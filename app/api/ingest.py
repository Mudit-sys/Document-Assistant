"""Document, YouTube, website ingestion and memory wipe endpoints."""

import os
import shutil

from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile

from app.config import DATASET_DIR, DB_PATH, MAX_UPLOAD_BYTES, MAX_UPLOAD_MB
from app.demo import demo_mode
from app.ingestion.index import add_to_store, create_store, load_docstore
from app.llm import get_selected_provider_key_env, is_selected_provider_configured
from app.pipelines.naive import create_rag_chain
from app.rate_limit import enforce_rate_limit
from app.retrieval.scope import normalize_chat_id
from app.state import brain
from ingest import chunk_documents

router = APIRouter()


def _normalize_chat_id_or_422(chat_id: str | None) -> str:
    """Validate and canonicalize a chat ID, mapping invalid values to 422."""
    try:
        return normalize_chat_id(chat_id)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc))


def validate_upload_size(size_bytes: int | None) -> None:
    """Reject uploads larger than the configured limit."""
    if size_bytes is not None and size_bytes > MAX_UPLOAD_BYTES:
        raise HTTPException(
            status_code=413,
            detail=f"File exceeds the {MAX_UPLOAD_MB} MB upload limit.",
        )


def validate_url(url: str) -> None:
    """Validate that URL is absolute http/https with a valid hostname."""
    from urllib.parse import urlsplit

    try:
        parsed = urlsplit(url)
    except ValueError:
        raise HTTPException(
            status_code=422,
            detail="Invalid URL: malformed URL.",
        )
    if not parsed.scheme or parsed.scheme.lower() not in ("http", "https"):
        raise HTTPException(
            status_code=422,
            detail=f"Invalid URL scheme '{parsed.scheme or 'none'}'. Only http:// and https:// URLs are allowed.",
        )
    try:
        hostname = parsed.hostname
        parsed.port  # Accessing .port validates malformed/out-of-range ports.
    except ValueError:
        raise HTTPException(
            status_code=422,
            detail="Invalid URL: malformed hostname or port.",
        )
    if not hostname:
        raise HTTPException(
            status_code=422,
            detail="Invalid URL: missing hostname.",
        )
    if any(char.isspace() for char in hostname):
        raise HTTPException(
            status_code=422,
            detail="Invalid URL: hostname contains whitespace.",
        )


def _create_store_or_raise(chunks):
    """Create a new index only when no existing index needs protecting."""
    if brain.load_error or brain.index_exists():
        raise HTTPException(
            status_code=503,
            detail="The existing document index could not be loaded. Fix or wipe it before adding new documents.",
        )
    return create_store(chunks, DB_PATH)


def _refresh_docstore():
    """Reload docstore state and invalidate the derived BM25 index."""
    brain.docstore = load_docstore(DB_PATH)
    brain.bm25 = None


@router.post("/api/upload", dependencies=[Depends(demo_mode), Depends(enforce_rate_limit)])
async def upload_document(
    file: UploadFile = File(...),
    chat_id: str | None = Form(..., min_length=1, max_length=100)
):
    """
    Dynamically ingests a user-uploaded PDF into the AI's mathematical brain.
    """
    chat_id = _normalize_chat_id_or_422(chat_id)

    brain.ensure_loaded()

    os.makedirs(DATASET_DIR, exist_ok=True)
    filename = os.path.basename(file.filename or "")
    if not filename or filename != file.filename:
        raise HTTPException(status_code=400, detail="Invalid file name.")
    validate_upload_size(file.size)
    file_path = os.path.join(DATASET_DIR, filename)

    import gc
    try:
        # Save the PDF to disk securely
        with open(file_path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)
        validate_upload_size(os.path.getsize(file_path))
        # Load ONLY the newly uploaded file to save RAM
        from langchain_community.document_loaders import PyMuPDFLoader
        loader = PyMuPDFLoader(file_path)
        new_docs = loader.load()
        for doc in new_docs:
            doc.metadata['source_file'] = filename
            # Set chat_id metadata for chat scoping
            doc.metadata['chat_id'] = chat_id

        new_chunks = chunk_documents(new_docs, chunk_size=500, chunk_overlap=50)
        del new_docs  # Instantly free the raw document objects from RAM

        # Incremental Update: Add to existing store instead of re-creating everything
        if brain.vector_store is None:
            brain.vector_store = _create_store_or_raise(new_chunks)
        else:
            add_to_store(brain.vector_store, new_chunks, DB_PATH)
        _refresh_docstore()

        # Refresh the RAG chain with the updated vector store (global, no chat scope)
        brain.rag_chain = create_rag_chain(brain.vector_store, chat_id=None)

        # 🚀 Generate Automated Executive Summary:
        # SKIP THIS ON RENDER TO PREVENT OOM CRASHES
        if os.getenv("RENDER"):
            summary = "Paper ingested safely! (Auto-summary disabled on Render to save RAM). Ask me anything about the document below."
        else:
            latest_chunks = [c.page_content for c in new_chunks][:4]
            combined_text = "\n\n".join(latest_chunks)
            summary = "No readable text found for summarization."
            if combined_text.strip():
                from app.llm import get_llm
                from langchain_core.prompts import PromptTemplate
                try:
                    llm_summarizer = get_llm(temperature=0.2, max_tokens=512)
                    summary_prompt = PromptTemplate.from_template(
                        "You are an expert document analyst. Read the following excerpts from a newly uploaded document named '{filename}':\n\n{text}\n\nWrite a concise 2-paragraph executive summary capturing the key topics, purpose, and highlights of this document. Make it sound extremely professional and engaging."
                    )
                    summary_chain = summary_prompt | llm_summarizer
                    summary_res = summary_chain.invoke({"filename": filename, "text": combined_text})
                    summary = summary_res.content.strip()
                except Exception as exc:
                    print(f"Warning: summary generation failed: {exc}")
                    summary = (
                        "Document ingested successfully. Automatic summary "
                        "is temporarily unavailable."
                    )

        return {
            "success": True,
            "message": f"'{filename}' processed safely.",
            "summary": summary
        }
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to ingest document: {str(e)}")
    finally:
        # Cleanup: Remove the raw PDF file from disk after ingestion to save space/RAM
        if 'file_path' in locals() and os.path.exists(file_path):
            os.remove(file_path)

        # Linux-specific Magic Bullet: Force release memory to the OS
        try:
            import ctypes
            libc = ctypes.CDLL("libc.so.6")
            libc.malloc_trim(0)
        except Exception:
            pass

        gc.collect()  # Force memory cleanup after heavy processing


@router.post("/api/youtube", dependencies=[Depends(demo_mode), Depends(enforce_rate_limit)])
async def process_youtube(
    link: str = Form(...),
    chat_id: str | None = Form(..., min_length=1, max_length=100)
):
    chat_id = _normalize_chat_id_or_422(chat_id)

    brain.ensure_loaded()
    try:
        from youtube_transcript_api import YouTubeTranscriptApi
        from langchain_core.documents import Document
        from langchain_text_splitters import RecursiveCharacterTextSplitter

        if "v=" in link:
            video_id = link.split("v=")[1].split("&")[0]
        elif "youtu.be/" in link:
            video_id = link.split("youtu.be/")[1].split("?")[0]
        else:
            raise Exception("Invalid YouTube URL")

        transcript = YouTubeTranscriptApi.get_transcript(video_id)
        full_text = " ".join([t['text'] for t in transcript])

        docs = [Document(
            page_content=full_text,
            metadata={
                "source_file": f"YT Video (ID: {video_id})",
                "page": "Transcript",
                "chat_id": chat_id
            }
        )]

        splitter = RecursiveCharacterTextSplitter(chunk_size=800, chunk_overlap=150)
        splits = splitter.split_documents(docs)


        if brain.vector_store:
            add_to_store(brain.vector_store, splits, DB_PATH)
        else:
            brain.vector_store = _create_store_or_raise(splits)
        _refresh_docstore()
        brain.rag_chain = create_rag_chain(brain.vector_store, chat_id=None)

        return {"success": True, "message": "YouTube Video dynamically vectorized and merged!"}
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/api/wipe", dependencies=[Depends(demo_mode), Depends(enforce_rate_limit)])
async def wipe_memory():
    """Destroys FAISS memory context permanently across sessions."""
    brain.reset()

    errors = []
    if os.path.exists(DATASET_DIR):
        try:
            shutil.rmtree(DATASET_DIR)
        except Exception as exc:
            errors.append(f"{DATASET_DIR}: {exc}")

    if os.path.exists(DB_PATH):
        try:
            shutil.rmtree(DB_PATH)
        except Exception as exc:
            errors.append(f"{DB_PATH}: {exc}")

    if errors:
        raise HTTPException(
            status_code=500, detail="Failed to wipe: " + "; ".join(errors)
        )

    import gc
    gc.collect()  # Instantly release RAM after wiping
    return {"success": True, "message": "Memory Wiped"}


@router.post("/api/scrape", dependencies=[Depends(demo_mode), Depends(enforce_rate_limit)])
async def scrape_website(
    link: str = Form(...),
    chat_id: str | None = Form(..., min_length=1, max_length=100)
):
    chat_id = _normalize_chat_id_or_422(chat_id)

    if not is_selected_provider_configured():
        key_env = get_selected_provider_key_env()
        raise HTTPException(
            status_code=503,
            detail=f"{key_env} is not configured on the backend. Add it to the backend .env file and restart the server before ingesting websites.",
        )
    brain.ensure_loaded()
    validate_url(link)
    try:
        import requests
        from bs4 import BeautifulSoup
        from langchain_core.documents import Document
        from langchain_text_splitters import RecursiveCharacterTextSplitter

        headers = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"}
        res = requests.get(link, headers=headers, timeout=10)
        soup = BeautifulSoup(res.text, "html.parser")

        for script in soup(["script", "style"]):
            script.extract()
        text = soup.get_text(separator=" ", strip=True)

        docs = [Document(
            page_content=text,
            metadata={
                "source_file": "Web Article",
                "page": link,
                "chat_id": chat_id
            }
        )]

        splitter = RecursiveCharacterTextSplitter(chunk_size=800, chunk_overlap=150)
        splits = splitter.split_documents(docs)

        if brain.vector_store:
            add_to_store(brain.vector_store, splits, DB_PATH)
        else:
            brain.vector_store = _create_store_or_raise(splits)
        _refresh_docstore()
        brain.rag_chain = create_rag_chain(brain.vector_store, chat_id=None)

        return {"success": True, "message": "Website scraped successfully"}
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
