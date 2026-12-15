import asyncio
import base64
import hashlib
import hmac
import os
import re
import secrets
import sqlite3
import shutil
import time
import json
import uuid
from contextlib import contextmanager
from fastapi import FastAPI, HTTPException, UploadFile, File, Form, Request, Response
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from dotenv import load_dotenv

# Import our backend RAG pipeline components
from qa_chain import load_vector_store, create_rag_chain
from ingest import load_all_pdfs, chunk_documents
from vector_store import create_vector_store

load_dotenv()

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
AUTH_DB_PATH = os.getenv("AUTH_DB_PATH", os.path.join(BASE_DIR, "auth.sqlite3"))
ALLOWED_FRONTEND_ORIGINS = [
    origin.strip().rstrip("/")
    for origin in os.getenv(
        "FRONTEND_ORIGINS",
        "http://localhost:5173,http://127.0.0.1:5173",
    ).split(",")
    if origin.strip()
]
AUTH_COOKIE_SAMESITE = os.getenv("AUTH_COOKIE_SAMESITE", "lax").lower()
AUTH_COOKIE_SECURE = os.getenv(
    "AUTH_COOKIE_SECURE", "true" if os.getenv("RENDER") else "false"
).lower() in {"1", "true", "yes", "on"}
if AUTH_COOKIE_SAMESITE not in {"lax", "strict", "none"}:
    raise RuntimeError("AUTH_COOKIE_SAMESITE must be lax, strict, or none")
if AUTH_COOKIE_SAMESITE == "none" and not AUTH_COOKIE_SECURE:
    raise RuntimeError("AUTH_COOKIE_SECURE must be true when SameSite=None")

app = FastAPI(title="Dynamic RAG AI Server")

app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_FRONTEND_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

DB_PATH = os.path.join(BASE_DIR, "faiss_index")
DATASET_DIR = os.path.join(BASE_DIR, "dataset")
AUTH_SESSION_COOKIE = "paper_assistant_session"
AUTH_SESSION_TTL = 60 * 60 * 24 * 7
SCRYPT_N = 2**14
SCRYPT_R = 8
SCRYPT_P = 1
SCRYPT_KEY_LENGTH = 64
SCRYPT_MAX_MEMORY = 64 * 1024 * 1024

import time
START_TIME = time.time()

# Global variables for the AI Brain
vector_store = None
rag_chain = None

def ensure_brain_loaded():
    """
    Lazy-loads the AI brain only when needed to save RAM during server startup.
    """
    global vector_store, rag_chain
    if vector_store is None:
        print("Lazy-loading AI Brain into memory...")
        try:
            if os.path.exists(DB_PATH):
                vector_store = load_vector_store(DB_PATH)
                rag_chain = create_rag_chain(vector_store)
            else:
                print("No local database found. Brain will initialize on first upload.")
        except Exception as e:
            print(f"Warning: Failed to lazy-load brain: {e}")
            vector_store = None
            rag_chain = None

class ChatRequest(BaseModel):
    query: str
    chat_history: str = ""
    language: str = "English"
    search_mode: str = "pdf" # 'pdf' or 'web'

class TitleRequest(BaseModel):
    query: str

class AuthCredentials(BaseModel):
    username: str
    password: str

class SignupCredentials(AuthCredentials):
    confirm_password: str

class ChatSessionCreate(BaseModel):
    name: str = "New Chat"
    messages: list[dict]

class ChatSessionUpdate(BaseModel):
    name: str
    messages: list[dict]

@contextmanager
def auth_database():
    os.makedirs(os.path.dirname(os.path.abspath(AUTH_DB_PATH)), exist_ok=True)
    connection = sqlite3.connect(AUTH_DB_PATH, timeout=10)
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA foreign_keys = ON")
    try:
        yield connection
        connection.commit()
    except Exception:
        connection.rollback()
        raise
    finally:
        connection.close()

def initialize_auth_database():
    with auth_database() as connection:
        connection.executescript(
            """
            CREATE TABLE IF NOT EXISTS users (
                id INTEGER PRIMARY KEY,
                username TEXT NOT NULL UNIQUE,
                password_hash TEXT NOT NULL,
                created_at INTEGER NOT NULL
            );
            CREATE TABLE IF NOT EXISTS auth_sessions (
                token_hash TEXT PRIMARY KEY,
                user_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
                expires_at INTEGER NOT NULL,
                created_at INTEGER NOT NULL
            );
            CREATE INDEX IF NOT EXISTS auth_sessions_expiry
                ON auth_sessions(expires_at);
            CREATE TABLE IF NOT EXISTS chat_sessions (
                id TEXT PRIMARY KEY,
                owner_user_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
                name TEXT NOT NULL,
                messages TEXT NOT NULL,
                created_at INTEGER NOT NULL,
                updated_at INTEGER NOT NULL
            );
            CREATE INDEX IF NOT EXISTS chat_sessions_owner_updated
                ON chat_sessions(owner_user_id, updated_at DESC);
            """
        )
        connection.execute(
            "DELETE FROM auth_sessions WHERE expires_at <= ?", (int(time.time()),)
        )
    if os.name != "nt":
        os.chmod(AUTH_DB_PATH, 0o600)

def hash_password(password: str) -> str:
    salt = secrets.token_bytes(16)
    digest = hashlib.scrypt(
        password.encode("utf-8"),
        salt=salt,
        n=SCRYPT_N,
        r=SCRYPT_R,
        p=SCRYPT_P,
        dklen=SCRYPT_KEY_LENGTH,
        maxmem=SCRYPT_MAX_MEMORY,
    )
    salt_text = base64.urlsafe_b64encode(salt).decode("ascii").rstrip("=")
    digest_text = base64.urlsafe_b64encode(digest).decode("ascii").rstrip("=")
    return f"scrypt${salt_text}${digest_text}"

def verify_password(password: str, encoded_hash: str) -> bool:
    try:
        algorithm, salt_text, digest_text = encoded_hash.split("$", 2)
        if algorithm != "scrypt":
            return False
        salt = base64.urlsafe_b64decode(salt_text + "=" * (-len(salt_text) % 4))
        expected = base64.urlsafe_b64decode(
            digest_text + "=" * (-len(digest_text) % 4)
        )
        actual = hashlib.scrypt(
            password.encode("utf-8"),
            salt=salt,
            n=SCRYPT_N,
            r=SCRYPT_R,
            p=SCRYPT_P,
            dklen=SCRYPT_KEY_LENGTH,
            maxmem=SCRYPT_MAX_MEMORY,
        )
        return hmac.compare_digest(actual, expected)
    except (ValueError, TypeError):
        return False

def validate_auth_origin(request: Request):
    origin = request.headers.get("origin")
    if origin and origin.rstrip("/") not in ALLOWED_FRONTEND_ORIGINS:
        raise HTTPException(status_code=403, detail="Origin is not allowed")

def require_authenticated_user(request: Request):
    token = request.cookies.get(AUTH_SESSION_COOKIE)
    if not token:
        raise HTTPException(status_code=401, detail="Please log in to access chats.")
    token_hash = hashlib.sha256(token.encode("utf-8")).hexdigest()
    with auth_database() as connection:
        user = connection.execute(
            """
            SELECT users.id, users.username FROM auth_sessions
            JOIN users ON users.id = auth_sessions.user_id
            WHERE auth_sessions.token_hash = ? AND auth_sessions.expires_at > ?
            """,
            (token_hash, int(time.time())),
        ).fetchone()
    if user is None:
        raise HTTPException(status_code=401, detail="Please log in to access chats.")
    return user

def set_auth_session(user_id: int, request: Request, response: Response):
    previous_token = request.cookies.get(AUTH_SESSION_COOKIE)
    if previous_token:
        previous_hash = hashlib.sha256(previous_token.encode("ascii", errors="ignore")).hexdigest()
        with auth_database() as connection:
            connection.execute(
                "DELETE FROM auth_sessions WHERE token_hash = ?", (previous_hash,)
            )

    token = secrets.token_urlsafe(32)
    token_hash = hashlib.sha256(token.encode("ascii")).hexdigest()
    now = int(time.time())
    with auth_database() as connection:
        connection.execute(
            "INSERT INTO auth_sessions (token_hash, user_id, expires_at, created_at) "
            "VALUES (?, ?, ?, ?)",
            (token_hash, user_id, now + AUTH_SESSION_TTL, now),
        )
    response.set_cookie(
        AUTH_SESSION_COOKIE,
        token,
        max_age=AUTH_SESSION_TTL,
        path="/api",
        httponly=True,
        secure=AUTH_COOKIE_SECURE,
        samesite=AUTH_COOKIE_SAMESITE,
    )

def clear_auth_session(response: Response):
    response.delete_cookie(
        AUTH_SESSION_COOKIE,
        path="/api",
        httponly=True,
        secure=AUTH_COOKIE_SECURE,
        samesite=AUTH_COOKIE_SAMESITE,
    )

@app.post("/api/auth/signup", status_code=201)
async def signup(credentials: SignupCredentials, request: Request, response: Response):
    validate_auth_origin(request)
    username = credentials.username.strip().lower()
    if not re.fullmatch(r"[a-zA-Z0-9_.-]{3,32}", username, flags=re.ASCII):
        raise HTTPException(
            status_code=422,
            detail="Username must be 3-32 characters using letters, numbers, '.', '_' or '-'.",
        )
    if not 12 <= len(credentials.password) <= 128:
        raise HTTPException(
            status_code=422, detail="Password must be between 12 and 128 characters."
        )
    if credentials.password != credentials.confirm_password:
        raise HTTPException(status_code=422, detail="Passwords do not match.")

    initialize_auth_database()
    password_hash = await asyncio.to_thread(hash_password, credentials.password)
    now = int(time.time())
    try:
        with auth_database() as connection:
            cursor = connection.execute(
                "INSERT INTO users (username, password_hash, created_at) VALUES (?, ?, ?)",
                (username, password_hash, now),
            )
            user_id = cursor.lastrowid
    except sqlite3.IntegrityError:
        with auth_database() as connection:
            existing_user = connection.execute(
                "SELECT password_hash FROM users WHERE username = ?", (username,)
            ).fetchone()
        if existing_user and await asyncio.to_thread(
            verify_password, credentials.password, existing_user["password_hash"]
        ):
            raise HTTPException(
                status_code=409,
                detail="This account already exists. Please log in instead.",
            )
        raise HTTPException(status_code=409, detail="That username is already in use.")

    set_auth_session(user_id, request, response)
    return {"user": {"username": username}}

@app.post("/api/auth/login")
async def login(credentials: AuthCredentials, request: Request, response: Response):
    validate_auth_origin(request)
    username = credentials.username.strip().lower()
    initialize_auth_database()
    with auth_database() as connection:
        user = connection.execute(
            "SELECT id, username, password_hash FROM users WHERE username = ?",
            (username,),
        ).fetchone()

    if user is None:
        await asyncio.to_thread(hash_password, credentials.password)
        raise HTTPException(status_code=401, detail="Invalid username or password.")
    if not await asyncio.to_thread(
        verify_password, credentials.password, user["password_hash"]
    ):
        raise HTTPException(status_code=401, detail="Invalid username or password.")

    set_auth_session(user["id"], request, response)
    return {"user": {"username": user["username"]}}

@app.get("/api/auth/me")
async def current_user(request: Request, response: Response):
    initialize_auth_database()
    token = request.cookies.get(AUTH_SESSION_COOKIE)
    if not token:
        return {"user": None}

    token_hash = hashlib.sha256(token.encode("utf-8")).hexdigest()
    with auth_database() as connection:
        user = connection.execute(
            """
            SELECT users.username FROM auth_sessions
            JOIN users ON users.id = auth_sessions.user_id
            WHERE auth_sessions.token_hash = ? AND auth_sessions.expires_at > ?
            """,
            (token_hash, int(time.time())),
        ).fetchone()
    if user is None:
        clear_auth_session(response)
        return {"user": None}
    return {"user": {"username": user["username"]}}

@app.post("/api/auth/logout")
async def logout(request: Request, response: Response):
    validate_auth_origin(request)
    initialize_auth_database()
    token = request.cookies.get(AUTH_SESSION_COOKIE)
    if token:
        token_hash = hashlib.sha256(token.encode("utf-8")).hexdigest()
        with auth_database() as connection:
            connection.execute(
                "DELETE FROM auth_sessions WHERE token_hash = ?", (token_hash,)
            )
    clear_auth_session(response)
    return {"success": True}

@app.get("/api/chats")
async def list_chats(request: Request):
    user = require_authenticated_user(request)
    with auth_database() as connection:
        rows = connection.execute(
            """
            SELECT id, name, messages FROM chat_sessions
            WHERE owner_user_id = ? ORDER BY updated_at DESC
            """,
            (user["id"],),
        ).fetchall()
    return {
        "sessions": [
            {"id": row["id"], "name": row["name"], "messages": json.loads(row["messages"])}
            for row in rows
        ]
    }

@app.post("/api/chats", status_code=201)
async def create_chat(chat: ChatSessionCreate, request: Request):
    validate_auth_origin(request)
    user = require_authenticated_user(request)
    session_id = uuid.uuid4().hex
    now = int(time.time())
    name = chat.name.strip()[:100] or "New Chat"
    messages = json.dumps(chat.messages, ensure_ascii=False)
    with auth_database() as connection:
        connection.execute(
            """
            INSERT INTO chat_sessions (id, owner_user_id, name, messages, created_at, updated_at)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (session_id, user["id"], name, messages, now, now),
        )
    return {"id": session_id, "name": name, "messages": chat.messages}

@app.put("/api/chats/{session_id}")
async def update_chat(session_id: str, chat: ChatSessionUpdate, request: Request):
    validate_auth_origin(request)
    user = require_authenticated_user(request)
    with auth_database() as connection:
        result = connection.execute(
            """
            UPDATE chat_sessions SET name = ?, messages = ?, updated_at = ?
            WHERE id = ? AND owner_user_id = ?
            """,
            (
                chat.name.strip()[:100] or "New Chat",
                json.dumps(chat.messages, ensure_ascii=False),
                int(time.time()),
                session_id,
                user["id"],
            ),
        )
    if result.rowcount == 0:
        raise HTTPException(status_code=404, detail="Chat session not found.")
    return {"success": True}

@app.delete("/api/chats/{session_id}")
async def delete_chat(session_id: str, request: Request):
    validate_auth_origin(request)
    user = require_authenticated_user(request)
    with auth_database() as connection:
        result = connection.execute(
            "DELETE FROM chat_sessions WHERE id = ? AND owner_user_id = ?",
            (session_id, user["id"]),
        )
    if result.rowcount == 0:
        raise HTTPException(status_code=404, detail="Chat session not found.")
    return {"success": True}

@app.get("/api/metrics")
async def get_metrics():
    global vector_store
    ensure_brain_loaded()
    uptime_seconds = int(time.time() - START_TIME)
    
    vec_count = 0
    if vector_store and hasattr(vector_store, "index"):
        vec_count = vector_store.index.ntotal
        
    pdf_count = 0
    if os.path.exists(DATASET_DIR):
        pdf_count = len([f for f in os.listdir(DATASET_DIR) if f.endswith(".pdf")])
        
    return {
        "uptime": uptime_seconds,
        "vectors": vec_count,
        "pdfs": pdf_count,
        "model": "Llama 3.1"
    }

@app.post("/api/upload")
async def upload_document(file: UploadFile = File(...)):
    """
    Dynamically ingests a user-uploaded PDF into the AI's mathematical brain.
    """
    global vector_store
    global rag_chain
    ensure_brain_loaded()
    
    os.makedirs(DATASET_DIR, exist_ok=True)
    file_path = os.path.join(DATASET_DIR, file.filename)
    
    # Save the PDF to disk securely
    with open(file_path, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)
        
    import gc
    try:
        # Load ONLY the newly uploaded file to save RAM
        from langchain_community.document_loaders import PyMuPDFLoader
        loader = PyMuPDFLoader(file_path)
        new_docs = loader.load()
        for doc in new_docs:
            doc.metadata['source_file'] = file.filename
        
        new_chunks = chunk_documents(new_docs, chunk_size=500, chunk_overlap=50)
        del new_docs # Instantly free the raw document objects from RAM
        
        # Incremental Update: Add to existing store instead of re-creating everything
        if vector_store is None:
            vector_store = create_vector_store(new_chunks, DB_PATH)
        else:
            vector_store.add_documents(new_chunks)
            vector_store.save_local(DB_PATH)
            
        # Refresh the RAG chain with the updated vector store
        rag_chain = create_rag_chain(vector_store)
        
        # 🚀 Generate Automated Executive Summary:
        # SKIP THIS ON RENDER TO PREVENT OOM CRASHES
        if os.getenv("RENDER"):
            summary = "Paper ingested safely! (Auto-summary disabled on Render to save RAM). Ask me anything about the document below."
        else:
            latest_chunks = [c.page_content for c in new_chunks][:4]
            combined_text = "\n\n".join(latest_chunks)
            summary = "No readable text found for summarization."
            if combined_text.strip():
                from shared_resources import get_llm
                from langchain_core.prompts import PromptTemplate
                llm_summarizer = get_llm(temperature=0.2)
                summary_prompt = PromptTemplate.from_template(
                    "You are an expert document analyst. Read the following excerpts from a newly uploaded document named '{filename}':\n\n{text}\n\nWrite a concise 2-paragraph executive summary capturing the key topics, purpose, and highlights of this document. Make it sound extremely professional and engaging."
                )
                summary_chain = summary_prompt | llm_summarizer
                summary_res = summary_chain.invoke({"filename": file.filename, "text": combined_text})
                summary = summary_res.content.strip()
        
        return {
            "success": True, 
            "message": f"'{file.filename}' processed safely.", 
            "summary": summary
        }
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
            
        gc.collect() # Force memory cleanup after heavy processing

@app.post("/api/chat")
async def chat_endpoint(request: ChatRequest):
    global vector_store
    global rag_chain
    ensure_brain_loaded()
    try:
        from langchain_community.tools import DuckDuckGoSearchRun
        from langchain_groq import ChatGroq
        from langchain_core.prompts import PromptTemplate
        
        # 🌐 EXPLICIT WEB SEARCH AGENT MODE OVERRIDE
        if hasattr(request, 'search_mode') and request.search_mode == 'web':
            try:
                search = DuckDuckGoSearchRun()
                web_results = search.run(request.query)
            except Exception as e:
                web_results = f"DuckDuckGo Search Engine blocked the request (Rate Limit / Connection Error). Unable to fetch live data. Error trace: {str(e)}"
                
            from shared_resources import get_llm
            llm = get_llm(temperature=0.4)
            
            lang_instruction = f" You MUST translate your entire answer and output perfectly into {request.language}." if request.language != "English" else ""
            fallback_prompt = PromptTemplate.from_template(
                "You are an AI Web Engine. The user asked: '{query}'. Answer carefully relying ONLY on this real-time scraped web data: {web_data}\n\n(IMPORTANT:{lang_instruction} After your answer, append '|||' and 3 short follow-up questions separated by '|||'.)"
            )
            fallback_ans = (fallback_prompt | llm).invoke({"query": request.query, "web_data": web_results[:3000], "lang_instruction": lang_instruction})
            
            answer = "🌐 *Explicit Web Search Mode Triggered*\n\n"
            suggestions = []
            if "|||" in fallback_ans.content:
                f_parts = fallback_ans.content.split("|||")
                answer += f_parts[0].strip()
                suggestions = [p.strip() for p in f_parts[1:] if p.strip()][:3]
            else:
                answer += fallback_ans.content
                
            sources = [{"page_content": web_results[:400] + "...", "source_file": "DuckDuckGo Web Scraper Engine", "page": "Live Internet Data"}]
            return {"answer": answer, "sources": sources, "suggestions": suggestions}

        # 📄 STANDARD MULTI-MODAL FAISS PIPELINE
        if not rag_chain:
            if not os.getenv("GROQ_API_KEY"):
                detail = "GROQ_API_KEY is not configured on the backend. Add it to the backend .env file and restart the server."
            else:
                detail = "No document or website has been ingested into the AI brain yet. Paste a website URL, upload a PDF, or add a YouTube link first."
            raise HTTPException(status_code=503, detail=detail)
    
        # Secretly force the LLM to generate predicted follow-up queries and Translate!
        lang_instruction = f" You MUST translate your entire answer and output perfectly into {request.language}." if request.language != "English" else ""
        augmented_query = request.query + f"\n\n(IMPORTANT:{lang_instruction} At the very end of your answer, regardless of language, you MUST append the exact delimiter '|||' followed by exactly 3 short, intelligent suggested follow-up questions the user can ask next in {request.language}, separated by '|||'.)"
        
        response = rag_chain.invoke({
            "input": augmented_query,
            "chat_history": request.chat_history
        })
        
        raw_answer = response["answer"]
        sources = []
        suggestions = []
        
        # Parse out the secret suggestions
        if "|||" in raw_answer:
            parts = raw_answer.split("|||")
            answer = parts[0].strip()
            suggestions = [p.strip() for p in parts[1:] if p.strip()][:3] # Grab maximum 3 suggestions safely
        else:
            answer = raw_answer

        # 🌐 AGENTIC HYBRID RAG: Live Internet Web Search Fallback!
        if "don't know" in answer.lower() or "not present in the context" in answer.lower():
            try:
                search = DuckDuckGoSearchRun()
                web_results = search.run(request.query)
                
                from shared_resources import get_llm
                llm = get_llm(temperature=0.4)
                fallback_prompt = PromptTemplate.from_template(
                    "You are an AI. The user asked: '{query}'. Answer this using entirely live internet data: {web_data}\nAfter your answer, append '|||' and 3 short follow-up questions separated by '|||'."
                )
                fallback_ans = (fallback_prompt | llm).invoke({"query": request.query, "web_data": web_results[:3000]})
                
                # Check for suggestions in fallback!
                if "|||" in fallback_ans.content:
                    f_parts = fallback_ans.content.split("|||")
                    answer = "🌐 *Web Search Fallback Triggered*\n\n" + f_parts[0].strip()
                    suggestions = [p.strip() for p in f_parts[1:] if p.strip()][:3]
                else:
                    answer = "🌐 *Web Search Fallback Triggered*\n\n" + fallback_ans.content
                    
                sources.append({
                    "page_content": web_results[:400] + "...", 
                    "source_file": "Live Internet (DuckDuckGo Engine)", 
                    "page": "Web Search"
                })
            except Exception as e:
                pass
        else:
            # 📄 Traditional Document Citations
            for doc in response["context"]:
                sources.append({
                    "page_content": doc.page_content[:400] + "...", 
                    "source_file": doc.metadata.get("source_file", "Unknown Document"),
                    "page": doc.metadata.get("page", "?")
                })
            
        return {
            "answer": answer,
            "sources": sources,
            "suggestions": suggestions
        }
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/api/youtube")
async def process_youtube(link: str = Form(...)):
    global vector_store, rag_chain
    try:
        from youtube_transcript_api import YouTubeTranscriptApi
        import urllib.parse as urlparse
        from langchain_core.documents import Document
        from langchain_text_splitters import RecursiveCharacterTextSplitter
        from langchain_huggingface import HuggingFaceEmbeddings
        from langchain_community.vectorstores import FAISS
        
        if "v=" in link:
            video_id = link.split("v=")[1].split("&")[0]
        elif "youtu.be/" in link:
            video_id = link.split("youtu.be/")[1].split("?")[0]
        else:
            raise Exception("Invalid YouTube URL")
            
        transcript = YouTubeTranscriptApi.get_transcript(video_id)
        full_text = " ".join([t['text'] for t in transcript])
        
        docs = [Document(page_content=full_text, metadata={"source_file": f"YT Video (ID: {video_id})", "page": "Transcript"})]
        
        splitter = RecursiveCharacterTextSplitter(chunk_size=800, chunk_overlap=150)
        splits = splitter.split_documents(docs)
        
        
        from shared_resources import get_embeddings
        embeddings = get_embeddings()
        
        if vector_store:
            vector_store.add_documents(splits)
        else:
            vector_store = FAISS.from_documents(splits, embeddings)
            
        vector_store.save_local(DB_PATH)
        rag_chain = create_rag_chain(vector_store)
        
        return {"success": True, "message": "YouTube Video dynamically vectorized and merged!"}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/api/wipe")
async def wipe_memory():
    """Destroys FAISS memory context permanently across sessions."""
    global vector_store, rag_chain
    vector_store = None
    rag_chain = None
    
    if os.path.exists(DATASET_DIR):
        try:
            shutil.rmtree(DATASET_DIR)
        except Exception:
            pass
            
    if os.path.exists(DB_PATH):
        try:
            shutil.rmtree(DB_PATH)
        except Exception:
            pass
            
    import gc
    gc.collect() # Instantly release RAM after wiping
    return {"success": True, "message": "Memory Wiped"}

@app.post("/api/scrape")
async def scrape_website(link: str = Form(...)):
    global vector_store, rag_chain
    if not os.getenv("GROQ_API_KEY"):
        raise HTTPException(
            status_code=503,
            detail="GROQ_API_KEY is not configured on the backend. Add it to the backend .env file and restart the server before ingesting websites.",
        )
    try:
        import requests
        from bs4 import BeautifulSoup
        from langchain_core.documents import Document
        from langchain_text_splitters import RecursiveCharacterTextSplitter
        from langchain_huggingface import HuggingFaceEmbeddings
        from langchain_community.vectorstores import FAISS
        
        headers = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"}
        res = requests.get(link, headers=headers, timeout=10)
        soup = BeautifulSoup(res.text, "html.parser")
        
        for script in soup(["script", "style"]):
            script.extract()
        text = soup.get_text(separator=" ", strip=True)
        
        docs = [Document(page_content=text, metadata={"source_file": "Web Article", "page": link})]
        
        splitter = RecursiveCharacterTextSplitter(chunk_size=800, chunk_overlap=150)
        splits = splitter.split_documents(docs)
        
        from shared_resources import get_embeddings
        embeddings = get_embeddings()
        
        if vector_store:
            vector_store.add_documents(splits)
        else:
            vector_store = FAISS.from_documents(splits, embeddings)
            
        vector_store.save_local(DB_PATH)
        rag_chain = create_rag_chain(vector_store)
        
        return {"success": True, "message": "Website scraped successfully"}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/api/vision")
async def process_vision(image: UploadFile = File(...), query: str = Form("Analyze this image and explain any math, charts, or diagrams in extreme detail.")):
    try:
        import base64
        import requests
        import os
        
        contents = await image.read()
        base64_image = base64.b64encode(contents).decode('utf-8')
        
        api_key = os.getenv("GROQ_API_KEY")
        if not api_key:
            raise Exception("GROQ_API_KEY missing")
            
        headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json"
        }
        
        payload = {
            "model": "llama-3.2-11b-vision-preview",
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": query},
                        {"type": "image_url", "image_url": {"url": f"data:{image.content_type};base64,{base64_image}"}}
                    ]
                }
            ],
            "temperature": 0.4
        }
        
        res = requests.post("https://api.groq.com/openai/v1/chat/completions", json=payload, headers=headers, timeout=60)
        data = res.json()
        if res.status_code != 200:
            raise Exception(data.get("error", {}).get("message", "Vision API failed"))
            
        answer = data["choices"][0]["message"]["content"]
        return {"answer": answer}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/api/title")
async def generate_title(request: TitleRequest):
    try:
        from langchain_groq import ChatGroq
        from langchain_core.prompts import PromptTemplate
        from shared_resources import get_llm
        llm = get_llm(temperature=0.7)
        prompt = PromptTemplate.from_template("Generate a very short, clever 3-5 word title summarizing this specific chat topic. DO NOT USE QUOTES or extra text. Topic: {query}")
        ans = (prompt | llm).invoke({"query": request.query})
        return {"title": ans.content.strip().replace('"', '')}
    except Exception as e:
        return {"title": request.query[:15] + "..."}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8080)
