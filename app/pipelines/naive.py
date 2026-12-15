"""Variant A: naive RAG.

Dense top-k retrieval + stuffed prompt + generation. This is the historical
qa_chain behavior behind the uniform PipelineResult contract.
"""

import os
import time
from operator import itemgetter

from langchain_community.vectorstores import FAISS
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import RunnableParallel, RunnablePassthrough

from app import config
from app.llm import get_embeddings, get_llm
from app.pipelines.base import PipelineRequest, PipelineResult, empty_result
from app.suggestions import split_raw_answer

PROMPT_TEMPLATE = (
    "You are a highly intelligent Document Assistant.\n"
    "For any questions regarding facts, concepts, or information, you MUST answer based strictly on the provided Context excerpts. If the answer is not present in the Context, you must say \"I don't know based on the provided documents,\" do not guess or hallucinate outside facts.\n"
    "However, you are allowed to politely respond to simple casual greetings or conversational pleasantries (like \"hello\", \"hi\", \"how are you\", \"okay\", \"thanks\") in a friendly manner without referencing the context.\n"
    "\n"
    "Chat History: \n"
    "{chat_history}\n"
    "\n"
    "Context: \n"
    "{context}\n"
    "\n"
    "Question: {input}\n"
    "\n"
    "Detailed Answer:"
)


def load_vector_store(db_path: str | None = None):
    embeddings = get_embeddings()
    # allow_dangerous_deserialization is required locally to load the pickle file
    return FAISS.load_local(
        db_path or config.DB_PATH,
        embeddings,
        allow_dangerous_deserialization=True,
    )


def format_docs(docs):
    return "\n\n".join(doc.page_content for doc in docs)


def create_rag_chain(vector_store):
    """Build the naive chain: retriever -> prompt -> LLM, keeping source docs."""
    if not os.getenv("GROQ_API_KEY"):
        return None

    retriever = vector_store.as_retriever(search_kwargs={"k": 3})
    llm = get_llm(temperature=0)
    prompt = PromptTemplate.from_template(PROMPT_TEMPLATE)

    rag_chain_from_docs = (
        RunnablePassthrough.assign(context=(lambda x: format_docs(x["context"])))
        | prompt
        | llm
        | StrOutputParser()
    )

    return RunnableParallel(
        {
            "context": itemgetter("input") | retriever,
            "input": itemgetter("input"),
            "chat_history": itemgetter("chat_history"),
        }
    ).assign(answer=rag_chain_from_docs)


def run(request: PipelineRequest) -> PipelineResult:
    """Run naive RAG for a request. The API guarantees the brain is loaded."""
    from app.state import brain

    started = time.perf_counter()
    if brain.rag_chain is None:
        raise RuntimeError("Naive RAG chain is not initialized")

    llm_query = request.get("query", "") + request.get("prompt_suffix", "")
    response = brain.rag_chain.invoke(
        {
            "input": llm_query,
            "chat_history": request.get("chat_history", ""),
        }
    )
    answer, suggestions = split_raw_answer(response["answer"])

    citations = [
        {
            "chunk_id": doc.metadata.get("chunk_id", ""),
            "source_file": doc.metadata.get("source_file", "Unknown Document"),
            "page": doc.metadata.get("page", "?"),
            "excerpt": doc.page_content[:400] + "...",
            "score": None,
        }
        for doc in response["context"]
    ]

    return empty_result(
        answer,
        suggestions=suggestions,
        citations=citations,
        trace=[
            {
                "step": "retrieve",
                "decision": f"dense top-{len(citations)}",
                "latency_ms": int((time.perf_counter() - started) * 1000),
                "detail": {"k": 3},
            }
        ],
        latency_ms=int((time.perf_counter() - started) * 1000),
        usage={"llm_calls": 1, "retries": 0},
    )