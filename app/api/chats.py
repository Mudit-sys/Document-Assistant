import json
import time
import uuid
from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel

from app.api.auth import auth_database, require_authenticated_user, validate_auth_origin

router = APIRouter()

class ChatSessionCreate(BaseModel):
    name: str = "New Chat"
    messages: list[dict]

class ChatSessionUpdate(BaseModel):
    name: str
    messages: list[dict]

@router.get("/api/chats")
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

@router.post("/api/chats", status_code=201)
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

@router.put("/api/chats/{session_id}")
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

@router.delete("/api/chats/{session_id}")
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
