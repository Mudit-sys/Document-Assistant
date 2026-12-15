import asyncio
import base64
import hashlib
import hmac
import os
import re
import secrets
import sqlite3
import time
from contextlib import contextmanager
from fastapi import APIRouter, HTTPException, Request, Response
from pydantic import BaseModel

from app.config import (
    AUTH_DB_PATH,
    AUTH_SESSION_COOKIE,
    AUTH_SESSION_TTL,
    SCRYPT_N,
    SCRYPT_R,
    SCRYPT_P,
    SCRYPT_KEY_LENGTH,
    SCRYPT_MAX_MEMORY,
    ALLOWED_FRONTEND_ORIGINS,
    AUTH_COOKIE_SECURE,
    AUTH_COOKIE_SAMESITE,
)

router = APIRouter()

class AuthCredentials(BaseModel):
    username: str
    password: str

class SignupCredentials(AuthCredentials):
    confirm_password: str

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

@router.post("/api/auth/signup", status_code=201)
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

@router.post("/api/auth/login")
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

@router.get("/api/auth/me")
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

@router.post("/api/auth/logout")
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
