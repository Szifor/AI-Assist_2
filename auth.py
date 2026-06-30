"""
auth.py — AutoAssist v2.3
============================
SQLite-backed authentication with JWT tokens.

Tables:
  users         — engineer accounts with bcrypt-hashed passwords
  chat_messages — per-user chat history per domain
  jobs          — audit log of every TARA / HARA / Safety Plan run

Dependencies:
  python-jose[cryptography]
  passlib[bcrypt]

First-time setup:
  python setup_users.py
"""

import os
import sqlite3
import uuid
from datetime import datetime, timedelta
from typing import Optional

from dotenv import load_dotenv
from fastapi import APIRouter, Depends, HTTPException, status
from fastapi.security import HTTPBearer, HTTPAuthorizationCredentials
from jose import JWTError, jwt
from passlib.context import CryptContext
from pydantic import BaseModel

load_dotenv()

# ── Config from .env ──────────────────────────────────────────────
SECRET_KEY         = os.getenv("JWT_SECRET", "change-this-in-production")
ALGORITHM          = "HS256"
TOKEN_EXPIRE_HOURS = int(os.getenv("TOKEN_EXPIRE_HOURS", "8"))
DB_PATH            = os.getenv("DB_PATH", "autoassist.db")

# ── Crypto ────────────────────────────────────────────────────────
pwd_context = CryptContext(schemes=["bcrypt"], deprecated="auto")
bearer      = HTTPBearer()

router = APIRouter(prefix="/auth", tags=["auth"])


# ─────────────────────────────────────────────────────────────────
# DATABASE
# ─────────────────────────────────────────────────────────────────

def get_db() -> sqlite3.Connection:
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def init_db():
    """Create all tables on startup."""
    conn = get_db()
    conn.executescript("""
    CREATE TABLE IF NOT EXISTS users (
        id            TEXT PRIMARY KEY,
        username      TEXT UNIQUE NOT NULL,
        full_name     TEXT NOT NULL,
        password_hash TEXT NOT NULL,
        role          TEXT NOT NULL DEFAULT 'engineer',
        created_at    TEXT NOT NULL
    );

    CREATE TABLE IF NOT EXISTS chat_messages (
        id        TEXT PRIMARY KEY,
        user_id   TEXT NOT NULL,
        domain    TEXT NOT NULL DEFAULT 'cybersecurity',
        role      TEXT NOT NULL,
        content   TEXT NOT NULL,
        sources   TEXT,
        grounded  INTEGER DEFAULT 0,
        timestamp TEXT NOT NULL,
        FOREIGN KEY (user_id) REFERENCES users(id)
    );

    CREATE TABLE IF NOT EXISTS jobs (
        id           TEXT PRIMARY KEY,
        user_id      TEXT NOT NULL,
        username     TEXT NOT NULL,
        job_type     TEXT NOT NULL,
        product_name TEXT NOT NULL,
        status       TEXT NOT NULL DEFAULT 'running',
        filename     TEXT,
        created_at   TEXT NOT NULL,
        completed_at TEXT,
        FOREIGN KEY (user_id) REFERENCES users(id)
    );
    """)
    conn.commit()
    conn.close()
    print(f"✅ Database ready: {DB_PATH}")


# ─────────────────────────────────────────────────────────────────
# PASSWORD & JWT UTILS
# ─────────────────────────────────────────────────────────────────

def hash_password(pw: str) -> str:
    return pwd_context.hash(pw)


def verify_password(plain: str, hashed: str) -> bool:
    return pwd_context.verify(plain, hashed)


def create_token(username: str) -> str:
    exp = datetime.utcnow() + timedelta(hours=TOKEN_EXPIRE_HOURS)
    return jwt.encode({"sub": username, "exp": exp}, SECRET_KEY, algorithm=ALGORITHM)


# ─────────────────────────────────────────────────────────────────
# AUTH DEPENDENCY
# ─────────────────────────────────────────────────────────────────

def get_current_user(creds: HTTPAuthorizationCredentials = Depends(bearer)) -> dict:
    """FastAPI dependency — validates JWT, returns user dict."""
    err = HTTPException(
        status_code=status.HTTP_401_UNAUTHORIZED,
        detail="Invalid or expired token. Please log in again.",
    )
    try:
        payload  = jwt.decode(creds.credentials, SECRET_KEY, algorithms=[ALGORITHM])
        username = payload.get("sub")
        if not username:
            raise err
    except JWTError:
        raise err

    conn = get_db()
    row  = conn.execute("SELECT * FROM users WHERE username=?", (username,)).fetchone()
    conn.close()

    if not row:
        raise err
    return dict(row)


# ─────────────────────────────────────────────────────────────────
# REQUEST MODELS
# ─────────────────────────────────────────────────────────────────

class LoginRequest(BaseModel):
    username: str
    password: str


class SaveMessageRequest(BaseModel):
    domain:   str  = "cybersecurity"
    role:     str
    content:  str
    sources:  list = []
    grounded: bool = False


# ─────────────────────────────────────────────────────────────────
# AUTH ROUTES
# ─────────────────────────────────────────────────────────────────

@router.post("/login")
def login(req: LoginRequest):
    conn = get_db()
    row  = conn.execute("SELECT * FROM users WHERE username=?", (req.username,)).fetchone()
    conn.close()

    if not row or not verify_password(req.password, row["password_hash"]):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Incorrect username or password.",
        )

    token = create_token(row["username"])
    return {
        "access_token": token,
        "token_type":   "bearer",
        "user": {
            "id":        row["id"],
            "username":  row["username"],
            "full_name": row["full_name"],
            "role":      row["role"],
        },
    }


@router.get("/me")
def me(user: dict = Depends(get_current_user)):
    return {k: user[k] for k in ("id", "username", "full_name", "role")}


# ─────────────────────────────────────────────────────────────────
# CHAT HISTORY
# ─────────────────────────────────────────────────────────────────

@router.post("/chat/save")
def save_message(req: SaveMessageRequest, user: dict = Depends(get_current_user)):
    conn = get_db()
    conn.execute(
        "INSERT INTO chat_messages VALUES (?,?,?,?,?,?,?,?)",
        (
            str(uuid.uuid4()),
            user["id"],
            req.domain,
            req.role,
            req.content,
            ",".join(req.sources) if req.sources else "",
            int(req.grounded),
            datetime.utcnow().isoformat(),
        ),
    )
    conn.commit()
    conn.close()
    return {"ok": True}


@router.get("/chat/history")
def get_history(domain: str = "cybersecurity", user: dict = Depends(get_current_user)):
    conn = get_db()
    rows = conn.execute(
        "SELECT * FROM chat_messages WHERE user_id=? AND domain=? ORDER BY timestamp ASC",
        (user["id"], domain),
    ).fetchall()
    conn.close()
    return [
        {
            "role":      r["role"],
            "content":   r["content"],
            "sources":   [s for s in r["sources"].split(",") if s] if r["sources"] else [],
            "grounded":  bool(r["grounded"]),
            "timestamp": r["timestamp"],
        }
        for r in rows
    ]


@router.delete("/chat/history")
def clear_history(domain: str = "cybersecurity", user: dict = Depends(get_current_user)):
    conn = get_db()
    conn.execute(
        "DELETE FROM chat_messages WHERE user_id=? AND domain=?",
        (user["id"], domain),
    )
    conn.commit()
    conn.close()
    return {"ok": True}


# ─────────────────────────────────────────────────────────────────
# JOBS
# ─────────────────────────────────────────────────────────────────

@router.get("/jobs")
def get_jobs(user: dict = Depends(get_current_user)):
    """Admins see all jobs. Engineers see only their own."""
    conn = get_db()
    if user["role"] == "admin":
        rows = conn.execute(
            "SELECT * FROM jobs ORDER BY created_at DESC LIMIT 200"
        ).fetchall()
    else:
        rows = conn.execute(
            "SELECT * FROM jobs WHERE user_id=? ORDER BY created_at DESC LIMIT 50",
            (user["id"],),
        ).fetchall()
    conn.close()
    return [dict(r) for r in rows]
