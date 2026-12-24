"""
NEXORA CORE — app.py (v10.0.0)
All-in-One Mobile-First AI Manhwa Production Studio, Deep Red-Team Critic,
Telugu Conversational AI, Image Prompt Architect, and Direct URL Video Streamer.

Python 3.10+
Required: streamlit
Optional AI integrations use Python standard library (urllib).
Security: Configure OPENAI_API_KEY / GEMINI_API_KEY via Streamlit Secrets or
environment variables. Never hardcode API keys in source code.
"""

from __future__ import annotations

import json
import os
import re
import sqlite3
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.parse import urlparse
from urllib.request import Request, urlopen

import streamlit as st
import streamlit.components.v1 as components


# ---------------------------------------------------------------------------
# App Configuration & Security
# ---------------------------------------------------------------------------

APP_NAME = "NEXORA CORE"
APP_VERSION = "10.0.0"
ROOT = Path(__file__).resolve().parent
DATA_DIR = Path(os.getenv("NEXORA_DATA_DIR", str(ROOT / "storage")))
PROJECT_DIR = DATA_DIR / "projects"
DB_PATH = Path(os.getenv("NEXORA_DB_PATH", str(DATA_DIR / "nexora.db")))

DATA_DIR.mkdir(parents=True, exist_ok=True)
PROJECT_DIR.mkdir(parents=True, exist_ok=True)

# Planned Modular Engine Registry (Future Plug-in Hooks)
ENGINE_REGISTRY = [
    "omni_engine.py", "anime_quality_engine.py", "anime_visual_engine.py",
    "asset_manager.py", "character_engine.py", "continuity_engine.py",
    "creative_innovation_engine.py", "deep_learning_engine.py",
    "evaluation_engine.py", "knowledge_engine.py", "memory_intelligence.py",
    "model_router.py", "output_verifier.py", "panel_engine.py",
    "planning_engine.py", "reasoning_engine.py", "red_team_engine.py",
    "script_engine.py", "self_correction.py", "self_critique.py",
    "story_simulation_engine.py", "task_orchestrator.py",
    "test_automation_engine.py", "universal_ai_engine.py",
    "visual_intelligence_engine.py", "workflow_engine.py",
    "workflow_scheduler.py",
]


def get_secret(key: str, default: str = "") -> str:
    """Safely retrieve secrets from environment variables or Streamlit secrets."""
    val = os.getenv(key, "").strip()
    if val:
        return val
    try:
        if key in st.secrets:
            return str(st.secrets[key]).strip()
    except Exception:
        pass
    return default


def is_safe_url(url: str) -> bool:
    """Validate URL scheme to prevent javascript:/file: injection."""
    try:
        parsed = urlparse(url.strip())
        return parsed.scheme in ("http", "https") and bool(parsed.netloc)
    except Exception:
        return False


def sanitize_text(text: str) -> str:
    """Basic HTML stripping/sanitization for safe display labels."""
    return re.sub(r"[<>]", "", text).strip()


st.set_page_config(
    page_title=f"{APP_NAME} — Omni AI Production Studio",
    page_icon="✦",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ---------------------------------------------------------------------------
# Midnight Cyan UI Styling (Mobile-First)
# ---------------------------------------------------------------------------

st.markdown(
    """
    <style>
    :root {
        color-scheme: dark;
        --bg-deep: #090b18;
        --bg-panel: #101729;
        --cyan: #22d3ee;
        --indigo: #818cf8;
        --text-muted: #94a3b8;
        --border-subtle: rgba(34, 211, 238, 0.18);
    }
    .stApp {
        background:
          radial-gradient(ellipse at 10% 0%, rgba(34, 211, 238, 0.12), transparent 40%),
          radial-gradient(ellipse at 90% 10%, rgba(99, 102, 241, 0.14), transparent 42%),
          linear-gradient(155deg, #070a14 0%, #0e1424 55%, #090d1a 100%);
    }
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #0c1222, #070b15);
        border-right: 1px solid rgba(34, 211, 238, 0.14);
    }
    .hero {
        padding: 1.4rem 1.6rem;
        border: 1px solid var(--border-subtle);
        border-radius: 18px;
        background: linear-gradient(125deg, rgba(16, 28, 54, 0.85), rgba(11, 18, 36, 0.92));
        box-shadow: 0 12px 32px rgba(0, 0, 0, 0.35);
        margin-bottom: 1.15rem;
    }
    .hero-kicker {
        color: var(--cyan);
        font-size: 0.76rem;
        letter-spacing: 0.2em;
        text-transform: uppercase;
        font-weight: 700;
    }
    .hero h1 {
        margin: 0.35rem 0;
        font-size: clamp(1.7rem, 4vw, 2.6rem);
        color: #f8fafc;
    }
    .muted { color: var(--text-muted); }
    .metric-card {
        border: 1px solid rgba(148, 163, 184, 0.18);
        background: rgba(15, 23, 42, 0.78);
        padding: 1rem;
        border-radius: 14px;
        min-height: 98px;
    }
    .metric-label { color: var(--text-muted); font-size: 0.82rem; }
    .metric-value { font-size: 1.4rem; font-weight: 750; color: #f1f5f9; margin-top: 0.25rem; }
    .badge-ok {
        display: inline-block;
        padding: 0.15rem 0.55rem;
        border-radius: 999px;
        background: rgba(16, 185, 129, 0.18);
        color: #34d399;
        font-size: 0.75rem;
        font-weight: 600;
        border: 1px solid rgba(52, 211, 153, 0.35);
    }
    .badge-warn {
        display: inline-block;
        padding: 0.15rem 0.55rem;
        border-radius: 999px;
        background: rgba(244, 63, 94, 0.18);
        color: #fb7185;
        font-size: 0.75rem;
        font-weight: 600;
        border: 1px solid rgba(251, 113, 133, 0.35);
    }
    div.stButton > button {
        border-radius: 10px;
        min-height: 2.65rem;
        font-weight: 650;
    }
    .stTextArea textarea, .stTextInput input {
        border-radius: 10px !important;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------------------
# Database & Persistence Layer
# ---------------------------------------------------------------------------

def db_connect() -> sqlite3.Connection:
    conn = sqlite3.connect(DB_PATH, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    return conn


def init_db() -> None:
    with db_connect() as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS projects (
                id TEXT PRIMARY KEY,
                name TEXT NOT NULL,
                description TEXT DEFAULT '',
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            )
        """)
        conn.execute("""
            CREATE TABLE IF NOT EXISTS memories (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                project_id TEXT NOT NULL,
                category TEXT NOT NULL,
                content TEXT NOT NULL,
                status TEXT NOT NULL DEFAULT 'proposed',
                created_at TEXT NOT NULL
            )
        """)
        conn.execute("""
            CREATE TABLE IF NOT EXISTS conversations (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                project_id TEXT NOT NULL,
                role TEXT NOT NULL,
                content TEXT NOT NULL,
                created_at TEXT NOT NULL
            )
        """)
        conn.execute("""
            CREATE TABLE IF NOT EXISTS artifacts (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                project_id TEXT NOT NULL,
                artifact_type TEXT NOT NULL,
                title TEXT NOT NULL,
                content TEXT NOT NULL,
                created_at TEXT NOT NULL
            )
        """)
        conn.commit()


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def list_projects() -> list[dict[str, Any]]:
    with db_connect() as conn:
        rows = conn.execute("SELECT * FROM projects ORDER BY updated_at DESC").fetchall()
    return [dict(row) for row in rows]


def create_project(name: str, description: str = "") -> str:
    project_id = uuid.uuid4().hex[:12]
    stamp = now_iso()
    with db_connect() as conn:
        conn.execute(
            "INSERT INTO projects(id,name,description,created_at,updated_at) VALUES(?,?,?,?,?)",
            (project_id, sanitize_text(name), description.strip(), stamp, stamp),
        )
        conn.commit()
    return project_id


def touch_project(project_id: str) -> None:
    with db_connect() as conn:
        conn.execute("UPDATE projects SET updated_at=? WHERE id=?", (now_iso(), project_id))
        conn.commit()


def save_memory(project_id: str, category: str, content: str, status: str = "proposed") -> None:
    with db_connect() as conn:
        conn.execute(
            "INSERT INTO memories(project_id,category,content,status,created_at) VALUES(?,?,?,?,?)",
            (project_id, category, content.strip(), status, now_iso()),
        )
        conn.commit()
    touch_project(project_id)


def get_memories(project_id: str, status_filter: str | None = None, limit: int = 100) -> list[dict[str, Any]]:
    with db_connect() as conn:
        if status_filter:
            rows = conn.execute(
                "SELECT * FROM memories WHERE project_id=? AND status=? ORDER BY id DESC LIMIT ?",
                (project_id, status_filter, limit),
            ).fetchall()
        else:
            rows
