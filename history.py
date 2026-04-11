"""
Session history — saves and loads past CTF runs.
Stored as JSON in ~/.ctf-agent/history/
"""

import json
import uuid
from datetime import datetime
from pathlib import Path

HISTORY_DIR = Path.home() / ".ctf-agent" / "history"


def _ensure():
    HISTORY_DIR.mkdir(parents=True, exist_ok=True)


def save_session(
    description: str,
    files: list[str],
    categories: list[str],
    answers: list[str],
    text_events: list[str],
) -> str:
    _ensure()
    session_id = str(uuid.uuid4())[:8]
    summary = " ".join(text_events)[:2000] if text_events else ""
    session = {
        "id": session_id,
        "timestamp": datetime.now().isoformat(),
        "description": description[:2000],
        "files": files,
        "categories": categories,
        "answers": answers,
        "summary": summary,
    }
    fname = f"{session['timestamp'][:19].replace(':', '-')}_{session_id}.json"
    (HISTORY_DIR / fname).write_text(json.dumps(session, indent=2))
    return session_id


def load_sessions(limit: int = 50) -> list[dict]:
    if not HISTORY_DIR.exists():
        return []
    sessions = []
    for f in sorted(HISTORY_DIR.glob("*.json"), key=lambda x: x.stat().st_mtime, reverse=True):
        try:
            sessions.append(json.loads(f.read_text()))
        except Exception:
            pass
    return sessions[:limit]


def clear_history():
    if not HISTORY_DIR.exists():
        return
    for f in HISTORY_DIR.glob("*.json"):
        f.unlink()
