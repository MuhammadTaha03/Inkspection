"""SQLite index of cases and human review decisions. Case details live in
storage/cases/<id>/case.json next to the case's image layers."""
from __future__ import annotations

import sqlite3
import threading
import time
from pathlib import Path

from .config import path

_lock = threading.Lock()
DECISIONS = {"confirm_fraud": "Confirmed fraud", "clear": "Cleared (genuine)", "escalate": "Escalated"}


def db_path() -> Path:
    return path("storage") / "inkspection.db"


def case_dir(case_id: str) -> Path:
    d = path("storage") / "cases" / case_id
    d.mkdir(parents=True, exist_ok=True)
    return d


def _conn() -> sqlite3.Connection:
    c = sqlite3.connect(db_path(), check_same_thread=False)
    c.row_factory = sqlite3.Row
    return c


def init() -> None:
    with _lock, _conn() as c:
        c.executescript("""
        CREATE TABLE IF NOT EXISTS cases (
            id TEXT PRIMARY KEY, created REAL, filename TEXT, status TEXT,
            tier TEXT, score REAL, source TEXT, regions INTEGER DEFAULT 0, synthetic_model INTEGER DEFAULT 0);
        CREATE TABLE IF NOT EXISTS reviews (
            id INTEGER PRIMARY KEY AUTOINCREMENT, case_id TEXT, created REAL,
            reviewer TEXT, decision TEXT, note TEXT);
        """)


def upsert_case(case, source: str = "upload") -> None:
    v = case.verdict or {}
    with _lock, _conn() as c:
        c.execute("""INSERT INTO cases (id, created, filename, status, tier, score, source, regions, synthetic_model)
                     VALUES (?,?,?,?,?,?,?,?,?)
                     ON CONFLICT(id) DO UPDATE SET status=excluded.status, tier=excluded.tier, score=excluded.score,
                       regions=excluded.regions, synthetic_model=excluded.synthetic_model""",
                  (case.id, case.created, case.filename, case.status, v.get("tier"), v.get("score"), source,
                   len(case.regions), int(bool(v.get("synthetic_model")))))


def list_cases(limit: int = 50) -> list[dict]:
    with _lock, _conn() as c:
        rows = c.execute("""SELECT cases.*, (SELECT decision FROM reviews r WHERE r.case_id = cases.id
                                ORDER BY r.created DESC LIMIT 1) AS review
                            FROM cases ORDER BY created DESC LIMIT ?""", (limit,)).fetchall()
    return [dict(r) for r in rows]


def add_review(case_id: str, reviewer: str, decision: str, note: str) -> dict:
    if decision not in DECISIONS:
        raise ValueError(f"decision must be one of {', '.join(DECISIONS)}")
    row = {"case_id": case_id, "created": time.time(), "reviewer": reviewer.strip()[:80] or "anonymous",
           "decision": decision, "note": note.strip()[:2000]}
    with _lock, _conn() as c:
        c.execute("INSERT INTO reviews (case_id, created, reviewer, decision, note) VALUES (?,?,?,?,?)",
                  tuple(row.values()))
    return row


def reviews_for(case_id: str) -> list[dict]:
    with _lock, _conn() as c:
        return [dict(r) for r in c.execute("SELECT * FROM reviews WHERE case_id=? ORDER BY created DESC", (case_id,))]


def all_reviews() -> list[dict]:
    with _lock, _conn() as c:
        return [dict(r) for r in c.execute(
            """SELECT r.*, c.filename, c.tier, c.score FROM reviews r LEFT JOIN cases c ON c.id = r.case_id
               ORDER BY r.created DESC""")]
