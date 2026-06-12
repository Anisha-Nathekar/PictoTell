"""
database/db.py
==============
SQLite database layer for the Flask caption web application.

Schema
------
caption_history
    id           INTEGER  PRIMARY KEY AUTOINCREMENT
    image_name   TEXT     NOT NULL   (original uploaded filename)
    image_path   TEXT     NOT NULL   (saved path under static/uploads/)
    caption      TEXT     NOT NULL   (best-ranked caption)
    all_captions TEXT               (JSON list of top-3 captions)
    search_type  TEXT               ('greedy' or 'beam')
    length_mode  TEXT               ('short', 'medium', 'long')
    timestamp    DATETIME DEFAULT CURRENT_TIMESTAMP
"""

import os
import json
import sqlite3
from datetime import datetime


# ──────────────────────────────────────────────────────────────────────────────
# DATABASE PATH
# ──────────────────────────────────────────────────────────────────────────────
DB_DIR  = os.path.join(os.path.dirname(__file__))
DB_PATH = os.path.join(DB_DIR, "captions.db")


# ──────────────────────────────────────────────────────────────────────────────
# INIT
# ──────────────────────────────────────────────────────────────────────────────

def init_db(db_path: str = DB_PATH) -> None:
    """Create tables if they do not already exist."""
    os.makedirs(os.path.dirname(db_path) or ".", exist_ok=True)
    conn = sqlite3.connect(db_path)
    cursor = conn.cursor()
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS caption_history (
            id           INTEGER PRIMARY KEY AUTOINCREMENT,
            image_name   TEXT    NOT NULL,
            image_path   TEXT    NOT NULL,
            caption      TEXT    NOT NULL,
            all_captions TEXT,
            search_type  TEXT    DEFAULT 'beam',
            length_mode  TEXT    DEFAULT 'medium',
            timestamp    DATETIME DEFAULT CURRENT_TIMESTAMP
        )
    """)
    conn.commit()
    conn.close()
    print(f"[DB] Initialised → {db_path}")


# ──────────────────────────────────────────────────────────────────────────────
# CRUD OPERATIONS
# ──────────────────────────────────────────────────────────────────────────────

def insert_caption(image_name: str,
                   image_path: str,
                   caption: str,
                   all_captions: list = None,
                   search_type: str   = "beam",
                   length_mode: str   = "medium",
                   db_path: str       = DB_PATH) -> int:
    """
    Insert a new caption record.

    Returns
    -------
    int — row ID of the inserted record
    """
    conn   = sqlite3.connect(db_path)
    cursor = conn.cursor()
    cursor.execute(
        """
        INSERT INTO caption_history
            (image_name, image_path, caption, all_captions, search_type, length_mode)
        VALUES (?, ?, ?, ?, ?, ?)
        """,
        (
            image_name,
            image_path,
            caption,
            json.dumps(all_captions or [caption]),
            search_type,
            length_mode,
        ),
    )
    row_id = cursor.lastrowid
    conn.commit()
    conn.close()
    return row_id


def get_all_captions(limit: int = 100,
                     db_path: str = DB_PATH) -> list:
    """
    Fetch all caption history records, most recent first.

    Returns
    -------
    list[dict]
    """
    conn   = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    cursor = conn.cursor()
    cursor.execute(
        """
        SELECT * FROM caption_history
        ORDER BY timestamp DESC
        LIMIT ?
        """,
        (limit,),
    )
    rows = [dict(row) for row in cursor.fetchall()]
    conn.close()

    # Deserialise JSON field
    for row in rows:
        try:
            row["all_captions"] = json.loads(row.get("all_captions") or "[]")
        except (json.JSONDecodeError, TypeError):
            row["all_captions"] = [row["caption"]]

    return rows


def get_caption_by_id(record_id: int,
                      db_path: str = DB_PATH) -> dict:
    """Fetch a single record by primary key."""
    conn   = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    cursor = conn.cursor()
    cursor.execute("SELECT * FROM caption_history WHERE id = ?", (record_id,))
    row = cursor.fetchone()
    conn.close()

    if row is None:
        return {}

    result = dict(row)
    try:
        result["all_captions"] = json.loads(result.get("all_captions") or "[]")
    except (json.JSONDecodeError, TypeError):
        result["all_captions"] = [result["caption"]]
    return result


def delete_caption(record_id: int,
                   db_path: str = DB_PATH) -> bool:
    """Delete a record by primary key.  Returns True on success."""
    conn   = sqlite3.connect(db_path)
    cursor = conn.cursor()
    cursor.execute("DELETE FROM caption_history WHERE id = ?", (record_id,))
    affected = cursor.rowcount
    conn.commit()
    conn.close()
    return affected > 0


def get_stats(db_path: str = DB_PATH) -> dict:
    """Return basic statistics about the caption history."""
    conn   = sqlite3.connect(db_path)
    cursor = conn.cursor()
    cursor.execute("SELECT COUNT(*) FROM caption_history")
    total = cursor.fetchone()[0]
    cursor.execute(
        "SELECT COUNT(*) FROM caption_history WHERE search_type = 'beam'"
    )
    beam_count = cursor.fetchone()[0]
    cursor.execute(
        "SELECT COUNT(*) FROM caption_history WHERE search_type = 'greedy'"
    )
    greedy_count = cursor.fetchone()[0]
    conn.close()
    return {
        "total":        total,
        "beam_count":   beam_count,
        "greedy_count": greedy_count,
    }
