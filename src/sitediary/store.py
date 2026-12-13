"""SQLite schema and helpers. (Phase 2)

One database file holds everything: the raw messages, people and sites, the
records derived from messages, and the runs that produced them.

    conn = connect("sitediary.db")          # creates the tables if they're missing
    result = upsert_messages(conn, msgs)    # safe to run twice on the same export

Conventions:
- Datetimes are stored as ISO 8601 text with the offset ("2026-11-13T09:05:00+05:30"),
  so they stay timezone-aware. All stored times are IST, so sorting the text sorts
  them in time order.
- Lists and dicts (aliases, payload, flags, source_message_ids) are stored as JSON text.
  SQLite can still look inside them with json_each() if we ever need to.
- Allowed values (kind, status, review_status, ...) are repeated as CHECK constraints,
  so even a bug that bypasses Pydantic can't write a bad value.

The database contains real names, numbers and message text: `*.db` is git-ignored.
"""

from __future__ import annotations

import sqlite3
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

from sitediary.whatsapp import IST, ChatMessage

# Bump this, and add a migration in connect(), whenever SCHEMA changes.
SCHEMA_VERSION = 1

SCHEMA = """
CREATE TABLE IF NOT EXISTS people (
    id      TEXT PRIMARY KEY,
    name    TEXT NOT NULL,
    aliases TEXT NOT NULL DEFAULT '[]',           -- JSON list of spellings
    phone   TEXT UNIQUE,                          -- "+919000000001"; NULL if no phone
    trade   TEXT,
    active  INTEGER NOT NULL DEFAULT 1 CHECK (active IN (0, 1))
);

CREATE TABLE IF NOT EXISTS sites (
    id      TEXT PRIMARY KEY,
    name    TEXT NOT NULL,
    aliases TEXT NOT NULL DEFAULT '[]'
);

CREATE TABLE IF NOT EXISTS group_sites (
    group_name TEXT NOT NULL,                     -- "group" is an SQL keyword
    site_id    TEXT NOT NULL REFERENCES sites(id),
    is_default INTEGER NOT NULL DEFAULT 0 CHECK (is_default IN (0, 1)),
    PRIMARY KEY (group_name, site_id)
);

CREATE TABLE IF NOT EXISTS messages (
    id               TEXT PRIMARY KEY,            -- whatsapp.message_id()
    source           TEXT NOT NULL CHECK (source IN ('export', 'live')),
    group_name       TEXT NOT NULL,
    sender           TEXT NOT NULL,
    sender_person_id TEXT REFERENCES people(id),
    sent_at          TEXT NOT NULL,
    kind             TEXT NOT NULL CHECK (kind IN ('text', 'image', 'audio', 'other', 'system')),
    status           TEXT NOT NULL CHECK (status IN ('normal', 'edited', 'deleted')),
    text             TEXT,
    media_path       TEXT
);
CREATE INDEX IF NOT EXISTS messages_by_time ON messages (group_name, sent_at);

CREATE TABLE IF NOT EXISTS runs (
    id             TEXT PRIMARY KEY,              -- same id as the trace file
    started_at     TEXT NOT NULL,
    command        TEXT NOT NULL,                 -- e.g. "ingest", "extract attendance"
    model          TEXT,
    prompt_version TEXT
);

CREATE TABLE IF NOT EXISTS records (
    id                 TEXT PRIMARY KEY,
    type               TEXT NOT NULL CHECK (type IN
                           ('attendance_day', 'material_receipt', 'progress', 'issue')),
    site_id            TEXT REFERENCES sites(id),
    person_id          TEXT REFERENCES people(id),
    date               TEXT NOT NULL,             -- "2026-11-13"
    payload            TEXT NOT NULL,             -- JSON, validated by the type's model
    source_message_ids TEXT NOT NULL CHECK (source_message_ids != '[]'),
    model              TEXT,
    prompt_version     TEXT,
    run_id             TEXT REFERENCES runs(id),
    review_status      TEXT NOT NULL CHECK (review_status IN
                           ('auto', 'needs_review', 'confirmed', 'corrected', 'rejected')),
    flags              TEXT NOT NULL DEFAULT '[]',
    boq_item_id        TEXT,
    location           TEXT,
    quantity           REAL,
    unit               TEXT
);
CREATE INDEX IF NOT EXISTS records_by_day ON records (type, date);
"""


def connect(path: Path | str) -> sqlite3.Connection:
    """Open (or create) the database and make sure the tables exist."""
    conn = sqlite3.connect(path)
    conn.row_factory = sqlite3.Row  # rows behave like dicts: row["sender"]
    # SQLite ignores REFERENCES unless this is switched on, per connection.
    conn.execute("PRAGMA foreign_keys = ON")

    # user_version is a free integer SQLite keeps in the file header; we use it to
    # know which schema a file was created with.
    version = conn.execute("PRAGMA user_version").fetchone()[0]
    if version > SCHEMA_VERSION:
        conn.close()
        raise RuntimeError(f"{path} has schema v{version}; this code knows v{SCHEMA_VERSION}")
    if version < SCHEMA_VERSION:
        # executescript() commits any open transaction before it runs, so `with conn:`
        # can't wrap it. Putting BEGIN/COMMIT inside the script makes it one
        # transaction: all tables and the version number are written, or none.
        try:
            conn.executescript(f"BEGIN; {SCHEMA} PRAGMA user_version = {SCHEMA_VERSION}; COMMIT;")
        except sqlite3.Error:
            conn.rollback()
            conn.close()
            raise
    return conn


# --- Messages ----------------------------------------------------------------------


@dataclass
class UpsertResult:
    inserted: int = 0
    already_present: int = 0
    # Newly inserted *deleted* messages that may be a later copy of a stored message:
    # (deleted message id, ids of the stored messages it could be). Needs review.
    deleted_matches: list[tuple[str, list[str]]] = field(default_factory=list)


def upsert_messages(conn: sqlite3.Connection, messages: list[ChatMessage]) -> UpsertResult:
    """Insert new messages; for ones already stored, only fill in what was missing.

    `messages` should be one whole export. The id is built from the message's content,
    so "same id" means "same message": nothing about it can have changed except what
    we learn later (its media file turning up, its sender being resolved to a person).
    COALESCE(new, old) keeps the old value when the new one is NULL, so a re-import
    never erases information.
    """
    result = UpsertResult()
    batch_ids = {m.id for m in messages}
    with conn:  # one transaction: a crash halfway leaves the database unchanged
        for msg in messages:
            exists = conn.execute("SELECT 1 FROM messages WHERE id = ?", (msg.id,)).fetchone()
            if not exists and msg.status == "deleted":
                originals = _possibly_deleted(conn, msg, batch_ids)
                if originals:
                    result.deleted_matches.append((msg.id, originals))
            conn.execute(
                """
                INSERT INTO messages (id, source, group_name, sender, sender_person_id,
                                      sent_at, kind, status, text, media_path)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT (id) DO UPDATE SET
                    sender_person_id = COALESCE(excluded.sender_person_id, sender_person_id),
                    media_path       = COALESCE(excluded.media_path, media_path)
                """,
                (
                    msg.id,
                    msg.source,
                    msg.group,
                    msg.sender,
                    msg.sender_person_id,
                    msg.sent_at.isoformat(),
                    msg.kind,
                    msg.status,
                    msg.text,
                    msg.media_path,
                ),
            )
            if exists:
                result.already_present += 1
            else:
                result.inserted += 1
    return result


def _possibly_deleted(
    conn: sqlite3.Connection, deleted: ChatMessage, batch_ids: set[str]
) -> list[str]:
    """Stored messages that this "This message was deleted" placeholder could stand for.

    Export 1 has "in 9:05". The sender deletes it; export 2 shows "This message was
    deleted" at the same minute. Its text differs, so it gets a new id and both rows
    would exist. A candidate is a stored message from the same sender in the same
    minute that is *missing* from the current export: if export 2 still contains it,
    it wasn't the one deleted. (This also rules out the common "delete, then re-send
    a corrected message a moment later" case, where both are in the same export.)
    We can't tell which candidate it was if there are several, so a person decides.
    """
    rows = conn.execute(
        """
        SELECT id FROM messages
        WHERE group_name = ? AND sender = ? AND sent_at = ? AND status != 'deleted'
        ORDER BY rowid
        """,
        (deleted.group, deleted.sender, deleted.sent_at.isoformat()),
    ).fetchall()
    return [r["id"] for r in rows if r["id"] not in batch_ids]


def get_messages(conn: sqlite3.Connection, group: str | None = None) -> list[ChatMessage]:
    """All messages (optionally of one group), oldest first.

    Messages in the same minute keep the order they were inserted in (rowid), which
    is their order in the export.
    """
    sql = "SELECT * FROM messages"
    params: tuple = ()
    if group is not None:
        sql += " WHERE group_name = ?"
        params = (group,)
    rows = conn.execute(sql + " ORDER BY sent_at, rowid", params).fetchall()
    return [_row_to_message(r) for r in rows]


def _row_to_message(row: sqlite3.Row) -> ChatMessage:
    return ChatMessage(
        id=row["id"],
        source=row["source"],
        group=row["group_name"],
        sender=row["sender"],
        sender_person_id=row["sender_person_id"],
        # fromisoformat gives a fixed +05:30 offset; astimezone(IST) turns it back into
        # the Asia/Kolkata zone, so a message read back equals the one that was parsed.
        sent_at=datetime.fromisoformat(row["sent_at"]).astimezone(IST),
        kind=row["kind"],
        status=row["status"],
        text=row["text"],
        media_path=row["media_path"],
    )
