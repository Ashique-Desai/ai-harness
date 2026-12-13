"""Tests for the SQLite store. All names, numbers and text are made up."""

import sqlite3

import pytest

from sitediary.store import (
    SCHEMA_VERSION,
    connect,
    get_messages,
    upsert_messages,
)
from sitediary.whatsapp import parse_chat

NNBSP = " "


def chat(*lines: str) -> str:
    """Build export text from "13/11/26 9:05 am|Sender: body" style shorthand."""
    out = []
    for line in lines:
        stamp, body = line.split("|", 1)
        date, time, ampm = stamp.split()
        out.append(f"{date}, {time}{NNBSP}{ampm} - {body}")
    return "\n".join(out) + "\n"


EXPORT_1 = chat(
    "13/11/26 9:05 am|+91 90000 00002: in",
    "13/11/26 9:05 am|+91 90000 00002: in",
    "13/11/26 9:10 am|+91 90000 00002: IMG-20261113-WA0001.jpg (file attached)",
    "13/11/26 6:00 pm|Ravi Fake: out",
)
# Overlaps export 1 and adds a later day. Ravi's "out" has since been deleted.
EXPORT_2 = chat(
    "13/11/26 9:05 am|+91 90000 00002: in",
    "13/11/26 9:05 am|+91 90000 00002: in",
    "13/11/26 9:10 am|+91 90000 00002: IMG-20261113-WA0001.jpg (file attached)",
    "13/11/26 6:00 pm|Ravi Fake: This message was deleted",
    "14/11/26 9:01 am|+91 90000 00002: in",
)


@pytest.fixture
def conn(tmp_path):
    c = connect(tmp_path / "test.db")
    yield c
    c.close()


def parse(text):
    return parse_chat(text, group="Test Site")


def test_creates_all_tables(conn):
    tables = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    assert tables == {"people", "sites", "group_sites", "messages", "runs", "records"}
    assert conn.execute("PRAGMA user_version").fetchone()[0] == SCHEMA_VERSION


def test_reopening_keeps_data(tmp_path):
    c = connect(tmp_path / "test.db")
    upsert_messages(c, parse(EXPORT_1))
    c.close()
    assert len(get_messages(connect(tmp_path / "test.db"))) == 4


def test_newer_schema_is_refused(tmp_path):
    c = sqlite3.connect(tmp_path / "test.db")
    c.execute(f"PRAGMA user_version = {SCHEMA_VERSION + 1}")
    c.close()
    with pytest.raises(RuntimeError, match="schema"):
        connect(tmp_path / "test.db")


def test_messages_round_trip(conn):
    msgs = parse(EXPORT_1)
    upsert_messages(conn, msgs)
    assert get_messages(conn) == msgs  # same ids, order, and tz-aware IST times


def test_importing_twice_changes_nothing(conn):
    first = upsert_messages(conn, parse(EXPORT_1))
    again = upsert_messages(conn, parse(EXPORT_1))
    assert (first.inserted, first.already_present) == (4, 0)
    assert (again.inserted, again.already_present) == (0, 4)
    assert len(get_messages(conn)) == 4


def test_overlapping_export_adds_only_new_messages(conn):
    upsert_messages(conn, parse(EXPORT_1))
    result = upsert_messages(conn, parse(EXPORT_2))
    # New: the deleted placeholder (its text differs, so its id differs) and 14/11.
    assert (result.inserted, result.already_present) == (2, 3)
    assert len(get_messages(conn)) == 6


def test_deleted_message_is_matched_for_review(conn):
    upsert_messages(conn, parse(EXPORT_1))
    result = upsert_messages(conn, parse(EXPORT_2))

    ((deleted_id, original_ids),) = result.deleted_matches
    by_id = {m.id: m for m in get_messages(conn)}
    assert by_id[deleted_id].status == "deleted"
    assert [by_id[i].text for i in original_ids] == ["out"]


def test_deleted_message_with_no_earlier_copy_is_not_matched(conn):
    assert upsert_messages(conn, parse(EXPORT_2)).deleted_matches == []


def test_delete_then_resend_in_same_export_is_not_matched(conn):
    """Sender deletes a message and re-sends a corrected one in the same minute."""
    export = chat(
        "13/11/26 9:05 am|Ravi Fake: This message was deleted",
        "13/11/26 9:05 am|Ravi Fake: in 9:00",
    )
    upsert_messages(conn, parse(export))  # first import
    assert upsert_messages(conn, parse(export)).deleted_matches == []  # re-import


def test_resent_message_is_not_a_candidate_but_the_missing_one_is(conn):
    upsert_messages(conn, parse(chat("13/11/26 9:05 am|Ravi Fake: in 9:50")))
    later = chat(
        "13/11/26 9:05 am|Ravi Fake: This message was deleted",
        "13/11/26 9:05 am|Ravi Fake: in 9:05",
    )
    ((_, original_ids),) = upsert_messages(conn, parse(later)).deleted_matches
    by_id = {m.id: m for m in get_messages(conn)}
    assert [by_id[i].text for i in original_ids] == ["in 9:50"]


def test_reimport_fills_in_missing_media_but_never_erases(conn, tmp_path):
    msgs = parse(EXPORT_1)
    upsert_messages(conn, msgs)  # first import: media file wasn't there
    assert get_messages(conn)[2].media_path is None

    msgs[2].media_path = str(tmp_path / "IMG-20261113-WA0001.jpg")
    upsert_messages(conn, msgs)
    assert get_messages(conn)[2].media_path == msgs[2].media_path

    msgs[2].media_path = None  # a later export without media
    upsert_messages(conn, msgs)
    assert get_messages(conn)[2].media_path is not None


def test_get_messages_filters_by_group(conn):
    upsert_messages(conn, parse(EXPORT_1))
    upsert_messages(conn, parse_chat(EXPORT_1, group="Other Site"))
    assert len(get_messages(conn)) == 8
    assert {m.group for m in get_messages(conn, group="Other Site")} == {"Other Site"}


def test_check_constraints_reject_bad_values(conn):
    with pytest.raises(sqlite3.IntegrityError):
        conn.execute(
            "INSERT INTO messages (id, source, group_name, sender, sent_at, kind, status)"
            " VALUES ('x', 'export', 'g', 's', '2026-11-13T09:05:00+05:30', 'video', 'normal')"
        )


def test_foreign_keys_are_enforced(conn):
    with pytest.raises(sqlite3.IntegrityError):
        conn.execute("INSERT INTO group_sites (group_name, site_id) VALUES ('g', 'no-such-site')")


def test_record_needs_source_messages(conn):
    with pytest.raises(sqlite3.IntegrityError):
        conn.execute(
            "INSERT INTO records (id, type, date, payload, source_message_ids, review_status)"
            " VALUES ('r1', 'attendance_day', '2026-11-13', '{}', '[]', 'auto')"
        )
