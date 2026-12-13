"""WhatsApp export parser. Plain code, no LLM. (Phase 2)

Reads an Android "Export chat -> Include media" export: one `.txt` file plus the
media files, all in one folder. Each message starts with a header line:

    13/11/26, 9:05 am - +91 90000 00001: in
    13/11/26, 9:06 am - +91 90000 00001: IMG-20261113-WA0015.jpg (file attached)
    site photo                      <- a continuation line: caption of the photo above
    13/11/26, 9:10 am - Messages and calls are end-to-end encrypted. ...   <- system

The date is day/month/year. The space before "am"/"pm" is a NARROW NO-BREAK SPACE
(U+202F), not a normal space. Lines that don't start with a header belong to the
message above them.

iPhone exports use a different format ("[13/11/26, 9:05:12 AM] Name: text") and
are not handled yet: parse_chat() raises on them rather than guessing.
"""

from __future__ import annotations

import hashlib
import re
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Literal
from zoneinfo import ZoneInfo

from pydantic import BaseModel

IST = ZoneInfo("Asia/Kolkata")


class ChatMessage(BaseModel):
    id: str  # stable: hash(group + sender + sent_at + kind + text + n); see message_id()
    source: Literal["export", "live"]
    group: str  # the WhatsApp group name
    sender: str  # phone number if the export shows it (no spaces: "+919000000001"), else name
    sender_person_id: str | None  # resolved by code from the people table (people.py)
    sent_at: datetime  # WhatsApp's own timestamp, IST, timezone-aware
    kind: Literal["text", "image", "audio", "other", "system"]
    status: Literal["normal", "edited", "deleted"]
    text: str | None  # what the reader sees: caption for media, None if deleted or no caption
    media_path: str | None  # path to the media file, None if the file isn't in the export


# --- Header line -------------------------------------------------------------------
# "13/11/26, 9:05 am - rest". `[\u202f ]` accepts the narrow no-break space or a
# normal one, in case a file has been through an editor that "fixed" it.
HEADER_RE = re.compile(
    r"^(?P<day>\d{1,2})/(?P<month>\d{1,2})/(?P<year>\d{2}), "
    r"(?P<hour>\d{1,2}):(?P<minute>\d{2})[\u202f ](?P<ampm>[ap]m) - (?P<rest>.*)$",
    re.IGNORECASE,
)

# "IMG-20261113-WA0015.jpg (file attached)"
ATTACHMENT_RE = re.compile(r"^(?P<file>\S+\.\w+) \(file attached\)$")

# WhatsApp's file name prefix tells us the kind. PTT = "push to talk" (voice note).
MEDIA_KINDS = {"IMG": "image", "STK": "image", "PTT": "audio", "AUD": "audio"}

DELETED_MARKERS = {"This message was deleted", "You deleted this message"}
EDITED_MARKER = "<This message was edited>"

# Invisible "isolate" characters WhatsApp wraps around @mentions and names. They
# would make "@Ravi" and "@\u2068Ravi\u2069" look different to code, so drop them.
INVISIBLE = str.maketrans("", "", "\u2068\u2069\u200e\u200f")

PHONE_RE = re.compile(r"^\+?[\d\s\-()]{7,}$")


class ExportFormatError(ValueError):
    """The export doesn't look like the format this parser understands."""


def parse_export(folder: Path | str, group: str) -> list[ChatMessage]:
    """Parse the one `.txt` chat file in an export folder; media is looked up next to it."""
    folder = Path(folder)
    txt_files = sorted(folder.glob("*.txt"))
    if len(txt_files) != 1:
        raise ExportFormatError(f"expected one .txt file in {folder}, found {len(txt_files)}")
    # utf-8-sig: also accepts a file that starts with a byte-order mark.
    text = txt_files[0].read_text(encoding="utf-8-sig")
    return parse_chat(text, group, media_dir=folder)


def parse_chat(text: str, group: str, media_dir: Path | None = None) -> list[ChatMessage]:
    """Turn the contents of an export `.txt` into messages, in chat order."""
    # Pass 1: group lines into (header match, body lines) blocks.
    blocks: list[tuple[re.Match[str], list[str]]] = []
    for lineno, line in enumerate(text.splitlines(), start=1):
        m = HEADER_RE.match(line)
        if m:
            blocks.append((m, [m["rest"]]))
        elif blocks:
            blocks[-1][1].append(line)  # continuation of the previous message
        elif line.strip():
            raise ExportFormatError(f"line {lineno} is not a message header: unknown format")

    # Pass 2: build messages. `seen` counts identical messages for the id (see message_id).
    seen: Counter[tuple] = Counter()
    messages = []
    for header, body_lines in blocks:
        sent_at = _parse_time(header)
        sender, body = _split_sender("\n".join(body_lines))
        msg = _build_message(group, sender, sent_at, body, media_dir)

        key = (group, msg.sender, sent_at, msg.kind, msg.text)
        msg.id = message_id(*key, n=seen[key])
        seen[key] += 1
        messages.append(msg)
    return messages


def message_id(
    group: str, sender: str, sent_at: datetime, kind: str, text: str | None, n: int
) -> str:
    """Stable id from what the message *is*, never from where it sits in the file.

    `n` counts earlier identical messages (same sender, same minute, same text): two
    "in" messages sent within one minute get n=0 and n=1, so both are kept. The same
    message in an overlapping export gets the same id, so ingest can upsert.
    """
    text_hash = hashlib.sha256((text or "").encode()).hexdigest()
    # \x1f (unit separator) can't appear in the parts, so ("a b", "c") and ("a", "b c")
    # can never produce the same string.
    key = "\x1f".join([group, sender, sent_at.isoformat(), kind, text_hash, str(n)])
    return hashlib.sha256(key.encode()).hexdigest()[:16]


def _parse_time(header: re.Match[str]) -> datetime:
    hour = int(header["hour"]) % 12  # 12 am -> 0, 12 pm -> 12 (after adding 12 below)
    if header["ampm"].lower() == "pm":
        hour += 12
    try:
        return datetime(
            2000 + int(header["year"]),
            int(header["month"]),
            int(header["day"]),
            hour,
            int(header["minute"]),
            tzinfo=IST,
        )
    except ValueError as e:
        # e.g. month 13: the export is probably month/day, which we don't support.
        raise ExportFormatError(f"bad date in header {header[0]!r}: {e}") from None


def _split_sender(rest: str) -> tuple[str | None, str]:
    """`"+91 90000 00001: in"` -> (sender, body). System messages have no sender.

    WhatsApp doesn't escape ": " in names, so this is a heuristic: everything before
    the first ": " on the header line is the sender. A system message that happens to
    contain ": " on its first line would be misread as a user message.
    """
    first_line = rest.partition("\n")[0]
    if ": " not in first_line:
        return None, rest
    sender, _, body = rest.partition(": ")
    return _normalize_sender(sender), body


def _normalize_sender(sender: str) -> str:
    sender = sender.translate(INVISIBLE).strip()
    if PHONE_RE.match(sender):
        # "+91 90000 00001" -> "+919000000001", so it matches people.phone exactly.
        return "+" + re.sub(r"\D", "", sender)
    return sender


def _build_message(
    group: str, sender: str | None, sent_at: datetime, body: str, media_dir: Path | None
) -> ChatMessage:
    body = body.translate(INVISIBLE).strip()
    kind, status, media_path = "text", "normal", None

    if sender is None:
        kind = "system"
    else:
        first_line, _, caption = body.partition("\n")
        attachment = ATTACHMENT_RE.match(first_line)
        if attachment:
            filename = attachment["file"]
            kind = MEDIA_KINDS.get(filename.split("-", 1)[0], "other")
            if media_dir is not None and (media_dir / filename).is_file():
                media_path = str(media_dir / filename)
            body = caption.strip()

    if body in DELETED_MARKERS:
        status, body = "deleted", ""
    elif body.endswith(EDITED_MARKER):
        status, body = "edited", body.removesuffix(EDITED_MARKER).rstrip()

    return ChatMessage(
        id="",  # filled in by parse_chat, which knows how many identical messages came before
        source="export",
        group=group,
        sender=sender or "",
        sender_person_id=None,
        sent_at=sent_at,
        kind=kind,
        status=status,
        text=body or None,
        media_path=media_path,
    )
