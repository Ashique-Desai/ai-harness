"""Tests for the WhatsApp export parser. All names, numbers and text are made up."""

from datetime import datetime

import pytest

from sitediary.whatsapp import IST, ExportFormatError, parse_chat, parse_export

NNBSP = "\u202f"  # the narrow no-break space WhatsApp puts before am/pm

SAMPLE = f"""\
26/04/22, 4:15{NNBSP}pm - +91 90000 00001 created group "Test Site"
13/11/26, 8:58{NNBSP}am - Messages and calls are end-to-end encrypted. Tap to learn more.
13/11/26, 9:05{NNBSP}am - +91 90000 00002: in
13/11/26, 9:05{NNBSP}am - +91 90000 00002: in
13/11/26, 9:07{NNBSP}am - Ravi Fake: Aaj ka kaam:
slab shuttering
2nd floor
13/11/26, 9:10{NNBSP}am - +91 90000 00002: IMG-20261113-WA0001.jpg (file attached)
cement delivery
13/11/26, 9:11{NNBSP}am - +91 90000 00002: PTT-20261113-WA0002.opus (file attached)
13/11/26, 12:30{NNBSP}pm - Ravi Fake: This message was deleted
13/11/26, 6:02{NNBSP}pm - Ravi Fake: out 6pm <This message was edited>
14/11/26, 12:05{NNBSP}am - Ravi Fake: @\u2068+91 90000 00002\u2069 kal 9 baje
"""


@pytest.fixture
def msgs():
    return parse_chat(SAMPLE, group="Test Site")


def test_one_message_per_header(msgs):
    assert len(msgs) == 10


def test_times_are_ist_and_timezone_aware(msgs):
    assert msgs[2].sent_at == datetime(2026, 11, 13, 9, 5, tzinfo=IST)
    assert msgs[2].sent_at.utcoffset().total_seconds() == 5.5 * 3600
    assert msgs[9].sent_at == datetime(2026, 11, 14, 0, 5, tzinfo=IST)  # 12:05 am
    assert msgs[7].sent_at.hour == 12  # 12:30 pm


def test_system_messages(msgs):
    assert [m.kind for m in msgs[:2]] == ["system", "system"]
    assert msgs[0].sender == ""
    assert msgs[0].text.startswith("+91 90000 00001 created group")


def test_phone_senders_are_normalized(msgs):
    assert msgs[2].sender == "+919000000002"
    assert msgs[4].sender == "Ravi Fake"


def test_multiline_message(msgs):
    assert msgs[4].text == "Aaj ka kaam:\nslab shuttering\n2nd floor"


def test_media_with_caption_and_without(msgs):
    photo, voice = msgs[5], msgs[6]
    assert (photo.kind, photo.text) == ("image", "cement delivery")
    assert (voice.kind, voice.text) == ("audio", None)
    assert photo.media_path is None  # no media_dir given


def test_deleted_and_edited(msgs):
    deleted, edited = msgs[7], msgs[8]
    assert (deleted.status, deleted.text) == ("deleted", None)
    assert (edited.status, edited.text) == ("edited", "out 6pm")
    assert msgs[2].status == "normal"


def test_invisible_mention_characters_removed(msgs):
    assert msgs[9].text == "@+91 90000 00002 kal 9 baje"


def test_identical_messages_in_same_minute_get_different_ids(msgs):
    assert msgs[2].text == msgs[3].text == "in"
    assert msgs[2].id != msgs[3].id
    assert len({m.id for m in msgs}) == len(msgs)


def test_ids_are_stable_across_overlapping_exports():
    """A later export that starts earlier/ends later must give the same ids."""
    lines = SAMPLE.splitlines(keepends=True)
    first = parse_chat("".join(lines[:9]), group="Test Site")  # up to the photo caption
    full = parse_chat(SAMPLE, group="Test Site")
    assert [m.id for m in first] == [m.id for m in full[: len(first)]]


def test_id_depends_on_group(msgs):
    other = parse_chat(SAMPLE, group="Other Site")
    assert msgs[2].id != other[2].id


def test_parse_export_finds_media(tmp_path):
    (tmp_path / "chat.txt").write_text(SAMPLE, encoding="utf-8")
    (tmp_path / "IMG-20261113-WA0001.jpg").write_bytes(b"fake jpeg")
    msgs = parse_export(tmp_path, group="Test Site")
    assert msgs[5].media_path == str(tmp_path / "IMG-20261113-WA0001.jpg")
    assert msgs[6].media_path is None  # the voice note file is missing


def test_parse_export_needs_exactly_one_txt(tmp_path):
    with pytest.raises(ExportFormatError, match="found 0"):
        parse_export(tmp_path, group="Test Site")


def test_unknown_format_raises():
    iphone = "[13/11/26, 9:05:12 AM] Ravi Fake: in\n"
    with pytest.raises(ExportFormatError, match="unknown format"):
        parse_chat(iphone, group="Test Site")


def test_month_first_dates_raise():
    us_style = f"11/13/26, 9:05{NNBSP}am - Ravi Fake: in\n"
    with pytest.raises(ExportFormatError, match="bad date"):
        parse_chat(us_style, group="Test Site")
