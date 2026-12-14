"""A card as a picture, and a card corrected in place (``scripts/pipeline/notify.py``).

Until 2026-12-14 the bot could only ``sendMessage`` and kept no message id, so
a card could be neither a picture nor corrected. What these tests hold:

- a picture goes out as one ``sendPhoto`` (multipart, the card's text as its
  caption) and the result names Telegram's message id;
- a picture Telegram does not take is followed by the text card: the alert is
  never lost to its picture;
- a correction edits the card that is in the chat (caption, picture or text);
- none of it can leave a test process: the suppression covers the new request
  function, and so does the suite's tripwire.

The stand-in for Telegram answers as the Bot API does (``{"ok": true,
"result": {"message_id": N}}``; a refusal is an HTTP 400 with a
``description``). Nothing here opens a socket.
"""

from __future__ import annotations

import io
import json
import logging
import re
import urllib.error
import urllib.request

import pytest

from scripts.pipeline import notify as N
from tests.test_notify_gaps import _assert_telegram_parseable

JPEG = b"\xff\xd8\xff\xe0" + b"\x00picture-bytes\xff\r\n--not-a-boundary\r\n" * 3
PNG = b"\x89PNG\r\n\x1a\n" + b"png-bytes" * 4
TOKEN = "123456:SECRET-TOKEN"  # noqa: S105 - a stand-in: the tests check it is never logged


class _Answer:
    status = 200

    def __init__(self, body: dict):
        self._body = json.dumps(body).encode()

    def read(self) -> bytes:
        return self._body

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


class _Telegram:
    """Stands in for api.telegram.org: keeps each request, answers by method."""

    def __init__(self) -> None:
        self.requests: list[dict] = []
        self.refuse: dict[str, tuple[int, str]] = {}  # method -> (HTTP status, description)
        self.unreachable: set[str] = set()
        self._next_id = 700

    def __call__(self, req, timeout=None):
        url = req.full_url
        assert url.startswith(f"https://api.telegram.org/bot{TOKEN}/")
        method = url.rsplit("/", 1)[-1]
        kind = req.get_header("Content-type") or ""
        entry: dict = {"method": method, "content_type": kind, "timeout": timeout}
        if kind.startswith("multipart/form-data"):
            entry.update(_parts(req.data, kind))
        else:
            entry["fields"] = json.loads(req.data.decode())
        self.requests.append(entry)
        if method in self.unreachable:
            raise urllib.error.URLError("timed out")
        if method in self.refuse:
            status, said = self.refuse[method]
            body = json.dumps({"ok": False, "error_code": status, "description": said}).encode()
            raise urllib.error.HTTPError(url, status, "refused", {}, io.BytesIO(body))
        self._next_id += 1
        return _Answer({"ok": True, "result": {"message_id": self._next_id}})

    def methods(self) -> list[str]:
        return [r["method"] for r in self.requests]


def _parts(body: bytes, content_type: str) -> dict:
    """{"fields": the text fields, "photo": the upload's bytes, "filename", "photo_type"}."""
    boundary = b"--" + re.search(r"boundary=(.+)$", content_type).group(1).encode()
    assert body.endswith(boundary + b"--\r\n")
    out: dict = {"fields": {}}
    for part in body[: -len(boundary) - 4].split(boundary + b"\r\n")[1:]:
        head, _, value = part.partition(b"\r\n\r\n")
        value = value[:-2]  # the line break that closes the part
        name = re.search(rb'name="([^"]+)"', head).group(1).decode()
        filename = re.search(rb'filename="([^"]+)"', head)
        if filename:
            out["photo"], out["filename"] = value, filename.group(1).decode()
            out["photo_type"] = re.search(rb"Content-Type: (\S+)", head).group(1).decode()
        else:
            out["fields"][name] = value.decode("utf-8")
    return out


@pytest.fixture
def telegram(monkeypatch, tmp_path, _no_real_notifications):
    """The real transports over a stand-in Telegram, with sending switched on."""
    server = _Telegram()
    real_text, _ = _no_real_notifications
    monkeypatch.setattr(urllib.request, "urlopen", server)
    monkeypatch.setattr(N, "_notify_telegram", real_text)
    monkeypatch.setattr(N, "_telegram_call", _no_real_notifications.call)
    monkeypatch.setattr(N, "_notify_macos", lambda *a, **k: False)
    monkeypatch.setattr(N, "_sending_suppressed", lambda: False)
    monkeypatch.setattr(
        N, "_load_env_key", lambda k: {"TELEGRAM_BOT_TOKEN": TOKEN, "TELEGRAM_CHAT_ID": "4242"}.get(str(k), "")
    )
    monkeypatch.setattr(N, "_should_send", lambda ch, cat, pri="": ch == "telegram")
    monkeypatch.setattr(N, "_HISTORY_PATH", tmp_path / "notification_history.jsonl")
    monkeypatch.setattr(N, "PROJECT_ROOT", tmp_path)
    import time

    monkeypatch.setattr(time, "sleep", lambda *a, **k: None)
    return server


def _history(tmp_path) -> list[dict]:
    path = tmp_path / "notification_history.jsonl"
    return [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []


# ---------------------------------------------------------------- a picture


def test_a_picture_is_one_upload_with_the_card_as_its_caption(telegram, tmp_path):
    result = N.notify(
        "Kean (Fiorentina) 12'",
        title="Goal 1-0",
        category="live",
        priority=N.PRIORITY_NORMAL,
        tg_html="<b>Kean</b> (Fiorentina) 12'",
        tg_photo=JPEG,
    )
    assert telegram.methods() == ["sendPhoto"]
    sent = telegram.requests[0]
    assert sent["photo"] == JPEG  # byte for byte, whatever the bytes look like
    assert (sent["filename"], sent["photo_type"]) == ("card.jpeg", "image/jpeg")
    assert sent["fields"]["chat_id"] == "4242" and sent["fields"]["parse_mode"] == "HTML"
    caption = sent["fields"]["caption"]
    assert re.match(r"^\S+ <b>Goal 1-0</b>\n<b>Kean</b> \(Fiorentina\) 12'$", caption)
    assert "disable_notification" not in sent["fields"]

    assert result["telegram"] is True and result["macos"] is False
    assert result["telegram_transport"] == "photo" and result["telegram_message_id"] == 701
    row = _history(tmp_path)[-1]
    assert row["channels"]["telegram_transport"] == "photo" and row["channels"]["telegram_message_id"] == 701
    assert row["title"] == "Goal 1-0" and row["category"] == "live"


def test_a_png_is_uploaded_as_a_png(telegram):
    N.notify("x", title="t", category="live", priority=N.PRIORITY_NORMAL, tg_photo=PNG)
    sent = telegram.requests[0]
    assert (sent["filename"], sent["photo_type"], sent["photo"]) == ("card.png", "image/png", PNG)
    # no HTML of its own: the plain message is escaped into the caption
    assert sent["fields"]["caption"].endswith("<b>t</b>\nx")


def test_a_plain_message_is_escaped_in_a_caption(telegram):
    N.notify("5 > 3 & <b>", title="A <title>", category="live", priority=N.PRIORITY_NORMAL, tg_photo=JPEG)
    caption = telegram.requests[0]["fields"]["caption"]
    assert "5 &gt; 3 &amp; &lt;b&gt;" in caption and "<b>A &lt;title&gt;</b>" in caption
    _assert_telegram_parseable(caption, "caption")


def test_a_quiet_card_is_a_quiet_picture(telegram):
    N.notify("x", title="t", category="live", priority=N.PRIORITY_LOW, tg_photo=JPEG)
    assert telegram.requests[0]["fields"]["disable_notification"] == "true"


def test_a_keyboard_goes_with_the_picture(telegram):
    markup = {"inline_keyboard": [[{"text": "Open", "callback_data": "open"}]]}
    N.notify("x", title="t", category="live", priority=N.PRIORITY_NORMAL, tg_photo=JPEG, tg_reply_markup=markup)
    assert json.loads(telegram.requests[0]["fields"]["reply_markup"]) == markup


def test_a_picture_telegram_refuses_is_followed_by_the_text_card(telegram, caplog, tmp_path):
    telegram.refuse["sendPhoto"] = (400, "Bad Request: IMAGE_PROCESS_FAILED")
    with caplog.at_level(logging.WARNING):
        result = N.notify(
            "Kean 12'",
            title="Goal 1-0",
            category="live",
            priority=N.PRIORITY_NORMAL,
            tg_html="<b>Kean</b> 12'",
            tg_photo=JPEG,
        )
    assert telegram.methods() == ["sendPhoto", "sendMessage"]  # the picture is tried once
    text = telegram.requests[1]["fields"]
    assert text["text"] == telegram.requests[0]["fields"]["caption"]  # the same card
    assert text["parse_mode"] == "HTML"
    assert result["telegram"] is True
    assert result["telegram_transport"] == "text" and result["telegram_message_id"] == 701
    assert "IMAGE_PROCESS_FAILED" in caplog.text and "sending the text card" in caplog.text
    assert TOKEN not in caplog.text
    assert _history(tmp_path)[-1]["channels"]["telegram_transport"] == "text"


def test_a_picture_that_cannot_reach_telegram_is_followed_by_the_text_card(telegram, caplog):
    telegram.unreachable.add("sendPhoto")
    with caplog.at_level(logging.WARNING):
        result = N.notify("x", title="t", category="live", priority=N.PRIORITY_NORMAL, tg_photo=JPEG)
    assert telegram.methods() == ["sendPhoto", "sendMessage"]
    assert result["telegram_transport"] == "text"
    assert "could not be reached" in caplog.text and TOKEN not in caplog.text


def test_when_neither_is_taken_the_card_says_so(telegram):
    telegram.refuse["sendPhoto"] = (400, "Bad Request: wrong file")
    telegram.refuse["sendMessage"] = (400, "Bad Request: chat not found")
    result = N.notify("x", title="t", category="live", priority=N.PRIORITY_NORMAL, tg_photo=JPEG)
    assert result["telegram"] is False
    assert "telegram_transport" not in result and "telegram_message_id" not in result
    assert N._LAST_TELEGRAM_FAILURE == "Telegram answered 400: Bad Request: chat not found"
    assert TOKEN not in N._LAST_TELEGRAM_FAILURE


def test_a_card_the_preferences_hold_back_uploads_nothing(telegram, monkeypatch):
    """Quiet hours and a switched-off category are asked before the picture,
    as before the text."""
    monkeypatch.setattr(N, "_should_send", lambda ch, cat, pri="": False)
    result = N.notify("x", title="t", category="live", priority=N.PRIORITY_NORMAL, tg_photo=JPEG)
    assert telegram.requests == [] and result["telegram"] is False


def test_a_text_card_reports_its_message_id_and_nothing_else_changed(telegram, tmp_path):
    """What every existing caller gets back: the two channel booleans, as
    before, plus how the card went and what to call it in an edit."""
    result = N.notify("Pipeline done", title="Scheduler", category="system")
    assert telegram.methods() == ["sendMessage"]
    assert result == {"macos": False, "telegram": True, "telegram_transport": "text", "telegram_message_id": 701}
    assert _history(tmp_path)[-1]["channels"] == result


def test_an_answer_that_names_no_message_is_still_a_sent_card(telegram, monkeypatch):
    def nameless(req, timeout=None):
        telegram.requests.append({"method": req.full_url.rsplit("/", 1)[-1]})
        return _Answer({"ok": True, "result": True})

    monkeypatch.setattr(urllib.request, "urlopen", nameless)
    result = N.notify("x", title="t", category="live", priority=N.PRIORITY_NORMAL, tg_photo=JPEG)
    assert telegram.methods() == ["sendPhoto"]  # sent: no text card on top of it
    assert result["telegram"] is True and result["telegram_transport"] == "photo"
    assert "telegram_message_id" not in result


def test_without_credentials_nothing_is_asked(telegram, monkeypatch):
    monkeypatch.setattr(N, "_load_env_key", lambda k: "")
    assert N._telegram_call("sendPhoto", {"caption": "x"}, photo=JPEG) is None
    assert N.edit_telegram_card(5, "t", "b") is False
    result = N.notify("x", title="t", category="live", priority=N.PRIORITY_NORMAL, tg_photo=JPEG)
    assert telegram.requests == [] and result["telegram"] is False


# ---------------------------------------------------------------- a caption's length


def test_a_long_caption_is_cut_on_a_line_end_with_no_tag_left_open():
    lines = [f"<b>Scorer number {i}</b> &amp; <code>{i} - {i}</code> at the far post" for i in range(40)]
    text = "\n".join(lines)
    assert len(text) > N.MAX_TG_CAPTION
    cut = N._fit_caption(text)
    assert len(cut) <= N.MAX_TG_CAPTION and cut.endswith("\n…")
    kept = cut[:-2].split("\n")
    assert kept == lines[: len(kept)] and len(kept) > 10  # whole lines, in order
    _assert_telegram_parseable(cut, "cut caption")
    assert N._fit_caption("short") == "short"
    assert N._fit_caption("x" * N.MAX_TG_CAPTION) == "x" * N.MAX_TG_CAPTION


def test_one_line_too_long_for_a_caption_goes_without_its_tags():
    line = "<b>" + "Milan &amp; Inter &lt;derby&gt; " * 80 + "</b>"
    cut = N._fit_caption(line)
    assert len(cut) <= N.MAX_TG_CAPTION and cut.endswith("…")
    assert "<b>" not in cut and "&amp;" in cut and "&lt;derby&gt;" in cut
    assert not re.search(r"&[a-z]*$", cut[:-1])  # never cut inside an entity
    _assert_telegram_parseable(cut, "cut line")


def test_a_long_card_sent_as_a_picture_has_a_caption_telegram_takes(telegram):
    body = "\n".join(f"<b>Line {i}</b> of a very long card &amp; more" for i in range(60))
    N.notify("x", title="Long", category="live", priority=N.PRIORITY_NORMAL, tg_html=body, tg_photo=JPEG)
    caption = telegram.requests[0]["fields"]["caption"]
    assert len(caption) <= 1024
    _assert_telegram_parseable(caption, "long caption")


# ---------------------------------------------------------------- a correction


def test_a_pictures_caption_is_corrected_in_place(telegram, tmp_path):
    assert N.edit_telegram_card(701, "Goal cancelled", "<s>Kean 12'</s>\nRuled out", level="warning") is True
    assert telegram.methods() == ["editMessageCaption"]
    fields = telegram.requests[0]["fields"]
    assert fields["chat_id"] == "4242" and fields["message_id"] == 701 and fields["parse_mode"] == "HTML"
    assert re.match(r"^\S+ <b>Goal cancelled</b>\n<s>Kean 12'</s>\nRuled out$", fields["caption"])
    row = _history(tmp_path)[-1]
    assert row["channels"] == {
        "macos": False,
        "telegram": True,
        "telegram_transport": "edit",
        "telegram_message_id": 701,
    }
    assert row["message"] == "edit of message 701"


def test_a_text_card_is_corrected_as_text(telegram):
    assert N.edit_telegram_card(55, "Goal cancelled", "Ruled out", transport="text") is True
    assert telegram.methods() == ["editMessageText"]
    fields = telegram.requests[0]["fields"]
    assert fields["message_id"] == 55 and fields["text"].endswith("<b>Goal cancelled</b>\nRuled out")
    assert "caption" not in fields


def test_a_picture_can_be_replaced_with_its_caption(telegram):
    assert N.edit_telegram_card(701, "Full time", "2 - 1", photo=PNG) is True
    sent = telegram.requests[0]
    assert sent["method"] == "editMessageMedia" and sent["photo"] == PNG
    media = json.loads(sent["fields"]["media"])
    assert media["type"] == "photo" and media["media"] == "attach://photo" and media["parse_mode"] == "HTML"
    assert media["caption"].endswith("<b>Full time</b>\n2 - 1")
    assert sent["fields"]["message_id"] == "701"


def test_an_edit_telegram_refuses_is_false_and_is_on_file_as_refused(telegram, tmp_path, caplog):
    telegram.refuse["editMessageCaption"] = (400, "Bad Request: message to edit not found")
    with caplog.at_level(logging.WARNING):
        assert N.edit_telegram_card(9, "t", "b") is False
    assert "message to edit not found" in caplog.text
    assert _history(tmp_path)[-1]["channels"]["telegram"] is False


def test_a_cancelled_goal_edits_its_card_and_says_so_once(telegram):
    result = N.notify_goal_cancelled(
        "Pisa vs AS Roma", "Matías Soulé", "AS Roma", "61'", 0, 1, announced=(0, 2), message_id=701
    )
    assert telegram.methods() == ["editMessageCaption", "sendMessage"]
    edit, line = telegram.requests[0]["fields"], telegram.requests[1]["fields"]
    assert edit["message_id"] == 701
    assert "<s>Matías Soulé (AS Roma) 61'</s>" in edit["caption"]
    assert "<s>Pisa vs AS Roma 0 - 2</s>" in edit["caption"]  # the score the card had announced
    assert "Score: <b>0 - 1</b>" in edit["caption"]
    assert "is ruled out after a VAR review" in line["text"] and "<code>0 - 1</code>" in line["text"]
    assert result["edited"] is True and result["telegram"] is True
    for text in (edit["caption"], line["text"]):
        _assert_telegram_parseable(text, "goal cancelled")


def test_a_cancelled_goal_that_went_out_as_text_is_corrected_as_text(telegram):
    N.notify_goal_cancelled("A vs B", "X", "B", "10'", 0, 0, announced=(0, 1), message_id=12, transport="text")
    assert telegram.methods() == ["editMessageText", "sendMessage"]


def test_a_cancelled_goal_with_no_card_to_edit_is_the_line_alone(telegram):
    result = N.notify_goal_cancelled("A vs B", "X", "B", "10'", 0, 0, announced=(0, 1))
    assert telegram.methods() == ["sendMessage"] and result["edited"] is False


def test_the_line_is_sent_when_the_edit_is_refused(telegram):
    """The card may be gone (deleted in the chat, older than Telegram edits):
    the correction is still said."""
    telegram.refuse["editMessageCaption"] = (400, "Bad Request: message can't be edited")
    result = N.notify_goal_cancelled("A vs B", "X", "B", "10'", 0, 0, announced=(0, 1), message_id=3)
    assert telegram.methods() == ["editMessageCaption", "sendMessage"]
    assert result["edited"] is False and result["telegram"] is True


def test_a_goal_that_stands_after_all_puts_its_card_right_and_says_so(telegram):
    result = N.notify_goal_stands(
        "Pisa vs AS Roma", "Matías Soulé", "AS Roma", "61'", 0, 2, announced=(0, 2), message_id=701
    )
    assert telegram.methods() == ["editMessageCaption", "sendMessage"]
    edit, line = telegram.requests[0]["fields"], telegram.requests[1]["fields"]
    assert edit["message_id"] == 701 and "<s>" not in edit["caption"]
    assert "<b>Matías Soulé</b> (AS Roma) 61'" in edit["caption"] and "The goal stands" in edit["caption"]
    assert "counts after all" in line["text"] and "<code>0 - 2</code>" in line["text"]
    assert result["edited"] is True and result["telegram"] is True
    for text in (edit["caption"], line["text"]):
        _assert_telegram_parseable(text, "goal stands")

    N.notify_goal_stands("A vs B", "X", "B", "10'", 0, 1, message_id=12, transport="text")
    assert telegram.methods()[2:] == ["editMessageText", "sendMessage"]
    assert N.notify_goal_stands("A vs B", "X", "B", "10'", 0, 1)["edited"] is False  # no card: the line alone
    assert telegram.methods()[4:] == ["sendMessage"]


def test_the_digest_command_lists_channels_not_how_the_card_went(monkeypatch, capsys):
    """``notify()`` also answers with the card's transport and message id:
    the command line printed them as two more channels ("[OK] telegram_message_id")."""
    answer = {"macos": False, "telegram": True, "telegram_transport": "text", "telegram_message_id": 99}
    monkeypatch.setattr(N, "notify_daily_digest", lambda: answer)
    monkeypatch.setattr("sys.argv", ["notify.py", "--digest"])
    assert N._test() == 0
    listed = [line.strip() for line in capsys.readouterr().out.splitlines() if line.strip().startswith("[")]
    assert listed == ["[SKIP] macos", "[OK] telegram"]


# ---------------------------------------------------------------- nothing leaves a test


def test_a_test_process_sends_no_picture_and_edits_nothing(monkeypatch, tmp_path, _no_real_notifications):
    """The suppression in the sender covers the new request function too: with
    credentials in hand and the real functions in place, nothing is asked."""
    asked = []
    monkeypatch.setattr(urllib.request, "urlopen", lambda *a, **k: asked.append(a) or _Answer({"ok": True}))
    monkeypatch.setattr(N, "_telegram_call", _no_real_notifications.call)
    monkeypatch.setattr(N, "_notify_telegram", _no_real_notifications[0])
    monkeypatch.setattr(N, "_load_env_key", lambda k: "x")
    monkeypatch.setattr(N, "_should_send", lambda ch, cat, pri="": True)
    monkeypatch.setattr(N, "_HISTORY_PATH", tmp_path / "history.jsonl")
    assert N._sending_suppressed() is True  # pytest sets PYTEST_CURRENT_TEST for every test

    assert N._telegram_call("sendPhoto", {"caption": "x"}, photo=JPEG) is None
    assert N._notify_telegram_photo(JPEG, "caption", "title") is None
    assert N.edit_telegram_card(1, "t", "b") is False
    result = N.notify("x", title="t", category="live", priority=N.PRIORITY_URGENT, tg_photo=JPEG)
    assert result == {"macos": False, "telegram": False, "suppressed": True}
    cancelled = N.notify_goal_cancelled("A vs B", "X", "B", "10'", 0, 0, message_id=1)
    assert cancelled["suppressed"] is True and cancelled["edited"] is False
    assert asked == [] and not (tmp_path / "history.jsonl").exists()


def test_the_suites_tripwire_covers_the_new_request(monkeypatch):
    """Behind the suppression: were it ever removed, a test that reaches the
    Bot API through a picture or an edit fails instead of posting."""
    monkeypatch.setattr(N, "_sending_suppressed", lambda: False)
    monkeypatch.setattr(N, "_should_send", lambda ch, cat, pri="": ch == "telegram")
    for reach in (
        lambda: N._notify_telegram_photo(JPEG, "caption", "title"),
        lambda: N.edit_telegram_card(1, "t", "b"),
        lambda: N.edit_telegram_card(1, "t", "b", transport="text"),
        lambda: N.notify("x", title="t", category="live", priority=N.PRIORITY_NORMAL, tg_photo=JPEG),
        lambda: N.notify_goal_cancelled("A vs B", "X", "B", "10'", 0, 0, message_id=1),
    ):
        with pytest.raises(AssertionError, match="real notification transport"):
            reach()


def test_the_request_is_never_in_what_a_failure_says(telegram, caplog):
    """The URL holds the bot's token: a failure is told in Telegram's words."""
    telegram.refuse["sendPhoto"] = (401, "Unauthorized")
    with caplog.at_level(logging.DEBUG):
        assert N._telegram_call("sendPhoto", {"caption": "x"}, photo=JPEG) is None
    assert N._LAST_TELEGRAM_FAILURE == "Telegram answered 401: Unauthorized"
    assert TOKEN not in caplog.text and "api.telegram.org" not in caplog.text
