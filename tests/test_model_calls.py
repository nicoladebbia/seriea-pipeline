"""Every call to the language model passes arguments its SDK takes, and the chat's
fact-check says what happened when it comes back with nothing.

Found on 2026-12-07, the day the API key came back and the SDK was installed for the
first time since the rebuild (`anthropic` 2.17.0): the web chat's fact-check
(`web/advisor.py::_verify_answer_critic`) passed `temperature=0`. The SDK has not
taken that argument since 2.0 (the API version it speaks, 2026-10-21, refuses
`temperature`, `top_p` and `top_k` on every model), so every call raised a TypeError
before it left the machine. The function caught it under `except Exception`, logged
"Answer critic failed" at WARNING and returned "nothing to flag": the check had not
run once, and a chat answer with no note under it looked checked.

Two guards. The first reads every model call in the tree and holds its keywords to
the installed SDK's own signature (and to no sampling parameter, SDK or not). The
second runs the fact-check against a stand-in client that refuses what the SDK
refuses, and holds the two ways of failing apart: the API did not answer (WARNING)
and a bug in the check (ERROR with its traceback).

Found the same day, before the first real question was asked: the chat counted its
spend into `data/api_usage.json`, which is the Odds API's credit ledger (two ledgers
in one file, each read whole and written back by its own process), nothing read the
count, and the web chat had no budget at all. The count has its own file and one
reader: the day's budget (bottom section).
"""

from __future__ import annotations

import ast
import inspect
import json
import logging
import types
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
CODE_DIRS = ("web", "scripts", "ml", "features", "scraper", "config", "pipeline", "models", "storage", "parser")
MODEL_METHODS = ("create", "stream", "parse", "count_tokens")
SAMPLING = {"temperature", "top_p", "top_k"}

# The chat's streamed answer and its fact-check (web/advisor.py), and the bot's one
# loop for a typed question and a photo (scripts/pipeline/telegram_bot.py: it was two
# loops, and the photo's lost the picture after its first tool call).
KNOWN_CALLS = 3


def _model_calls() -> list[tuple[str, int, str, ast.Call]]:
    """(file, line, method, call) for every `<client>.messages.<method>(...)`."""
    found: list[tuple[str, int, str, ast.Call]] = []
    for folder in CODE_DIRS:
        base = ROOT / folder
        if not base.is_dir():
            continue
        for path in sorted(base.rglob("*.py")):
            text = path.read_text(encoding="utf-8")
            if ".messages." not in text:
                continue
            for node in ast.walk(ast.parse(text)):
                if not isinstance(node, ast.Call):
                    continue
                func = node.func
                if (
                    isinstance(func, ast.Attribute)
                    and func.attr in MODEL_METHODS
                    and isinstance(func.value, ast.Attribute)
                    and func.value.attr == "messages"
                ):
                    found.append((str(path.relative_to(ROOT)), node.lineno, func.attr, node))
    return found


def test_no_model_call_sets_a_sampling_parameter() -> None:
    calls = _model_calls()
    assert len(calls) >= KNOWN_CALLS, f"the reader found {len(calls)} model calls, the tree has at least {KNOWN_CALLS}"

    problems = []
    for file, line, method, call in calls:
        for kw in call.keywords:
            where = f"{file}:{line} messages.{method}"
            if kw.arg is None:
                problems.append(f"{where} spreads a dict into the call: its keys cannot be read here")
            elif kw.arg in SAMPLING:
                problems.append(f"{where} sets {kw.arg}: refused on every model since API version 2026-10-21")
            elif kw.arg == "extra_body":
                problems.append(f"{where} passes extra_body: a field sent round the SDK's own arguments")
    assert not problems, "\n".join(problems)


def test_every_model_call_passes_only_arguments_the_sdk_takes() -> None:
    pytest.importorskip("anthropic")
    from anthropic.resources.messages import Messages

    calls = _model_calls()
    assert len(calls) >= KNOWN_CALLS

    problems = []
    for file, line, method, call in calls:
        signature = inspect.signature(getattr(Messages, method))
        assert not any(p.kind is inspect.Parameter.VAR_KEYWORD for p in signature.parameters.values()), (
            f"messages.{method} takes **kwargs in this SDK: its signature no longer says what it accepts"
        )
        accepted = set(signature.parameters) - {"self"}
        for kw in call.keywords:
            if kw.arg is not None and kw.arg not in accepted:
                problems.append(f"{file}:{line} messages.{method}({kw.arg}=...): not an argument of the installed SDK")
    assert not problems, "\n".join(problems)


# ---------------------------------------------------------------------------
# The fact-check itself
# ---------------------------------------------------------------------------

ANSWER = (
    "Lautaro Martinez has 9 goals in 14 matches this season from 6.5 expected goals, "
    "which is the best finishing run of his career and a classic bounce-back after last "
    "year. He has started every league match and takes the penalties, so the volume is "
    "there and the price on him to score looks generous for Saturday."
)
TOOL_DATA = json.dumps({"record": "ok", "player": "Lautaro Martinez", "goals": 9, "xg": 6.5, "matches": 14})


class _StandInMessages:
    """`messages.create` that refuses what the installed SDK refuses."""

    def __init__(self, reply: str = "CLEAN", raises: BaseException | None = None) -> None:
        self.reply = reply
        self.raises = raises
        self.calls: list[dict] = []

    def create(self, **kwargs):  # noqa: ANN003, ANN201
        from anthropic.resources.messages import Messages

        inspect.signature(Messages.create).bind(None, **kwargs)  # a TypeError, as from the SDK
        self.calls.append(kwargs)
        if self.raises is not None:
            raise self.raises
        from anthropic.types import Usage

        # the SDK's own type: the cache counts it was not given are None, not 0
        return types.SimpleNamespace(
            content=[types.SimpleNamespace(type="text", text=self.reply)],
            usage=Usage(input_tokens=1200, output_tokens=40),
        )


@pytest.fixture
def critic(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    """The advisor module with a stand-in client and its usage file in tmp_path."""
    anthropic = pytest.importorskip("anthropic")
    from web import advisor

    messages = _StandInMessages()
    monkeypatch.setattr(anthropic, "Anthropic", lambda **_: types.SimpleNamespace(messages=messages))
    monkeypatch.setattr(advisor, "USAGE_FILE", tmp_path / "api_usage.json")
    monkeypatch.setattr(advisor, "_SPENT_HERE", {})
    return advisor, messages


def test_the_fact_check_reaches_the_model_and_reads_its_verdict(critic) -> None:  # noqa: ANN001
    advisor, messages = critic

    messages.reply = "CLEAN"
    assert advisor._verify_answer_critic(ANSWER, TOOL_DATA, "a-key") == []
    assert len(messages.calls) == 1, "the fact-check never reached the model"
    sent = messages.calls[0]
    assert sent["model"] == advisor._CRITIC_MODEL
    assert ANSWER in sent["messages"][0]["content"] and TOOL_DATA in sent["messages"][0]["content"]

    messages.reply = (
        "- 'the best finishing run of his career': no season row ranks it\n"
        "- 'a classic bounce-back': a forecast from one season"
    )
    notes = advisor._verify_answer_critic(ANSWER, TOOL_DATA, "a-key")
    assert notes == [
        "'the best finishing run of his career': no season row ranks it",
        "'a classic bounce-back': a forecast from one season",
    ]

    # a billed call: both are on the usage file, priced as the critic's model
    usage = json.loads(advisor.USAGE_FILE.read_text())
    (day,) = usage["daily"].values()
    assert day["requests"] == 2 and day["input_tokens"] == 2400 and day["estimated_cost"] > 0


def test_a_short_answer_is_not_sent_to_the_fact_check(critic) -> None:  # noqa: ANN001
    advisor, messages = critic
    assert advisor._verify_answer_critic("Inter are top.", TOOL_DATA, "a-key") == []
    assert messages.calls == []


def test_an_api_that_does_not_answer_is_a_warning_and_a_bug_in_the_check_is_an_error(
    critic,  # noqa: ANN001
    caplog: pytest.LogCaptureFixture,
) -> None:
    import anthropic
    import httpx2

    advisor, messages = critic

    messages.raises = anthropic.APIConnectionError(
        request=httpx2.Request("POST", "https://api.anthropic.com/v1/messages")
    )
    with caplog.at_level(logging.WARNING, logger="web.advisor"):
        assert advisor._verify_answer_critic(ANSWER, TOOL_DATA, "a-key") == []
    (record,) = [r for r in caplog.records if r.name == "web.advisor"]
    assert record.levelno == logging.WARNING and "did not answer" in record.getMessage()

    caplog.clear()
    messages.raises = TypeError("Messages.create() got an unexpected keyword argument 'temperature'")
    with caplog.at_level(logging.WARNING, logger="web.advisor"):
        assert advisor._verify_answer_critic(ANSWER, TOOL_DATA, "a-key") == []
    (record,) = [r for r in caplog.records if r.name == "web.advisor"]
    assert record.levelno == logging.ERROR, "a bug in the check was logged like a network blip"
    assert record.exc_info is not None and "a bug in the check" in record.getMessage()


# ---------------------------------------------------------------------------
# The chat's spend: its own file, read as the day's budget
# ---------------------------------------------------------------------------


def _usage_of_today(path: Path, cost: float) -> None:
    from scripts.utils.match_timing import now_local

    path.write_text(json.dumps({"daily": {now_local().strftime("%Y-%m-%d"): {"requests": 30, "estimated_cost": cost}}}))


def test_the_chats_spend_is_not_kept_in_the_odds_credit_file() -> None:
    from scripts.data import odds_fetcher
    from web import advisor

    assert advisor.USAGE_FILE != odds_fetcher.USAGE_FILE
    assert advisor.USAGE_FILE.name == "chat_usage.json"


def test_the_chat_says_so_past_its_daily_budget_and_asks_no_model(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    anthropic = pytest.importorskip("anthropic")
    from flask import Flask

    from web import advisor

    asked: list[dict] = []
    monkeypatch.setattr(anthropic, "Anthropic", lambda **kw: asked.append(kw))
    monkeypatch.setattr(advisor, "USAGE_FILE", tmp_path / "chat_usage.json")
    monkeypatch.setattr(advisor, "_SPENT_HERE", {})
    monkeypatch.setenv("ANTHROPIC_API_KEY", "a-key")
    monkeypatch.delenv("CHAT_DAILY_USD", raising=False)
    app = Flask(__name__)
    app.register_blueprint(advisor.advisor_bp)
    client = app.test_client()

    _usage_of_today(advisor.USAGE_FILE, advisor.CHAT_DAILY_USD_DEFAULT + 0.01)
    answer = client.post("/api/chat", json={"message": "How are Inter doing?", "session_id": "budget-test"})
    assert answer.status_code == 429
    assert "budget" in answer.get_json()["error"] and "CHAT_DAILY_USD" in answer.get_json()["error"]
    assert asked == [], "a question past the budget still reached the model"
    assert advisor._conversations.get("budget-test") is None, "a refused question was kept as history"


def test_the_budget_is_todays_row_against_the_limit_in_the_environment(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    from web import advisor

    monkeypatch.setattr(advisor, "USAGE_FILE", tmp_path / "chat_usage.json")
    monkeypatch.setattr(advisor, "_SPENT_HERE", {})
    monkeypatch.delenv("CHAT_DAILY_USD", raising=False)

    # no file yet: nothing spent, the default limit
    assert advisor.chat_budget() == {"spent": 0.0, "limit": advisor.CHAT_DAILY_USD_DEFAULT}

    _usage_of_today(advisor.USAGE_FILE, 0.42)
    assert advisor.chat_budget()["spent"] == 0.42

    # another day's row is not today's
    advisor.USAGE_FILE.write_text(json.dumps({"daily": {"2026-01-01": {"estimated_cost": 9.0}}}))
    assert advisor.chat_budget()["spent"] == 0.0

    monkeypatch.setenv("CHAT_DAILY_USD", "10")
    assert advisor.chat_budget()["limit"] == 10.0

    monkeypatch.setenv("CHAT_DAILY_USD", "ten dollars")
    with caplog.at_level(logging.WARNING, logger="web.advisor"):
        assert advisor.chat_budget()["limit"] == advisor.CHAT_DAILY_USD_DEFAULT
    assert any("CHAT_DAILY_USD is not a number" in r.getMessage() for r in caplog.records)

    # "nan" and "inf" parse as numbers, and a budget of either never closes
    for not_a_budget in ("nan", "inf", "-inf"):
        monkeypatch.setenv("CHAT_DAILY_USD", not_a_budget)
        assert advisor.chat_budget()["limit"] == advisor.CHAT_DAILY_USD_DEFAULT, not_a_budget
    monkeypatch.delenv("CHAT_DAILY_USD")

    # a file that is not the tracker's shape, or not text at all, counts as nothing
    # spent and raises nothing (bytes that are not UTF-8 took /api/chat down with a 500)
    advisor.USAGE_FILE.write_text("[1, 2, 3]")
    assert advisor.chat_budget()["spent"] == 0.0
    advisor.USAGE_FILE.write_text(json.dumps({"daily": {"today": "not a row"}}))
    assert advisor.chat_budget()["spent"] == 0.0
    advisor.USAGE_FILE.write_bytes(b"\xff\xfe\x00 not text")
    assert advisor.chat_budget()["spent"] == 0.0


# The review of the budget (2026-12-07) found it could not close: the SDK's `Usage`
# holds None for a cache count the response leaves out, `+= None` raised inside the
# tracker's broad `except`, nothing was written, and the one number the budget reads
# stayed 0.00. The stand-in above had typed the two counts as 0.


def _tracked(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):  # noqa: ANN202
    pytest.importorskip("anthropic")
    from web import advisor

    monkeypatch.setattr(advisor, "USAGE_FILE", tmp_path / "chat_usage.json")
    monkeypatch.setattr(advisor, "_SPENT_HERE", {})
    monkeypatch.delenv("CHAT_DAILY_USD", raising=False)
    return advisor


def test_a_call_whose_usage_leaves_the_cache_counts_out_is_still_counted(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from anthropic.types import Usage

    advisor = _tracked(monkeypatch, tmp_path)
    usage = Usage(input_tokens=120_000, output_tokens=4_000)
    assert usage.cache_read_input_tokens is None, "the SDK now defaults the count: this test needs another None"

    advisor._track_usage(usage.__dict__, model=advisor._MODEL_SONNET)
    advisor._track_usage(usage.__dict__, model=advisor._MODEL_SONNET)

    (day,) = json.loads(advisor.USAGE_FILE.read_text())["daily"].values()
    assert day["requests"] == 2 and day["input_tokens"] == 240_000 and day["cache_read_tokens"] == 0
    in_p, out_p, _, _ = advisor._PRICING[advisor._MODEL_SONNET]
    cost = 2 * (120_000 * in_p + 4_000 * out_p) / 1_000_000
    assert day["estimated_cost"] == pytest.approx(cost)
    assert advisor.chat_budget()["spent"] == pytest.approx(cost)


def test_the_budget_does_not_open_when_the_usage_file_cannot_be_written(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    advisor = _tracked(monkeypatch, tmp_path)

    def disk_full(*_args, **_kwargs):  # noqa: ANN002, ANN003, ANN202
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(advisor, "atomic_write_json", disk_full)
    with caplog.at_level(logging.WARNING, logger="web.advisor"):
        advisor._track_usage({"input_tokens": 1_000_000, "output_tokens": 0}, model=advisor._MODEL_SONNET)
    assert not advisor.USAGE_FILE.exists()
    assert any("could not be read or written" in r.getMessage() for r in caplog.records)

    in_p = advisor._PRICING[advisor._MODEL_SONNET][0]
    budget = advisor.chat_budget()
    assert budget["spent"] == pytest.approx(in_p), "nothing on file read as nothing spent"
    assert budget["spent"] >= budget["limit"], "this spend is past the default budget: the chat must refuse"

    # the file's own row wins when it is the larger (another process's start, a restart)
    _usage_of_today(advisor.USAGE_FILE, in_p + 5.0)
    assert advisor.chat_budget()["spent"] == pytest.approx(in_p + 5.0)


def test_a_usage_file_of_another_shape_is_started_again(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    advisor = _tracked(monkeypatch, tmp_path)
    usage = {"input_tokens": 1_000, "output_tokens": 100}

    for not_the_trackers in ("[1, 2, 3]", '{"daily": []}', "{ cut off"):
        advisor.USAGE_FILE.write_text(not_the_trackers)
        with caplog.at_level(logging.WARNING, logger="web.advisor"):
            advisor._track_usage(usage, model=advisor._MODEL_HAIKU)
        (day,) = json.loads(advisor.USAGE_FILE.read_text())["daily"].values()
        assert day["requests"] == 1 and day["input_tokens"] == 1_000, not_the_trackers
    assert any("started again" in r.getMessage() for r in caplog.records)

    # a row somebody edited by hand is counted from what can be read of it
    from scripts.utils.match_timing import now_local

    today = now_local().strftime("%Y-%m-%d")
    advisor.USAGE_FILE.write_text(json.dumps({"daily": {today: {"requests": "three", "estimated_cost": "1.50"}}}))
    advisor._track_usage(usage, model=advisor._MODEL_HAIKU)
    day = json.loads(advisor.USAGE_FILE.read_text())["daily"][today]
    assert day["requests"] == 1 and day["estimated_cost"] > 1.50


def test_a_usage_file_that_cannot_be_opened_is_left_as_it_is(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """Read as "another shape", a file the tracker could not OPEN was started again:
    one call written over every earlier row of it."""
    advisor = _tracked(monkeypatch, tmp_path)
    usage_file = advisor.USAGE_FILE
    _usage_of_today(usage_file, 1.25)
    before = usage_file.read_text()
    read_text = Path.read_text

    def no_permission(self: Path, *args, **kwargs):  # noqa: ANN002, ANN003, ANN202
        if self == usage_file:
            raise PermissionError(13, "Permission denied")
        return read_text(self, *args, **kwargs)

    with monkeypatch.context() as unreadable, caplog.at_level(logging.WARNING, logger="web.advisor"):
        unreadable.setattr(Path, "read_text", no_permission)
        advisor._track_usage({"input_tokens": 1_000_000, "output_tokens": 0}, model=advisor._MODEL_HAIKU)

    assert usage_file.read_text() == before, "a file that could not be read was written over"
    assert any("could not be read or written" in r.getMessage() for r in caplog.records)
    assert not any("started again" in r.getMessage() for r in caplog.records)
    # the call is counted all the same: the budget reads the larger of the file and the process
    in_p = advisor._PRICING[advisor._MODEL_HAIKU][0]
    monkeypatch.setattr(advisor, "_SPENT_HERE", {day: spent + 1.0 for day, spent in advisor._SPENT_HERE.items()})
    assert advisor.chat_budget()["spent"] == pytest.approx(in_p + 1.0)


def test_every_model_a_chat_names_has_its_own_price() -> None:
    """The Telegram bot's Sonnet had no line: priced at all, it would have been at the
    web chat's dearer one. A model with no line is priced as the dearer tier, never free."""
    from scripts.pipeline import telegram_bot
    from web import advisor

    named = {
        advisor._MODEL_SONNET,
        advisor._MODEL_HAIKU,
        advisor._CRITIC_MODEL,
        telegram_bot._MODEL_SONNET,
        telegram_bot._MODEL_HAIKU,
    }
    assert named <= set(advisor._PRICING), f"no price for {sorted(named - set(advisor._PRICING))}"

    usage = {"input_tokens": 1_000_000, "output_tokens": 100_000, "cache_read_input_tokens": None}
    assert advisor.model_call_cost(usage, "claude-sonnet-5") == pytest.approx(2.0 + 1.0)
    assert advisor.model_call_cost(usage, "a-model-nobody-priced") == pytest.approx(
        advisor.model_call_cost(usage, advisor._MODEL_SONNET)
    )
    assert advisor.model_call_cost({}, advisor._MODEL_HAIKU) == 0.0
    cached = {"input_tokens": 0, "output_tokens": 0, "cache_read_input_tokens": 1_000_000}
    written = {"input_tokens": 0, "output_tokens": 0, "cache_creation_input_tokens": 1_000_000}
    for model, (in_p, _out_p, read_p, write_p) in advisor._PRICING.items():
        assert advisor.model_call_cost(cached, model) == pytest.approx(read_p) and read_p < in_p, model
        assert advisor.model_call_cost(written, model) == pytest.approx(write_p) and write_p > in_p, model


def test_a_bug_in_the_tracker_is_an_error_and_loses_no_answer(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    advisor = _tracked(monkeypatch, tmp_path)
    with caplog.at_level(logging.WARNING, logger="web.advisor"):
        advisor._track_usage({"input_tokens": "many"}, model=advisor._MODEL_SONNET)  # raises nothing
    (record,) = [r for r in caplog.records if r.name == "web.advisor"]
    assert record.levelno == logging.ERROR and record.exc_info is not None
