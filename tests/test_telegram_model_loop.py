"""The Telegram bot's question to the model: one loop for a typed question and a photo,
against a stand-in API that refuses what the real one was measured to refuse.

Found on 2026-12-07, the day the API key came back, by reading the two loops the bot
had (free text, a photo) beside what the API answers:

  * a reply with no text (the length limit spent on thinking, a refusal) was sent to
    the chat as nothing at all, and kept in the conversation as an empty answer;
  * the photo loop read the conversation again after the first tool call, and the
    conversation holds the text "[Photo sent] ..." alone: an answer that followed a
    tool call was written without the picture;
  * the conversation was cut to its last twenty entries wherever that fell. A tool
    exchange is two entries, so the cut could open on a tool RESULT whose call was
    gone, and the API refuses that conversation whole;
  * an empty text block beside a tool call was sent back as the model wrote it;
  * an API error was told apart by words in its message ("429" in str(error)).

The stand-in's four refusals are the API's own, each asked of it that day with a free
token count on both models the bot names (the words are the API's):

  * "unexpected `tool_use_id` found in `tool_result` blocks": a result whose call is
    not in the turn before it;
  * "`tool_use` ids were found without `tool_result` blocks immediately after";
  * "text content blocks must be non-empty";
  * "Invalid `signature` in `thinking` block": a thinking block the API did not write.

Two user messages in a row, and a typed question after a tool result, are accepted.
"""

from __future__ import annotations

import copy
import inspect
import json
import logging
import types
from pathlib import Path

import pytest

SONNET_QUESTION = "Analyze Inter against Torino for me, please"
HAIKU_QUESTION = "Standings?"  # a bare lookup: the whole message is the phrase


def _blocks(content: object) -> list[dict]:
    return content if isinstance(content, list) else []


def _refusal(messages: list[dict], issued: set[str]) -> str | None:
    """The API's reason to refuse this conversation, or None."""
    awaiting: set[str] = set()  # the calls of the turn before, still to be answered
    for message in messages:
        answered: set[str] = set()
        calls: set[str] = set()
        for block in _blocks(message["content"]):
            kind = block.get("type")
            if kind == "text" and not str(block.get("text") or "").strip():
                return "text content blocks must be non-empty"
            if kind == "thinking" and block.get("signature") not in issued:
                return "Invalid `signature` in `thinking` block"
            if kind == "tool_result":
                if message["role"] != "user" or block.get("tool_use_id") not in awaiting:
                    return "unexpected `tool_use_id` found in `tool_result` blocks"
                answered.add(block["tool_use_id"])
            if kind == "tool_use":
                calls.add(block["id"])
        if awaiting - answered:
            return "`tool_use` ids were found without `tool_result` blocks immediately after"
        awaiting = calls
    if awaiting:
        return "`tool_use` ids were found without `tool_result` blocks immediately after"
    return None


def _status_error(cls_name: str, status: int, words: str = "the API's words"):  # noqa: ANN202
    """An error the API answered with, as the SDK raises it: built with the HTTP library
    the SDK's own errors carry (httpx2 from SDK 2.0; httpx before)."""
    import anthropic
    from anthropic import _exceptions as sdk_errors

    names = vars(sdk_errors)
    http = names.get("httpx2") or names["httpx"]
    response = http.Response(status, request=http.Request("POST", "https://api.anthropic.com/v1/messages"))
    return getattr(anthropic, cls_name)(words, response=response, body={"error": {"message": words}})


def _no_connection():  # noqa: ANN202
    """The API could not be reached, as the SDK raises it."""
    import anthropic
    from anthropic import _exceptions as sdk_errors

    names = vars(sdk_errors)
    http = names.get("httpx2") or names["httpx"]
    return anthropic.APIConnectionError(request=http.Request("POST", "https://api.anthropic.com/v1/messages"))


class _StandInApi:
    """`messages.create` with a script of replies, the SDK's argument check and the
    API's refusals. A reply is (blocks, stop_reason), or an exception to raise."""

    def __init__(self) -> None:
        self.script: list[object] = []
        self.requests: list[dict] = []
        self.issued: set[str] = set()
        self.usage: dict = {"input_tokens": 900, "output_tokens": 60}

    def say(self, *blocks: dict, stop: str = "end_turn") -> None:
        self.script.append((list(blocks), stop))

    def fail(self, error: BaseException) -> None:
        self.script.append(error)

    def create(self, **kwargs):  # noqa: ANN003, ANN201
        from anthropic.resources.messages import Messages
        from anthropic.types import Message

        inspect.signature(Messages.create).bind(None, **kwargs)  # a TypeError, as from the SDK
        self.requests.append(copy.deepcopy(kwargs))
        reason = _refusal(kwargs["messages"], self.issued)
        if reason:
            raise _status_error("BadRequestError", 400, reason)
        assert self.script, "the bot asked the model more often than the test scripted"
        reply = self.script.pop(0)
        if isinstance(reply, BaseException):
            raise reply
        blocks, stop = reply
        self.issued |= {block["signature"] for block in blocks if block["type"] == "thinking"}
        return Message.model_validate(
            {
                "id": f"msg_{len(self.requests)}",
                "type": "message",
                "role": "assistant",
                "model": kwargs["model"],
                "stop_reason": stop,
                "stop_sequence": None,
                "usage": dict(self.usage),
                "content": blocks,
            }
        )


def _text(text: str) -> dict:
    return {"type": "text", "text": text}


def _call(tool_id: str, name: str = "get_standings", **args: object) -> dict:
    return {"type": "tool_use", "id": tool_id, "name": name, "input": args}


def _thinking(signature: str) -> dict:
    return {"type": "thinking", "thinking": "The table tool answers this.", "signature": signature}


class _Chat:
    """What the bot did to the Telegram chat's status message."""

    def __init__(self) -> None:
        self.sent: list[str] = []
        self.edited: list[str] = []
        self.deleted: list[int | None] = []

    def send(self, token: str, chat_id: str, text: str) -> int:
        self.sent.append(text)
        return 700 + len(self.sent)

    def edit(self, token: str, chat_id: str, message_id: int | None, text: str) -> None:
        self.edited.append(text)

    def delete(self, token: str, chat_id: str, message_id: int | None) -> None:
        self.deleted.append(message_id)


@pytest.fixture
def bot(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    """The bot module with a stand-in API, its files in tmp_path and no Telegram."""
    anthropic = pytest.importorskip("anthropic")
    from scripts.pipeline import telegram_bot

    api = _StandInApi()
    chat = _Chat()
    tools_run: list[tuple[str, dict]] = []

    def standings(args: dict) -> str:
        tools_run.append(("get_standings", args))
        return json.dumps({"record": "ok", "top": "Inter"})

    def broken(args: dict) -> str:
        tools_run.append(("get_h2h", args))
        raise KeyError("home_goals")

    monkeypatch.setattr(anthropic, "Anthropic", lambda **_: types.SimpleNamespace(messages=api))
    monkeypatch.setattr(telegram_bot, "_get_env", lambda name: "stand-in")
    monkeypatch.setattr(telegram_bot, "_build_telegram_prompt", lambda: "You answer about Serie A.")
    monkeypatch.setattr(telegram_bot, "_CONVERSATION_FILE", tmp_path / "conversation.json")
    monkeypatch.setattr(telegram_bot, "_LEAGUE_PREFS_FILE", tmp_path / "league_pref.json")
    monkeypatch.setattr(telegram_bot, "_AI_USAGE_FILE", tmp_path / "tg_ai_usage.json")
    monkeypatch.setattr(telegram_bot, "_AI_COUNTED_HERE", {})
    monkeypatch.delenv("TG_AI_DAILY_USD", raising=False)
    monkeypatch.setattr(telegram_bot, "_TG_TOOL_HANDLERS", {"get_standings": standings, "get_h2h": broken})
    monkeypatch.setattr(telegram_bot, "_send_status", chat.send)
    monkeypatch.setattr(telegram_bot, "_edit_message_status", chat.edit)
    monkeypatch.setattr(telegram_bot, "_delete_message", chat.delete)
    monkeypatch.setattr(telegram_bot, "_record_observed_module", lambda text: None)
    return types.SimpleNamespace(
        module=telegram_bot,
        api=api,
        chat=chat,
        tools_run=tools_run,
        conversation=telegram_bot.ConversationManager(),
        on_disk=lambda: json.loads((tmp_path / "conversation.json").read_text()),
        usage_on_disk=lambda: json.loads((tmp_path / "tg_ai_usage.json").read_text()),
    )


def _ask(bot, question: str) -> str:  # noqa: ANN001
    return bot.module._call_claude(question, bot.conversation, "token", "chat")


def _kinds(message: dict) -> list[str]:
    return [block["type"] for block in _blocks(message["content"])]


# ---------------------------------------------------------------------------
# A tool round
# ---------------------------------------------------------------------------


def test_a_tool_round_sends_the_models_turn_back_whole_and_keeps_no_thinking_block(bot) -> None:  # noqa: ANN001
    bot.api.say(_thinking("sig-1"), _text("Let me look."), _call("toolu_1"), stop="tool_use")
    bot.api.say(_text("Inter are top."))

    reply = _ask(bot, SONNET_QUESTION)

    assert reply == "Inter are top."
    assert bot.tools_run == [("get_standings", {})]
    first, second = bot.api.requests
    assert first["model"] == second["model"] == bot.module._MODEL_SONNET
    assert [m["role"] for m in second["messages"]] == ["user", "assistant", "user"]
    # the model is sent its own turn as it wrote it, the thinking block and its signature included
    assert second["messages"][1]["content"][0] == _thinking("sig-1")
    assert _kinds(second["messages"][1]) == ["thinking", "text", "tool_use"]
    result = second["messages"][2]["content"][0]
    assert result["type"] == "tool_result" and result["tool_use_id"] == "toolu_1"
    assert json.loads(result["content"])["top"] == "Inter"
    assert "is_error" not in result

    # the conversation keeps the text and the call, in memory and on disk
    for history in (bot.conversation.get_messages(), bot.on_disk()):
        assert [_kinds(m) for m in history] == [[], ["text", "tool_use"], ["tool_result"], []]
        assert history[-1] == {"role": "assistant", "content": "Inter are top."}
    assert "sig-1" not in json.dumps(bot.on_disk())


def test_the_next_question_is_sent_no_thinking_block_of_the_last_one(bot) -> None:  # noqa: ANN001
    bot.api.say(_thinking("sig-1"), _call("toolu_1"), stop="tool_use")
    bot.api.say(_thinking("sig-2"), _text("Inter are top."))
    bot.api.say(_text("Milan."))

    assert _ask(bot, SONNET_QUESTION) == "Inter are top."
    assert _ask(bot, HAIKU_QUESTION) == "Milan."

    last = bot.api.requests[-1]
    assert last["model"] == bot.module._MODEL_HAIKU, "the second question was meant for the other model"
    assert all("thinking" not in _kinds(m) for m in last["messages"])
    # and it is the whole conversation: the first question, its tool round, its answer, the new question
    assert [m["role"] for m in last["messages"]] == ["user", "assistant", "user", "assistant", "user"]


def test_an_empty_text_block_beside_a_tool_call_is_not_sent_back(bot) -> None:  # noqa: ANN001
    bot.api.say(_text(""), _call("toolu_1"), stop="tool_use")
    bot.api.say(_text("Inter are top."))

    assert _ask(bot, SONNET_QUESTION) == "Inter are top."
    assert _kinds(bot.api.requests[1]["messages"][1]) == ["tool_use"]
    assert _kinds(bot.on_disk()[1]) == ["tool_use"]


def test_every_call_of_a_turn_is_answered_and_a_failed_tool_is_told_as_an_error(
    bot,  # noqa: ANN001
    caplog: pytest.LogCaptureFixture,
) -> None:
    bot.api.say(
        _call("toolu_1"),
        _call("toolu_2", "get_h2h", match="Inter vs Torino"),
        _call("toolu_3", "get_weather"),
        stop="tool_use",
    )
    bot.api.say(_text("Inter are top."))

    with caplog.at_level(logging.ERROR, logger=bot.module.log.name):
        assert _ask(bot, SONNET_QUESTION).startswith("Inter are top.")

    ok, raised, unknown = bot.api.requests[1]["messages"][2]["content"]
    assert [r["tool_use_id"] for r in (ok, raised, unknown)] == ["toolu_1", "toolu_2", "toolu_3"]
    assert "is_error" not in ok
    assert raised["is_error"] is True and "home_goals" in raised["content"]
    assert unknown["is_error"] is True and "Unknown tool: get_weather" in unknown["content"]
    # a tool that raises is our bug: an ERROR with its traceback, not a line at WARNING
    failed = [r for r in caplog.records if "get_h2h" in r.getMessage()]
    assert failed and failed[0].levelno == logging.ERROR and failed[0].exc_info
    # one status message, edited as the tools change, gone when the answer is ready
    assert len(bot.chat.sent) == 1 and "Checking" not in bot.chat.sent[0]
    assert any("Inter vs Torino" in text for text in bot.chat.edited)
    assert bot.chat.deleted == [701]


def test_a_model_still_calling_tools_after_the_last_round_is_stopped_and_the_chat_goes_on(bot) -> None:  # noqa: ANN001
    rounds = bot.module.MAX_TOOL_ROUNDS
    for i in range(rounds):
        bot.api.say(_call(f"toolu_{i}"), stop="tool_use")
    bot.api.say(_text("Milan."))

    ran_out = "I ran out of processing rounds. Try a simpler question."
    assert _ask(bot, SONNET_QUESTION) == ran_out
    assert len(bot.api.requests) == rounds and len(bot.tools_run) == rounds
    # the question is closed by what the chat was told, not left on a tool result
    assert _kinds(bot.on_disk()[-2]) == ["tool_result"]
    assert bot.on_disk()[-1] == {"role": "assistant", "content": ran_out}
    assert _ask(bot, HAIKU_QUESTION) == "Milan."


@pytest.mark.parametrize(
    ("ending", "told"),
    [
        ("the API fails", "Too many requests. Wait a minute and try again."),
        ("a bug of ours", "Something went wrong. Try again."),
        ("a reply with no text", "The model came back with an empty answer. Ask again."),
    ],
)
def test_a_question_left_unanswered_after_a_tool_round_is_closed_by_what_the_chat_was_told(
    bot,  # noqa: ANN001
    ending: str,
    told: str,
) -> None:
    """A tool round is stored when it is run. A question that then ends with no answer
    left the conversation on tool results, and the next question was sent behind them
    in one user turn."""
    bot.api.say(_call("toolu_1"), stop="tool_use")
    if ending == "the API fails":
        bot.api.fail(_status_error("RateLimitError", 429))
    elif ending == "a bug of ours":
        bot.api.fail(AttributeError("'NoneType' object has no attribute 'content'"))
    else:
        bot.api.say()
    bot.api.say(_text("Milan."))

    assert _ask(bot, SONNET_QUESTION) == told

    history = bot.on_disk()
    assert [_kinds(m) for m in history] == [[], ["tool_use"], ["tool_result"], []]
    assert history[-1] == {"role": "assistant", "content": told}
    # the next question follows an answered one
    assert _ask(bot, HAIKU_QUESTION) == "Milan."
    assert [m["role"] for m in bot.api.requests[-1]["messages"]] == ["user", "assistant", "user", "assistant", "user"]


def test_a_question_that_failed_before_any_tool_round_keeps_nothing_but_the_question(bot) -> None:  # noqa: ANN001
    bot.api.fail(_status_error("RateLimitError", 429))

    assert _ask(bot, SONNET_QUESTION).startswith("Too many requests")
    assert bot.on_disk() == [{"role": "user", "content": SONNET_QUESTION}]


# ---------------------------------------------------------------------------
# A reply with no text, a reply cut short
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("blocks", "stop", "said"),
    [
        ([], "end_turn", "The model came back with an empty answer. Ask again."),
        ([{"type": "thinking", "thinking": "Long.", "signature": "sig-9"}], "max_tokens", "length limit"),
        ([], "refusal", "The model declined to answer that one."),
        ([{"type": "text", "text": "  \n"}], "end_turn", "The model came back with an empty answer. Ask again."),
    ],
)
def test_a_reply_with_no_text_is_said_in_words_and_not_kept(
    bot,  # noqa: ANN001
    caplog: pytest.LogCaptureFixture,
    blocks: list[dict],
    stop: str,
    said: str,
) -> None:
    bot.api.say(*blocks, stop=stop)
    bot.api.say(_text("Inter are top."))

    with caplog.at_level(logging.WARNING, logger=bot.module.log.name):
        reply = _ask(bot, SONNET_QUESTION)

    assert said in reply
    assert any(stop in r.getMessage() for r in caplog.records if r.levelno == logging.WARNING)
    # no empty answer in the conversation, and the question asked next is answered
    assert bot.on_disk() == [{"role": "user", "content": SONNET_QUESTION}]
    assert _ask(bot, HAIKU_QUESTION) == "Inter are top."


def test_an_answer_cut_at_its_length_limit_says_so_and_is_kept(bot) -> None:  # noqa: ANN001
    bot.api.say(_text("Inter are top, and behind them"), stop="max_tokens")

    reply = _ask(bot, SONNET_QUESTION)

    assert reply.startswith("Inter are top, and behind them")
    assert "cut short" in reply
    assert bot.on_disk()[-1] == {"role": "assistant", "content": "Inter are top, and behind them"}


def test_a_tool_call_the_length_limit_cut_is_not_run(bot) -> None:  # noqa: ANN001
    bot.api.say(_call("toolu_1"), stop="max_tokens")

    reply = _ask(bot, SONNET_QUESTION)

    assert "length limit" in reply
    assert bot.tools_run == []
    assert bot.on_disk() == [{"role": "user", "content": SONNET_QUESTION}]


def test_every_cap_on_a_reply_is_one_the_sdk_sends_without_streaming() -> None:
    """The SDK refuses a plain (not streamed) request whose reply could take over ten
    minutes, by its cap; the bot does not stream."""
    anthropic = pytest.importorskip("anthropic")
    from scripts.pipeline import telegram_bot

    client = anthropic.Anthropic(api_key="stand-in")
    limit_of = getattr(client, "_calculate_nonstreaming_timeout", None)
    if limit_of is None:
        pytest.skip("this SDK does not say where its limit is")
    assert set(telegram_bot._MAX_TOKENS) == {telegram_bot._MODEL_SONNET, telegram_bot._MODEL_HAIKU}
    for model, cap in telegram_bot._MAX_TOKENS.items():
        limit_of(cap, None)  # raises ValueError past the limit
        assert cap >= 2048, f"{model}: a cap of {cap} cuts an ordinary answer"


# ---------------------------------------------------------------------------
# A photo
# ---------------------------------------------------------------------------

PHOTO = {"media_type": "image/jpeg", "base64": "AAAA"}


def test_a_photo_is_in_the_question_on_every_round(bot) -> None:  # noqa: ANN001
    bot.api.say(_thinking("sig-1"), _call("toolu_1"), stop="tool_use")
    bot.api.say(_call("toolu_2"), stop="tool_use")
    bot.api.say(_text("Your eleven is fine."))

    reply = bot.module._call_claude_with_image("Is this eleven right?", PHOTO, bot.conversation, "token", "chat")

    assert reply == "Your eleven is fine."
    assert len(bot.api.requests) == 3
    for request in bot.api.requests:
        question = request["messages"][0]["content"]
        assert [block["type"] for block in question] == ["image", "text"]
        assert question[0]["source"] == {"type": "base64", "media_type": "image/jpeg", "data": "AAAA"}
        assert question[1]["text"] == "Is this eleven right?"
    # the model's own first turn goes back whole on the third request too
    assert _kinds(bot.api.requests[2]["messages"][1]) == ["thinking", "tool_use"]
    # the conversation file holds the words, never the picture
    assert bot.on_disk()[0] == {"role": "user", "content": "[Photo sent] Is this eleven right?"}
    assert "AAAA" not in json.dumps(bot.on_disk())
    # the "analyzing" message the photo opened with is the one edited and deleted
    assert len(bot.chat.sent) == 1 and len(bot.chat.edited) == 2 and bot.chat.deleted == [701]


def test_a_photo_with_no_answer_says_so(bot) -> None:  # noqa: ANN001
    bot.api.say(stop="refusal")

    reply = bot.module._call_claude_with_image("What is this?", PHOTO, bot.conversation, "token", "chat")

    assert reply == "The model declined to answer that one."
    assert bot.chat.deleted == [701]


# ---------------------------------------------------------------------------
# The conversation window
# ---------------------------------------------------------------------------


def test_a_long_chat_is_never_opened_on_a_tool_result(bot) -> None:  # noqa: ANN001
    """One question with a tool round is four entries, a plain one two: after nine
    plain questions the last twenty entries begin at the tool's RESULT."""
    bot.api.say(_call("toolu_1"), stop="tool_use")
    bot.api.say(_text("Answer 0."))
    assert _ask(bot, SONNET_QUESTION) == "Answer 0."

    for i in range(1, 12):
        bot.api.say(_text(f"Answer {i}."))
        assert _ask(bot, f"Plain question number {i}, please") == f"Answer {i}."

    for request in bot.api.requests:
        first = request["messages"][0]
        assert first["role"] == "user" and isinstance(first["content"], str)
    assert len(bot.conversation.get_messages()) <= bot.module.MAX_CONVERSATION_MESSAGES


def test_a_window_with_no_typed_question_in_it_is_left_as_cut(bot) -> None:  # noqa: ANN001
    conversation = bot.conversation
    for i in range(bot.module.MAX_CONVERSATION_MESSAGES):
        conversation.add_assistant_message(f"Line {i}")
    conversation.add_assistant_message("One more")

    kept = conversation.get_messages()
    assert len(kept) == bot.module.MAX_CONVERSATION_MESSAGES
    assert kept[0]["content"] == "Line 1" and kept[-1]["content"] == "One more"


# ---------------------------------------------------------------------------
# An API that answers with an error, and a bug of ours
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("cls_name", "status", "said"),
    [
        ("NotFoundError", 404, "AI model temporarily unavailable"),
        ("RateLimitError", 429, "Too many requests"),
        ("AuthenticationError", 401, "ANTHROPIC_API_KEY"),
        ("PermissionDeniedError", 403, "ANTHROPIC_API_KEY"),
        ("APIStatusError", 529, "overloaded"),
        ("BadRequestError", 400, "Something went wrong with the AI"),
    ],
)
def test_an_api_error_is_told_by_its_class_and_the_status_message_goes(
    bot,  # noqa: ANN001
    cls_name: str,
    status: int,
    said: str,
) -> None:
    bot.api.say(_call("toolu_1"), stop="tool_use")
    bot.api.fail(_status_error(cls_name, status))

    reply = _ask(bot, SONNET_QUESTION)

    assert said in reply
    assert bot.chat.deleted == [701], "the status message of the tool round was left in the chat"


@pytest.mark.parametrize(
    ("cls_name", "status", "level"),
    [
        ("RateLimitError", 429, logging.WARNING),
        ("APIStatusError", 529, logging.WARNING),
        ("InternalServerError", 500, logging.WARNING),
        ("APIConnectionError", None, logging.WARNING),
        ("BadRequestError", 400, logging.ERROR),
        ("AuthenticationError", 401, logging.ERROR),
        ("NotFoundError", 404, logging.ERROR),
    ],
)
def test_an_api_that_did_not_answer_is_a_warning_and_a_refused_request_is_an_error(
    bot,  # noqa: ANN001
    caplog: pytest.LogCaptureFixture,
    cls_name: str,
    status: int | None,
    level: int,
) -> None:
    """Every API error was an ERROR: a rate limit or an overloaded API filled the error
    log beside the one kind that is ours to mend, a request or a key the API refuses."""
    bot.api.fail(_no_connection() if status is None else _status_error(cls_name, status))

    with caplog.at_level(logging.WARNING, logger=bot.module.log.name):
        _ask(bot, SONNET_QUESTION)

    (record,) = [r for r in caplog.records if "Claude API error" in r.getMessage()]
    assert record.levelno == level


def test_an_error_is_not_told_by_a_number_in_its_words(bot) -> None:  # noqa: ANN001
    """A refused request that quotes "429" or "404" in its message is not a rate limit."""
    bot.api.fail(_status_error("BadRequestError", 400, "messages.429: not_found 404 overloaded 529 rate_limit"))

    assert _ask(bot, SONNET_QUESTION) == "Something went wrong with the AI. Try again."


def test_a_bug_in_the_loop_is_an_error_with_its_traceback(
    bot,  # noqa: ANN001
    caplog: pytest.LogCaptureFixture,
) -> None:
    bot.api.fail(AttributeError("'NoneType' object has no attribute 'content'"))

    with caplog.at_level(logging.ERROR, logger=bot.module.log.name):
        reply = _ask(bot, SONNET_QUESTION)

    assert reply == "Something went wrong. Try again."
    record = next(r for r in caplog.records if r.levelno == logging.ERROR)
    assert record.exc_info, "a bug of ours was logged without its traceback"


# ---------------------------------------------------------------------------
# The day's budget: questions and dollars
# ---------------------------------------------------------------------------
#
# The bot's cap was a count of questions (300 a day). One question is up to
# MAX_TOOL_ROUNDS requests, each with the whole prompt in and up to 16,000 tokens out:
# a count is not a budget. Every request is priced by the model that ran it, on the
# web chat's price list, and the day has a limit in dollars beside the count.


def _request_cost(bot, model: str, usage: dict | None = None) -> float:  # noqa: ANN001
    from web.advisor import model_call_cost

    return model_call_cost(usage or bot.api.usage, model)


def test_every_request_of_a_question_is_counted_in_dollars_at_its_models_price(bot) -> None:  # noqa: ANN001
    sonnet, haiku = bot.module._MODEL_SONNET, bot.module._MODEL_HAIKU
    bot.api.say(_call("toolu_1"), stop="tool_use")
    bot.api.say(_text("Inter are top."))
    assert _ask(bot, SONNET_QUESTION) == "Inter are top."

    day = bot.usage_on_disk()
    assert day["calls"] == 1, "a question is counted once, however many requests it took"
    assert day["usd"] == pytest.approx(2 * _request_cost(bot, sonnet))
    assert _request_cost(bot, sonnet) == pytest.approx((900 * 2.0 + 60 * 10.0) / 1_000_000)

    # the other model at its own price, a cached prompt at the cache's
    cached = {"input_tokens": 40, "output_tokens": 60, "cache_read_input_tokens": 9_000}
    bot.api.usage = cached
    bot.api.say(_text("Milan."))
    assert _ask(bot, HAIKU_QUESTION) == "Milan."

    day = bot.usage_on_disk()
    assert day["calls"] == 2
    assert day["usd"] == pytest.approx(
        2 * _request_cost(bot, sonnet, {"input_tokens": 900, "output_tokens": 60}) + _request_cost(bot, haiku, cached)
    )
    assert _request_cost(bot, haiku, cached) < _request_cost(bot, sonnet, cached)


def test_a_day_past_its_dollars_is_told_so_and_asks_no_model(
    bot,  # noqa: ANN001
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from datetime import date

    spent = {"date": date.today().isoformat(), "calls": 3, "usd": bot.module._AI_DAILY_USD_DEFAULT}
    bot.module._AI_USAGE_FILE.write_text(json.dumps(spent))

    reply = _ask(bot, SONNET_QUESTION)
    assert "TG_AI_DAILY_USD" in reply and "$2.00" in reply
    # the photo's question is under the same budget
    assert "TG_AI_DAILY_USD" in bot.module._call_claude_with_image("What?", PHOTO, bot.conversation, "token", "chat")
    assert bot.api.requests == [], "a question past the budget still reached the model"
    assert bot.conversation.get_messages() == [], "a refused question was kept as history"
    assert bot.usage_on_disk() == spent, "a refused question was counted"
    assert bot.chat.sent == [], "a status message was sent for a question nobody asked the model"

    # a higher limit in the environment opens the day again
    monkeypatch.setenv("TG_AI_DAILY_USD", "5")
    bot.api.say(_text("Inter are top."))
    assert _ask(bot, SONNET_QUESTION) == "Inter are top."
    assert bot.usage_on_disk()["calls"] == 4


def test_the_bots_budget_does_not_open_when_its_file_cannot_be_written(
    bot,  # noqa: ANN001
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    def disk_full(*_args, **_kwargs):  # noqa: ANN002, ANN003, ANN202
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(bot.module, "atomic_write_json", disk_full)
    # one request of the stand-in on Sonnet costs more than this
    monkeypatch.setenv("TG_AI_DAILY_USD", str(_request_cost(bot, bot.module._MODEL_SONNET) / 2))
    bot.api.say(_text("Inter are top."))

    with caplog.at_level(logging.WARNING, logger=bot.module.log.name):
        assert _ask(bot, SONNET_QUESTION) == "Inter are top."

    assert not bot.module._AI_USAGE_FILE.exists()
    assert any("could not be written" in r.getMessage() for r in caplog.records)
    assert "TG_AI_DAILY_USD" in _ask(bot, HAIKU_QUESTION), "nothing on file read as nothing spent"
    assert len(bot.api.requests) == 1


def test_a_usage_file_that_is_not_the_bots_does_not_reopen_the_day(
    bot,  # noqa: ANN001
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from datetime import date

    monkeypatch.setenv("TG_AI_DAILY_USD", str(_request_cost(bot, bot.module._MODEL_SONNET) / 2))
    bot.api.say(_text("Inter are top."))
    assert _ask(bot, SONNET_QUESTION) == "Inter are top."

    today = date.today().isoformat()
    for not_the_bots in (
        "[1, 2, 3]",
        "{ cut off",
        json.dumps({"date": "2020-01-01", "calls": 99, "usd": 50.0}),
        json.dumps({"date": today, "calls": "three", "usd": "a lot"}),
    ):
        bot.module._AI_USAGE_FILE.write_text(not_the_bots)
        assert "TG_AI_DAILY_USD" in _ask(bot, HAIKU_QUESTION), not_the_bots
    bot.module._AI_USAGE_FILE.write_bytes(b"\xff\xfe\x00 not text")
    assert "TG_AI_DAILY_USD" in _ask(bot, HAIKU_QUESTION)
    assert len(bot.api.requests) == 1

    # and the file's own row is the day's when it is the larger (a restart, the process before)
    monkeypatch.setenv("TG_AI_DAILY_USD", "1")
    bot.module._AI_USAGE_FILE.write_text(json.dumps({"date": today, "calls": 7, "usd": 1.5}))
    assert "$1.50" in _ask(bot, HAIKU_QUESTION)


@pytest.mark.parametrize("typed", ["nan", "inf", "-inf", "two dollars"])
def test_a_dollar_limit_that_is_not_a_number_is_the_default(
    bot,  # noqa: ANN001
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    typed: str,
) -> None:
    """"nan" and "inf" parse as numbers, and a budget of either never closes."""
    monkeypatch.setenv("TG_AI_DAILY_USD", typed)

    with caplog.at_level(logging.WARNING, logger=bot.module.log.name):
        assert bot.module._ai_daily_usd() == bot.module._AI_DAILY_USD_DEFAULT

    assert any("TG_AI_DAILY_USD is not a number" in r.getMessage() for r in caplog.records)


def test_a_bug_in_the_counter_is_an_error_and_loses_no_answer(
    bot,  # noqa: ANN001
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    def broken(usage: dict, model: str) -> float:
        raise KeyError("input_tokens")

    monkeypatch.setattr(bot.module, "model_call_cost", broken)
    bot.api.say(_text("Inter are top."))

    with caplog.at_level(logging.ERROR, logger=bot.module.log.name):
        assert _ask(bot, SONNET_QUESTION) == "Inter are top."

    record = next(r for r in caplog.records if "not counted" in r.getMessage())
    assert record.levelno == logging.ERROR and record.exc_info


def test_the_stand_in_refuses_what_the_api_refuses() -> None:
    """The stand-in is only worth its refusals: each shape as it was asked of the API."""
    question = {"role": "user", "content": "Who is top?"}
    call = {"role": "assistant", "content": [_text("Let me look."), _call("toolu_1")]}
    result = {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "toolu_1", "content": "{}"}]}
    answer = {"role": "assistant", "content": "Inter."}

    assert _refusal([question, call, result, answer, question], set()) is None
    assert _refusal([question, question], set()) is None
    assert _refusal([question, call, result, question], set()) is None
    assert _refusal([question, {"role": "assistant", "content": ""}, question], set()) is None
    assert "unexpected" in (_refusal([result, answer, question], set()) or "")
    assert "without" in (_refusal([question, call, question], set()) or "")
    assert "without" in (_refusal([question, call], set()) or "")
    empty = {"role": "assistant", "content": [_text(""), _call("toolu_1")]}
    assert "non-empty" in (_refusal([question, empty, result], set()) or "")
    thought = {"role": "assistant", "content": [_thinking("sig-1"), _call("toolu_1")]}
    assert "signature" in (_refusal([question, thought, result], set()) or "")
    assert _refusal([question, thought, result], {"sig-1"}) is None


# ---------------------------------------------------------------------------
# Which model a question goes to, and a bet nobody's engine made
# ---------------------------------------------------------------------------
# 2026-12-07, "How is inter doing ?": the router's two phrase lists were matched
# as substrings and anything in neither went to the smaller model, which wrote
# that Inter "lucked into a point after conceding 2.01 xG vs their own 2.86" and
# closed on "take Under on totals" for a club whose away matches averaged 4.4
# goals, from the club's table row alone. A question is the larger model's now
# unless it is a quick lookup, and a bet put to the reader in an answer that
# read no verdict of the engine's is said to be nobody's.

THE_ANSWER_OF_2026_12_07 = (
    "<b>The story:</b> Inter are elite at home and inconsistent away. That 4-4 draw at Frosinone is a "
    "warning sign — they're not as tight defensively on the road. If you're eyeing their away matches, "
    "wait for a retreat fixture or take Under on totals."
)


@pytest.mark.parametrize(
    "question",
    [
        "How is inter doing ?",
        "how did Torino do last week",  # "no" is in Torino
        "what do you know about Genoa",  # ... and in Genoa and "know"
        "which of these two is in better shape",  # "hi" is in "which"
        "can Lautaro deliver against a low block",  # "live" is in "deliver"
        "tell me about this team's scorers",
        "is there no way Milan catch them before the break, given the table",  # a lookup word in a long question
        # the first repair (whole words in a short message, a floor of 15 characters) still sent these to the smaller one
        "How is Inter?",
        "How is Napoli?",
        "How is Inter doing in the table?",
        "How are Inter's results lately?",
        "Who will score for Inter?",
        "what are the odds Inter win?",
        "Is there no value in Inter v Torino?",
        "hi, how is Lautaro doing?",
        "Who is top?",
        "what time does milan play",
    ],
)
def test_a_question_goes_to_the_larger_model(question: str) -> None:
    from scripts.pipeline import telegram_bot

    assert telegram_bot._select_model(question) == telegram_bot._MODEL_SONNET


@pytest.mark.parametrize("small_talk", ["thanks", "yes", "Hi!", "Thank you.", "ok", "standings", "Who plays today?", "odds?"])
def test_a_message_that_is_only_a_greeting_or_a_bare_lookup_goes_to_the_smaller_model(small_talk: str) -> None:
    from scripts.pipeline import telegram_bot

    assert telegram_bot._select_model(small_talk) == telegram_bot._MODEL_HAIKU


def test_a_yes_after_a_long_answer_stays_with_the_model_that_wrote_it(bot) -> None:  # noqa: ANN001
    from scripts.pipeline import telegram_bot as tb

    bot.conversation.add_user_message("break down Inter v Torino")
    bot.conversation.add_assistant_message("x" * 501)
    assert tb._select_model("yes", bot.conversation) == tb._MODEL_SONNET
    bot.conversation.add_user_message("thanks")
    bot.conversation.add_assistant_message("Any time.")
    assert tb._select_model("yes", bot.conversation) == tb._MODEL_HAIKU


def test_a_bet_put_to_the_reader_with_no_verdict_of_the_engines_is_said_to_be_nobodys() -> None:
    from scripts.pipeline import telegram_bot as tb

    checked = tb._fact_check_response(THE_ANSWER_OF_2026_12_07, ["{}"], True, False)
    assert checked.startswith(THE_ANSWER_OF_2026_12_07) and checked.endswith(tb._NOT_THE_ENGINES_BET)
    # the same words with the engine's verdict in hand are the model reporting it
    assert tb._fact_check_response(THE_ANSWER_OF_2026_12_07, ["{}"], True, True) == THE_ANSWER_OF_2026_12_07


@pytest.mark.parametrize(
    "advice",
    [
        "Back the Over 2.5 here.",
        "I'd lean Under.",
        "Take BTTS at that price",
        "prendi l'Under 2.5",
        "go with the handicap",
        # the first cut of the pattern missed these
        "I'd back Inter to win.",
        "Take Lautaro to score.",
        "Under 2.5 is the play here.",
        "I'd go Over 2.5.",
        "The bet: Over 2.5 at 1.90.",
        "Back the draw at that price.",
    ],
)
def test_advice_is_found_in_the_words_a_tip_is_written_in(advice: str) -> None:
    from scripts.pipeline import telegram_bot as tb

    assert tb._fact_check_response(advice, ["{}"], True, False).endswith(tb._NOT_THE_ENGINES_BET)


@pytest.mark.parametrize(
    "football",
    [
        "Inter take over at the top of the table.",
        "They play over the top a lot.",
        "Thuram has 9 goals from 6.5 xG: he is over his xG by two and a half.",
        "Away they have conceded 14 in 7, two a match.",
        "They go with a back three; the handicap of a short bench shows late.",
        # ... and it read these as tips: a verb and a market anywhere in one clause
        "When they play away, over 2.5 landed in 4 of their last 5.",
        "Lautaro is back from injury and Under 2.5 has hit in 3 of 4.",
        "Inter take on Torino on Saturday, and over 2.5 came in both meetings last season.",
        "They play with a high line, and their totals are the league's highest.",
        "Conte will take over in January.",
        "Over 2.5 goals were scored in 9 of their 14 matches.",
        "They are back to winning ways and should go on to win the group.",
    ],
)
def test_football_is_not_read_as_a_tip(football: str) -> None:
    from scripts.pipeline import telegram_bot as tb

    assert tb._fact_check_response(football, ["{}"], True, False) == football


def test_the_note_reaches_the_chat_through_the_loop_by_the_tools_that_ran(bot) -> None:  # noqa: ANN001
    """End to end: the reply is checked against the tool answers the
    conversation holds."""
    bot.api.say(_call("toolu_1"), stop="tool_use")
    bot.api.say(_text("Inter are top. Take Under on totals."))
    reply = _ask(bot, SONNET_QUESTION)
    assert bot.tools_run == [("get_standings", {})]
    assert reply.startswith("Inter are top. Take Under on totals.")
    assert "not a bet of the engine's" in reply
    # what the conversation keeps is the model's own words, without the note
    assert bot.conversation.get_messages()[-1]["content"] == "Inter are top. Take Under on totals."


def _verdict_tool(bot, monkeypatch, answer: str) -> None:  # noqa: ANN001
    """A stand-in for a tool that carries the engine's verdicts, answering `answer`."""
    from scripts.pipeline import telegram_bot as tb

    monkeypatch.setitem(tb._TG_TOOL_HANDLERS, "get_value_bets", lambda args: answer)


def test_a_bet_reported_from_the_engines_slate_carries_no_note_and_neither_does_the_follow_up(bot, monkeypatch) -> None:  # noqa: ANN001
    """The verdict is in hand for the question that read it and for the one
    after ("so should I take it?" is answered from the slate already read: the
    first version looked at the tools of one turn and put the note under the
    engine's own bet)."""
    _verdict_tool(bot, monkeypatch, json.dumps({"today_bets": [{"match": "Inter vs Torino", "selection": "Over 2.5"}]}))
    bot.api.say(_call("toolu_1", name="get_value_bets"), stop="tool_use")
    bot.api.say(_text("The slip has one: take Over 2.5 in Inter v Torino."))
    assert "not a bet of the engine's" not in _ask(bot, "what should I bet today, anything on the slip?")

    bot.api.say(_text("Yes: take Over 2.5, it is the slip's bet."))
    assert "not a bet of the engine's" not in _ask(bot, "so should I take it or leave it this time?")


def test_a_verdict_tool_that_answered_with_an_error_put_nothing_in_hand(bot, monkeypatch) -> None:  # noqa: ANN001
    _verdict_tool(bot, monkeypatch, json.dumps({"error": "No prediction found for Inter vs Torino."}))
    bot.api.say(_call("toolu_1", name="get_value_bets"), stop="tool_use")
    bot.api.say(_text("Nothing on file, but I'd go Over 2.5."))
    assert "not a bet of the engine's" in _ask(bot, "what should I bet on Inter against Torino?")


def test_the_record_and_the_journals_edits_hold_no_verdict_on_a_bet_to_take() -> None:
    from scripts.pipeline import telegram_bot as tb

    assert not {"get_betting_performance", "manage_bets", "get_team_detail"} & tb._ENGINE_VERDICT_TOOLS
    assert tb._ENGINE_VERDICT_TOOLS <= set(tb._TG_TOOL_HANDLERS), "a tool named here is one the bot can call"


def test_the_telegram_rules_ask_for_no_tip_and_no_insight() -> None:
    from scripts.pipeline import telegram_bot as tb

    rules = tb._TELEGRAM_SYSTEM_ADDON
    assert "When recommending a bet" not in rules and "INSIGHT" not in rules
    assert "Rule 7" in rules, "the Telegram rules point at the prompt's rule on what a bet is"
