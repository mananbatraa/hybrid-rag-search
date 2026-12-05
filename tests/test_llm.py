from __future__ import annotations

import json
from typing import Any

import anthropic
import httpx2
import pytest

from hybrid_rag.generation.llm import DEFAULT_MODEL, FALLBACK_BETA, ClaudeLLM, LLMError, LLMRefusal


def _message(text: str, stop_reason: str = "end_turn", **extra: Any) -> dict[str, Any]:
    return {
        "id": "msg_1",
        "type": "message",
        "role": "assistant",
        "model": DEFAULT_MODEL,
        "content": [{"type": "thinking", "thinking": "", "signature": "sig"}, {"type": "text", "text": text}],
        "stop_reason": stop_reason,
        "stop_sequence": None,
        "usage": {"input_tokens": 12, "output_tokens": 7},
        **extra,
    }


class Recorder:
    def __init__(self, status: int = 200, body: dict[str, Any] | None = None) -> None:
        self.status = status
        self.body = body or _message("hello [1]")
        self.requests: list[httpx2.Request] = []

    def __call__(self, request: httpx2.Request) -> httpx2.Response:
        self.requests.append(request)
        return httpx2.Response(self.status, json=self.body)

    @property
    def last_json(self) -> dict[str, Any]:
        data: dict[str, Any] = json.loads(self.requests[-1].content)
        return data


def _llm(rec: Recorder, **kwargs: Any) -> ClaudeLLM:
    client = anthropic.Anthropic(
        api_key="test-key",
        max_retries=0,
        http_client=anthropic.DefaultHttpxClient(transport=httpx2.MockTransport(rec)),
    )
    return ClaudeLLM(client=client, **kwargs)


def test_complete_sends_expected_request() -> None:
    rec = Recorder()
    resp = _llm(rec).complete("sys", "question?", max_tokens=1234)
    assert resp.text == "hello [1]"
    assert resp.model == DEFAULT_MODEL and resp.input_tokens == 12 and resp.output_tokens == 7
    body = rec.last_json
    assert body["model"] == "claude-opus-5-5"
    assert body["max_tokens"] == 1234
    assert body["system"] == "sys"
    assert body["messages"] == [{"role": "user", "content": "question?"}]
    assert body["thinking"] == {"type": "adaptive"}
    assert body["output_config"] == {"effort": "medium"}
    assert body["fallbacks"] == "default"
    assert FALLBACK_BETA in rec.requests[-1].headers["anthropic-beta"]


def test_fallbacks_can_be_disabled() -> None:
    rec = Recorder()
    _llm(rec, use_fallbacks=False, effort="low").complete("s", "p")
    assert "fallbacks" not in rec.last_json
    assert rec.last_json["output_config"] == {"effort": "low"}


def test_refusal_raises() -> None:
    rec = Recorder(body=_message("", stop_reason="refusal", stop_details={"type": "refusal", "category": "cyber"}))
    with pytest.raises(LLMRefusal, match="cyber"):
        _llm(rec).complete("s", "p")


def test_api_error_wrapped() -> None:
    rec = Recorder(status=500, body={"type": "error", "error": {"type": "api_error", "message": "boom"}})
    with pytest.raises(LLMError, match="500"):
        _llm(rec).complete("s", "p")


def test_connection_error_wrapped() -> None:
    def fail(request: httpx2.Request) -> httpx2.Response:
        raise httpx2.ConnectError("no route", request=request)

    client = anthropic.Anthropic(
        api_key="k", max_retries=0, http_client=anthropic.DefaultHttpxClient(transport=httpx2.MockTransport(fail))
    )
    with pytest.raises(LLMError, match="could not reach"):
        ClaudeLLM(client=client).complete("s", "p")


def test_complete_json_uses_structured_output() -> None:
    rec = Recorder(body=_message('{"claims": [{"claim": "x", "supported": true, "supporting_sources": [1]}]}'))
    schema = {"type": "object", "properties": {"claims": {"type": "array"}}, "required": ["claims"]}
    out = _llm(rec).complete_json("s", "p", schema)
    assert out["claims"][0]["supported"] is True
    assert rec.last_json["output_config"]["format"] == {"type": "json_schema", "schema": schema}


@pytest.mark.parametrize("text", ["not json", "[1, 2]"])
def test_complete_json_rejects_bad_output(text: str) -> None:
    with pytest.raises(LLMError, match="JSON"):
        _llm(Recorder(body=_message(text))).complete_json("s", "p", {"type": "object"})
