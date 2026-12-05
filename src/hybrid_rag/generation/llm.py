"""LLM client protocol and the Claude implementation."""

from __future__ import annotations

import json
import logging
from collections.abc import Iterator
from dataclasses import dataclass
from typing import Any, Protocol, runtime_checkable

import anthropic

log = logging.getLogger(__name__)

DEFAULT_MODEL = "claude-opus-5-5"
FALLBACK_BETA = "server-side-fallback-2026-07-01"


class LLMError(RuntimeError):
    """The model could not produce a usable answer."""


class LLMRefusal(LLMError):
    """The model declined the request (``stop_reason == "refusal"``)."""


@dataclass(frozen=True, slots=True)
class LLMResponse:
    text: str
    model: str
    stop_reason: str | None
    input_tokens: int = 0
    output_tokens: int = 0


LLMStreamEvent = str | LLMResponse
"""A streamed text delta, or (exactly once, last) the final response."""


@runtime_checkable
class LLM(Protocol):
    def complete(self, system: str, prompt: str, max_tokens: int = 4096) -> LLMResponse: ...

    def complete_json(self, system: str, prompt: str, schema: dict[str, Any], max_tokens: int = 4096) -> dict[str, Any]:
        """Return a JSON object that validates against ``schema`` (structured outputs)."""
        ...


@runtime_checkable
class StreamingLLM(LLM, Protocol):
    def stream(self, system: str, prompt: str, max_tokens: int = 4096) -> Iterator[LLMStreamEvent]:
        """Yield text deltas as they arrive, then one :class:`LLMResponse` with the full text.

        Raises :class:`LLMRefusal` / :class:`LLMError` (possibly after some deltas, in
        which case the caller must discard the partial text).
        """
        ...


class ClaudeLLM:
    """Claude via the Anthropic SDK.

    Uses adaptive thinking with an explicit effort level and opts into server-side
    refusal fallbacks, so a safety-classifier decline is retried on a fallback model
    inside the same call instead of failing the request.
    """

    def __init__(
        self,
        client: anthropic.Anthropic | None = None,
        model: str = DEFAULT_MODEL,
        effort: str = "medium",
        use_fallbacks: bool = True,
    ) -> None:
        self.client = client or anthropic.Anthropic()
        self.model = model
        self.effort = effort
        self.use_fallbacks = use_fallbacks

    def _kwargs(self, system: str, prompt: str, max_tokens: int, output_config: dict[str, Any]) -> dict[str, Any]:
        kwargs: dict[str, Any] = {
            "model": self.model,
            "max_tokens": max_tokens,
            "system": system,
            "messages": [{"role": "user", "content": prompt}],
            "thinking": {"type": "adaptive"},
            "output_config": output_config,
        }
        if self.use_fallbacks:
            kwargs["betas"] = [FALLBACK_BETA]
            kwargs["fallbacks"] = "default"
        return kwargs

    def _create(self, system: str, prompt: str, max_tokens: int, output_config: dict[str, Any]) -> Any:
        try:
            return self.client.beta.messages.create(**self._kwargs(system, prompt, max_tokens, output_config))
        except anthropic.APIStatusError as exc:
            raise LLMError(f"Claude API error {exc.status_code}: {exc.message}") from exc
        except anthropic.APIConnectionError as exc:
            raise LLMError(f"could not reach the Claude API: {exc}") from exc

    def stream(self, system: str, prompt: str, max_tokens: int = 4096) -> Iterator[LLMStreamEvent]:
        """Stream the answer text.

        With server-side fallbacks a decline mid-stream keeps the partial text and the
        fallback model continues on the same stream, so deltas stay valid; only a
        refusal of the whole chain (final ``stop_reason == "refusal"``) is an error.
        """
        kwargs = self._kwargs(system, prompt, max_tokens, {"effort": self.effort})
        try:
            with self.client.beta.messages.stream(**kwargs) as stream:
                for text in stream.text_stream:
                    if text:
                        yield text
                message = stream.get_final_message()
        except anthropic.APIStatusError as exc:
            raise LLMError(f"Claude API error {exc.status_code}: {exc.message}") from exc
        except anthropic.APIConnectionError as exc:
            raise LLMError(f"could not reach the Claude API: {exc}") from exc
        yield LLMResponse(
            text=self._text(message),
            model=str(message.model),
            stop_reason=message.stop_reason,
            input_tokens=int(getattr(message.usage, "input_tokens", 0) or 0),
            output_tokens=int(getattr(message.usage, "output_tokens", 0) or 0),
        )

    @staticmethod
    def _text(message: Any) -> str:
        if message.stop_reason == "refusal":
            details = getattr(message, "stop_details", None)
            category = getattr(details, "category", None) if details else None
            raise LLMRefusal(f"the model declined this request (category: {category or 'unspecified'})")
        if message.stop_reason == "max_tokens":
            log.warning("response hit max_tokens and may be truncated")
        return "".join(block.text for block in message.content if block.type == "text").strip()

    def complete(self, system: str, prompt: str, max_tokens: int = 4096) -> LLMResponse:
        message = self._create(system, prompt, max_tokens, {"effort": self.effort})
        return LLMResponse(
            text=self._text(message),
            model=str(message.model),
            stop_reason=message.stop_reason,
            input_tokens=int(getattr(message.usage, "input_tokens", 0) or 0),
            output_tokens=int(getattr(message.usage, "output_tokens", 0) or 0),
        )

    def complete_json(self, system: str, prompt: str, schema: dict[str, Any], max_tokens: int = 4096) -> dict[str, Any]:
        message = self._create(
            system,
            prompt,
            max_tokens,
            {"effort": self.effort, "format": {"type": "json_schema", "schema": schema}},
        )
        text = self._text(message)
        try:
            data = json.loads(text)
        except json.JSONDecodeError as exc:
            raise LLMError(f"model returned invalid JSON: {text[:200]!r}") from exc
        if not isinstance(data, dict):
            raise LLMError("model returned JSON that is not an object")
        return data
