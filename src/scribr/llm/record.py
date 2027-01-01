"""Diagnostics for one transcription without changing `Transcriber`."""

from dataclasses import dataclass, field
from typing import TypeGuard

from scribr.representation import Melody


def is_non_negative_int(value: object) -> TypeGuard[int]:
    """Return whether `value` is a non-negative integer, excluding booleans."""
    return (
        isinstance(value, int)
        and not isinstance(value, bool)
        and value >= 0
    )


@dataclass(slots=True)
class RequestRecord:
    """One API attempt, including rejected or partially received answers.

    Token counts come from the provider, never from a local estimate.
    `elapsed_seconds` excludes rate-limit waits and retry backoff.
    """

    prompt: str
    raw_response: str | None = None
    prompt_tokens: int | None = None
    token_usage_reason: str | None = "Provider did not report prompt usage."
    elapsed_seconds: float = 0.0
    invalid_reason: str | None = None
    status: str = "failed"

    def capture_usage(self, count: object) -> None:
        """Accept only a provider-reported non-negative integer count."""
        if is_non_negative_int(count):
            self.prompt_tokens = count
            self.token_usage_reason = None


@dataclass(slots=True)
class TranscriptionRecord:
    """Outcome of the latest call, available even when transcription fails.

    `elapsed_seconds` is local wall time, including waits and cache access.
    `api_elapsed_seconds` counts this call's API attempts only. On cache hits,
    token usage and `cached_api_elapsed_seconds` describe the original call;
    `attempts` stays empty because no new request was made.
    """

    prompt: str = ""
    raw_response: str | None = None
    prediction: Melody | None = None
    invalid_reason: str | None = None
    status: str = "failed"
    elapsed_seconds: float = 0.0
    api_elapsed_seconds: float = 0.0
    cache_hit: bool = False
    source: str = "api"
    prompt_tokens: int | None = None
    token_usage_reason: str | None = "No provider usage was received."
    cached_api_elapsed_seconds: float | None = None
    attempts: list[RequestRecord] = field(default_factory=list)
    input_provenance: dict[str, object] = field(default_factory=dict)

    def collect_attempts(self) -> None:
        """Aggregate usage only when every attempt reported its count."""
        self.api_elapsed_seconds = sum(
            attempt.elapsed_seconds for attempt in self.attempts
        )
        if not self.attempts:
            return

        self.raw_response = self.attempts[-1].raw_response
        missing = sum(
            attempt.prompt_tokens is None for attempt in self.attempts
        )
        if missing:
            self.prompt_tokens = None
            self.token_usage_reason = (
                f"Prompt usage missing for {missing} of "
                f"{len(self.attempts)} API attempts; see individual attempts."
            )
        else:
            self.prompt_tokens = sum(
                attempt.prompt_tokens
                for attempt in self.attempts
                if attempt.prompt_tokens is not None
            )
            self.token_usage_reason = None
