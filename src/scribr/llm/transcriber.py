"""Audio transcription with bounded provider requests and caching."""

import hashlib
import math
import os
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlsplit, urlunsplit

import httpx2
import numpy as np

from scribr.representation import Melody
from scribr.transcription import validate_transcription_inputs
from scribr.wav import encode_wav

from .cache import ResponseCache
from .openai import (
    OPENAI_REASONING_EFFORT,
    OPENAI_REASONING_EFFORTS,
    OpenAIAPIError,
)
from .openai import generate_note_table as generate_openai_note_table
from .prompts import (
    DEFAULT_PROMPT_VERSION,
    get_prompt_version,
    transcription_prompt,
)
from .qwen import QwenAPIError
from .qwen import generate_note_table as generate_qwen_note_table
from .record import RequestRecord, TranscriptionRecord
from .representations import (
    INPUT_REPRESENTATIONS,
    derived_input_hashes,
    render_cqt_png,
)
from .table import parse_response_for_version

# Leave room for base64 and request metadata below the inline request limit.
_MAX_WAV_BYTES = 10 * 1024 * 1024
_MAX_QWEN_WAV_BYTES = 7 * 1024 * 1024
_RETRYABLE_CODES = frozenset({408, 429, 500, 502, 503, 504})


class LLMTranscriptionError(RuntimeError):
    """A request failed or did not yield a valid, complete note table."""


@dataclass(frozen=True, slots=True)
class LLMConfig:
    """Provider settings, excluding credentials and local cache paths.

    Attributes:
        model: Audio-capable model ID, defaulting to
            `LLM_MODEL`, falling back to `SCRIBR_LLM_MODEL`.
            Required for non-silent audio.
        quantize: Round predictions to 0.25 beats; `False` keeps raw times.
        max_attempts: Total attempts per clip, including format repairs.
        timeout_seconds: Per-request timeout, not an overall run deadline.
        min_interval_seconds: Minimum interval between API request starts.
        retry_delay_seconds: Initial exponential backoff, capped at 60 s.
        max_output_tokens: Output budget; truncated responses are rejected.
        provider: `qwen` or `openai`; defaults to OpenAI.
        qwen_base_url: Regional Qwen endpoint, defaulting to `QWEN_BASE_URL`.
        trim_leading_silence: Crop leading samples below `silence_threshold`,
            then restore their duration in the returned note times.
        silence_threshold: Normalized amplitude floor for optional cropping.
            Two PCM16 steps exclude FluidSynth's low-level dither.
        prompt_version: Immutable prompt registry ID; defaults to `v0`.
        reasoning_effort: OpenAI reasoning effort; defaults to `medium`.
        input_representation: `audio`, `cqt`, or `audio_cqt`. The CQT is a
            deterministic MIDI-aligned spectrogram; non-audio inputs require
            the OpenAI provider.
    """

    model: str | None = None
    quantize: bool = True
    max_attempts: int = 3
    timeout_seconds: float = 60.0
    min_interval_seconds: float = 1.0
    retry_delay_seconds: float = 2.0
    max_output_tokens: int = 8192
    provider: str = "openai"
    qwen_base_url: str | None = None
    trim_leading_silence: bool = False
    silence_threshold: float = 2 / 32768
    prompt_version: str = DEFAULT_PROMPT_VERSION
    reasoning_effort: str = OPENAI_REASONING_EFFORT
    input_representation: str = "audio"

    def __post_init__(self) -> None:
        get_prompt_version(self.prompt_version)
        if self.provider not in ("openai", "qwen"):
            raise ValueError("provider must be openai or qwen")
        if self.reasoning_effort not in OPENAI_REASONING_EFFORTS:
            raise ValueError(
                "reasoning_effort must be one of "
                + ", ".join(OPENAI_REASONING_EFFORTS)
            )
        if self.input_representation not in INPUT_REPRESENTATIONS:
            raise ValueError(
                "input_representation must be one of "
                + ", ".join(INPUT_REPRESENTATIONS)
            )
        if self.provider != "openai" and self.input_representation != "audio":
            raise ValueError(
                "non-audio input representations require provider='openai'"
            )

        if self.provider == "qwen":
            base_url = self.qwen_base_url or os.getenv("QWEN_BASE_URL")
            if base_url is not None:
                parsed = urlsplit(base_url)
                if (
                    parsed.scheme != "https"
                    or not parsed.hostname
                    or not parsed.hostname.endswith(".aliyuncs.com")
                    or parsed.username
                    or parsed.password
                    or parsed.query
                    or parsed.fragment
                ):
                    raise ValueError(
                        "QWEN_BASE_URL must be an Alibaba HTTPS endpoint "
                        "without credentials or query parameters"
                    )

                # The console also shows a native API base; this adapter
                # uses Chat Completions on the same regional workspace.
                if parsed.path.rstrip("/") == "/api/v1":
                    parsed = parsed._replace(path="/compatible-mode/v1")
                if parsed.path.rstrip("/") != "/compatible-mode/v1":
                    raise ValueError(
                        "QWEN_BASE_URL must end with /compatible-mode/v1 "
                        "or /api/v1"
                    )

                object.__setattr__(
                    self, "qwen_base_url", urlunsplit(parsed).rstrip("/") + "/"
                )

        model = (
            self.model
            if self.model is not None
            else os.getenv("LLM_MODEL", os.getenv("SCRIBR_LLM_MODEL"))
        )
        if model is not None and (
            not isinstance(model, str) or not model.strip()
        ):
            raise ValueError("model must be a non-empty model ID")
        object.__setattr__(self, "model", model.strip() if model else None)

        if model and model.startswith("qwen") and self.provider != "qwen":
            raise ValueError("Qwen model IDs require provider='qwen'")
        if model and model.startswith("gpt-") and self.provider != "openai":
            raise ValueError("OpenAI model IDs require provider='openai'")

        if not isinstance(self.quantize, bool):
            raise ValueError("quantize must be a boolean")
        if not isinstance(self.trim_leading_silence, bool):
            raise ValueError("trim_leading_silence must be a boolean")
        if (
            not math.isfinite(self.silence_threshold)
            or not 0 <= self.silence_threshold < 1
        ):
            raise ValueError("silence_threshold must be finite and in [0, 1)")

        for name in ("max_attempts", "max_output_tokens"):
            value = getattr(self, name)
            if (
                isinstance(value, bool)
                or not isinstance(value, int)
                or value < 1
            ):
                raise ValueError(f"{name} must be a positive integer")

        for name in (
            "timeout_seconds",
            "min_interval_seconds",
            "retry_delay_seconds",
        ):
            value = getattr(self, name)
            if not math.isfinite(value) or value < 0:
                raise ValueError(f"{name} must be finite and non-negative")
        if self.timeout_seconds == 0:
            raise ValueError("timeout_seconds must be positive")


class LLMTranscriber:
    """Implement `Transcriber` using inline WAV audio and LLM note tables.

    OpenAI is the default provider and uses `OPENAI_API_KEY` with the Responses
    API. Qwen uses `QWEN_API_KEY` with `QWEN_BASE_URL`. Silence and valid cached
    responses need no credentials. Failures raise an error and leave diagnostics
    in `last_record`; the evaluation harness decides how to score them.
    """

    def __init__(
        self,
        config: LLMConfig | None = None,
        *,
        cache_dir: str | Path | None = None,
        client: httpx2.Client | None = None,
        on_prompt: Callable[[str], None] | None = None,
    ) -> None:
        """Configure transcription, optionally injecting an offline client.

        Args:
            config: Provider, timing, and request limits.
            cache_dir: Successful raw table cache; disable with `None`.
            client: Existing SDK client; ownership stays with its caller.
            on_prompt: Optional observer called with the complete base prompt
                before cache lookup or any request, including for silence.
        """
        self.config = config or LLMConfig()
        self.cache = ResponseCache(
            cache_dir,
            provider=self.config.provider,
            model=self.config.model,
            prompt_version=self.config.prompt_version,
            max_output_tokens=self.config.max_output_tokens,
            qwen_base_url=self.config.qwen_base_url,
            reasoning_effort=self.config.reasoning_effort,
            input_representation=self.config.input_representation,
        )
        self._client = client
        self._owns_client = False
        self._last_request: float | None = None
        self.api_calls = 0
        self.cache_hits = 0
        self.on_prompt = on_prompt
        self.last_record: TranscriptionRecord | None = None

    def close(self) -> None:
        """Release connections owned by this transcriber."""
        if self._client is not None and self._owns_client:
            self._client.close()
            self._client = None
            self._owns_client = False

    def transcribe(
        self, audio: np.ndarray, sample_rate: int, tempo: float
    ) -> Melody:
        """Return notes in quarter-note beats measured from the first sample.

        Args:
            audio: Mono floating-point synthesis waveform in `[-1, 1]`.
            sample_rate: Positive integer sample rate in Hz.
            tempo: Finite positive synthesis tempo in BPM.

        Returns:
            A validated, optionally quantized `Melody`.

        Raises:
            ValueError: If input audio, timing, or configuration is invalid.
            LLMTranscriptionError: If attempts fail or the API rejects input.
        """
        started = time.perf_counter()
        record = TranscriptionRecord()
        self.last_record = record
        try:
            melody = self._transcribe(audio, sample_rate, tempo, record)
        except LLMTranscriptionError as error:
            record.invalid_reason = str(error)
            raise
        else:
            record.prediction = melody
            record.status = "valid"
            return melody
        finally:
            record.elapsed_seconds = time.perf_counter() - started

    def _transcribe(
        self,
        audio: np.ndarray,
        sample_rate: int,
        tempo: float,
        record: TranscriptionRecord,
    ) -> Melody:
        (
            wav,
            image_png,
            duration,
            time_origin,
            prompt,
            silent,
            provenance,
        ) = self._prepare_request(audio, sample_rate, tempo)
        record.prompt = prompt
        record.input_provenance = provenance
        if self.on_prompt is not None:
            self.on_prompt(prompt)

        if silent:
            record.source = "silence"
            record.token_usage_reason = "Silent audio required no API request."
            return Melody()

        model = self.config.model
        if not model:
            raise ValueError(
                "set LLM_MODEL or SCRIBR_LLM_MODEL to an audio-capable "
                "model ID"
            )

        cache_path = self.cache.path(
            wav,
            prompt,
            image_png=image_png,
            derived_input_sha256=(
                provenance if image_png is not None else None
            ),
        )
        cached = self.cache.read(
            cache_path,
            duration,
            quantize=self.config.quantize,
            time_origin=time_origin,
            prompt_version=self.config.prompt_version,
        )
        if cached is not None:
            self.cache_hits += 1
            melody, text = cached
            record.cache_hit = True
            record.source = "cache"
            record.raw_response = text
            if cache_path is not None:
                self.cache.read_usage(cache_path, text, record)
            return melody

        client = self._get_client()
        provider_name = {
            "openai": "OpenAI",
            "qwen": "Qwen",
        }[self.config.provider]
        repair = ""
        audio_payload = (
            wav
            if self.config.input_representation in ("audio", "audio_cqt")
            else None
        )
        for attempt in range(self.config.max_attempts):
            self._wait_for_rate_limit()
            request = RequestRecord(prompt + repair)
            record.attempts.append(request)
            started = time.perf_counter()
            try:
                self.api_calls += 1
                text = self._request_text(
                    client,
                    model,
                    prompt + repair,
                    audio_payload,
                    request,
                    image_png=image_png,
                )

                melody = parse_response_for_version(
                    self.config.prompt_version,
                    text,
                    duration,
                    quantize=self.config.quantize,
                    time_origin_beats=time_origin,
                )
            except (OpenAIAPIError, QwenAPIError) as error:
                # Provider payloads can contain request data; omit them.
                request.invalid_reason = (
                    f"{provider_name} request failed (HTTP {error.code})"
                )
                if error.code not in _RETRYABLE_CODES:
                    raise LLMTranscriptionError(
                        f"{provider_name} rejected the request "
                        f"(HTTP {error.code}); check key and model access"
                    ) from None

                failure = f"{provider_name} request failed (HTTP {error.code})"
            except (httpx2.TransportError, TimeoutError, ConnectionError):
                failure = (
                    f"{provider_name} request timed out or lost its connection"
                )
                request.invalid_reason = failure
            except ValueError as error:
                request.status = "invalid"
                request.invalid_reason = str(error)
                failure = (
                    f"{provider_name} returned an invalid or incomplete "
                    "note table"
                )
                # Keep raw responses and references out of the repair prompt.
                repair = (
                    "\nThe previous response was invalid. Return a complete "
                    "table following every rule above."
                )
            else:
                request.status = "valid"
            finally:
                request.elapsed_seconds = time.perf_counter() - started
                record.status = request.status
                record.collect_attempts()

            if request.status == "valid":
                self.cache.write(
                    cache_path,
                    text,
                    record,
                    provenance={
                        **provenance,
                        "reasoning_effort": self.config.reasoning_effort,
                        "max_output_tokens": self.config.max_output_tokens,
                    },
                )
                return melody

            if attempt + 1 < self.config.max_attempts:
                time.sleep(
                    min(60.0, self.config.retry_delay_seconds * 2**attempt)
                )

        raise LLMTranscriptionError(
            f"{failure} after {self.config.max_attempts} attempt(s)"
        )

    def _prepare_request(
        self,
        audio: np.ndarray,
        sample_rate: int,
        tempo: float,
    ) -> tuple[
        bytes,
        bytes | None,
        float,
        float,
        str,
        bool,
        dict[str, object],
    ]:
        """Validate a clip and build its WAV payload, representation, prompt.

        Returns:
            A tuple of `wav`, `image_png`, `duration`, `time_origin`,
            `prompt`, `silent`, and input provenance.
        """
        waveform = validate_transcription_inputs(audio, sample_rate, tempo)

        silent = not np.any(waveform)
        time_origin = 0.0
        if self.config.trim_leading_silence:
            active = np.abs(waveform) > self.config.silence_threshold
            if not np.any(active):
                silent = True
            else:
                first_sample = int(np.argmax(active))
                time_origin = first_sample / sample_rate * tempo / 60
                waveform = waveform[first_sample:]

        wav = encode_wav(waveform, sample_rate)
        limit = (
            _MAX_QWEN_WAV_BYTES
            if self.config.provider == "qwen"
            else _MAX_WAV_BYTES
        )
        if len(wav) > limit:
            raise ValueError(
                "audio exceeds the provider's inline WAV limit; "
                "use shorter clips"
            )

        representation = self.config.input_representation
        image_png = None
        if representation in ("cqt", "audio_cqt") and not silent:
            image_png = render_cqt_png(waveform, sample_rate, tempo)
        provenance: dict[str, object] = derived_input_hashes(
            hashlib.sha256(wav).hexdigest(),
            representation,
            image_png=image_png,
        )

        duration = waveform.size / sample_rate * tempo / 60
        prompt = transcription_prompt(
            tempo,
            duration,
            version=self.config.prompt_version,
            provider=self.config.provider,
        )
        return (
            wav,
            image_png,
            duration,
            time_origin,
            prompt,
            silent,
            provenance,
        )

    def _request_text(
        self,
        client: httpx2.Client,
        model: str,
        prompt: str,
        wav: bytes | None,
        record: RequestRecord,
        *,
        image_png: bytes | None,
    ) -> str:
        """Run one provider attempt and return its response text."""
        if self.config.provider == "qwen":
            if wav is None:
                raise ValueError("Qwen requires audio input")
            return generate_qwen_note_table(
                client,
                model,
                prompt,
                wav,
                max_output_tokens=self.config.max_output_tokens,
                timeout_seconds=self.config.timeout_seconds,
                record=record,
            )

        return generate_openai_note_table(
            client,
            model,
            prompt,
            wav,
            max_output_tokens=self.config.max_output_tokens,
            reasoning_effort=self.config.reasoning_effort,
            image_png=image_png,
            record=record,
        )

    def _get_client(self) -> httpx2.Client:
        if self._client is None:
            if self.config.provider == "qwen":
                api_key = os.getenv("QWEN_API_KEY")
                if not api_key or not api_key.strip():
                    raise ValueError(
                        "set QWEN_API_KEY before making uncached Qwen requests"
                    )
                if not self.config.qwen_base_url:
                    raise ValueError(
                        "set QWEN_BASE_URL to your regional Alibaba API "
                        "endpoint"
                    )

                self._client = httpx2.Client(
                    base_url=self.config.qwen_base_url,
                    headers={"Authorization": f"Bearer {api_key}"},
                    timeout=self.config.timeout_seconds,
                    follow_redirects=False,
                )
            else:
                api_key = os.getenv("OPENAI_API_KEY")
                if not api_key or not api_key.strip():
                    raise ValueError(
                        "set OPENAI_API_KEY before making uncached OpenAI requests"
                    )
                self._client = httpx2.Client(
                    base_url="https://api.openai.com/v1/",
                    headers={"Authorization": f"Bearer {api_key}"},
                    timeout=self.config.timeout_seconds,
                    follow_redirects=False,
                )
            self._owns_client = True
        return self._client

    def _wait_for_rate_limit(self) -> None:
        if self._last_request is not None:
            remaining = self.config.min_interval_seconds - (
                time.monotonic() - self._last_request
            )
            if remaining > 0:
                time.sleep(remaining)
        self._last_request = time.monotonic()
