"""File-backed cache for raw LLM responses and usage metadata."""

import hashlib
import json
import math
from collections.abc import Mapping
from pathlib import Path

from scribr.representation import Melody

from .openai import OPENAI_REASONING_EFFORT
from .record import TranscriptionRecord, is_non_negative_int
from .table import parse_response_for_version


class ResponseCache:
    """Store successful raw responses with JSON usage sidecars.

    Keys cover provider request identity, generation settings, input
    representation, and derived-input hashes, but not local quantization, so
    one raw answer can serve both quantized and unquantized runs.
    """

    def __init__(
        self,
        cache_dir: str | Path | None,
        *,
        provider: str,
        model: str | None,
        prompt_version: str,
        max_output_tokens: int,
        qwen_base_url: str | None = None,
        reasoning_effort: str = OPENAI_REASONING_EFFORT,
        input_representation: str = "audio",
    ) -> None:
        self.cache_dir = Path(cache_dir) if cache_dir is not None else None
        self.provider = provider
        self.model = model
        self.prompt_version = prompt_version
        self.max_output_tokens = max_output_tokens
        self.qwen_base_url = qwen_base_url
        self.reasoning_effort = reasoning_effort
        self.input_representation = input_representation

    def path(
        self,
        wav: bytes | None,
        prompt: str,
        *,
        image_png: bytes | None = None,
        derived_input_sha256: Mapping[str, object] | None = None,
    ) -> Path | None:
        """Return the cache path for a request, or `None` when disabled."""
        if self.cache_dir is None:
            return None
        request = {
            "provider": self.provider,
            "model": self.model,
            "prompt_version": self.prompt_version,
            "prompt": prompt,
            "input_representation": self.input_representation,
            "audio_sha256": (
                hashlib.sha256(wav).hexdigest() if wav is not None else None
            ),
            "image_sha256": (
                hashlib.sha256(image_png).hexdigest()
                if image_png is not None
                else None
            ),
            "derived_input_sha256": dict(
                sorted((derived_input_sha256 or {}).items())
            ),
            "max_output_tokens": self.max_output_tokens,
            "temperature": 0,
        }
        if self.provider == "qwen":
            request["base_url"] = self.qwen_base_url
        elif self.provider == "openai":
            request.pop("temperature")
            request["reasoning_effort"] = self.reasoning_effort
            request["store"] = False

        digest = hashlib.sha256(
            json.dumps(request, sort_keys=True).encode()
        ).hexdigest()
        return self.cache_dir / f"{digest}.txt"

    def read(
        self,
        path: Path | None,
        duration: float,
        *,
        quantize: bool,
        time_origin: float = 0.0,
        prompt_version: str | None = None,
    ) -> tuple[Melody, str] | None:
        """Parse a usable cached answer, ignoring missing or corrupt entries."""
        if path is None or not path.is_file():
            return None

        try:
            text = path.read_text(encoding="utf-8")
            melody = parse_response_for_version(
                prompt_version or self.prompt_version,
                text,
                duration,
                quantize=quantize,
                time_origin_beats=time_origin,
            )
            return melody, text
        except (UnicodeError, ValueError):
            # Interrupted or edited cache entries must not become silence.
            return None

    @staticmethod
    def read_usage(
        path: Path, text: str, record: TranscriptionRecord
    ) -> None:
        """Restore original usage from a matching, readable JSON sidecar."""
        record.token_usage_reason = (
            "Cache hit: original provider usage is unavailable."
        )
        try:
            metadata = json.loads(path.with_suffix(".json").read_text())
            if (
                not isinstance(metadata, dict)
                or metadata.get("text_sha256")
                != hashlib.sha256(text.encode()).hexdigest()
            ):
                return

            count = metadata.get("prompt_tokens")
            if is_non_negative_int(count):
                record.prompt_tokens = count
                record.token_usage_reason = None
            elif isinstance(metadata.get("token_usage_reason"), str):
                record.token_usage_reason = metadata["token_usage_reason"]

            elapsed = metadata.get("api_elapsed_seconds")
            if (
                isinstance(elapsed, (int, float))
                and not isinstance(elapsed, bool)
                and math.isfinite(elapsed)
                and elapsed >= 0
            ):
                record.cached_api_elapsed_seconds = elapsed
        except (OSError, ValueError):
            # Legacy text caches stay useful without making another paid call.
            pass

    @staticmethod
    def write(
        path: Path | None,
        text: str,
        record: TranscriptionRecord,
        *,
        provenance: Mapping[str, object] | None = None,
    ) -> None:
        """Write a raw answer and its usage sidecar atomically when enabled."""
        if path is not None:
            path.parent.mkdir(parents=True, exist_ok=True)
            temporary = path.with_suffix(".tmp")
            temporary.write_text(text, encoding="utf-8")
            temporary.replace(path)

            metadata: dict[str, object] = {
                "text_sha256": hashlib.sha256(text.encode()).hexdigest(),
                "prompt_tokens": record.prompt_tokens,
                "token_usage_reason": record.token_usage_reason,
                "api_elapsed_seconds": record.api_elapsed_seconds,
            }
            if provenance:
                metadata["provenance"] = dict(provenance)
            sidecar = path.with_suffix(".json")
            temporary = sidecar.with_suffix(".json.tmp")
            temporary.write_text(json.dumps(metadata), encoding="utf-8")
            temporary.replace(sidecar)
