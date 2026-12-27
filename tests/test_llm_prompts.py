"""Prompt identity, configuration, and cache isolation without API calls."""

import hashlib
from dataclasses import FrozenInstanceError
from pathlib import Path
from unittest.mock import MagicMock

import httpx2
import numpy as np
import pytest

from scribr.llm import LLMConfig, LLMTranscriber
from scribr.llm.prompts import PROMPT_VERSIONS, transcription_prompt


@pytest.mark.parametrize(
    "provider,version,digest",
    [
        (
            "openai",
            "v0",
            "27a380264c5ced4cb0ea7a620c7323bba32b27a287d46bf48f36f6579474d57e",
        ),
        (
            "qwen",
            "v0",
            "57a1e46ed4bf25bffc89a8aebc4bff11357b7e9803b8b90cc5be4120fa800700",
        ),
        (
            "openai",
            "v1-control",
            "bf2d383614ece10cff5c67577b46e94804229842917c067d681e2dacbf8be6ae",
        ),
        (
            "qwen",
            "v1-control",
            "6ea318b2b3447c0c24cf3979764f044074667f7dd8a46454b517fa8076a87983",
        ),
        (
            "openai",
            "v2-attacks",
            "a77cc98fe129347de605ace3003a0f865e361c3775faab8de25a2a28d41401b4",
        ),
        (
            "qwen",
            "v2-attacks",
            "e4d0a0d5dd806de6a665d2be07779a26e32c927e3948181315c6bbe72d6cf4d0",
        ),
        (
            "openai",
            "v3-timing",
            "780e7259fd389172d747791229dc48a5b772cdec919811a4f4377fed72ac5dac",
        ),
        (
            "qwen",
            "v3-timing",
            "1e86cf9f17ae4f6d58444c6a2ae0ef3e91e40d2a677896f8a4ec6a8b2dece505",
        ),
    ],
)
def test_scored_prompts_keep_their_exact_identity(
    provider: str, version: str, digest: str
) -> None:
    # New experiments need a new ID, not an edit to a scored template.
    prompt = transcription_prompt(
        90, 12.75, version=version, provider=provider
    )
    assert hashlib.sha256(prompt.encode()).hexdigest() == digest
    assert "reference" not in prompt.lower()
    assert "C4, 0.25, 0.75" not in prompt
    assert ("Timing check:" in prompt) == (provider == "qwen")


def test_openai_uses_base_prompt_without_qwen_timing_suffix() -> None:
    for version in PROMPT_VERSIONS:
        openai = transcription_prompt(
            90, 12.75, version=version, provider="openai"
        )
        qwen = transcription_prompt(
            90, 12.75, version=version, provider="qwen"
        )
        assert "Timing check:" not in openai
        assert "Timing check:" in qwen
        assert qwen.startswith(openai)


def test_registry_and_provider_templates_are_immutable() -> None:
    with pytest.raises(TypeError):
        PROMPT_VERSIONS["new"] = PROMPT_VERSIONS["v0"]
    with pytest.raises(TypeError):
        PROMPT_VERSIONS["v0"].templates["qwen"] = "edited"
    with pytest.raises(FrozenInstanceError):
        PROMPT_VERSIONS["v0"].hypothesis = "edited"
    assert len(PROMPT_VERSIONS) >= 4
    assert all(v.change and v.hypothesis for v in PROMPT_VERSIONS.values())


@pytest.mark.parametrize("version", ["unknown", "../v0", "", None, 1])
def test_unknown_version_is_rejected_before_provider_creation(
    version: str,
) -> None:
    with pytest.raises(ValueError, match="unknown prompt version"):
        LLMConfig(prompt_version=version)


def test_versions_isolate_cached_responses_and_fix_generation_settings(
    tmp_path: Path,
) -> None:
    client = MagicMock()
    client.post.return_value = httpx2.Response(
        200,
        json={
            "status": "completed",
            "output": [
                {
                    "type": "message",
                    "content": [{"type": "output_text", "text": "A4, 0, 1"}],
                }
            ],
        },
    )
    waveform = np.full(200, 0.25, np.float32)
    keys = set()
    for version in PROMPT_VERSIONS:
        transcriber = LLMTranscriber(
            LLMConfig(
                model="offline-model",
                provider="openai",
                prompt_version=version,
                min_interval_seconds=0,
            ),
            client=client,
            cache_dir=tmp_path,
        )
        # The ID must isolate caches even if two versions rendered the same text.
        keys.add(transcriber.cache.path(b"same audio", "same text"))
        transcriber.transcribe(waveform, 100, 120)
        transcriber.transcribe(waveform, 100, 120)
        assert transcriber.cache_hits == 1
        assert transcriber.last_record.prompt == transcription_prompt(
            120, 4, version=version, provider="openai"
        )
    assert len(keys) == 4
    assert len(list(tmp_path.glob("*.txt"))) == 4
    assert client.post.call_count == 4
    requests = [call.kwargs["json"] for call in client.post.call_args_list]
    assert (
        len(
            {
                request["input"][0]["content"][0]["text"]
                for request in requests
            }
        )
        == 4
    )
    assert all(request["model"] == "offline-model" for request in requests)
    assert all("temperature" not in request for request in requests)
    assert all(
        request["reasoning"] == {"effort": "medium"}
        for request in requests
    )
    assert (
        len(
            {
                request["input"][0]["content"][1]["audio_url"]
                for request in requests
            }
        )
        == 1
    )


def test_openai_is_the_default_provider() -> None:
    assert LLMConfig().provider == "openai"
    assert transcription_prompt(120, 4) == transcription_prompt(
        120, 4, provider="openai"
    )
