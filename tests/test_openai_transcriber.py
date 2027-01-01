"""Offline OpenAI Responses audio transport, retry, and cache checks."""

import base64
import json
from pathlib import Path
from unittest.mock import MagicMock

import httpx2
import numpy as np
import pytest

from scribr.llm import LLMConfig, LLMTranscriber, LLMTranscriptionError
from scribr.llm import transcriber as implementation
from scribr.llm.openai import OPENAI_REASONING_EFFORT
from scribr.representation import Melody, Note
from scribr.wav import encode_wav

_BASE = "https://api.openai.com/v1/"
_MODEL = "gpt-6.3-astra"
_AUDIO = np.full(200, 0.25, dtype=np.float32)


@pytest.fixture(autouse=True)
def offline(monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep provider credentials and sleep out of ordinary tests."""
    for name in (
        "OPENAI_API_KEY",
        "QWEN_API_KEY",
        "QWEN_BASE_URL",
    ):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(implementation.time, "sleep", MagicMock())


def _config(**kwargs: object) -> LLMConfig:
    options = {
        "model": _MODEL,
        "provider": "openai",
        "min_interval_seconds": 0,
        "retry_delay_seconds": 0,
        **kwargs,
    }
    return LLMConfig(**options)


def _answer(
    text: str = "A4, 1, 3",
    *,
    status: str = "completed",
    prompt_tokens: object = 42,
) -> httpx2.Response:
    return httpx2.Response(
        200,
        json={
            "status": status,
            "output": [
                {
                    "type": "reasoning",
                    "summary": [
                        {"type": "summary_text", "text": "private reasoning"}
                    ],
                },
                {
                    "type": "message",
                    "content": [{"type": "output_text", "text": text}],
                },
            ],
            "usage": {"input_tokens": prompt_tokens},
        },
    )


def test_responses_audio_protocol_and_cache(tmp_path: Path) -> None:
    received: list[httpx2.Request] = []

    def respond(request: httpx2.Request) -> httpx2.Response:
        received.append(request)
        return _answer()

    with httpx2.Client(
        base_url=_BASE, transport=httpx2.MockTransport(respond)
    ) as client:
        transcriber = LLMTranscriber(
            _config(), client=client, cache_dir=tmp_path
        )
        assert transcriber.transcribe(_AUDIO, 100, 120) == Melody(
            (Note(69, 1, 3),)
        )
        assert transcriber.transcribe(_AUDIO, 100, 120) == Melody(
            (Note(69, 1, 3),)
        )
        assert (transcriber.api_calls, transcriber.cache_hits) == (1, 1)
        assert transcriber.last_record.prompt_tokens == 42

    assert len(received) == 1
    request = received[0]
    assert request.url.path == "/v1/responses"
    body = json.loads(request.content)
    assert body["model"] == _MODEL
    assert body["reasoning"] == {"effort": OPENAI_REASONING_EFFORT}
    assert body["max_output_tokens"] == 8192
    assert body["store"] is False
    assert "temperature" not in body
    assert "stream" not in body
    prompt, audio = body["input"][0]["content"]
    assert prompt["type"] == "input_text"
    assert "120 BPM" in prompt["text"]
    assert "A4, 1, 3" not in prompt["text"]
    assert audio["type"] == "input_audio"
    encoded = audio["audio_url"]
    assert encoded.startswith("data:audio/wav;base64,")
    assert base64.b64decode(encoded.split(",", 1)[1]) == encode_wav(_AUDIO, 100)
    assert len(list(tmp_path.glob("*.txt"))) == 1
    assert "private reasoning" not in "".join(
        path.read_text() for path in tmp_path.iterdir()
    )


@pytest.mark.parametrize(
    "status,expected_calls", [(429, 2), (503, 2), (401, 1), (403, 1)]
)
def test_http_failure_handling(status: int, expected_calls: int) -> None:
    calls: list[httpx2.Request] = []

    def respond(request: httpx2.Request) -> httpx2.Response:
        calls.append(request)
        return (
            httpx2.Response(status, json={"error": "sensitive provider data"})
            if len(calls) == 1
            else _answer()
        )

    with httpx2.Client(
        base_url=_BASE, transport=httpx2.MockTransport(respond)
    ) as client:
        transcriber = LLMTranscriber(_config(max_attempts=2), client=client)
        if expected_calls == 1:
            with pytest.raises(LLMTranscriptionError) as failure:
                transcriber.transcribe(_AUDIO, 100, 120)
            assert "sensitive provider data" not in str(failure.value)
        else:
            assert len(transcriber.transcribe(_AUDIO, 100, 120)) == 1
    assert len(calls) == expected_calls


def test_incomplete_answer_retains_text_and_usage(tmp_path: Path) -> None:
    def respond(request: httpx2.Request) -> httpx2.Response:
        return _answer("A4, 1", status="incomplete", prompt_tokens=19)

    with httpx2.Client(
        base_url=_BASE, transport=httpx2.MockTransport(respond)
    ) as client:
        transcriber = LLMTranscriber(
            _config(max_attempts=1), client=client, cache_dir=tmp_path
        )
        with pytest.raises(LLMTranscriptionError):
            transcriber.transcribe(_AUDIO, 100, 120)
        record = transcriber.last_record
        assert record.raw_response == "A4, 1"
        assert record.prompt_tokens == 19
        assert record.prediction is None and record.status == "invalid"
    assert list(tmp_path.iterdir()) == []


def test_refusal_is_not_parsed_as_a_prediction() -> None:
    def respond(request: httpx2.Request) -> httpx2.Response:
        return httpx2.Response(
            200,
            json={
                "status": "completed",
                "output": [
                    {
                        "type": "message",
                        "content": [{"type": "refusal", "refusal": "A4, 1, 3"}],
                    }
                ],
            },
        )

    with httpx2.Client(
        base_url=_BASE, transport=httpx2.MockTransport(respond)
    ) as client:
        transcriber = LLMTranscriber(_config(max_attempts=1), client=client)
        with pytest.raises(LLMTranscriptionError):
            transcriber.transcribe(_AUDIO, 100, 120)
        assert transcriber.last_record.raw_response == "A4, 1, 3"
        assert transcriber.last_record.prediction is None


def test_openai_key_and_owned_client_configuration(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    constructor = MagicMock()
    monkeypatch.setattr(implementation.httpx2, "Client", constructor)
    monkeypatch.setenv("OPENAI_API_KEY", "offline-openai-key")
    transcriber = LLMTranscriber(_config())
    transcriber._get_client()
    assert constructor.call_args.kwargs["base_url"] == _BASE
    assert constructor.call_args.kwargs["headers"] == {
        "Authorization": "Bearer offline-openai-key"
    }
    assert constructor.call_args.kwargs["follow_redirects"] is False
    transcriber.close()
    constructor.return_value.close.assert_called_once()


def test_openai_key_does_not_fall_back_to_other_provider_keys(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("QWEN_API_KEY", "offline-qwen-key")
    with pytest.raises(ValueError, match="OPENAI_API_KEY"):
        LLMTranscriber(_config()).transcribe(_AUDIO, 100, 120)


def test_provider_and_model_separate_cache_entries(tmp_path: Path) -> None:
    openai = LLMTranscriber(_config(model="shared-model"), cache_dir=tmp_path)
    qwen = LLMTranscriber(
        LLMConfig(model="shared-model", provider="qwen"), cache_dir=tmp_path
    )
    other_model = LLMTranscriber(
        _config(model="other-model"), cache_dir=tmp_path
    )
    paths = {
        transcriber.cache.path(b"audio", "prompt")
        for transcriber in (openai, qwen, other_model)
    }
    assert len(paths) == 3


def test_openai_model_id_requires_openai_provider() -> None:
    with pytest.raises(ValueError, match="OpenAI model IDs"):
        LLMConfig(model=_MODEL, provider="qwen")


def test_reasoning_effort_and_spectrogram_input_are_configurable() -> None:
    received: list[httpx2.Request] = []

    def respond(request: httpx2.Request) -> httpx2.Response:
        received.append(request)
        return _answer()

    with httpx2.Client(
        base_url=_BASE, transport=httpx2.MockTransport(respond)
    ) as client:
        transcriber = LLMTranscriber(
            _config(reasoning_effort="high", input_representation="cqt"),
            client=client,
        )
        assert len(transcriber.transcribe(_AUDIO, 100, 120)) == 1
        provenance = transcriber.last_record.input_provenance
        assert provenance["input_representation"] == "cqt"
        assert len(provenance["cqt_sha256"]) == 64

    body = json.loads(received[0].content)
    assert body["reasoning"] == {"effort": "high"}
    types = [item["type"] for item in body["input"][0]["content"]]
    assert types == ["input_text", "input_image"]
    assert body["input"][0]["content"][1]["image_url"].startswith(
        "data:image/png;base64,"
    )


def test_combined_audio_and_spectrogram_sends_both_inputs() -> None:
    received: list[httpx2.Request] = []

    def respond(request: httpx2.Request) -> httpx2.Response:
        received.append(request)
        return _answer()

    with httpx2.Client(
        base_url=_BASE, transport=httpx2.MockTransport(respond)
    ) as client:
        transcriber = LLMTranscriber(
            _config(input_representation="audio_cqt"), client=client
        )
        transcriber.transcribe(_AUDIO, 100, 120)
        assert transcriber.last_record.input_provenance["cqt_sha256"]
    body = json.loads(received[0].content)
    types = [item["type"] for item in body["input"][0]["content"]]
    assert types == ["input_text", "input_audio", "input_image"]


def test_reasoning_effort_and_representation_separate_cache_keys(
    tmp_path: Path,
) -> None:
    keys = {
        LLMTranscriber(
            _config(
                reasoning_effort=effort,
                input_representation=representation,
            ),
            cache_dir=tmp_path,
        ).cache.path(b"audio", "prompt")
        for effort in ("medium", "high")
        for representation in ("audio", "cqt")
    }
    assert len(keys) == 4
