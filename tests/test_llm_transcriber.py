"""Offline tests for audio encoding, tables, retries, and caching."""

import base64
import io
import wave
from dataclasses import replace
from pathlib import Path
from unittest.mock import MagicMock

import httpx2
import numpy as np
import pytest

from scribr.llm import LLMConfig, LLMTranscriber, LLMTranscriptionError
from scribr.llm import transcriber as implementation
from scribr.llm.prompts import transcription_prompt
from scribr.llm.table import parse_response
from scribr.representation import Melody, Note
from scribr.transcription import Transcriber
from scribr.wav import encode_wav

_TABLE = "pitch, onset, offset\nC4, 0.25, 0.75\nC4, 1, 1.5\n"
_AUDIO = np.full(200, 0.25, dtype=np.float32)


@pytest.fixture(autouse=True)
def offline(monkeypatch: pytest.MonkeyPatch) -> MagicMock:
    """Prevent any test from creating a real provider client or sleeping."""
    constructor = MagicMock()
    monkeypatch.setattr(implementation.httpx2, "Client", constructor)
    monkeypatch.setattr(implementation.time, "sleep", MagicMock())
    monkeypatch.delenv("SCRIBR_LLM_MODEL", raising=False)
    monkeypatch.delenv("LLM_MODEL", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("QWEN_API_KEY", raising=False)
    monkeypatch.delenv("QWEN_BASE_URL", raising=False)
    return constructor


def _payload(
    text: str = _TABLE,
    *,
    status: str = "completed",
    prompt_tokens: object = None,
) -> dict[str, object]:
    payload: dict[str, object] = {
        "status": status,
        "output": [
            {
                "type": "message",
                "content": [{"type": "output_text", "text": text}],
            }
        ],
    }
    if prompt_tokens is not None:
        payload["usage"] = {"input_tokens": prompt_tokens}
    return payload


def _answer(
    text: str = _TABLE,
    *,
    status: str = "completed",
    prompt_tokens: object = None,
) -> httpx2.Response:
    return httpx2.Response(
        200,
        json=_payload(
            text, status=status, prompt_tokens=prompt_tokens
        ),
    )


def _client() -> MagicMock:
    client = MagicMock()
    client.post.return_value = _answer()
    return client


def _config(**kwargs: object) -> LLMConfig:
    return replace(
        LLMConfig(
            model="test-audio-model",
            provider="openai",
            min_interval_seconds=0,
        ),
        **kwargs,
    )


def test_protocol_and_inline_audio_without_files(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    client = _client()
    transcriber: Transcriber = LLMTranscriber(_config(), client=client)
    assert transcriber.transcribe(_AUDIO, 100, 120) == Melody(
        (
            Note(60, 0.25, 0.75),
            Note(60, 1, 1.5),
        )
    )
    body = client.post.call_args.kwargs["json"]
    assert body["model"] == "test-audio-model"
    prompt, audio = body["input"][0]["content"]
    assert "120 BPM" in prompt["text"] and "4 beats" in prompt["text"]
    assert "C4, 0.25, 0.75" not in prompt["text"]
    assert audio["audio_url"].startswith("data:audio/wav;base64,")
    wav = base64.b64decode(audio["audio_url"].split(",", 1)[1])
    with wave.open(io.BytesIO(wav), "rb") as file:
        assert (
            file.getframerate(),
            file.getnchannels(),
            file.getsampwidth(),
        ) == (100, 1, 2)
        assert (
            np.frombuffer(file.readframes(200), "<i2").tolist() == [8192] * 200
        )
    assert list(tmp_path.iterdir()) == []


def test_prompt_preserves_beats_rests_and_no_reference() -> None:
    prompt = transcription_prompt(90, 12.75)
    assert "seconds * 90 / 60" in prompt
    assert "12.75" in prompt
    assert "FIRST AUDIO SAMPLE" in prompt
    assert "release tails" in prompt
    assert "reference" not in prompt.lower()


@pytest.mark.parametrize(
    "table", [_TABLE, "```csv\n" + _TABLE + "```", "c4, .25, .75\nC4, 1, 1.5"]
)
def test_table_uses_shared_pitch_names_and_keeps_repeated_notes(
    table: str,
) -> None:
    assert parse_response(table, 4).notes == (
        Note(60, 0.25, 0.75),
        Note(60, 1, 1.5),
    )
    assert parse_response("Bb3, 0, 1", 4).notes == (Note(58, 0, 1),)


def test_quantized_and_unquantized_keep_timing_origin() -> None:
    table = "C4, 0.38, 0.88\nD4, 1.01, 1.12\nE4, 1.5, 1.99"
    assert parse_response(table, 2).notes == (
        Note(60, 0.5, 1),
        Note(64, 1.5, 2),
    )
    assert parse_response(table, 2, quantize=False).notes == (
        Note(60, 0.38, 0.88),
        Note(62, 1.01, 1.12),
        Note(64, 1.5, 1.99),
    )
    assert parse_response("C4, 0.125, 0.9", 0.9).notes == (
        Note(60, 0.25, 0.75),
    )


@pytest.mark.parametrize(
    "table",
    [
        "",
        "  ",
        "```csv\nC4, 0, 1",
        "```csv\n```",
        "Here are your notes\nC4, 0, 1",
        '{"notes": []}',
        "60, 0, 1",
        "C4, 0",
        "C4, 0, 1, 2",
        "C4, nan, 1",
        "C4, 0, inf",
        "C4, -1, 1",
        "C4, 1, 1",
        "C4, 1, 0",
        "C4, 0, 4.01",
        "C4, 1, 2\nD4, 0, 1",
        "C4, 0, 2\nD4, 1, 3",
        "C0, 0, 1",
        "C9, 0, 1",
    ],
)
def test_invalid_tables_are_rejected(table: str) -> None:
    with pytest.raises(ValueError):
        parse_response(table, 4)


def test_silence_header_is_distinct_from_empty_response() -> None:
    assert parse_response("pitch, onset, offset", 4) == Melody()
    with pytest.raises(ValueError, match="empty"):
        parse_response("", 4)


@pytest.mark.parametrize(
    "audio", [np.zeros(0, np.float32), np.zeros(200, np.float32)]
)
def test_silent_audio_needs_no_model_key_or_client(
    audio: np.ndarray, offline: MagicMock
) -> None:
    assert LLMTranscriber().transcribe(audio, 100, 120) == Melody()
    offline.assert_not_called()


@pytest.mark.parametrize(
    "audio,rate,tempo",
    [
        (np.zeros((2, 10), np.float32), 100, 120),
        (np.zeros(10, np.int16), 100, 120),
        (np.zeros(10, np.complex64), 100, 120),
        (np.array([np.nan], np.float32), 100, 120),
        (np.array([np.inf], np.float32), 100, 120),
        (np.array([1.01], np.float32), 100, 120),
        (_AUDIO, 0, 120),
        (_AUDIO, -1, 120),
        (_AUDIO, 1.5, 120),
        (_AUDIO, True, 120),
        (_AUDIO, 100, 0),
        (_AUDIO, 100, -120),
        (_AUDIO, 100, True),
        (_AUDIO, 100, float("nan")),
        (_AUDIO, 100, float("inf")),
    ],
)
def test_invalid_audio_never_calls_provider(
    audio: np.ndarray, rate: int, tempo: float
) -> None:
    client = _client()
    with pytest.raises(ValueError):
        LLMTranscriber(_config(), client=client).transcribe(audio, rate, tempo)
    client.post.assert_not_called()


def test_inline_size_guard(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(implementation, "_MAX_WAV_BYTES", 50)
    with pytest.raises(ValueError, match="inline"):
        LLMTranscriber(_config(), client=_client()).transcribe(
            _AUDIO, 100, 120
        )


def test_model_and_key_are_required_for_live_requests() -> None:
    with pytest.raises(ValueError, match="SCRIBR_LLM_MODEL"):
        LLMTranscriber().transcribe(_AUDIO, 100, 120)
    with pytest.raises(ValueError, match="OPENAI_API_KEY"):
        LLMTranscriber(_config()).transcribe(_AUDIO, 100, 120)


def test_env_config_and_owned_client_close(
    monkeypatch: pytest.MonkeyPatch, offline: MagicMock
) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "offline-test-key")
    monkeypatch.setenv("SCRIBR_LLM_MODEL", "env-model")
    offline.return_value = _client()
    transcriber = LLMTranscriber(LLMConfig(provider="openai"))
    assert transcriber.config.model == "env-model"
    transcriber.transcribe(_AUDIO, 100, 120)
    options = offline.call_args.kwargs
    assert options["base_url"] == "https://api.openai.com/v1/"
    assert options["headers"] == {"Authorization": "Bearer offline-test-key"}
    assert options["timeout"] == 60.0
    assert options["follow_redirects"] is False
    transcriber.close()
    offline.return_value.close.assert_called_once()
    transcriber.close()


@pytest.mark.parametrize(
    "kwargs",
    [
        {"model": " "},
        {"max_attempts": 0},
        {"max_attempts": True},
        {"max_output_tokens": 0},
        {"timeout_seconds": 0},
        {"timeout_seconds": float("inf")},
        {"min_interval_seconds": -1},
        {"retry_delay_seconds": -1},
        {"quantize": "false"},
        {"reasoning_effort": "extreme"},
        {"input_representation": "mel"},
    ],
)
def test_invalid_configuration(kwargs: dict[str, object]) -> None:
    with pytest.raises(ValueError):
        _config(**kwargs)


def test_llm_model_takes_precedence_over_scribr_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("LLM_MODEL", "new-model")
    monkeypatch.setenv("SCRIBR_LLM_MODEL", "old-model")
    assert LLMConfig(provider="openai").model == "new-model"
    assert (
        LLMConfig(model="explicit-model", provider="openai").model
        == "explicit-model"
    )


def test_malformed_then_corrected_table_uses_one_retry_budget() -> None:
    client = _client()
    client.post.side_effect = [_answer("bad"), _answer()]
    transcriber = LLMTranscriber(_config(), client=client)
    assert len(transcriber.transcribe(_AUDIO, 100, 120)) == 2
    assert transcriber.api_calls == 2
    second_body = client.post.call_args_list[1].kwargs["json"]
    second_prompt = second_body["input"][0]["content"][0]["text"]
    assert "previous response was invalid" in second_prompt


@pytest.mark.parametrize(
    "failure",
    [
        httpx2.ReadTimeout("offline timeout"),
        httpx2.ConnectError("offline connection"),
    ],
)
def test_transport_failure_then_success(
    failure: httpx2.TransportError,
) -> None:
    client = _client()
    client.post.side_effect = [failure, _answer()]
    transcriber = LLMTranscriber(_config(), client=client)
    assert len(transcriber.transcribe(_AUDIO, 100, 120)) == 2
    assert transcriber.api_calls == 2


@pytest.mark.parametrize("code", [408, 429, 500, 502, 503, 504])
def test_transient_http_failure_then_success(code: int) -> None:
    client = _client()
    client.post.side_effect = [
        httpx2.Response(code, json={"error": "offline"}),
        _answer(),
    ]
    transcriber = LLMTranscriber(_config(), client=client)
    assert len(transcriber.transcribe(_AUDIO, 100, 120)) == 2
    assert transcriber.api_calls == 2
    implementation.time.sleep.assert_called_once_with(2.0)


@pytest.mark.parametrize("code", [400, 401, 403, 404])
def test_permanent_failure_does_not_retry_or_expose_payload(code: int) -> None:
    client = _client()
    client.post.return_value = httpx2.Response(
        code, json={"message": "secret-payload"}
    )
    with pytest.raises(LLMTranscriptionError, match=f"HTTP {code}") as failure:
        LLMTranscriber(_config(), client=client).transcribe(_AUDIO, 100, 120)
    assert "secret-payload" not in str(failure.value)
    assert client.post.call_count == 1


@pytest.mark.parametrize(
    "payload",
    [
        _payload(""),
        _payload(_TABLE, status="incomplete"),
        {
            "status": "completed",
            "output": [
                {
                    "type": "message",
                    "content": [{"type": "refusal", "refusal": _TABLE}],
                }
            ],
        },
        {},
        _payload("not a table"),
    ],
)
def test_failed_responses_never_score_as_silence(
    payload: dict[str, object], tmp_path: Path
) -> None:
    client = _client()
    client.post.return_value = httpx2.Response(200, json=payload)
    transcriber = LLMTranscriber(
        _config(max_attempts=2), client=client, cache_dir=tmp_path
    )
    with pytest.raises(LLMTranscriptionError, match="2 attempt"):
        transcriber.transcribe(_AUDIO, 100, 120)
    assert transcriber.api_calls == 2
    assert not list(tmp_path.iterdir())


def test_rate_limit_between_request_starts(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        implementation.time, "monotonic", MagicMock(side_effect=[10, 10.5, 12])
    )
    transcriber = LLMTranscriber(
        _config(min_interval_seconds=2), client=_client()
    )
    transcriber.transcribe(_AUDIO, 100, 120)
    transcriber.transcribe(_AUDIO, 100, 120)
    implementation.time.sleep.assert_called_once_with(1.5)


def test_cache_replays_without_key_and_reuses_raw_unquantized_table(
    tmp_path: Path, offline: MagicMock
) -> None:
    client = _client()
    client.post.return_value = _answer("C4, .38, .88")
    first = LLMTranscriber(_config(), client=client, cache_dir=tmp_path)
    assert first.transcribe(_AUDIO, 100, 120).notes == (Note(60, 0.5, 1),)
    first.close()
    client.close.assert_not_called()
    second = LLMTranscriber(_config(quantize=False), cache_dir=tmp_path)
    assert second.transcribe(_AUDIO, 100, 120).notes == (Note(60, 0.38, 0.88),)
    assert (second.api_calls, second.cache_hits) == (0, 1)
    offline.assert_not_called()
    assert len(list(tmp_path.glob("*.txt"))) == 1
    assert all(
        "offline-test-key" not in p.read_text() for p in tmp_path.glob("*.txt")
    )


def test_model_audio_tempo_and_output_budget_separate_cache_entries(
    tmp_path: Path,
) -> None:
    client = _client()
    for config, audio, tempo in [
        (_config(), _AUDIO, 120),
        (_config(model="other-model"), _AUDIO, 120),
        (_config(), _AUDIO * 0.5, 120),
        (_config(), _AUDIO, 90),
        (_config(max_output_tokens=1024), _AUDIO, 120),
    ]:
        LLMTranscriber(config, client=client, cache_dir=tmp_path).transcribe(
            audio, 100, tempo
        )
    assert client.post.call_count == 5
    assert len(list(tmp_path.glob("*.txt"))) == 5


def test_corrupted_cache_is_replaced_after_valid_response(
    tmp_path: Path,
) -> None:
    transcriber = LLMTranscriber(
        _config(), client=_client(), cache_dir=tmp_path
    )
    transcriber.transcribe(_AUDIO, 100, 120)
    (path,) = tmp_path.glob("*.txt")
    path.write_text("C4, nan, 1")
    assert len(transcriber.transcribe(_AUDIO, 100, 120)) == 2
    assert transcriber.api_calls == 2
    assert path.read_text() == _TABLE


def test_attempt_records_keep_rejected_text_usage_and_repair_prompt() -> None:
    client = _client()
    client.post.side_effect = [
        _answer("invalid table", prompt_tokens=11),
        _answer(prompt_tokens=17),
    ]
    transcriber = LLMTranscriber(_config(), client=client)
    melody = transcriber.transcribe(_AUDIO, 100, 120)
    record = transcriber.last_record
    assert record.prediction == melody
    assert record.status == "valid"
    assert record.invalid_reason is None
    assert record.raw_response == _TABLE
    assert record.prompt_tokens == 28
    assert record.token_usage_reason is None
    first, second = record.attempts
    assert first.raw_response == "invalid table"
    assert first.status == "invalid"
    assert first.invalid_reason
    second_prompt = client.post.call_args_list[1].kwargs["json"]["input"][0][
        "content"
    ][0]["text"]
    assert second.prompt == second_prompt
    assert "previous response was invalid" in second.prompt
    assert (
        record.api_elapsed_seconds
        == first.elapsed_seconds + second.elapsed_seconds
    )


def test_partial_usage_is_not_estimated_after_retry() -> None:
    client = _client()
    client.post.side_effect = [
        _answer("invalid table"),
        _answer(prompt_tokens=17),
    ]
    transcriber = LLMTranscriber(_config(), client=client)
    transcriber.transcribe(_AUDIO, 100, 120)
    record = transcriber.last_record
    assert record.prompt_tokens is None
    assert "1 of 2" in record.token_usage_reason
    assert record.attempts[1].prompt_tokens == 17


@pytest.mark.parametrize("tokens", [0, 29, None])
def test_cached_usage_is_historical_and_does_not_call_provider(
    tmp_path: Path, offline: MagicMock, tokens: int | None
) -> None:
    client = _client()
    client.post.return_value = _answer(prompt_tokens=tokens)
    transcriber = LLMTranscriber(_config(), client=client, cache_dir=tmp_path)
    melody = transcriber.transcribe(_AUDIO, 100, 120)
    original_time = transcriber.last_record.api_elapsed_seconds
    cached = LLMTranscriber(_config(), cache_dir=tmp_path)
    assert cached.transcribe(_AUDIO, 100, 120) == melody
    record = cached.last_record
    assert record.cache_hit
    assert record.source == "cache"
    assert record.attempts == []
    assert record.api_elapsed_seconds == 0
    assert record.cached_api_elapsed_seconds == original_time
    assert record.raw_response == _TABLE
    assert record.prompt_tokens == tokens
    assert (record.token_usage_reason is None) == (tokens is not None)
    offline.assert_not_called()


@pytest.mark.parametrize(
    "sidecar", [None, "invalid JSON", '{"prompt_tokens": 999}']
)
def test_legacy_or_corrupt_cache_metadata_never_triggers_request(
    tmp_path: Path, offline: MagicMock, sidecar: str | None
) -> None:
    transcriber = LLMTranscriber(_config(), cache_dir=tmp_path)
    prompt = transcription_prompt(120, 4, provider="openai")
    path = transcriber.cache.path(encode_wav(_AUDIO, 100), prompt)
    path.write_text(_TABLE)
    if sidecar is not None:
        path.with_suffix(".json").write_text(sidecar)
    assert len(transcriber.transcribe(_AUDIO, 100, 120)) == 2
    record = transcriber.last_record
    assert record.cache_hit and record.prompt_tokens is None
    assert "unavailable" in record.token_usage_reason
    assert record.cached_api_elapsed_seconds is None
    assert transcriber.api_calls == 0
    offline.assert_not_called()


def test_blocked_answer_retains_text_and_usage_without_caching(
    tmp_path: Path,
) -> None:
    client = _client()
    client.post.return_value = _answer(
        "C4, 0", status="incomplete", prompt_tokens=7
    )
    transcriber = LLMTranscriber(
        _config(max_attempts=1), client=client, cache_dir=tmp_path
    )
    with pytest.raises(LLMTranscriptionError):
        transcriber.transcribe(_AUDIO, 100, 120)
    record = transcriber.last_record
    assert record.status == "invalid"
    assert record.prediction is None
    assert record.invalid_reason
    assert record.raw_response == "C4, 0"
    assert record.prompt_tokens == 7
    assert list(tmp_path.iterdir()) == []


def test_request_failure_record_excludes_provider_error_payload() -> None:
    client = _client()
    client.post.return_value = httpx2.Response(
        403, json={"message": "sensitive-request-data"}
    )
    transcriber = LLMTranscriber(_config(), client=client)
    with pytest.raises(LLMTranscriptionError):
        transcriber.transcribe(_AUDIO, 100, 120)
    record = transcriber.last_record
    assert record.status == "failed"
    assert record.prediction is None and record.raw_response is None
    assert record.prompt_tokens is None and record.token_usage_reason
    assert len(record.attempts) == 1
    assert "HTTP 403" in record.invalid_reason
    assert "sensitive-request-data" not in repr(record)


def test_prompt_observer_runs_before_provider_and_on_cache_hits(
    tmp_path: Path,
) -> None:
    observed: list[str] = []
    client = _client()

    def respond(
        _endpoint: str, *, json: dict[str, object]
    ) -> httpx2.Response:
        prompt = json["input"][0]["content"][0]["text"]
        assert observed == [prompt]
        return _answer()

    client.post.side_effect = respond
    transcriber = LLMTranscriber(
        _config(), client=client, cache_dir=tmp_path, on_prompt=observed.append
    )
    transcriber.transcribe(_AUDIO, 100, 120)
    transcriber.transcribe(_AUDIO, 100, 120)
    assert len(observed) == 2 and observed[0] == observed[1]
    assert client.post.call_count == 1


def test_silence_has_valid_record_without_fabricated_usage() -> None:
    transcriber = LLMTranscriber()
    transcriber.transcribe(np.zeros(100, np.float32), 100, 120)
    record = transcriber.last_record
    assert record.status == "valid" and record.source == "silence"
    assert record.prediction == Melody()
    assert record.raw_response is None
    assert record.prompt_tokens is None and record.token_usage_reason
    assert record.attempts == []


def test_non_audio_representation_requires_openai() -> None:
    with pytest.raises(ValueError, match="non-audio input"):
        LLMConfig(
            model="qwen3.8-omni-flash",
            provider="qwen",
            input_representation="cqt",
        )


def test_cqt_and_combined_inputs_are_cache_isolated(tmp_path: Path) -> None:
    for representation in ("audio", "cqt", "audio_cqt"):
        transcriber = LLMTranscriber(
            _config(input_representation=representation),
            client=_client(),
            cache_dir=tmp_path,
        )
        transcriber.transcribe(_AUDIO, 100, 120)
        provenance = transcriber.last_record.input_provenance
        assert provenance["input_representation"] == representation
        if representation != "audio":
            assert len(provenance["cqt_sha256"]) == 64
        else:
            assert "cqt_sha256" not in provenance
    assert len(list(tmp_path.glob("*.txt"))) == 3
