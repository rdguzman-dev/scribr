"""Offline manifest-to-report tests for the bounded LLM experiment."""

import hashlib
import json
import sys
from dataclasses import replace
from pathlib import Path
from unittest.mock import MagicMock

import httpx2
import numpy as np
import pytest

from experiments.common.materialize import Manifest, ManifestExample
from experiments.common.spec import DatasetSpec, ExperimentSpec, SynthesisSpec
from experiments.llm import evaluate as experiment
from experiments.llm import rescore
from scribr.llm import transcriber as implementation
from scribr.representation import Melody, Note, melody_to_text
from scribr.synthesis import Instrument
from scribr.wav import write_wav


def _answer(
    text: str = "A4, 0, 1",
    *,
    status: str = "completed",
    prompt_tokens: object = None,
) -> httpx2.Response:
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
    return httpx2.Response(200, json=payload)


@pytest.fixture
def provider(monkeypatch: pytest.MonkeyPatch) -> MagicMock:
    monkeypatch.delenv("LLM_MODEL", raising=False)
    client = MagicMock()
    client.post.return_value = _answer()
    monkeypatch.setattr(
        implementation.httpx2, "Client", MagicMock(return_value=client)
    )
    monkeypatch.setattr(implementation.time, "sleep", MagicMock())
    monkeypatch.setenv("OPENAI_API_KEY", "offline-key")
    monkeypatch.setenv("SCRIBR_LLM_MODEL", "offline-model")
    return client


def _manifest(directory: Path, count: int = 5) -> Manifest:
    directory.mkdir(parents=True, exist_ok=True)
    reference = Melody((Note(69, 0, 1),))
    examples = []
    for index in range(count):
        wav = write_wav(
            np.full(200, 0.25, np.float32), 100, directory / f"{index}.wav"
        )
        table = directory / f"{index}.txt"
        table.write_text(melody_to_text(reference))
        examples.append(
            ManifestExample(
                f"{index:03d}-piano",
                index,
                Instrument.PIANO,
                0,
                wav.name,
                table.name,
                hashlib.sha256(wav.read_bytes()).hexdigest(),
                hashlib.sha256(table.read_bytes()).hexdigest(),
                1,
            )
        )
    config = ExperimentSpec(
        "human_baseline",
        DatasetSpec("test", count),
        (Instrument.PIANO,),
        SynthesisSpec(sample_rate=100),
    )
    manifest = Manifest("human_baseline", None, config, tuple(examples))
    manifest.save(directory / "manifest.json")
    return manifest


def _run(
    monkeypatch: pytest.MonkeyPatch,
    source: Path,
    output: Path,
    *extra: str,
    provider: str | None = "openai",
) -> None:
    args = [
        "evaluate",
        "--manifest",
        str(source / "manifest.json"),
        "--artifacts-dir",
        str(output),
    ]
    if provider is not None:
        args.extend(("--provider", provider))
    monkeypatch.setattr(sys, "argv", args + list(extra))
    experiment.main()


def _latest_run(output: Path) -> Path:
    return max(
        output.glob("runs/*/*"),
        key=lambda path: path.stat().st_mtime_ns,
    )


def test_manifest_default_cap_shared_scores_and_provenance(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, provider: MagicMock
) -> None:
    source, output = tmp_path / "source", tmp_path / "output"
    manifest = _manifest(source)
    # The unselected example must not be opened or sent to the provider.
    (source / "4.wav").unlink()
    _run(monkeypatch, source, output)
    report = json.loads((_latest_run(output) / "report.json").read_text())
    assert report["experiment"] == "llm_openai"
    assert report["overall"]["F-measure_no_offset"] == 1
    assert report["overall"]["F-measure"] == 1
    assert report["metadata"]["num_examples"] == 4
    assert report["source"]["manifest"] == manifest.to_dict()
    assert report["llm"]["selected_ids"] == [
        example.id for example in manifest.examples[:4]
    ]
    assert report["parameters"]["model"] == "offline-model"
    assert "httpx2" in report["metadata"]["package_versions"]
    assert len(list((_latest_run(output) / "predictions").glob("*.txt"))) == 4
    assert (_latest_run(output) / "report.md").is_file()
    assert (
        "offline-key" not in (_latest_run(output) / "report.json").read_text()
    )
    # Identical audio is deliberately shared by these fixtures.
    assert (report["llm"]["api_calls"], report["llm"]["cache_hits"]) == (1, 3)
    provider.close.assert_called_once()
    monkeypatch.delenv("OPENAI_API_KEY")
    _run(monkeypatch, source, output)
    rerun = json.loads((_latest_run(output) / "report.json").read_text())
    assert (rerun["llm"]["api_calls"], rerun["llm"]["cache_hits"]) == (0, 4)
    assert provider.post.call_count == 1


def test_custom_cap_and_disabled_cache(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, provider: MagicMock
) -> None:
    source, output = tmp_path / "source", tmp_path / "output"
    _manifest(source)
    _run(
        monkeypatch,
        source,
        output,
        "--max-examples",
        "2",
        "--no-cache",
        "--unquantized",
    )
    report = json.loads((_latest_run(output) / "report.json").read_text())
    assert report["metadata"]["num_examples"] == 2
    assert report["parameters"]["quantize"] is False
    assert report["llm"]["cache_enabled"] is False
    assert provider.post.call_count == 2
    assert not (output / "responses").exists()


def test_config_is_capped_before_materialization(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, provider: MagicMock
) -> None:
    manifest = _manifest(tmp_path / "output", 2)
    full_spec = replace(manifest.config, dataset=DatasetSpec("test", None))
    config_path = tmp_path / "config.json"
    full_spec.save(config_path)
    materialize = MagicMock(return_value=manifest)
    monkeypatch.setattr(experiment, "materialize", materialize)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "evaluate",
            "--provider",
            "openai",
            "--config",
            str(config_path),
            "--max-examples",
            "2",
            "--artifacts-dir",
            str(tmp_path / "output"),
        ],
    )
    experiment.main()
    assert materialize.call_args.args[0].dataset.sample_size == 2
    assert materialize.call_args.args[0].dataset.split == "test"


def test_bad_manifest_hash_fails_before_api(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, provider: MagicMock
) -> None:
    source = tmp_path / "source"
    _manifest(source)
    (source / "0.wav").write_bytes(b"edited")
    with pytest.raises(ValueError, match="hash mismatch"):
        _run(monkeypatch, source, tmp_path / "output")
    provider.post.assert_not_called()
    assert not (tmp_path / "output" / "report.json").exists()


def test_all_invalid_answers_are_scored_and_write_complete_reports(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, provider: MagicMock
) -> None:
    source, output = tmp_path / "source", tmp_path / "output"
    _manifest(source)
    provider.post.return_value = _answer("")
    with pytest.warns(UserWarning, match="Estimated notes are empty"):
        _run(monkeypatch, source, output, "--max-attempts", "1")
    report = json.loads((_latest_run(output) / "report.json").read_text())
    records = json.loads((_latest_run(output) / "responses.json").read_text())
    assert report["metadata"]["num_examples"] == 4
    assert report["overall"]["F-measure_no_offset"] == 0
    assert report["llm"]["invalid_count"] == 4
    assert len(records["examples"]) == 4
    assert all(entry["prediction"] is None for entry in records["examples"])
    assert provider.post.call_count == 4
    provider.close.assert_called_once()


def test_default_config_matches_baseline_synthesis() -> None:
    config = ExperimentSpec.load(
        Path(experiment.__file__).parent / "config.json"
    )
    algorithmic = ExperimentSpec.load("experiments/algorithmic/config.json")
    assert config.experiment == "llm_openai"
    assert config.dataset == DatasetSpec("test", 4)
    assert config.instruments == algorithmic.instruments
    assert config.synthesis == algorithmic.synthesis


def test_default_cli_records_openai_provider_and_endpoint(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source, output = tmp_path / "source", tmp_path / "output"
    _manifest(source, 1)
    received: list[httpx2.Request] = []

    def respond(request: httpx2.Request) -> httpx2.Response:
        received.append(request)
        return httpx2.Response(
            200,
            json={
                "status": "completed",
                "output": [
                    {
                        "type": "message",
                        "content": [
                            {"type": "output_text", "text": "A4, 0, 1"}
                        ],
                    }
                ],
                "usage": {"input_tokens": 123},
            },
        )

    client = httpx2.Client(
        base_url="https://api.openai.com/v1/",
        transport=httpx2.MockTransport(respond),
    )
    monkeypatch.setenv("OPENAI_API_KEY", "offline-openai-key")
    monkeypatch.setattr(
        implementation.httpx2, "Client", MagicMock(return_value=client)
    )
    _run(
        monkeypatch,
        source,
        output,
        "--model",
        "gpt-6.3-astra",
        provider=None,
    )
    report = json.loads((_latest_run(output) / "report.json").read_text())
    assert report["experiment"] == "llm_openai"
    assert report["llm"]["provider"] == "openai"
    assert report["overall"]["F-measure_no_offset"] == 1
    records = json.loads((_latest_run(output) / "responses.json").read_text())
    request = json.loads(received[0].content)
    prompt = request["input"][0]["content"][0]["text"]
    assert received[0].url.path == "/v1/responses"
    assert records["setup"]["prompt"] == prompt
    assert "Timing check:" not in prompt
    assert records["examples"][0]["prompt_tokens"] == 123
    assert records["summary"]["new_prompt_tokens"] == 123


def test_openai_cli_saves_bounded_run_records_and_reports(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source, output = tmp_path / "source", tmp_path / "output"
    manifest = _manifest(source, 2)
    received: list[httpx2.Request] = []

    def respond(request: httpx2.Request) -> httpx2.Response:
        received.append(request)
        return httpx2.Response(
            200,
            json={
                "status": "completed",
                "output": [
                    {
                        "type": "message",
                        "content": [
                            {"type": "output_text", "text": "A4, 0, 1"}
                        ],
                    }
                ],
                "usage": {"input_tokens": 123},
            },
        )

    client = httpx2.Client(
        base_url="https://api.openai.com/v1/",
        transport=httpx2.MockTransport(respond),
    )
    monkeypatch.setenv("OPENAI_API_KEY", "offline-openai-key")
    monkeypatch.setattr(
        implementation.httpx2, "Client", MagicMock(return_value=client)
    )
    _run(
        monkeypatch,
        source,
        output,
        "--model",
        "gpt-6.3-astra",
        "--max-attempts",
        "1",
        "--max-output-tokens",
        "1234",
        "--no-cache",
        "--run-name",
        "astra",
        provider="openai",
    )

    run = output / "runs" / "v0" / "astra"
    report = json.loads((run / "report.json").read_text())
    records = json.loads((run / "responses.json").read_text())
    assert report["experiment"] == "llm_openai"
    assert report["metadata"]["num_examples"] == 2
    assert report["overall"]["F-measure_no_offset"] == 1
    assert report["llm"]["selected_ids"] == [
        example.id for example in manifest.examples
    ]
    assert report["llm"]["api_calls"] == 2
    assert report["parameters"]["max_output_tokens"] == 1234
    assert records["setup"] == report["setup"]
    assert records["setup"]["provider"] == "openai"
    assert records["setup"]["model"] == "gpt-6.3-astra"
    assert records["setup"]["prompt_version"] == "v0"
    assert records["setup"]["generation_options"] == {
        "max_output_tokens": 1234,
        "temperature": None,
        "stream": False,
        "reasoning_effort": "medium",
        "store": False,
    }
    assert [entry["id"] for entry in records["examples"]] == [
        example.id for example in manifest.examples
    ]
    for entry in records["examples"]:
        assert entry["raw_response"] == "A4, 0, 1"
        assert entry["status"] == "valid"
        assert entry["prompt_tokens"] == 123
        assert entry["elapsed_seconds"] >= 0
        assert entry["api_elapsed_seconds"] >= 0
        assert len(entry["attempts"]) == 1
    assert records["summary"]["total_elapsed_seconds"] >= 0
    assert records["summary"]["api_elapsed_seconds"] >= 0
    assert len(list((run / "predictions").glob("*.txt"))) == 2
    assert (run / "report.md").is_file()
    assert "offline-openai-key" not in (run / "report.json").read_text()
    assert "offline-openai-key" not in (run / "responses.json").read_text()
    assert len(received) == 2
    assert all(request.url.path == "/v1/responses" for request in received)
    assert all(
        json.loads(request.content)["reasoning"] == {"effort": "medium"}
        for request in received
    )


@pytest.mark.parametrize("limit", ["0", "-1"])
def test_nonpositive_limit_is_rejected(
    limit: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(sys, "argv", ["evaluate", "--max-examples", limit])
    with pytest.raises(SystemExit):
        experiment.main()


def test_invalid_and_failed_examples_continue_without_biasing_mean(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    provider: MagicMock,
    capsys: pytest.CaptureFixture[str],
) -> None:
    source, output = tmp_path / "source", tmp_path / "output"
    _manifest(source, 3)
    provider.post.side_effect = [
        _answer("bad first attempt", prompt_tokens=10),
        _answer("bad second attempt", prompt_tokens=12),
        httpx2.Response(503, json={"error": "sensitive provider body"}),
        httpx2.Response(503, json={"error": "sensitive provider body"}),
        _answer("A4, 0, 1", prompt_tokens=15),
    ]
    with pytest.warns(UserWarning, match="Estimated notes are empty"):
        _run(monkeypatch, source, output, "--no-cache", "--max-attempts", "2")
    report = json.loads((_latest_run(output) / "report.json").read_text())
    run = json.loads((_latest_run(output) / "responses.json").read_text())
    assert report["metadata"]["num_examples"] == 3
    assert report["overall"]["F-measure_no_offset"] == pytest.approx(1 / 3)
    assert report["overall"]["F-measure"] == pytest.approx(1 / 3)
    assert report["llm"]["invalid_count"] == 2
    first, second, third = run["examples"]
    assert [entry["id"] for entry in run["examples"]] == run["setup"][
        "selected_ids"
    ]
    assert [a["raw_response"] for a in first["attempts"]] == [
        "bad first attempt",
        "bad second attempt",
    ]
    assert first["raw_response"] == "bad second attempt"
    assert first["status"] == "invalid" and first["prediction"] is None
    assert first["prompt_tokens"] == 22
    assert second["status"] == "failed" and second["prediction"] is None
    assert second["raw_response"] is None
    assert second["prompt_tokens"] is None and second["token_usage_reason"]
    assert third["status"] == "valid" and third["invalid_reason"] is None
    assert third["prediction"] == {
        "notes": [{"pitch": 69, "onset": 0, "offset": 1}]
    }
    assert run["summary"]["new_prompt_tokens"] is None
    assert run["summary"]["token_usage_reason"]
    assert run["summary"]["invalid_count"] == 2
    assert len(report["parse_errors"]) == 2
    assert (
        "sensitive provider body"
        not in (_latest_run(output) / "responses.json").read_text()
    )
    assert provider.post.call_count == 5
    printed = capsys.readouterr().out
    assert "Invalid examples: 2/3" in printed
    for label in ("Primary", "Secondary", "Total time:", "Time per example:"):
        assert label in printed


def test_prompt_prints_before_first_request_and_run_records_include_cache_hits(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    provider: MagicMock,
    capsys: pytest.CaptureFixture[str],
) -> None:
    source, output = tmp_path / "source", tmp_path / "output"
    manifest = _manifest(source, 3)
    printed_before_request: list[str] = []

    def respond(
        _endpoint: str, *, json: dict[str, object]
    ) -> httpx2.Response:
        prompt = json["input"][0]["content"][0]["text"]
        before = capsys.readouterr().out
        assert prompt in before
        assert before.count("First selected example prompt:") == 1
        printed_before_request.append(before)
        assert "A4, 0, 1" not in prompt
        return _answer("A4, 0, 1", prompt_tokens=0)

    provider.post.side_effect = respond
    _run(monkeypatch, source, output)
    run = json.loads((_latest_run(output) / "responses.json").read_text())
    assert len(printed_before_request) == 1
    assert run["schema_version"] == 1
    assert run["setup"]["provider"] == "openai"
    assert run["setup"]["model"] == "offline-model"
    assert run["setup"]["generation_options"]["temperature"] is None
    assert run["setup"]["prompt_version"] == "v0"
    assert run["setup"]["selected_ids"] == [
        item.id for item in manifest.examples
    ]
    assert run["setup"]["dataset"]["split"] == "test"
    for entry in run["examples"]:
        assert entry["prompt"] == run["setup"]["prompt"]
        assert entry["prompt_length_chars"] == len(entry["prompt"])
        assert entry["raw_response"] == "A4, 0, 1"
        assert entry["prompt_tokens"] == 0
        assert entry["token_usage_reason"] is None
        assert entry["elapsed_seconds"] >= 0
    assert [entry["cache_hit"] for entry in run["examples"]] == [
        False,
        True,
        True,
    ]
    assert run["summary"]["new_prompt_tokens"] == 0
    assert run["summary"]["cache_hits"] == 2
    first_time = run["examples"][0]["api_elapsed_seconds"]
    for entry in run["examples"][1:]:
        assert entry["api_elapsed_seconds"] == 0
        assert entry["cached_api_elapsed_seconds"] == first_time
        assert entry["attempts"] == []
    provider.post.side_effect = AssertionError("cache miss")
    monkeypatch.delenv("OPENAI_API_KEY")
    _run(monkeypatch, source, output)
    reused = json.loads((_latest_run(output) / "responses.json").read_text())
    assert reused["summary"]["cache_hits"] == 3
    assert reused["summary"]["new_prompt_tokens"] == 0
    assert reused["summary"]["api_elapsed_seconds"] == 0
    assert reused["summary"]["api_seconds_per_example"] is None
    assert all(entry["prediction"] is not None for entry in reused["examples"])
    assert provider.post.call_count == 1
    assert "cache reuse" in capsys.readouterr().out


def test_valid_silence_is_not_counted_as_invalid(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    provider: MagicMock,
) -> None:
    source, output = tmp_path / "source", tmp_path / "output"
    _manifest(source, 1)
    provider.post.return_value = _answer("pitch, onset, offset")
    with pytest.warns(UserWarning, match="Estimated notes are empty"):
        _run(monkeypatch, source, output)
    run = json.loads((_latest_run(output) / "responses.json").read_text())
    assert run["summary"]["invalid_count"] == 0
    assert run["examples"][0]["prediction"] == {"notes": []}
    assert run["examples"][0]["status"] == "valid"
    assert run["examples"][0]["prompt_tokens"] is None
    assert run["examples"][0]["token_usage_reason"]


def test_prompt_selection_and_unique_runs_preserve_earlier_evidence(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, provider: MagicMock
) -> None:
    source, output = tmp_path / "source", tmp_path / "output"
    _manifest(source, 1)
    _run(monkeypatch, source, output)
    first = _latest_run(output)
    original = (first / "responses.json").read_bytes()
    _run(monkeypatch, source, output, "--prompt-version", "v2-attacks")
    second = _latest_run(output)
    assert first != second
    assert first.parent.name == "v0" and second.parent.name == "v2-attacks"
    report = json.loads((second / "report.json").read_text())
    records = json.loads((second / "responses.json").read_text())
    assert report["llm"]["prompt_version"] == "v2-attacks"
    assert report["setup"] == records["setup"]
    assert "Count every audible re-attack" in report["setup"]["prompt"]
    assert (first / "responses.json").read_bytes() == original
    assert provider.post.call_count == 2


def test_named_run_cannot_overwrite_previous_results(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, provider: MagicMock
) -> None:
    source, output = tmp_path / "source", tmp_path / "output"
    _manifest(source, 1)
    _run(monkeypatch, source, output, "--run-name", "saved")
    path = output / "runs" / "v0" / "saved" / "responses.json"
    original = path.read_bytes()
    with pytest.raises(SystemExit):
        _run(monkeypatch, source, output, "--run-name", "saved")
    assert path.read_bytes() == original
    assert provider.post.call_count == 1


def test_unknown_prompt_is_rejected_before_materialization(
    monkeypatch: pytest.MonkeyPatch, provider: MagicMock
) -> None:
    materialize = MagicMock()
    monkeypatch.setattr(experiment, "materialize", materialize)
    monkeypatch.setattr(
        sys, "argv", ["evaluate", "--prompt-version", "missing"]
    )
    with pytest.raises(SystemExit):
        experiment.main()
    materialize.assert_not_called()
    provider.post.assert_not_called()


def test_prompt_development_config_uses_seeded_validation() -> None:
    config = ExperimentSpec.load(
        Path(experiment.__file__).parent / "validation_config.json"
    )
    assert config.dataset == DatasetSpec(
        "validation", 4, seed=42, sampling="reservoir"
    )
    assert (
        config.synthesis
        == ExperimentSpec.load("experiments/llm/config.json").synthesis
    )


def test_default_evaluation_uses_a_separate_validation_input_root(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, provider: MagicMock
) -> None:
    directory = tmp_path / "artifacts" / "validation"
    manifest = _manifest(directory, 1)
    spec = replace(
        manifest.config,
        dataset=DatasetSpec("validation", 1, seed=42, sampling="reservoir"),
    )
    spec.save(tmp_path / "validation_config.json")
    manifest = replace(manifest, config=spec)
    materialize = MagicMock(return_value=manifest)
    monkeypatch.setattr(experiment, "materialize", materialize)
    monkeypatch.setattr(experiment, "_DIR", tmp_path)
    monkeypatch.setattr(
        sys, "argv", ["evaluate", "--provider", "openai"]
    )
    experiment.main()
    assert materialize.call_args.args[0].dataset == spec.dataset
    assert materialize.call_args.args[1] == directory
    report = json.loads((_latest_run(directory) / "report.json").read_text())
    assert report["setup"]["dataset"]["split"] == "validation"


def test_rescore_saved_run_uses_a_subset_without_new_requests(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, provider: MagicMock
) -> None:
    source, output = tmp_path / "source", tmp_path / "output"
    manifest = _manifest(source)
    _run(monkeypatch, source, output)
    run = _latest_run(output)
    calls = provider.post.call_count
    subset = replace(manifest, examples=manifest.examples[:3])
    subset.save(source / "subset.json")
    rescored = tmp_path / "rescored"

    json_path, markdown_path = rescore.rescore_run(
        run, subset, source, rescored
    )

    report = json.loads(json_path.read_text())
    assert report["metadata"]["num_examples"] == 3
    assert report["experiment"] == "llm_openai"
    assert report["llm"]["selected_ids"] == [
        example.id for example in subset.examples
    ]
    assert report["llm"]["valid_count"] == 3
    assert report["llm"]["invalid_count"] == 0
    assert report["source"]["rescored_from"]
    assert markdown_path.is_file()
    assert len(list((rescored / "predictions").glob("*.txt"))) == 3
    assert provider.post.call_count == calls


def test_rescore_rejects_unsupported_record_schema(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, provider: MagicMock
) -> None:
    source, output = tmp_path / "source", tmp_path / "output"
    manifest = _manifest(source)
    _run(monkeypatch, source, output)
    run = _latest_run(output)
    path = run / "responses.json"
    content = json.loads(path.read_text())
    content["schema_version"] = 2
    path.write_text(json.dumps(content))
    with pytest.raises(
        ValueError, match="unsupported responses.json schema_version"
    ):
        rescore.rescore_run(
            run, manifest, source, tmp_path / "rescored"
        )


def test_cli_records_reasoning_effort_and_derived_input_hashes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, provider: MagicMock
) -> None:
    source, output = tmp_path / "source", tmp_path / "output"
    manifest = _manifest(source, 1)
    _run(
        monkeypatch,
        source,
        output,
        "--model",
        "gpt-6.3-astra",
        "--reasoning-effort",
        "high",
        "--input-representation",
        "audio_cqt",
        "--max-output-tokens",
        "16384",
        "--run-name",
        "astra-high",
    )
    run = output / "runs" / "v0" / "astra-high"
    records = json.loads((run / "responses.json").read_text())
    report = json.loads((run / "report.json").read_text())
    setup = records["setup"]
    assert setup["reasoning_effort"] == "high"
    assert setup["max_output_tokens"] == 16384
    assert setup["input_representation"] == "audio_cqt"
    assert setup["generation_options"]["reasoning_effort"] == "high"
    assert setup["generation_options"]["max_output_tokens"] == 16384
    assert setup["parameters"]["reasoning_effort"] == "high"
    assert setup["parameters"]["input_representation"] == "audio_cqt"
    advanced = setup["derived_input_hashes"][manifest.examples[0].id]
    assert advanced["input_representation"] == "audio_cqt"
    assert len(advanced["cqt_sha256"]) == 64
    assert report["setup"] == setup
    body = provider.post.call_args.kwargs["json"]
    assert body["reasoning"] == {"effort": "high"}
    assert body["max_output_tokens"] == 16384
    types = [item["type"] for item in body["input"][0]["content"]]
    assert types == ["input_text", "input_audio", "input_image"]
