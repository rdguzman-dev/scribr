"""Compare saved run records and canonical predictions entirely offline."""

import hashlib
import json
import sys
from dataclasses import asdict
from os.path import relpath
from pathlib import Path

import pytest

from experiments.common.json import write_json
from experiments.common.materialize import Manifest, ManifestExample
from experiments.common.predictions import TextPredictions
from experiments.common.report import write_report
from experiments.common.scoring import evaluate_predictions
from experiments.common.spec import DatasetSpec, ExperimentSpec, SynthesisSpec
from experiments.llm import compare
from experiments.llm.records import RunRecords
from scribr.llm.record import RequestRecord, TranscriptionRecord
from scribr.representation import Melody, Note, melody_to_text
from scribr.synthesis import Instrument

pytestmark = pytest.mark.filterwarnings("ignore:Estimated notes are empty")


def _saved_run(
    directory: Path,
    inputs: Path,
    version: str,
    predictions: tuple[Melody | None, Melody | None],
    *,
    model: str = "offline-model",
    statuses: tuple[str, str] | None = None,
    cached: bool = False,
) -> Path:
    inputs.mkdir(parents=True, exist_ok=True)
    references = (Melody((Note(69, 0, 1),)), Melody((Note(60, 0, 1),)))
    examples = []
    for index, melody in enumerate(references):
        path = inputs / f"{index}.txt"
        path.write_text(melody_to_text(melody))
        examples.append(
            ManifestExample(
                f"{index:03d}-piano",
                index,
                Instrument.PIANO,
                0,
                f"{index}.wav",
                path.name,
                hashlib.sha256(f"audio-{index}".encode()).hexdigest(),
                hashlib.sha256(path.read_bytes()).hexdigest(),
                len(melody),
            )
        )
    spec = ExperimentSpec(
        "llm_validation",
        DatasetSpec("validation", 2, seed=42),
        (Instrument.PIANO,),
        SynthesisSpec(),
    )
    manifest = Manifest("llm_validation", None, spec, tuple(examples))
    setup = {
        "provider": "openai",
        "model": model,
        "generation_options": {"temperature": 0},
        "prompt_version": version,
        "selected_ids": [example.id for example in examples],
        "dataset": asdict(spec.dataset),
    }
    records = RunRecords(directory / "responses.json", setup)
    records.on_prompt(f"Offline fixture prompt: {version}")
    estimates = {}
    errors = {}
    for index, prediction in enumerate(predictions):
        status = (
            statuses[index]
            if statuses
            else ("valid" if prediction is not None else "invalid")
        )
        error = (
            None if status == "valid" else "offline invalid or failed example"
        )
        text = (
            melody_to_text(prediction)
            if prediction is not None
            else "bad table"
        )
        record = TranscriptionRecord(
            prompt=records.data["setup"]["prompt"],
            raw_response=text,
            prediction=prediction,
            status=status,
            invalid_reason=error,
            elapsed_seconds=1,
            api_elapsed_seconds=0 if cached else 0.5,
            cache_hit=cached,
            source="cache" if cached else "api",
            prompt_tokens=2,
            token_usage_reason=None,
            attempts=[]
            if cached
            else [
                RequestRecord(
                    prompt=records.data["setup"]["prompt"],
                    raw_response=text,
                    prompt_tokens=2,
                    token_usage_reason=None,
                    elapsed_seconds=0.5,
                    status=status,
                    invalid_reason=error,
                )
            ],
        )
        example_id = examples[index].id
        records.add(example_id, "piano", record)
        estimates[example_id] = (
            prediction if prediction is not None else Melody()
        )
        if error:
            errors[example_id] = error
    evaluation = evaluate_predictions(
        (
            (example.id, reference, estimates[example.id], "piano")
            for example, reference in zip(examples, references)
        ),
        tempo=120,
    )
    write_report(
        manifest,
        evaluation,
        TextPredictions(estimates, (), errors),
        directory,
        extra={
            "setup": records.data["setup"],
            "parameters": {
                "model": model,
                "prompt_version": version,
                "quantize": True,
            },
            "source": {
                "manifest": manifest.to_dict(),
                "artifacts_dir": relpath(inputs, directory),
            },
        },
    )
    return directory


def test_comparison_deltas_fixed_broken_and_off_diagonal_confusion(
    tmp_path: Path,
) -> None:
    first = _saved_run(
        tmp_path / "v0",
        tmp_path / "inputs",
        "v0",
        (
            Melody((Note(70, 0, 1),)),
            Melody((Note(60, 0, 1),)),
        ),
    )
    second = _saved_run(
        tmp_path / "v2",
        tmp_path / "inputs",
        "v2-attacks",
        (
            Melody((Note(69, 0, 1),)),
            None,
        ),
    )
    data = compare.compare_runs(first, second)
    assert data["metric_delta"]["F-measure_no_offset"] == 0
    assert data["fixed_ids"] == ["000-piano"]
    assert data["broken_ids"] == ["001-piano"]
    assert data["candidate"]["invalid_outputs"] == 1
    assert data["candidate"]["failures"] == 0
    assert data["baseline"]["mean_prompt_length_chars"] > 0
    assert data["baseline"]["total_elapsed_seconds"] >= 0
    assert data["pitch_confusion"]["baseline"]["cells"]["69"]["70"] == 1
    assert data["pitch_confusion"]["candidate"]["cells"] == {"69": {"69": 1}}
    assert (
        data["pitch_confusion"]["candidate"]["unmatched_reference_notes"] == 1
    )
    assert data["timing_comparable"]


def test_confusion_matching_is_one_to_one_and_counts_extra_notes(
    tmp_path: Path,
) -> None:
    first = _saved_run(
        tmp_path / "first",
        tmp_path / "inputs",
        "v0",
        (
            Melody((Note(69, 0, 0.02), Note(70, 0.04, 0.06))),
            Melody(),
        ),
    )
    second = _saved_run(
        tmp_path / "second", tmp_path / "inputs", "v1-control", (None, None)
    )
    data = compare.compare_runs(first, second)
    matrix = data["pitch_confusion"]["baseline"]
    assert matrix["matched_notes"] == 1
    assert matrix["unmatched_predicted_notes"] == 1
    assert matrix["unmatched_reference_notes"] == 1
    assert "No onset-matched notes." in compare.render_comparison(data)


def test_failure_counts_and_cached_time_are_distinct(tmp_path: Path) -> None:
    first = _saved_run(
        tmp_path / "first",
        tmp_path / "inputs",
        "v0",
        (
            Melody((Note(69, 0, 1),)),
            Melody((Note(60, 0, 1),)),
        ),
        cached=True,
    )
    second = _saved_run(
        tmp_path / "second",
        tmp_path / "inputs",
        "v1-control",
        (None, None),
        statuses=("invalid", "failed"),
    )
    data = compare.compare_runs(first, second)
    assert data["candidate"]["invalid_outputs"] == 1
    assert data["candidate"]["failures"] == 1
    assert data["baseline"]["cache_hits"] == 2
    assert not data["timing_comparable"]
    assert "cannot measure model speed" in compare.render_comparison(data)


def test_comparison_cli_writes_json_and_readable_tables(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    first = _saved_run(
        tmp_path / "first", tmp_path / "inputs", "v0", (None, None)
    )
    second = _saved_run(
        tmp_path / "second",
        tmp_path / "inputs",
        "v2-attacks",
        (
            Melody((Note(69, 0, 1),)),
            Melody((Note(60, 0, 1),)),
        ),
    )
    output = tmp_path / "comparison"
    monkeypatch.setattr(
        sys,
        "argv",
        ["compare", str(first), str(second), "--output-dir", str(output)],
    )
    compare.main()
    data = json.loads((output / "comparison.json").read_text())
    assert data["metric_delta"]["F-measure_no_offset"] == 1
    markdown = (output / "comparison.md").read_text()
    assert "Primary delta: +1.0000" in markdown
    assert "Reference / predicted" in markdown
    assert "Fixed IDs" in capsys.readouterr().out


@pytest.mark.parametrize(
    "field,value,reason",
    [
        ("model", "another-model", "same model"),
        ("provider", "qwen", "same provider"),
        ("generation_options", {"temperature": 1}, "same generation_options"),
        ("dataset", {"split": "test"}, "same dataset"),
    ],
)
def test_comparison_rejects_confounded_setup(
    tmp_path: Path, field: str, value: object, reason: str
) -> None:
    first = _saved_run(
        tmp_path / "first", tmp_path / "inputs", "v0", (None, None)
    )
    second = _saved_run(
        tmp_path / "second", tmp_path / "inputs", "v1-control", (None, None)
    )
    for filename in ("responses.json", "report.json"):
        path = second / filename
        content = json.loads(path.read_text())
        content["setup"][field] = value
        write_json(content, path)
    with pytest.raises(ValueError, match=reason):
        compare.compare_runs(first, second)


@pytest.mark.parametrize(
    "change,reason",
    [
        ("audio", "identical WAV"),
        ("reference", "identical WAV"),
        ("tempo", "same tempo"),
        ("scoring", "same metric_options"),
        ("parameters", "only the prompt version"),
    ],
)
def test_comparison_rejects_input_scoring_or_processing_changes(
    tmp_path: Path, change: str, reason: str
) -> None:
    first = _saved_run(
        tmp_path / "first", tmp_path / "inputs", "v0", (None, None)
    )
    second = _saved_run(
        tmp_path / "second", tmp_path / "inputs", "v1-control", (None, None)
    )
    path = second / "report.json"
    content = json.loads(path.read_text())
    if change in ("audio", "reference"):
        key = "wav_sha256" if change == "audio" else "reference_sha256"
        content["source"]["manifest"]["examples"][0][key] = "changed"
    elif change == "tempo":
        content["metadata"]["tempo"] = 90
    elif change == "scoring":
        content["metadata"]["metric_options"]["onset_tolerance"] = 1
    else:
        content["parameters"]["quantize"] = False
    write_json(content, path)
    with pytest.raises(ValueError, match=reason):
        compare.compare_runs(first, second)


def test_incomplete_records_and_changed_reference_files_are_rejected(
    tmp_path: Path,
) -> None:
    first = _saved_run(
        tmp_path / "first", tmp_path / "inputs", "v0", (None, None)
    )
    second = _saved_run(
        tmp_path / "second", tmp_path / "inputs", "v1-control", (None, None)
    )
    path = second / "responses.json"
    original = path.read_text()
    content = json.loads(original)
    content["examples"].pop()
    write_json(content, path)
    with pytest.raises(ValueError, match="every selected ID"):
        compare.compare_runs(first, second)
    path.write_text(original)
    (tmp_path / "inputs" / "0.txt").write_text("edited")
    with pytest.raises(ValueError, match="reference hash mismatch"):
        compare.compare_runs(first, second)


def test_same_version_cannot_hide_an_edited_prompt(tmp_path: Path) -> None:
    first = _saved_run(
        tmp_path / "first", tmp_path / "inputs", "v0", (None, None)
    )
    second = _saved_run(
        tmp_path / "second", tmp_path / "inputs", "v0", (None, None)
    )
    path = second / "responses.json"
    content = json.loads(path.read_text())
    content["examples"][0]["prompt"] = "edited after scoring"
    write_json(content, path)
    with pytest.raises(ValueError, match="same prompt version has different"):
        compare.compare_runs(first, second)


@pytest.mark.parametrize(
    "mutate,reason",
    [
        ("schema_version", "unsupported responses.json schema_version"),
        ("duplicate_ids", "selected IDs must be non-empty and unique"),
        ("status", "unknown example status"),
    ],
)
def test_run_records_structural_validation_is_shared(
    tmp_path: Path, mutate: str, reason: str
) -> None:
    first = _saved_run(
        tmp_path / "first", tmp_path / "inputs", "v0", (None, None)
    )
    second = _saved_run(
        tmp_path / "second", tmp_path / "inputs", "v1-control", (None, None)
    )
    path = second / "responses.json"
    content = json.loads(path.read_text())
    if mutate == "schema_version":
        content["schema_version"] = 2
    elif mutate == "duplicate_ids":
        content["setup"]["selected_ids"][1] = content["setup"][
            "selected_ids"
        ][0]
    else:
        content["examples"][0]["status"] = "unknown"
    write_json(content, path)
    with pytest.raises(ValueError, match=reason):
        compare.compare_runs(first, second)


def test_arm_comparison_reports_allowed_setting_and_timbre_changes(
    tmp_path: Path,
) -> None:
    first = _saved_run(
        tmp_path / "first", tmp_path / "inputs", "v0", (None, None)
    )
    second = _saved_run(
        tmp_path / "second", tmp_path / "inputs", "v0", (None, None)
    )
    for filename in ("responses.json", "report.json"):
        path = second / filename
        content = json.loads(path.read_text())
        content["setup"]["generation_options"] = {
            "temperature": 0,
            "reasoning_effort": "high",
            "max_output_tokens": 16384,
        }
        content["setup"]["input_representation"] = "audio_cqt"
        write_json(content, path)
    report_path = second / "report.json"
    report = json.loads(report_path.read_text())
    report["parameters"].update(
        reasoning_effort="high",
        max_output_tokens=16384,
        input_representation="audio_cqt",
    )
    report["source"]["manifest"]["examples"][0]["wav_sha256"] = "changed"
    write_json(report, report_path)
    data = compare.compare_arm_runs(first, second)
    differences = data["setup_differences"]
    assert differences["parameters"]["reasoning_effort"] == {
        "baseline": None,
        "candidate": "high",
    }
    assert differences["parameters"]["input_representation"]["candidate"] == (
        "audio_cqt"
    )
    assert differences["generation_options"]["max_output_tokens"][
        "candidate"
    ] == 16384
    assert differences["changed_wav_ids"] == ["000-piano"]
    assert "Arm setup differences" in compare.render_comparison(data)


def test_arm_comparison_still_rejects_model_and_processing_changes(
    tmp_path: Path,
) -> None:
    first = _saved_run(
        tmp_path / "first", tmp_path / "inputs", "v0", (None, None)
    )
    second = _saved_run(
        tmp_path / "second", tmp_path / "inputs", "v0", (None, None)
    )
    for filename in ("responses.json", "report.json"):
        path = second / filename
        content = json.loads(path.read_text())
        content["setup"]["model"] = "other-model"
        write_json(content, path)
    with pytest.raises(ValueError, match="same model"):
        compare.compare_arm_runs(first, second)
    for filename in ("responses.json", "report.json"):
        path = second / filename
        content = json.loads(path.read_text())
        content["setup"]["model"] = "offline-model"
        write_json(content, path)
    report_path = second / "report.json"
    report = json.loads(report_path.read_text())
    report["parameters"]["quantize"] = False
    write_json(report, report_path)
    with pytest.raises(ValueError, match="unsupported arm parameter"):
        compare.compare_arm_runs(first, second)
