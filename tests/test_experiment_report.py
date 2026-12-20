"""Tests for JSON and Markdown experiment reports."""

import json
from pathlib import Path

import pytest

from experiments.common.materialize import Manifest, ManifestExample
from experiments.common.predictions import TextPredictions
from experiments.common.report import (
    build_report_data,
    common_metadata_rows,
    metric_option_rows,
    write_report,
)
from experiments.common.scoring import (
    ExampleEvaluation,
    ExperimentEvaluation,
)
from experiments.common.spec import (
    DatasetSpec,
    ExperimentSpec,
    SynthesisSpec,
)
from scribr.representation import Melody, Note
from scribr.synthesis import Instrument

METRICS = {
    "Precision": 1.0,
    "Recall": 1.0,
    "F-measure": 1.0,
    "Average_Overlap_Ratio": 1.0,
    "Precision_no_offset": 1.0,
    "Recall_no_offset": 1.0,
    "F-measure_no_offset": 1.0,
    "Average_Overlap_Ratio_no_offset": 1.0,
    "Onset_Precision": 1.0,
    "Onset_Recall": 1.0,
    "Onset_F-measure": 1.0,
    "Offset_Precision": 1.0,
    "Offset_Recall": 1.0,
    "Offset_F-measure": 1.0,
}


def example_instrument(index: int) -> Instrument:
    return Instrument.PIANO if index < 5 else Instrument.VIOLIN


def example_id(index: int) -> str:
    return f"{index:03d}-{example_instrument(index).value}"


def make_manifest() -> Manifest:
    return Manifest(
        experiment="human_baseline",
        soundfont_sha256=None,
        config=ExperimentSpec(
            experiment="human_baseline",
            dataset=DatasetSpec(),
            instruments=(Instrument.PIANO,),
            synthesis=SynthesisSpec(),
        ),
        examples=tuple(
            ManifestExample(
                id=example_id(index),
                index=index,
                instrument=example_instrument(index),
                program=example_instrument(index).program,
                wav=f"wav/{example_id(index)}.wav",
                reference=f"reference/{example_id(index)}.txt",
                wav_sha256="0" * 64,
                reference_sha256="0" * 64,
                num_notes=1,
            )
            for index in range(10)
        ),
    )


def make_evaluation() -> ExperimentEvaluation:
    per_example = []

    for index in range(10):
        instrument = example_instrument(index)
        metrics = dict(METRICS)

        if instrument is Instrument.VIOLIN:
            metrics["F-measure"] = 0.5
            metrics["F-measure_no_offset"] = 0.5

        per_example.append(
            ExampleEvaluation(
                example_id=example_id(index),
                group=instrument.value,
                metrics=metrics,
                off_grid_onsets=index % 2,
                off_grid_offsets=0,
            )
        )

    overall = dict(METRICS)
    overall["F-measure"] = 0.75
    overall["F-measure_no_offset"] = 0.75

    violin_metrics = dict(METRICS)
    violin_metrics["F-measure"] = 0.5
    violin_metrics["F-measure_no_offset"] = 0.5

    return ExperimentEvaluation(
        per_example=tuple(per_example),
        metrics=overall,
        grouped_metrics={
            "piano": dict(METRICS),
            "violin": violin_metrics,
        },
        tempo=120.0,
        metric_options={
            "onset_tolerance": 0.05,
            "pitch_tolerance": 50.0,
            "offset_ratio": 0.2,
            "offset_min_tolerance": 0.05,
        },
    )


def test_report_json_structure(tmp_path: Path) -> None:
    predictions = TextPredictions(
        melodies={"000-piano": Melody((Note(60, 0.0, 0.5),))},
        missing=("002-piano",),
        errors={"003-piano": "line 1: boom"},
    )

    json_path, markdown_path = write_report(
        make_manifest(),
        make_evaluation(),
        predictions,
        tmp_path,
        soundfont_path=tmp_path / "sound.sf2",
    )

    data = json.loads(json_path.read_text())

    assert data["experiment"] == "human_baseline"
    assert data["metadata"]["tempo"] == 120.0
    assert data["metadata"]["num_examples"] == 10
    assert data["metadata"]["soundfont_path"].endswith("sound.sf2")
    assert data["metadata"]["metric_options"]["onset_tolerance"] == 0.05
    assert set(data["metadata"]["package_versions"]) == {
        "scribr",
        "mir_eval",
    }
    assert data["overall"]["F-measure_no_offset"] == 0.75
    assert data["per_instrument"]["piano"]["num_examples"] == 5
    assert data["per_instrument"]["violin"]["metrics"]["F-measure"] == 0.5
    assert data["examples"][0] == {
        "id": "000-piano",
        "instrument": "piano",
        "off_grid_onsets": 0,
        "off_grid_offsets": 0,
        "metrics": METRICS,
    }
    assert data["missing"] == ["002-piano"]
    assert data["parse_errors"] == [
        {"id": "003-piano", "error": "line 1: boom"}
    ]
    assert markdown_path.is_file()


def test_report_includes_extra_provenance(tmp_path: Path) -> None:
    json_path, _ = write_report(
        make_manifest(),
        make_evaluation(),
        TextPredictions(melodies={}, missing=(), errors={}),
        tmp_path,
        extra={"run_id": "abc123", "seed": 7},
    )

    data = json.loads(json_path.read_text())

    assert data["run_id"] == "abc123"
    assert data["seed"] == 7


def test_report_rejects_extra_reserved_keys(tmp_path: Path) -> None:
    with pytest.raises(ValueError) as excinfo:
        write_report(
            make_manifest(),
            make_evaluation(),
            TextPredictions(melodies={}, missing=(), errors={}),
            tmp_path,
            extra={"metadata": {}, "experiment": "override"},
        )

    message = str(excinfo.value)

    assert "metadata" in message
    assert "experiment" in message


def test_report_merges_package_versions(tmp_path: Path) -> None:
    json_path, _ = write_report(
        make_manifest(),
        make_evaluation(),
        TextPredictions(melodies={}, missing=(), errors={}),
        tmp_path,
        package_versions={"torch": "2.14.0", "scribr": "local"},
    )

    data = json.loads(json_path.read_text())
    versions = data["metadata"]["package_versions"]

    assert versions["torch"] == "2.14.0"
    assert versions["scribr"] == "local"
    assert "mir_eval" in versions
    assert "versions" not in data


def test_markdown_tables_and_sections(tmp_path: Path) -> None:
    predictions = TextPredictions(
        melodies={},
        missing=("000-piano",),
        errors={"001-piano": "line 1: boom"},
    )

    _, markdown_path = write_report(
        make_manifest(),
        make_evaluation(),
        predictions,
        tmp_path,
        soundfont_path=tmp_path / "sound.sf2",
    )
    text = markdown_path.read_text()

    assert text.startswith("# Human baseline report")
    assert "## Overall metrics" in text
    assert "## Per-instrument metrics" in text
    assert "## Examples" in text
    assert "| F-measure_no_offset |" in text
    assert text.index("| F-measure_no_offset |") < text.index("| F-measure |")
    assert "release tails" in text
    assert "Per-instrument means are based on 5 examples each." in text
    assert "| Off-grid onsets | Off-grid offsets |" in text
    assert "| Offset ratio | 0.2 |" in text
    assert "| Offset min tolerance (s) | 0.05 |" in text
    assert "## Missing transcriptions" in text
    assert "- `000-piano`" in text
    assert "## Parse errors" in text
    assert "- `001-piano`: line 1: boom" in text


def test_markdown_handles_empty_evaluation(tmp_path: Path) -> None:
    empty = ExperimentEvaluation(
        per_example=(),
        metrics={},
        grouped_metrics={},
        tempo=120.0,
        metric_options={
            "onset_tolerance": 0.05,
            "pitch_tolerance": 50.0,
            "offset_ratio": 0.2,
            "offset_min_tolerance": 0.05,
        },
    )

    _, markdown_path = write_report(
        make_manifest(),
        empty,
        TextPredictions(melodies={}, missing=(), errors={}),
        tmp_path,
    )
    text = markdown_path.read_text()

    assert "No examples were evaluated." in text
    assert "## Missing transcriptions" not in text
    assert "## Parse errors" not in text


def test_build_report_data_shares_sections_and_orders_rows() -> None:
    evaluation = make_evaluation()
    report = build_report_data(
        evaluation,
        title="Shared report",
        experiment="shared",
        extra_metadata={"device": "cpu"},
        metadata_rows=(("Device", "cpu"),),
        missing=("002-piano",),
        parse_errors={"003-piano": "boom"},
        notes=("A note.",),
        show_group_counts=False,
        show_examples=False,
    )

    assert report.title == "Shared report"
    assert report.metadata["device"] == "cpu"
    assert report.metadata["tempo"] == evaluation.tempo
    assert report.metadata["num_examples"] == 10
    assert report.metadata_rows == (
        *common_metadata_rows(report.metadata),
        ("Device", "cpu"),
        *metric_option_rows(evaluation.metric_options),
    )
    assert report.per_instrument["piano"].num_examples == 5
    assert report.examples[0].id == "000-piano"
    assert report.missing == ("002-piano",)
    assert report.parse_errors == {"003-piano": "boom"}
    assert report.notes == ("A note.",)
    assert not report.show_group_counts
    assert not report.show_examples


def test_shared_metadata_rows_include_metric_options() -> None:
    metadata = {
        "git_commit": "abc123",
        "python_version": "3.13.0",
        "tempo": 120.0,
        "num_examples": 10,
    }
    options = {
        "onset_tolerance": 0.05,
        "pitch_tolerance": 50.0,
        "offset_ratio": None,
        "offset_min_tolerance": 0.05,
    }

    assert dict(common_metadata_rows(metadata)) == {
        "Git commit": "abc123",
        "Python": "3.13.0",
        "Tempo (BPM)": "120.0",
        "Examples evaluated": "10",
    }
    assert dict(metric_option_rows(options)) == {
        "Onset tolerance (s)": "0.05",
        "Pitch tolerance (cents)": "50.0",
        "Offset ratio": "n/a",
        "Offset min tolerance (s)": "0.05",
    }
