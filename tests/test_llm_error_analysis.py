"""Offline error-analysis reports from saved responses and predictions."""

import hashlib
from dataclasses import asdict
from os.path import relpath
from pathlib import Path

import pytest

from experiments.common.materialize import Manifest, ManifestExample
from experiments.common.predictions import TextPredictions
from experiments.common.report import write_report
from experiments.common.scoring import evaluate_predictions
from experiments.common.spec import DatasetSpec, ExperimentSpec, SynthesisSpec
from experiments.llm import error_analysis
from experiments.llm.records import RunRecords
from scribr.llm.record import RequestRecord, TranscriptionRecord
from scribr.representation import Melody, Note, melody_to_text
from scribr.synthesis import Instrument

pytestmark = pytest.mark.filterwarnings("ignore:Estimated notes are empty")


def _saved_run(tmp_path: Path) -> Path:
    inputs = tmp_path / "inputs"
    run = tmp_path / "run"
    inputs.mkdir()
    reference = Melody(
        (
            Note(60, 0.0, 1.0),
            Note(64, 1.0, 2.0),
            Note(67, 2.0, 3.0),
        )
    )
    prediction = Melody(
        (
            Note(72, 0.5, 1.5),
            Note(64, 1.25, 1.75),
            Note(67, 2.0, 3.0),
        )
    )
    ref_path = inputs / "ref.txt"
    ref_path.write_text(melody_to_text(reference))
    spec = ExperimentSpec(
        "llm_validation",
        DatasetSpec("validation", 1),
        (Instrument.PIANO,),
        SynthesisSpec(),
    )
    manifest = Manifest(
        "llm_validation",
        None,
        spec,
        (
            ManifestExample(
                "000-piano",
                0,
                Instrument.PIANO,
                0,
                "missing.wav",
                "ref.txt",
                "a" * 64,
                hashlib.sha256(ref_path.read_bytes()).hexdigest(),
                3,
            ),
        ),
    )
    setup = {
        "provider": "openai",
        "model": "offline-model",
        "generation_options": {"temperature": None},
        "prompt_version": "v0",
        "selected_ids": ["000-piano"],
        "dataset": asdict(spec.dataset),
    }
    records = RunRecords(run / "responses.json", setup)
    records.on_prompt("fixture prompt")
    record = TranscriptionRecord(
        prompt="fixture prompt",
        raw_response=melody_to_text(prediction),
        prediction=prediction,
        status="valid",
        elapsed_seconds=1,
        api_elapsed_seconds=1,
        prompt_tokens=2,
        token_usage_reason=None,
        attempts=[
            RequestRecord(
                prompt="fixture prompt",
                raw_response=melody_to_text(prediction),
                prompt_tokens=2,
                token_usage_reason=None,
                elapsed_seconds=1,
                status="valid",
            )
        ],
    )
    records.add("000-piano", "piano", record)
    evaluation = evaluate_predictions(
        (("000-piano", reference, prediction, "piano"),), tempo=120
    )
    write_report(
        manifest,
        evaluation,
        TextPredictions({"000-piano": prediction}, (), {}),
        run,
        extra={
            "setup": records.data["setup"],
            "parameters": {"model": "offline-model", "prompt_version": "v0"},
            "source": {
                "manifest": manifest.to_dict(),
                "artifacts_dir": relpath(inputs, run),
            },
        },
    )
    return run


def test_error_analysis_reports_all_categories_and_status(tmp_path: Path) -> None:
    data = error_analysis.analyze_run(_saved_run(tmp_path))
    assert data["evidence_status"]
    example = data["examples"][0]
    assert example["id"] == "000-piano"
    assert example["aligned_pairs"] == 3
    assert example["pitch_accuracy_independent_of_timing"] == {
        "exact_pitch_matches": 2,
        "over_reference_notes": pytest.approx(2 / 3),
        "over_aligned_pairs": pytest.approx(2 / 3),
    }
    assert example["signed_semitone_error"]["mean"] == pytest.approx(4.0)
    assert example["signed_semitone_error"]["mean_absolute"] == pytest.approx(4.0)
    assert example["signed_semitone_error"]["counts"] == {"0": 2, "12": 1}
    assert example["octave_error"]["count"] == 1
    assert example["octave_error"]["rate"] == pytest.approx(1 / 3)
    assert example["harmonic_confusion"] == {"octave": 1, "unison": 2}
    drift = example["timing_drift"]
    assert drift["mean_onset_deviation_beats"] == pytest.approx(0.25)
    assert drift["mean_absolute_onset_deviation_beats"] == pytest.approx(0.25)
    assert drift["by_position_quartile"]["first"] == pytest.approx(0.5)
    assert len(drift["by_reference_note_position"]) == 3
    assert example["onset_matched"]["matched_notes"] == 1
    assert example["onset_matched"]["aligned_pitch_accuracy"] == pytest.approx(1.0)
    aggregate = data["aggregate"]
    assert aggregate["num_examples"] == 1
    assert aggregate["invalid_count"] == 0
    assert aggregate["octave_error"]["count"] == 1
    assert aggregate["signed_semitone_error"]["mean"] == pytest.approx(4.0)
    markdown = error_analysis.render_error_analysis(data)
    assert "Timing drift by note-position quartile" in markdown
    assert "000-piano" in markdown


def test_error_analysis_cli_writes_offline_outputs(tmp_path: Path) -> None:
    run = _saved_run(tmp_path)
    output = tmp_path / "report"
    error_analysis_args = [
        "error_analysis",
        "--run",
        str(run),
        "--output-dir",
        str(output),
    ]
    import sys

    original = sys.argv
    sys.argv = error_analysis_args
    try:
        error_analysis.main()
    finally:
        sys.argv = original
    assert (output / "error_analysis.json").is_file()
    assert (output / "error_analysis.md").is_file()
