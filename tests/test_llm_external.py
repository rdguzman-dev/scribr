"""Offline scoring of recorded ChatGPT and tool-assisted transcripts."""

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from experiments.common.materialize import Manifest, ManifestExample
from experiments.common.spec import DatasetSpec, ExperimentSpec, SynthesisSpec
from experiments.llm import external
from scribr.representation import Melody, Note, melody_to_text
from scribr.synthesis import Instrument
from scribr.wav import write_wav


def _manifest(tmp_path: Path) -> Manifest:
    inputs = tmp_path / "inputs"
    inputs.mkdir()
    reference = Melody((Note(69, 0.0, 1.0),))
    ref_path = inputs / "ref.txt"
    ref_path.write_text(melody_to_text(reference))
    wav_path = inputs / "audio.wav"
    write_wav(np.full(200, 0.25, np.float32), 100, wav_path)
    spec = ExperimentSpec(
        "llm_validation",
        DatasetSpec("validation", 1),
        (Instrument.PIANO,),
        SynthesisSpec(sample_rate=100),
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
                "audio.wav",
                "ref.txt",
                hashlib.sha256(wav_path.read_bytes()).hexdigest(),
                hashlib.sha256(ref_path.read_bytes()).hexdigest(),
                1,
            ),
        ),
    )
    manifest.save(inputs / "manifest.json")
    return manifest


def _transcript(tmp_path: Path, raw: str, protocol: str = "chatgpt") -> Path:
    path = tmp_path / "transcript.json"
    path.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "protocol": protocol,
                "model": "gpt-6.3-astra",
                "prompt_version": "v0",
                "environment": {"product": "chatgpt", "tools": False},
                "parameters": {
                    "quantize": True,
                    "generation_options": {"temperature": None},
                },
                "input_representation": "audio",
                "examples": [
                    {
                        "id": "000-piano",
                        "prompt": "exact recorded prompt",
                        "shown_inputs": [{"name": "audio.wav", "sha256": "b" * 64}],
                        "model_environment": {
                            "model": "gpt-6.3-astra",
                            "mode": "web",
                        },
                        "conversation_state": "fresh conversation",
                        "tool_use": [],
                        "raw_response": raw,
                    }
                ],
            }
        )
    )
    return path


def test_external_transcript_is_scored_with_shared_parser(tmp_path: Path) -> None:
    manifest = _manifest(tmp_path)
    transcript = _transcript(tmp_path, "A4, 0, 1", protocol="tool_assisted")
    run = tmp_path / "run"
    json_path, markdown_path = external.score_external_transcript(
        transcript, manifest, tmp_path / "inputs", run
    )
    report = json.loads(json_path.read_text())
    records = json.loads((run / "responses.json").read_text())
    assert report["experiment"] == "llm_tool_assisted"
    assert report["overall"]["F-measure_no_offset"] == 1
    assert report["llm"]["provider"] == "tool_assisted"
    assert report["llm"]["api_calls"] == 0
    assert report["external"]["separate_baseline"] is True
    assert report["setup"]["external_protocol"]["transcript_sha256"] == (
        hashlib.sha256(transcript.read_bytes()).hexdigest()
    )
    example = records["examples"][0]
    assert example["status"] == "valid"
    assert example["source"] == "external:tool_assisted"
    assert example["prompt_tokens"] is None
    assert example["external"]["conversation_state"] == "fresh conversation"
    assert example["external"]["tool_use"] == []
    assert (run / "external_transcript.json").read_bytes() == (transcript.read_bytes())
    assert markdown_path.is_file()


def test_invalid_external_answer_scores_empty_without_hiding_error(
    tmp_path: Path,
) -> None:
    manifest = _manifest(tmp_path)
    transcript = _transcript(tmp_path, "not a table")
    run = tmp_path / "run"
    json_path, _ = external.score_external_transcript(
        transcript, manifest, tmp_path / "inputs", run
    )
    report = json.loads(json_path.read_text())
    records = json.loads((run / "responses.json").read_text())
    assert report["overall"]["F-measure_no_offset"] == 0
    assert report["llm"]["invalid_count"] == 1
    assert records["examples"][0]["status"] == "invalid"
    assert records["examples"][0]["prediction"] is None
    assert records["examples"][0]["invalid_reason"]


def test_external_transcript_validation_rejects_missing_provenance(
    tmp_path: Path,
) -> None:
    manifest = _manifest(tmp_path)
    transcript = _transcript(tmp_path, "A4, 0, 1")
    data = json.loads(transcript.read_text())
    data["examples"][0]["shown_inputs"] = []
    transcript.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="shown_inputs"):
        external.score_external_transcript(
            transcript, manifest, tmp_path / "inputs", tmp_path / "run"
        )
    data = json.loads(_transcript(tmp_path, "A4, 0, 1").read_text())
    data["protocol"] = "unknown"
    transcript.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="protocol"):
        external.load_transcript(transcript)
