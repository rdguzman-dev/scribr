"""Score recorded ChatGPT and tool-assisted transcripts with shared metrics.

These runs are external baselines rather than direct API arms: the protocol
requires the exact prompt, shown inputs and hashes, model/environment,
conversation state, tool use, and raw transcript before offline scoring.
"""

import argparse
import hashlib
import re
from dataclasses import asdict, replace
from os.path import relpath
from pathlib import Path
from typing import Any

from experiments.common.json import read_json
from experiments.common.materialize import Manifest
from experiments.common.predictions import TextPredictions
from experiments.common.report import write_report
from experiments.common.scoring import evaluate_predictions
from experiments.common.transcription import load_recordings
from experiments.llm.records import RunRecords
from scribr.llm.record import TranscriptionRecord
from scribr.llm.table import parse_response_for_version
from scribr.representation import Melody, melody_to_text

SCHEMA_VERSION = 1
PROTOCOLS = ("chatgpt", "tool_assisted")
_SHA256 = re.compile(r"[0-9a-f]{64}")


def load_transcript(path: str | Path) -> dict[str, Any]:
    """Load and validate an external transcript JSON file."""
    data = read_json(path)
    if not isinstance(data, dict):
        raise ValueError("external transcript must be a JSON object")
    if data.get("schema_version") != SCHEMA_VERSION:
        raise ValueError("unsupported external transcript schema_version")
    if data.get("protocol") not in PROTOCOLS:
        raise ValueError("protocol must be chatgpt or tool_assisted")
    for field in ("model", "prompt_version", "environment", "parameters"):
        if field not in data:
            raise ValueError(f"external transcript missing {field}")
    if not isinstance(data["environment"], dict):
        raise ValueError("environment must be an object")
    if not isinstance(data["parameters"], dict):
        raise ValueError("parameters must be an object")

    examples = data.get("examples")
    if not isinstance(examples, list) or not examples:
        raise ValueError("external transcript must contain examples")
    ids = []
    for entry in examples:
        if not isinstance(entry, dict):
            raise ValueError("each external example must be an object")
        for field in (
            "id",
            "prompt",
            "shown_inputs",
            "model_environment",
            "conversation_state",
            "tool_use",
            "raw_response",
        ):
            if field not in entry:
                raise ValueError(f"external example missing {field}")
        if not isinstance(entry["id"], str) or not entry["id"]:
            raise ValueError("external example ID must be a non-empty string")
        if not isinstance(entry["prompt"], str):
            raise ValueError("external example prompt must be a string")
        if not isinstance(entry["raw_response"], str):
            raise ValueError("external example raw_response must be a string")
        if not isinstance(entry["model_environment"], dict):
            raise ValueError("model_environment must be an object")
        if not isinstance(entry["conversation_state"], str):
            raise ValueError("conversation_state must be a string")
        if not isinstance(entry["tool_use"], list):
            raise ValueError("tool_use must be a list")
        _validate_shown_inputs(entry["shown_inputs"])
        ids.append(entry["id"])
    if len(set(ids)) != len(ids):
        raise ValueError("external example IDs must be unique")
    data["_example_ids"] = ids
    return data


def _validate_shown_inputs(shown_inputs: object) -> None:
    if not isinstance(shown_inputs, list) or not shown_inputs:
        raise ValueError("shown_inputs must be a non-empty list")
    for item in shown_inputs:
        if not isinstance(item, dict):
            raise ValueError("each shown input must be an object")
        name = item.get("name")
        digest = item.get("sha256")
        if not isinstance(name, str) or not name:
            raise ValueError("each shown input needs a name")
        if not isinstance(digest, str) or not _SHA256.fullmatch(digest):
            raise ValueError("each shown input needs a SHA-256 hex digest")


def score_external_transcript(
    transcript_path: str | Path,
    manifest: Manifest,
    manifest_dir: str | Path,
    run_dir: str | Path,
) -> tuple[Path, Path]:
    """Score an external transcript offline and write a standard run bundle."""
    transcript_path = Path(transcript_path)
    manifest_dir = Path(manifest_dir)
    run_dir = Path(run_dir)
    if (run_dir / "responses.json").exists():
        raise FileExistsError("run directory already contains responses.json")

    raw_bytes = transcript_path.read_bytes()
    transcript_sha256 = hashlib.sha256(raw_bytes).hexdigest()
    transcript = load_transcript(transcript_path)
    selected = [example.id for example in manifest.examples]
    if transcript["_example_ids"] != selected:
        raise ValueError(
            "external transcript examples must cover the manifest IDs in order"
        )

    recordings = {
        recording.example_id: recording
        for recording in load_recordings(manifest, manifest_dir)
    }
    manifest_examples = {example.id: example for example in manifest.examples}
    for entry in transcript["examples"]:
        expected_sha256 = manifest_examples[entry["id"]].wav_sha256
        shown_hashes = {item["sha256"] for item in entry["shown_inputs"]}
        if expected_sha256 not in shown_hashes:
            raise ValueError(
                f"shown_inputs for {entry['id']} must include the manifest WAV SHA-256"
            )
    parameters = dict(transcript["parameters"])
    prompt_version = transcript["prompt_version"]
    input_representation = transcript.get(
        "input_representation", parameters.get("input_representation", "audio")
    )
    quantize = parameters.get("quantize", True)
    if not isinstance(quantize, bool):
        raise ValueError("parameters.quantize must be a boolean")
    time_origin = parameters.get("time_origin_beats", 0.0)
    if not isinstance(time_origin, (int, float)) or isinstance(time_origin, bool):
        raise ValueError("parameters.time_origin_beats must be a number")

    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "external_transcript.json").write_bytes(raw_bytes)
    setup = {
        "provider": transcript["protocol"],
        "model": transcript["model"],
        "generation_options": parameters.get("generation_options", {}),
        "parameters": {
            **parameters,
            "prompt_version": prompt_version,
            "quantize": quantize,
            "input_representation": input_representation,
        },
        "prompt_version": prompt_version,
        "input_representation": input_representation,
        "prediction_time_unit": "quarter_note_beats",
        "selected_ids": selected,
        "dataset": asdict(manifest.config.dataset),
        "external_protocol": {
            "protocol": transcript["protocol"],
            "environment": transcript["environment"],
            "transcript_sha256": transcript_sha256,
            "transcript_file": "external_transcript.json",
            "scoring": ("offline parser and mir_eval scoring; no harness API requests"),
        },
    }
    records = RunRecords(run_dir / "responses.json", setup)

    estimates: dict[str, Melody] = {}
    errors: dict[str, str] = {}
    items = []
    for entry in transcript["examples"]:
        recording = recordings[entry["id"]]
        duration = (
            recording.audio.size
            / recording.sample_rate
            * manifest.config.synthesis.tempo
            / 60.0
        )
        try:
            prediction = parse_response_for_version(
                prompt_version,
                entry["raw_response"],
                duration,
                quantize=quantize,
                time_origin_beats=float(time_origin),
            )
        except ValueError as error:
            status = "invalid"
            invalid_reason = str(error)
            prediction = None
            estimate = Melody()
            errors[entry["id"]] = invalid_reason
        else:
            status = "valid"
            invalid_reason = None
            estimate = prediction

        record = TranscriptionRecord(
            prompt=entry["prompt"],
            raw_response=entry["raw_response"],
            prediction=prediction,
            status=status,
            invalid_reason=invalid_reason,
            elapsed_seconds=0.0,
            api_elapsed_seconds=0.0,
            source=f"external:{transcript['protocol']}",
            prompt_tokens=None,
            token_usage_reason=("External transcript has no provider-reported usage."),
            input_provenance={
                "transcript_sha256": transcript_sha256,
                "shown_inputs": entry["shown_inputs"],
            },
        )
        records.add(entry["id"], recording.group, record)
        records.data["examples"][-1]["external"] = {
            "model_environment": entry["model_environment"],
            "conversation_state": entry["conversation_state"],
            "tool_use": entry["tool_use"],
            "shown_inputs": entry["shown_inputs"],
            "model": entry.get("model", transcript["model"]),
        }
        records.save()
        estimates[entry["id"]] = estimate
        items.append(
            (
                entry["id"],
                recording.reference,
                estimate,
                recording.group,
            )
        )

    evaluation = evaluate_predictions(items, tempo=manifest.config.synthesis.tempo)
    predictions_dir = run_dir / "predictions"
    predictions_dir.mkdir(parents=True, exist_ok=True)
    for example_id, melody in estimates.items():
        (predictions_dir / f"{example_id}.txt").write_text(
            melody_to_text(melody), encoding="utf-8"
        )

    report_manifest = replace(manifest, experiment=f"llm_{transcript['protocol']}")
    return write_report(
        report_manifest,
        evaluation,
        TextPredictions(estimates, (), errors),
        run_dir,
        extra={
            "parameters": setup["parameters"],
            "source": {
                "manifest": report_manifest.to_dict(),
                "artifacts_dir": relpath(manifest_dir.resolve(), run_dir.resolve()),
            },
            "setup": records.data["setup"],
            "llm": {
                "provider": transcript["protocol"],
                "model": transcript["model"],
                "prompt_version": prompt_version,
                "input_representation": input_representation,
                "max_examples": len(selected),
                "selected_ids": selected,
                "status_counts": {
                    status: sum(
                        entry["status"] == status for entry in records.data["examples"]
                    )
                    for status in ("valid", "invalid", "failed")
                },
                "valid_count": sum(
                    entry["status"] == "valid" for entry in records.data["examples"]
                ),
                "invalid_count": sum(
                    entry["status"] != "valid" for entry in records.data["examples"]
                ),
                "api_calls": 0,
                "cache_hits": 0,
                "cache_enabled": False,
                "responses_file": records.path.name,
                **records.data["summary"],
            },
            "external": {
                "protocol": transcript["protocol"],
                "environment": transcript["environment"],
                "transcript_file": "external_transcript.json",
                "transcript_sha256": transcript_sha256,
                "separate_baseline": True,
            },
        },
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--transcript", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    manifest = Manifest.load(args.manifest)
    try:
        json_path, markdown_path = score_external_transcript(
            args.transcript,
            manifest,
            args.manifest.parent,
            args.output_dir,
        )
    except (OSError, ValueError, KeyError, TypeError) as error:
        parser.error(str(error))
    print(f"Wrote {json_path}")
    print(f"Wrote {markdown_path}")


if __name__ == "__main__":
    main()
