"""Persist LLM run evidence and score every selected example."""

import time
from collections.abc import Iterable, Iterator, Mapping
from dataclasses import asdict
from pathlib import Path
from typing import Any

from experiments.common.json import read_json, write_json
from experiments.common.scoring import (
    ExperimentEvaluation,
    evaluate_predictions,
)
from experiments.common.transcription import Recording
from scribr.llm import LLMTranscriber, LLMTranscriptionError
from scribr.llm.record import TranscriptionRecord
from scribr.representation import Melody

SCHEMA_VERSION = 1
_VALID_STATUSES = ("valid", "invalid", "failed")


def load_run_records(path: str | Path) -> dict[str, Any]:
    """Load and structurally validate a version-1 `responses.json` file."""
    data = read_json(path)
    if data.get("schema_version") != SCHEMA_VERSION:
        raise ValueError("unsupported responses.json schema_version")

    ids = data["setup"]["selected_ids"]
    if not ids or len(set(ids)) != len(ids):
        raise ValueError("selected IDs must be non-empty and unique")
    if [entry["id"] for entry in data["examples"]] != ids:
        raise ValueError("run records must cover every selected ID in order")
    if any(
        entry["status"] not in _VALID_STATUSES
        for entry in data["examples"]
    ):
        raise ValueError("unknown example status")
    return data


class RunRecords:
    """Own the version-1 `responses.json` format shared with prompt comparison.

    Records are saved after each completed example so a later local failure
    does not discard earlier evidence. References never enter these records
    or the prompt observer.
    """

    def __init__(self, path: Path, setup: Mapping[str, Any]) -> None:
        self.path = path
        self.data: dict[str, Any] = {
            "schema_version": SCHEMA_VERSION,
            "setup": dict(setup),
            "examples": [],
        }
        self._started = time.perf_counter()
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def on_prompt(self, prompt: str) -> None:
        """Print the first example's exact prompt before any request."""
        if "prompt" not in self.data["setup"]:
            self.data["setup"]["prompt"] = prompt
            self.data["setup"]["prompt_length_chars"] = len(prompt)
            print(f"First selected example prompt:\n{prompt}", flush=True)
            self.save()

    def add(
        self, example_id: str, instrument: str, record: TranscriptionRecord
    ) -> None:
        entry = asdict(record)
        entry.update(
            id=example_id,
            instrument=instrument,
            prompt_length_chars=len(record.prompt),
        )
        self.data["examples"].append(entry)
        self.save()

    def save(self) -> None:
        """Write current evidence and separate live request time from reuse."""
        examples = self.data["examples"]
        elapsed = time.perf_counter() - self._started
        live = [entry for entry in examples if entry["attempts"]]
        attempts = [attempt for entry in live for attempt in entry["attempts"]]
        unknown = sum(attempt["prompt_tokens"] is None for attempt in attempts)
        api_time = sum(entry["api_elapsed_seconds"] for entry in examples)

        self.data["summary"] = {
            "completed_examples": len(examples),
            "invalid_count": sum(
                entry["status"] != "valid" for entry in examples
            ),
            "total_elapsed_seconds": elapsed,
            "seconds_per_example": (
                elapsed / len(examples) if examples else None
            ),
            "api_elapsed_seconds": api_time,
            "api_seconds_per_example": api_time / len(live) if live else None,
            "cache_hits": sum(entry["cache_hit"] for entry in examples),
            "cache_elapsed_seconds": sum(
                entry["elapsed_seconds"]
                for entry in examples
                if entry["cache_hit"]
            ),
            "new_prompt_tokens": (
                None if unknown else sum(a["prompt_tokens"] for a in attempts)
            ),
            "token_usage_reason": (
                f"Usage missing for {unknown} API attempts; "
                "no total estimated."
                if unknown
                else None
            ),
        }
        write_json(self.data, self.path)


def score_run(
    recordings: Iterable[Recording],
    transcriber: LLMTranscriber,
    tempo: float,
    records: RunRecords,
) -> tuple[ExperimentEvaluation, dict[str, Melody], dict[str, str]]:
    """Keep failed LLM examples in the denominator as empty predictions.

    Only exhausted LLM failures are converted. Bad manifest hashes, missing
    input files, invalid configuration, and programming errors still stop
    the run rather than silently turning infrastructure problems into scores.
    """
    estimates: dict[str, Melody] = {}
    invalid: dict[str, str] = {}

    def items() -> Iterator[tuple[str, Melody, Melody, str]]:
        for recording in recordings:
            try:
                estimate = transcriber.transcribe(
                    recording.audio, recording.sample_rate, tempo
                )
            except LLMTranscriptionError as error:
                estimate = Melody()
                invalid[recording.example_id] = str(error)

            record = transcriber.last_record
            if record is None:
                raise RuntimeError(
                    "LLM transcriber did not record its outcome"
                )

            records.add(recording.example_id, recording.group, record)
            estimates[recording.example_id] = estimate

            outcome = (
                "INVALID (scored as empty)"
                if record.invalid_reason
                else f"{len(estimate)} note(s)"
            )
            source = "cache reuse" if record.cache_hit else record.source
            print(
                f"Transcribed {recording.example_id}: {outcome} "
                f"[{source}, {record.elapsed_seconds:.3f} s]",
                flush=True,
            )
            yield (
                recording.example_id,
                recording.reference,
                estimate,
                recording.group,
            )

    evaluation = evaluate_predictions(items(), tempo=tempo)
    records.save()
    return evaluation, estimates, invalid
