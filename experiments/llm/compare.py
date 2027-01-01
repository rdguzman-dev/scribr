"""Compare two complete LLM runs without making provider requests."""

import argparse
from pathlib import Path
from typing import Any

import mir_eval

from experiments.common.artifacts import load_reference
from experiments.common.json import read_json, write_json
from experiments.common.markdown import markdown_table
from experiments.common.materialize import Manifest
from experiments.llm.records import load_run_records
from scribr.evaluation import melody_to_mir_eval
from scribr.representation import Melody, Note

_PRIMARY = "F-measure_no_offset"
_SECONDARY = "F-measure"


def _load_run(directory: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    # Consume #62's records; do not reconstruct responses from success-only
    # caches.
    report = read_json(directory / "report.json")
    records = load_run_records(directory / "responses.json")

    setup = records["setup"]
    ids = setup["selected_ids"]
    if [entry["id"] for entry in report["examples"]] != ids:
        raise ValueError("report must cover every selected ID in order")
    if report.get("setup") != setup:
        raise ValueError("report setup does not match the run records")

    return report, records


def _validate_pair(
    baseline: dict[str, Any],
    candidate: dict[str, Any],
    baseline_records: dict[str, Any],
    candidate_records: dict[str, Any],
) -> None:
    first, second = baseline_records["setup"], candidate_records["setup"]
    for field in (
        "provider",
        "model",
        "generation_options",
        "selected_ids",
        "dataset",
    ):
        if first[field] != second[field]:
            raise ValueError(f"comparison requires the same {field}")

    if first["prompt_version"] == second["prompt_version"] and [
        entry["prompt"] for entry in baseline_records["examples"]
    ] != [entry["prompt"] for entry in candidate_records["examples"]]:
        raise ValueError("the same prompt version has different prompt text")
    if first["generation_options"].get("temperature") != 0:
        raise ValueError("prompt comparisons require temperature 0")

    for field in ("tempo", "metric_options"):
        if baseline["metadata"][field] != candidate["metadata"][field]:
            raise ValueError(f"comparison requires the same {field}")

    parameters = [dict(run["parameters"]) for run in (baseline, candidate)]
    for values in parameters:
        values.pop("prompt_version", None)
    if parameters[0] != parameters[1]:
        raise ValueError("only the prompt version may change between runs")

    manifests = [
        Manifest.from_dict(run["source"]["manifest"])
        for run in (baseline, candidate)
    ]
    selected = first["selected_ids"]
    inputs = [
        {
            example.id: (example.wav_sha256, example.reference_sha256)
            for example in manifest.examples
        }
        for manifest in manifests
    ]
    if any(inputs[0].get(key) != inputs[1].get(key) for key in selected):
        raise ValueError(
            "comparison requires identical WAV and reference hashes"
        )
    if set(baseline["overall"]) != set(candidate["overall"]):
        raise ValueError("metric names differ between runs")


def _references(report: dict[str, Any], directory: Path) -> dict[str, Melody]:
    manifest = Manifest.from_dict(report["source"]["manifest"])
    source = directory / report["source"]["artifacts_dir"]
    selected = set(report["setup"]["selected_ids"])

    references = {}
    for example in manifest.examples:
        if example.id not in selected:
            continue

        references[example.id] = load_reference(source, example)
    if set(references) != selected:
        raise ValueError("source manifest is missing selected reference IDs")

    return references


def _prediction(entry: dict[str, Any]) -> Melody:
    prediction = entry["prediction"]
    if entry["status"] != "valid":
        if prediction is not None:
            raise ValueError("invalid records must have a null prediction")
        return Melody()

    if prediction is None:
        raise ValueError("valid records must contain a parsed prediction")
    return Melody(tuple(Note(**note) for note in prediction["notes"]))


def _pitch_confusion(
    records: dict[str, Any],
    references: dict[str, Melody],
    report: dict[str, Any],
) -> dict[str, Any]:
    """Match onsets one-to-one without pitch filtering, exposing wrong pitches.

    Pitch-constrained matching would hide the mistakes and leave a mostly
    diagonal matrix. Unmatched notes are counted separately, not discarded.
    """
    cells: dict[str, dict[str, int]] = {}
    matched = missed = extra = 0
    tempo = report["metadata"]["tempo"]
    tolerance = report["metadata"]["metric_options"]["onset_tolerance"]

    for entry in records["examples"]:
        reference = references[entry["id"]]
        estimate = _prediction(entry)
        ref_intervals, _ = melody_to_mir_eval(reference, tempo)
        est_intervals, _ = melody_to_mir_eval(estimate, tempo)
        ref_notes = sorted(reference.notes, key=lambda n: (n.onset, n.pitch))
        est_notes = sorted(estimate.notes, key=lambda n: (n.onset, n.pitch))
        matching = (
            mir_eval.transcription.match_note_onsets(
                ref_intervals, est_intervals, onset_tolerance=tolerance
            )
            if ref_notes and est_notes
            else []
        )

        for ref_index, est_index in matching:
            row = cells.setdefault(str(ref_notes[ref_index].pitch), {})
            pitch = str(est_notes[est_index].pitch)
            row[pitch] = row.get(pitch, 0) + 1

        matched += len(matching)
        missed += len(ref_notes) - len(matching)
        extra += len(est_notes) - len(matching)

    return {
        "matching": (
            "one-to-one onset-only matching using the run's onset tolerance"
        ),
        "pitch_labels": (
            "MIDI note numbers (rows: reference, columns: predicted)"
        ),
        "cells": cells,
        "matched_notes": matched,
        "unmatched_reference_notes": missed,
        "unmatched_predicted_notes": extra,
    }


def _run_summary(
    directory: Path, report: dict[str, Any], records: dict[str, Any]
) -> dict[str, Any]:
    entries = records["examples"]
    lengths = [entry["prompt_length_chars"] for entry in entries]

    return {
        "directory": str(directory.resolve()),
        "prompt_version": records["setup"]["prompt_version"],
        "primary": report["overall"][_PRIMARY],
        "secondary": report["overall"][_SECONDARY],
        "invalid_outputs": sum(
            entry["status"] == "invalid" for entry in entries
        ),
        "failures": sum(entry["status"] == "failed" for entry in entries),
        "invalid_count": sum(entry["status"] != "valid" for entry in entries),
        "total_elapsed_seconds": records["summary"]["total_elapsed_seconds"],
        "seconds_per_example": records["summary"]["seconds_per_example"],
        "api_elapsed_seconds": records["summary"]["api_elapsed_seconds"],
        "cache_hits": sum(entry["cache_hit"] for entry in entries),
        "total_prompt_length_chars": sum(lengths),
        "mean_prompt_length_chars": sum(lengths) / len(lengths),
        "new_prompt_tokens": records["summary"]["new_prompt_tokens"],
        "token_usage_reason": records["summary"]["token_usage_reason"],
    }


def compare_runs(baseline_dir: Path, candidate_dir: Path) -> dict[str, Any]:
    """Compare complete runs with the model, settings, and selected inputs
    fixed.
    """
    baseline, baseline_records = _load_run(baseline_dir)
    candidate, candidate_records = _load_run(candidate_dir)
    _validate_pair(baseline, candidate, baseline_records, candidate_records)
    return _build_comparison(
        baseline_dir,
        candidate_dir,
        baseline,
        baseline_records,
        candidate,
        candidate_records,
    )


_ARM_ALLOWED_PARAMETERS = frozenset(
    {
        "prompt_version",
        "reasoning_effort",
        "max_output_tokens",
        "input_representation",
    }
)
_ARM_ALLOWED_GENERATION_OPTIONS = frozenset(
    {"reasoning_effort", "max_output_tokens"}
)


def compare_arm_runs(
    baseline_dir: Path, candidate_dir: Path
) -> dict[str, Any]:
    """Compare runs that intentionally differ in one experimental factor.

    Unlike `compare_runs`, this permits changes to prompt format/version,
    reasoning effort, output budget, input representation, and timbre while
    still requiring the same model, provider, selected IDs, dataset,
    references, and scoring. Setup differences are reported explicitly.
    """
    baseline, baseline_records = _load_run(baseline_dir)
    candidate, candidate_records = _load_run(candidate_dir)
    differences = _validate_arm_pair(
        baseline, candidate, baseline_records, candidate_records
    )
    data = _build_comparison(
        baseline_dir,
        candidate_dir,
        baseline,
        baseline_records,
        candidate,
        candidate_records,
    )
    data["setup_differences"] = differences
    return data


def _validate_arm_pair(
    baseline: dict[str, Any],
    candidate: dict[str, Any],
    baseline_records: dict[str, Any],
    candidate_records: dict[str, Any],
) -> dict[str, Any]:
    first, second = baseline_records["setup"], candidate_records["setup"]
    for field in ("provider", "model", "selected_ids", "dataset"):
        if first[field] != second[field]:
            raise ValueError(f"comparison requires the same {field}")
    for field in ("tempo", "metric_options"):
        if baseline["metadata"][field] != candidate["metadata"][field]:
            raise ValueError(f"comparison requires the same {field}")

    parameters = [
        dict(run["parameters"]) for run in (baseline, candidate)
    ]
    changed_parameters = _changed_keys(parameters[0], parameters[1])
    forbidden = changed_parameters - _ARM_ALLOWED_PARAMETERS
    if forbidden:
        raise ValueError(
            "unsupported arm parameter changes: "
            + ", ".join(sorted(forbidden))
        )

    generation = [
        first["generation_options"], second["generation_options"]
    ]
    changed_generation = _changed_keys(generation[0], generation[1])
    forbidden_generation = (
        changed_generation - _ARM_ALLOWED_GENERATION_OPTIONS
    )
    if forbidden_generation:
        raise ValueError(
            "unsupported arm generation option changes: "
            + ", ".join(sorted(forbidden_generation))
        )

    manifests = [
        Manifest.from_dict(run["source"]["manifest"])
        for run in (baseline, candidate)
    ]
    selected = first["selected_ids"]
    inputs = [
        {
            example.id: (example.wav_sha256, example.reference_sha256)
            for example in manifest.examples
        }
        for manifest in manifests
    ]
    for key in selected:
        left, right = inputs[0].get(key), inputs[1].get(key)
        if left is None or right is None:
            raise ValueError("source manifest is missing selected IDs")
        if left[1] != right[1]:
            raise ValueError(
                "arm comparison requires identical reference hashes"
            )
    if set(baseline["overall"]) != set(candidate["overall"]):
        raise ValueError("metric names differ between runs")

    changed_wav_ids = [
        key
        for key in selected
        if inputs[0][key][0] != inputs[1][key][0]
    ]
    return {
        "prompt_version": {
            "baseline": first["prompt_version"],
            "candidate": second["prompt_version"],
        },
        "prompt_text_changed": [
            entry["prompt"] for entry in baseline_records["examples"]
        ]
        != [entry["prompt"] for entry in candidate_records["examples"]],
        "generation_options": {
            key: {
                "baseline": generation[0].get(key),
                "candidate": generation[1].get(key),
            }
            for key in sorted(changed_generation)
        },
        "parameters": {
            key: {
                "baseline": parameters[0].get(key),
                "candidate": parameters[1].get(key),
            }
            for key in sorted(changed_parameters)
        },
        "changed_wav_ids": changed_wav_ids,
    }


def _changed_keys(first: dict[str, Any], second: dict[str, Any]) -> set[str]:
    keys = set(first) | set(second)
    return {key for key in keys if first.get(key) != second.get(key)}


def _build_comparison(
    baseline_dir: Path,
    candidate_dir: Path,
    baseline: dict[str, Any],
    baseline_records: dict[str, Any],
    candidate: dict[str, Any],
    candidate_records: dict[str, Any],
) -> dict[str, Any]:
    references = _references(baseline, baseline_dir)
    # Validate both copies before reporting a difference, including moved
    # artifacts.
    _references(candidate, candidate_dir)

    before = {
        entry["id"]: entry["metrics"][_PRIMARY]
        for entry in baseline["examples"]
    }
    after = {
        entry["id"]: entry["metrics"][_PRIMARY]
        for entry in candidate["examples"]
    }
    delta = {
        name: candidate["overall"][name] - value
        for name, value in baseline["overall"].items()
    }
    summaries = [
        _run_summary(directory, report, records)
        for directory, report, records in (
            (baseline_dir, baseline, baseline_records),
            (candidate_dir, candidate, candidate_records),
        )
    ]
    return {
        "baseline": summaries[0],
        "candidate": summaries[1],
        "metric_delta": delta,
        "fixed_ids": [
            key for key in before if after[key] > before[key] + 1e-12
        ],
        "broken_ids": [
            key for key in before if after[key] < before[key] - 1e-12
        ],
        "example_primary_delta": {
            key: after[key] - before[key] for key in before
        },
        "fixed_broken_definition": (
            "increased/decreased per-example pitch-and-onset F1, not "
            "necessarily a perfect transcription"
        ),
        "timing_comparable": not any(
            summary["cache_hits"] for summary in summaries
        ),
        "pitch_confusion": {
            "baseline": _pitch_confusion(
                baseline_records, references, baseline
            ),
            "candidate": _pitch_confusion(
                candidate_records, references, candidate
            ),
        },
    }


def render_comparison(comparison: dict[str, Any]) -> str:
    """Render score changes and sparse pitch matrices for inspection."""
    first, second = comparison["baseline"], comparison["candidate"]
    lines = [
        "# LLM prompt comparison",
        "",
        markdown_table(
            ("Field", first["prompt_version"], second["prompt_version"]),
            (
                (key, str(first[key]), str(second[key]))
                for key in (
                    "primary",
                    "secondary",
                    "invalid_outputs",
                    "failures",
                    "total_elapsed_seconds",
                    "api_elapsed_seconds",
                    "cache_hits",
                    "mean_prompt_length_chars",
                    "new_prompt_tokens",
                )
            ),
        ),
        "",
        f"Primary delta: {comparison['metric_delta'][_PRIMARY]:+.4f}",
        f"Secondary delta: {comparison['metric_delta'][_SECONDARY]:+.4f}",
        (
            f"Fixed IDs (higher F1): "
            f"{', '.join(comparison['fixed_ids']) or 'none'}"
        ),
        (
            f"Broken IDs (lower F1): "
            f"{', '.join(comparison['broken_ids']) or 'none'}"
        ),
        "",
    ]
    if not comparison["timing_comparable"]:
        lines.extend(
            [
                (
                    "Cache reuse is present; local reuse time cannot measure "
                    "model speed."
                ),
                "",
            ]
        )
    if comparison.get("setup_differences"):
        differences = comparison["setup_differences"]
        difference_rows = [
            (key, str(value["baseline"]), str(value["candidate"]))
            for key, value in (
                *differences["parameters"].items(),
                *differences["generation_options"].items(),
            )
        ]
        lines.extend(
            [
                "## Arm setup differences",
                "",
                (
                    "Prompt version: "
                    f"{differences['prompt_version']['baseline']} -> "
                    f"{differences['prompt_version']['candidate']}"
                ),
                "",
                markdown_table(
                    ("Field", "Baseline", "Candidate"),
                    difference_rows or [("none", "", "")],
                ),
                "",
                (
                    "Changed WAV input IDs: "
                    f"{', '.join(differences['changed_wav_ids']) or 'none'}"
                ),
                "",
            ]
        )
    for name, matrix in comparison["pitch_confusion"].items():
        cells = matrix["cells"]
        columns = sorted(
            {str(pitch) for row in cells.values() for pitch in row},
            key=int,
        )
        lines.extend(
            [
                f"## {name.capitalize()} pitch confusion",
                "",
                (
                    "One-to-one onset-only matches; MIDI pitch rows are "
                    "reference and columns are predictions."
                ),
                "",
                markdown_table(
                    ("Reference / predicted", *columns),
                    (
                        (
                            str(pitch),
                            *(
                                str(cells[pitch].get(column, 0))
                                for column in columns
                            ),
                        )
                        for pitch in sorted(cells, key=int)
                    ),
                )
                if cells
                else "No onset-matched notes.",
                "",
                (
                    f"Matched: {matrix['matched_notes']}; "
                    f"unmatched reference: "
                    f"{matrix['unmatched_reference_notes']}; "
                    f"unmatched prediction: "
                    f"{matrix['unmatched_predicted_notes']}."
                ),
                "",
            ]
        )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument(
        "--arm",
        action="store_true",
        help="allow one experimental factor to differ between runs",
    )
    args = parser.parse_args()
    try:
        comparison = (
            compare_arm_runs(args.baseline, args.candidate)
            if args.arm
            else compare_runs(args.baseline, args.candidate)
        )
    except (OSError, ValueError, KeyError, TypeError) as error:
        parser.error(str(error))

    markdown = render_comparison(comparison)
    print(markdown)
    if args.output_dir is not None:
        args.output_dir.mkdir(parents=True, exist_ok=True)
        write_json(comparison, args.output_dir / "comparison.json")
        (args.output_dir / "comparison.md").write_text(
            markdown, encoding="utf-8"
        )


if __name__ == "__main__":
    main()
