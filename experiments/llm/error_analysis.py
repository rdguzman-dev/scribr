"""Offline error analysis over saved LLM responses and predictions."""

import argparse
import math
import statistics
from collections import Counter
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

_HARMONIC_CATEGORIES = (
    ("unison", 0),
    ("octave", 12),
    ("fifth", 7),
    ("fourth", 5),
)


def analyze_run(run_dir: str | Path) -> dict[str, Any]:
    """Return aggregate and per-example error diagnostics without API calls."""
    directory = Path(run_dir)
    report = read_json(directory / "report.json")
    records = load_run_records(directory / "responses.json")
    setup = records["setup"]
    if report.get("setup") != setup:
        raise ValueError("report setup does not match the run records")
    manifest = Manifest.from_dict(report["source"]["manifest"])
    source = directory / report["source"]["artifacts_dir"]
    selected = setup["selected_ids"]
    if [entry["id"] for entry in report["examples"]] != selected:
        raise ValueError("report must cover every selected ID in order")
    references = {}
    for example in manifest.examples:
        if example.id in selected:
            references[example.id] = load_reference(source, example)
    if set(references) != set(selected):
        raise ValueError("source manifest is missing selected reference IDs")

    tempo = report["metadata"]["tempo"]
    tolerance = report["metadata"]["metric_options"]["onset_tolerance"]
    per_example = [
        _analyze_example(
            entry,
            references[entry["id"]],
            tempo=tempo,
            onset_tolerance=tolerance,
        )
        for entry in records["examples"]
    ]
    return {
        "schema_version": 1,
        "evidence_status": (
            "Descriptive measurements only; causal explanations remain "
            "hypotheses until confirmed by controlled runs."
        ),
        "run_directory": str(directory.resolve()),
        "setup": setup,
        "tempo": tempo,
        "metric_options": report["metadata"]["metric_options"],
        "aggregate": _aggregate(per_example),
        "examples": per_example,
    }


def _analyze_example(
    entry: dict[str, Any],
    reference: Melody,
    *,
    tempo: float,
    onset_tolerance: float,
) -> dict[str, Any]:
    prediction = _prediction(entry)
    ref_notes = sorted(reference.notes, key=lambda n: (n.onset, n.pitch))
    est_notes = sorted(prediction.notes, key=lambda n: (n.onset, n.pitch))
    pairs = _align_notes(ref_notes, est_notes)

    semitone_errors = [est_notes[j].pitch - ref_notes[i].pitch for i, j in pairs]
    onset_deviations = [est_notes[j].onset - ref_notes[i].onset for i, j in pairs]
    octave_count = sum(error != 0 and error % 12 == 0 for error in semitone_errors)
    harmonic_counts = Counter(_harmonic_category(error) for error in semitone_errors)
    by_position = [
        {
            "reference_index": i,
            "reference_pitch": ref_notes[i].pitch,
            "predicted_pitch": est_notes[j].pitch,
            "reference_onset_beats": ref_notes[i].onset,
            "predicted_onset_beats": est_notes[j].onset,
            "signed_semitone_error": est_notes[j].pitch - ref_notes[i].pitch,
            "onset_deviation_beats": est_notes[j].onset - ref_notes[i].onset,
        }
        for i, j in pairs
    ]
    quartile_drift: dict[str, list[float]] = {
        name: [] for name in ("first", "second", "third", "fourth")
    }
    for i, j in pairs:
        if ref_notes:
            quartile = min(3, (i * 4) // len(ref_notes))
            quartile_drift[_QUARTILES[quartile]].append(
                est_notes[j].onset - ref_notes[i].onset
            )

    exact_matches = sum(ref_notes[i].pitch == est_notes[j].pitch for i, j in pairs)
    onset_matched = _onset_matched(
        ref_notes,
        est_notes,
        reference,
        prediction,
        tempo=tempo,
        tolerance=onset_tolerance,
    )
    return {
        "id": entry["id"],
        "instrument": entry.get("instrument"),
        "status": entry["status"],
        "invalid_reason": entry.get("invalid_reason"),
        "reference_notes": len(ref_notes),
        "predicted_notes": len(est_notes),
        "aligned_pairs": len(pairs),
        "unmatched_reference_notes": len(ref_notes) - len(pairs),
        "unmatched_predicted_notes": len(est_notes) - len(pairs),
        "pitch_accuracy_independent_of_timing": {
            "exact_pitch_matches": exact_matches,
            "over_reference_notes": _ratio(exact_matches, len(ref_notes)),
            "over_aligned_pairs": _ratio(exact_matches, len(pairs)),
        },
        "signed_semitone_error": {
            "mean": _mean(semitone_errors),
            "median": (statistics.median(semitone_errors) if semitone_errors else None),
            "mean_absolute": _mean([abs(value) for value in semitone_errors]),
            "minimum": min(semitone_errors) if semitone_errors else None,
            "maximum": max(semitone_errors) if semitone_errors else None,
            "counts": {
                str(key): value
                for key, value in sorted(Counter(semitone_errors).items())
            },
        },
        "octave_error": {
            "count": octave_count,
            "rate": _ratio(octave_count, len(semitone_errors)),
        },
        "harmonic_confusion": dict(sorted(harmonic_counts.items())),
        "timing_drift": {
            "mean_onset_deviation_beats": _mean(onset_deviations),
            "mean_absolute_onset_deviation_beats": _mean(
                [abs(value) for value in onset_deviations]
            ),
            "slope_beats_per_beat": _slope(
                [ref_notes[i].onset for i, _ in pairs],
                onset_deviations,
            ),
            "by_position_quartile": {
                name: _mean(values) for name, values in quartile_drift.items()
            },
            "by_reference_note_position": by_position,
        },
        "onset_matched": onset_matched,
    }


def _onset_matched(
    ref_notes: list[Note],
    est_notes: list[Note],
    reference: Melody,
    prediction: Melody,
    *,
    tempo: float,
    tolerance: float,
) -> dict[str, Any]:
    ref_intervals, _ = melody_to_mir_eval(reference, tempo)
    est_intervals, _ = melody_to_mir_eval(prediction, tempo)
    matching = (
        mir_eval.transcription.match_note_onsets(
            ref_intervals, est_intervals, onset_tolerance=tolerance
        )
        if ref_notes and est_notes
        else []
    )
    errors = [est_notes[j].pitch - ref_notes[i].pitch for i, j in matching]
    exact = sum(error == 0 for error in errors)
    return {
        "matched_notes": len(matching),
        "pitch_accuracy": (_ratio(exact, len(ref_notes)) if ref_notes else None),
        "aligned_pitch_accuracy": _ratio(exact, len(matching)),
        "mean_signed_semitone_error": _mean(errors),
        "mean_absolute_semitone_error": _mean([abs(value) for value in errors]),
        "signed_semitone_counts": {
            str(key): value for key, value in sorted(Counter(errors).items())
        },
    }


def _aggregate(examples: list[dict[str, Any]]) -> dict[str, Any]:
    pairs = sum(example["aligned_pairs"] for example in examples)
    semitone_errors: list[int] = []
    onset_deviations: list[float] = []
    quartiles: dict[str, list[float]] = {
        name: [] for name in ("first", "second", "third", "fourth")
    }
    for example in examples:
        for item in example["timing_drift"]["by_reference_note_position"]:
            semitone_errors.append(item["signed_semitone_error"])
            onset_deviations.append(item["onset_deviation_beats"])
        for name, value in example["timing_drift"]["by_position_quartile"].items():
            if value is not None:
                quartiles[name].append(value)

    reference_notes = sum(example["reference_notes"] for example in examples)
    predicted_notes = sum(example["predicted_notes"] for example in examples)
    exact_matches = sum(
        example["pitch_accuracy_independent_of_timing"]["exact_pitch_matches"]
        for example in examples
    )
    octave_count = sum(example["octave_error"]["count"] for example in examples)
    harmonic_counts: Counter[str] = Counter()
    for example in examples:
        harmonic_counts.update(example["harmonic_confusion"])
    onset_matched = sum(
        example["onset_matched"]["matched_notes"] for example in examples
    )
    onset_matched_exact = sum(
        example["onset_matched"]["matched_notes"]
        * (example["onset_matched"]["aligned_pitch_accuracy"] or 0.0)
        for example in examples
    )
    return {
        "num_examples": len(examples),
        "valid_examples": sum(example["status"] == "valid" for example in examples),
        "invalid_count": sum(example["status"] != "valid" for example in examples),
        "reference_notes": reference_notes,
        "predicted_notes": predicted_notes,
        "aligned_pairs": pairs,
        "unmatched_reference_notes": reference_notes - pairs,
        "unmatched_predicted_notes": predicted_notes - pairs,
        "pitch_accuracy_independent_of_timing": {
            "exact_pitch_matches": exact_matches,
            "over_reference_notes": _ratio(exact_matches, reference_notes),
            "over_aligned_pairs": _ratio(exact_matches, pairs),
        },
        "signed_semitone_error": {
            "mean": _mean(semitone_errors),
            "median": (statistics.median(semitone_errors) if semitone_errors else None),
            "mean_absolute": _mean([abs(value) for value in semitone_errors]),
            "counts": {
                str(key): value
                for key, value in sorted(Counter(semitone_errors).items())
            },
        },
        "octave_error": {
            "count": octave_count,
            "rate": _ratio(octave_count, pairs),
        },
        "harmonic_confusion": dict(sorted(harmonic_counts.items())),
        "timing_drift": {
            "mean_onset_deviation_beats": _mean(onset_deviations),
            "mean_absolute_onset_deviation_beats": _mean(
                [abs(value) for value in onset_deviations]
            ),
            "by_position_quartile": {
                name: _mean(values) for name, values in quartiles.items()
            },
        },
        "onset_matched": {
            "matched_notes": onset_matched,
            "aligned_pitch_accuracy": _ratio(onset_matched_exact, onset_matched),
        },
    }


_QUARTILES = ("first", "second", "third", "fourth")


def _harmonic_category(error: int) -> str:
    if error == 0:
        return "unison"
    if error % 12 == 0:
        return "octave"
    interval = abs(error) % 12
    if interval == 7:
        return "fifth"
    if interval == 5:
        return "fourth"
    return "other"


def _align_notes(
    reference: list[Note], prediction: list[Note]
) -> list[tuple[int, int]]:
    """Align pitches order-preservingly, ignoring all timing information."""
    n, m = len(reference), len(prediction)
    gap = -1
    scores = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(1, n + 1):
        scores[i][0] = i * gap
    for j in range(1, m + 1):
        scores[0][j] = j * gap
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            match_score = 3 if reference[i - 1].pitch == prediction[j - 1].pitch else 0
            scores[i][j] = max(
                scores[i - 1][j - 1] + match_score,
                scores[i - 1][j] + gap,
                scores[i][j - 1] + gap,
            )

    pairs: list[tuple[int, int]] = []
    i, j = n, m
    while i > 0 or j > 0:
        if i > 0 and j > 0:
            match_score = 3 if reference[i - 1].pitch == prediction[j - 1].pitch else 0
            if scores[i][j] == scores[i - 1][j - 1] + match_score:
                pairs.append((i - 1, j - 1))
                i -= 1
                j -= 1
                continue
        if i > 0 and scores[i][j] == scores[i - 1][j] + gap:
            i -= 1
        else:
            j -= 1
    return list(reversed(pairs))


def _prediction(entry: dict[str, Any]) -> Melody:
    prediction = entry["prediction"]
    if entry["status"] != "valid":
        if prediction is not None:
            raise ValueError("invalid records must have a null prediction")
        return Melody()
    if prediction is None:
        raise ValueError("valid records must contain a parsed prediction")
    return Melody(tuple(Note(**note) for note in prediction["notes"]))


def _ratio(numerator: float, denominator: float) -> float | None:
    return None if not denominator else numerator / denominator


def _mean(values: list[float] | list[int]) -> float | None:
    return None if not values else sum(values) / len(values)


def _slope(xs: list[float], ys: list[float]) -> float | None:
    if len(xs) < 2:
        return None
    mean_x = sum(xs) / len(xs)
    mean_y = sum(ys) / len(ys)
    variance = sum((x - mean_x) ** 2 for x in xs)
    if variance == 0 or not math.isfinite(variance):
        return None
    return sum((x - mean_x) * (y - mean_y) for x, y in zip(xs, ys)) / variance


def render_error_analysis(data: dict[str, Any]) -> str:
    """Render aggregate and per-example error diagnostics as Markdown."""
    aggregate = data["aggregate"]
    lines = [
        "# LLM error analysis",
        "",
        data["evidence_status"],
        "",
        "## Aggregate",
        "",
        markdown_table(
            ("Category", "Metric", "Value"),
            (
                (
                    "Pitch",
                    "Pitch accuracy (timing-independent)",
                    _fmt(
                        aggregate["pitch_accuracy_independent_of_timing"][
                            "over_reference_notes"
                        ]
                    ),
                ),
                (
                    "Pitch",
                    "Aligned accuracy",
                    _fmt(
                        aggregate["pitch_accuracy_independent_of_timing"][
                            "over_aligned_pairs"
                        ]
                    ),
                ),
                (
                    "Pitch",
                    "Mean signed semitone error",
                    _fmt(aggregate["signed_semitone_error"]["mean"]),
                ),
                (
                    "Pitch",
                    "Mean absolute semitone error",
                    _fmt(aggregate["signed_semitone_error"]["mean_absolute"]),
                ),
                (
                    "Octave",
                    "Octave error count",
                    str(aggregate["octave_error"]["count"]),
                ),
                (
                    "Octave",
                    "Octave error rate",
                    _fmt(aggregate["octave_error"]["rate"]),
                ),
                (
                    "Timing",
                    "Mean onset deviation (beats)",
                    _fmt(aggregate["timing_drift"]["mean_onset_deviation_beats"]),
                ),
                (
                    "Timing",
                    "Mean absolute onset deviation (beats)",
                    _fmt(
                        aggregate["timing_drift"]["mean_absolute_onset_deviation_beats"]
                    ),
                ),
                (
                    "Validity",
                    "Invalid examples",
                    f"{aggregate['invalid_count']}/{aggregate['num_examples']}",
                ),
            ),
        ),
        "",
        "## Harmonic confusion",
        "",
        markdown_table(
            ("Category", "Count"),
            _harmonic_rows(aggregate["harmonic_confusion"]),
        ),
        "",
        "## Timing drift by note-position quartile",
        "",
        markdown_table(
            ("Quartile", "Mean onset deviation (beats)"),
            (
                (name, _fmt(aggregate["timing_drift"]["by_position_quartile"][name]))
                for name in _QUARTILES
            ),
        ),
        "",
        "## Per-example",
        "",
        markdown_table(
            (
                "Example",
                "Status",
                "Ref/Pred notes",
                "Pitch acc. (timing-free)",
                "Signed semitone mean",
                "Abs semitone mean",
                "Octave errors",
                "Harmonic confusion",
                "Onset drift mean (beats)",
                "Abs onset drift mean (beats)",
                "Onset-matched",
            ),
            (
                (
                    example["id"],
                    example["status"],
                    f"{example['reference_notes']}/{example['predicted_notes']}",
                    _fmt(
                        example["pitch_accuracy_independent_of_timing"][
                            "over_reference_notes"
                        ]
                    ),
                    _fmt(example["signed_semitone_error"]["mean"]),
                    _fmt(example["signed_semitone_error"]["mean_absolute"]),
                    str(example["octave_error"]["count"]),
                    _format_counts(example["harmonic_confusion"]),
                    _fmt(example["timing_drift"]["mean_onset_deviation_beats"]),
                    _fmt(
                        example["timing_drift"]["mean_absolute_onset_deviation_beats"]
                    ),
                    f"{example['onset_matched']['matched_notes']} notes, acc {_fmt(example['onset_matched']['pitch_accuracy'])}",
                )
                for example in data["examples"]
            ),
        ),
        "",
        "Per-reference-note positions, signed semitone counts, and onset deviations are retained in JSON.",
        "",
    ]
    return "\n".join(lines)


def _harmonic_rows(counts: dict[str, int]) -> list[tuple[str, str]]:
    rows = [(key, str(value)) for key, value in counts.items()]
    return rows or [("none", "0")]


def _format_counts(counts: dict[str, int]) -> str:
    return ", ".join(f"{key}:{value}" for key, value in counts.items()) or "none"


def _fmt(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.4f}"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    output_dir = args.output_dir or args.run / "error_analysis"
    try:
        data = analyze_run(args.run)
    except (OSError, ValueError, KeyError, TypeError) as error:
        parser.error(str(error))

    output_dir.mkdir(parents=True, exist_ok=True)
    write_json(data, output_dir / "error_analysis.json")
    markdown = render_error_analysis(data)
    (output_dir / "error_analysis.md").write_text(markdown, encoding="utf-8")
    print(f"Wrote {output_dir / 'error_analysis.json'}")
    print(f"Wrote {output_dir / 'error_analysis.md'}")


if __name__ == "__main__":
    main()
