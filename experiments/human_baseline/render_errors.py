"""Render note-level transcription errors as colored sheet music.

The truth melody is engraved on a staff. Truth notes that the approach
missed are blue, and predicted notes that do not match a truth note are
red. By default a note matches when its onset and pitch are within the
same tolerances used by the primary transcription metric; pass
`--match-offsets` to require a matching offset too.

Run the optional renderer dependencies with:

    uv run --with verovio --with cairosvg python -m \
        experiments.human_baseline.render_errors --approach all
"""

import argparse
import json
from pathlib import Path

from mir_eval.transcription import match_notes

from experiments.common.materialize import Manifest
from experiments.common.transcription import Recording, load_recording
from experiments.deep_learning.common.checkpoint import load_checkpoint
from experiments.deep_learning.logmel_cnn.pipeline import (
    build_features,
    build_model,
)
from scribr.algorithmic import AlgorithmicConfig, AlgorithmicTranscriber
from scribr.deep_learning.common import DeepLearningTranscriber
from scribr.evaluation import (
    DEFAULT_OFFSET_MIN_TOLERANCE_SECONDS,
    DEFAULT_OFFSET_RATIO,
    DEFAULT_ONSET_TOLERANCE_SECONDS,
    DEFAULT_PITCH_TOLERANCE_CENTS,
    melody_to_mir_eval,
)
from scribr.representation import Melody, Note, melody_from_text

from .musicxml import musicxml, render
from .paths import (
    DEFAULT_OUTPUT_DIR,
    MANIFEST,
    PACKAGE_DIR,
    TRANSCRIPTIONS_DIR,
)

_ALGORITHMIC_REPORT = (
    PACKAGE_DIR.parent
    / "algorithmic"
    / "artifacts"
    / "human-baseline"
    / "report.json"
)
_LOGMEL_CHECKPOINT = (
    PACKAGE_DIR.parent
    / "deep_learning"
    / "logmel_cnn"
    / "artifacts"
    / "logmel-cnn-tuning-20261203-233435"
    / "final"
    / "best.pt"
)
_QWEN_PREDICTIONS = (
    PACKAGE_DIR.parent
    / "llm"
    / "results"
    / "human_baseline_20"
    / "predictions"
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--example-id",
        default="819-electric_guitar",
        help="manifest example ID to render",
    )
    parser.add_argument(
        "--approach",
        action="append",
        choices=("human", "pyin", "logmel", "qwen", "all"),
        help="approach to render; repeat for more than one (default: all)",
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=MANIFEST,
        help="materialized human-baseline manifest",
    )
    parser.add_argument(
        "--algorithmic-report",
        type=Path,
        default=_ALGORITHMIC_REPORT,
        help="pYIN report whose parameters to reuse",
    )
    parser.add_argument(
        "--logmel-checkpoint",
        type=Path,
        default=_LOGMEL_CHECKPOINT,
        help="log-mel CNN checkpoint",
    )
    parser.add_argument(
        "--qwen-predictions",
        type=Path,
        default=_QWEN_PREDICTIONS,
        help="directory of saved Qwen prediction text files",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="directory for the generated SVG and PNG files",
    )
    parser.add_argument(
        "--match-offsets",
        action="store_true",
        help="also require offsets to match; default ignores offsets",
    )
    parser.add_argument(
        "--device",
        default="cpu",
        help="torch device for the log-mel CNN",
    )
    args = parser.parse_args()

    approaches = args.approach or ["all"]
    if "all" in approaches:
        approaches = ["human", "pyin", "logmel", "qwen"]

    manifest = Manifest.load(args.manifest)
    tempo = manifest.config.synthesis.tempo
    recording = load_recording(manifest, args.manifest.parent, args.example_id)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    for approach in approaches:
        label, estimate = _transcribe(
            approach,
            recording,
            tempo=tempo,
            algorithmic_report=args.algorithmic_report,
            logmel_checkpoint=args.logmel_checkpoint,
            qwen_predictions=args.qwen_predictions,
            device=args.device,
        )
        missing, extra = _note_errors(
            recording.reference,
            estimate,
            tempo=tempo,
            match_offsets=args.match_offsets,
        )
        title = (
            f"{args.example_id} - {label} "
            f"(missing {len(missing)}, extra {len(extra)})"
        )
        document = musicxml(
            title,
            recording.reference,
            missing,
            extra,
        )
        slug = {
            "human": "human",
            "pyin": "pyin",
            "logmel": "logmel-cnn",
            "qwen": "qwen",
        }[approach]
        stem = f"{args.example_id}__{slug}"
        svg_path = args.output_dir / f"{stem}.svg"
        png_path = args.output_dir / f"{stem}.png"
        render(document, svg_path, png_path, match_offsets=args.match_offsets)
        print(
            f"{label}: {len(missing)} missing, {len(extra)} extra -> "
            f"{png_path}"
        )


def _transcribe(
    approach: str,
    recording: Recording,
    *,
    tempo: float,
    algorithmic_report: Path,
    logmel_checkpoint: Path,
    qwen_predictions: Path,
    device: str,
) -> tuple[str, Melody]:
    if approach == "human":
        path = TRANSCRIPTIONS_DIR / f"{recording.example_id}.txt"
        return "Human", melody_from_text(path.read_text(encoding="utf-8"))

    if approach == "pyin":
        parameters = json.loads(algorithmic_report.read_text(encoding="utf-8"))[
            "parameters"
        ]
        transcriber = AlgorithmicTranscriber(AlgorithmicConfig(**parameters))
        return (
            "pYIN",
            transcriber.transcribe(
                recording.audio, recording.sample_rate, tempo
            ),
        )

    if approach == "logmel":
        config, features, model = load_checkpoint(
            logmel_checkpoint,
            build_features=build_features,
            build_model=build_model,
        )
        transcriber = DeepLearningTranscriber(
            model,
            features,
            training_tempo=config.synthesis.tempo,
            device=device,
        )
        return (
            "Log-mel CNN",
            transcriber.transcribe(
                recording.audio, recording.sample_rate, tempo
            ),
        )

    if approach == "qwen":
        path = qwen_predictions / f"{recording.example_id}.txt"
        return "Qwen", melody_from_text(path.read_text(encoding="utf-8"))

    raise ValueError(f"unknown approach {approach!r}")


def _note_errors(
    reference: Melody,
    estimate: Melody,
    *,
    tempo: float,
    match_offsets: bool,
) -> tuple[list[Note], list[Note]]:
    if not reference.notes or not estimate.notes:
        return list(reference.notes), list(estimate.notes)

    ref_intervals, ref_pitches = melody_to_mir_eval(reference, tempo)
    est_intervals, est_pitches = melody_to_mir_eval(estimate, tempo)
    pairs = match_notes(
        ref_intervals,
        ref_pitches,
        est_intervals,
        est_pitches,
        onset_tolerance=DEFAULT_ONSET_TOLERANCE_SECONDS,
        pitch_tolerance=DEFAULT_PITCH_TOLERANCE_CENTS,
        offset_ratio=DEFAULT_OFFSET_RATIO if match_offsets else None,
        offset_min_tolerance=DEFAULT_OFFSET_MIN_TOLERANCE_SECONDS,
    )
    matched_reference = {ref_index for ref_index, _ in pairs}
    matched_estimate = {est_index for _, est_index in pairs}
    reference_notes = sorted(
        reference.notes, key=lambda note: (note.onset, note.pitch)
    )
    estimate_notes = sorted(
        estimate.notes, key=lambda note: (note.onset, note.pitch)
    )
    missing = [
        note
        for index, note in enumerate(reference_notes)
        if index not in matched_reference
    ]
    extra = [
        note
        for index, note in enumerate(estimate_notes)
        if index not in matched_estimate
    ]
    return missing, extra


if __name__ == "__main__":
    main()
