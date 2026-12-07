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
import math
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from itertools import pairwise
from pathlib import Path

import torch
import verovio
from mir_eval.transcription import match_notes

from experiments.common.materialize import Manifest
from experiments.common.transcription import Recording, load_recordings
from experiments.deep_learning.common.spec import TrainingConfig
from experiments.deep_learning.logmel_cnn.pipeline import (
    build_features,
    build_model,
)
from scribr.algorithmic import AlgorithmicConfig, AlgorithmicTranscriber
from scribr.deep_learning.common import DeepLearningTranscriber
from scribr.evaluation import melody_to_mir_eval
from scribr.representation import Melody, Note, melody_from_text

_DIR = Path(__file__).resolve().parent
_ARTIFACTS = _DIR / "artifacts"
_MANIFEST = _ARTIFACTS / "manifest.json"
_ALGORITHMIC_REPORT = (
    _DIR.parent / "algorithmic" / "artifacts" / "human-baseline" / "report.json"
)
_LOGMEL_CHECKPOINT = (
    _DIR.parent
    / "deep_learning"
    / "logmel_cnn"
    / "artifacts"
    / "logmel-cnn-tuning-20261203-233435"
    / "final"
    / "best.pt"
)
_QWEN_PREDICTIONS = (
    _DIR.parent / "llm" / "results" / "human_baseline_20" / "predictions"
)
_HUMAN_TRANSCRIPTIONS = _DIR / "transcriptions"
_DEFAULT_OUTPUT = _ARTIFACTS / "error-overlays"

_ONSET_TOLERANCE_SECONDS = 0.05
_PITCH_TOLERANCE_CENTS = 50.0
_OFFSET_RATIO = 0.2
_OFFSET_MIN_TOLERANCE_SECONDS = 0.05
_STEPS_PER_BEAT = 4
_STEPS_PER_MEASURE = 16
_BLACK = "#000000"
_BLUE = "#0000ff"
_RED = "#ff0000"
_DURATION_TYPES = {
    1: ("16th", 0),
    2: ("eighth", 0),
    3: ("eighth", 1),
    4: ("quarter", 0),
    6: ("quarter", 1),
    8: ("half", 0),
    12: ("half", 1),
    16: ("whole", 0),
}
_DURATION_PARTS = (16, 12, 8, 6, 4, 3, 2, 1)
_PITCH_PARTS = {
    0: ("C", 0),
    1: ("C", 1),
    2: ("D", 0),
    3: ("D", 1),
    4: ("E", 0),
    5: ("F", 0),
    6: ("F", 1),
    7: ("G", 0),
    8: ("G", 1),
    9: ("A", 0),
    10: ("A", 1),
    11: ("B", 0),
}


@dataclass(frozen=True, slots=True)
class _Segment:
    start: int
    end: int
    note: Note
    color: str
    tie_from_previous: bool = False
    tie_to_next: bool = False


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
        default=_MANIFEST,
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
        default=_DEFAULT_OUTPUT,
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
    recording = _load_recording(manifest, args.manifest.parent, args.example_id)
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
        musicxml = _musicxml(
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
        _render(musicxml, svg_path, png_path, match_offsets=args.match_offsets)
        print(
            f"{label}: {len(missing)} missing, {len(extra)} extra -> "
            f"{png_path}"
        )


def _load_recording(
    manifest: Manifest, artifacts_dir: Path, example_id: str
) -> Recording:
    for recording in load_recordings(manifest, artifacts_dir):
        if recording.example_id == example_id:
            return recording

    raise ValueError(f"{example_id!r} is not in {artifacts_dir.parent}")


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
        path = _HUMAN_TRANSCRIPTIONS / f"{recording.example_id}.txt"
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
        payload = torch.load(
            logmel_checkpoint, map_location="cpu", weights_only=True
        )
        config = TrainingConfig.from_dict(payload["config"])
        features = build_features(config.features)
        model = build_model(config.model, config.features)
        model.load_state_dict(payload["model_state_dict"])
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
        onset_tolerance=_ONSET_TOLERANCE_SECONDS,
        pitch_tolerance=_PITCH_TOLERANCE_CENTS,
        offset_ratio=_OFFSET_RATIO if match_offsets else None,
        offset_min_tolerance=_OFFSET_MIN_TOLERANCE_SECONDS,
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


def _musicxml(
    title: str,
    reference: Melody,
    missing: list[Note],
    extra: list[Note],
) -> str:
    end = max([reference.duration, *(note.offset for note in extra)])
    measures = max(4, math.ceil(end / 4))
    missing_notes = set(missing)
    truth = [
        (note, _BLUE if note in missing_notes else _BLACK)
        for note in reference.notes
    ]
    false_notes = [(note, _RED) for note in extra]
    truth_measures = _segments_by_measure(truth, measures)
    false_measures = _segments_by_measure(false_notes, measures)

    body = []
    for measure_index in range(measures):
        body.append(f'<measure number="{measure_index + 1}">')

        if measure_index == 0:
            body.append(
                "<attributes>"
                "<divisions>4</divisions>"
                "<key><fifths>0</fifths></key>"
                "<time><beats>4</beats><beat-type>4</beat-type></time>"
                "<clef><sign>G</sign><line>2</line></clef>"
                "</attributes>"
            )

        accidentals: dict[tuple[str, int], int] = {}
        truth_segments = truth_measures.get(measure_index, [])
        body.extend(
            _measure_voice(
                truth_segments,
                voice=1,
                stem="up",
                accidentals=accidentals,
            )
        )
        false_segments = false_measures.get(measure_index, [])

        if false_segments:
            body.append(
                f"<backup><duration>{_STEPS_PER_MEASURE}</duration></backup>"
            )
            body.extend(
                _measure_voice(
                    false_segments,
                    voice=2,
                    stem="down",
                    accidentals=accidentals,
                    print_rests=False,
                )
            )

        body.append("</measure>")

    escaped_title = (
        title.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    )
    return (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        "<!DOCTYPE score-partwise PUBLIC "
        '"-//Recordare//DTD MusicXML 4.0 Partwise//EN" '
        '"http://www.musicxml.org/dtds/partwise.dtd">\n'
        '<score-partwise version="4.0">'
        f"<work><work-title>{escaped_title}</work-title></work>"
        "<part-list><score-part id=\"P1\"><part-name></part-name>"
        "</score-part></part-list>"
        '<part id="P1">'
        + "".join(body)
        + "</part></score-partwise>"
    )


def _segments_by_measure(
    events: list[tuple[Note, str]], measures: int
) -> dict[int, list[_Segment]]:
    segments: dict[int, list[_Segment]] = {}

    for note, color in events:
        start = round(note.onset * _STEPS_PER_BEAT)
        end = round(note.offset * _STEPS_PER_BEAT)
        end = max(end, start + 1)

        for measure_index in range(measures):
            measure_start = measure_index * _STEPS_PER_MEASURE
            measure_end = measure_start + _STEPS_PER_MEASURE
            segment_start = max(start, measure_start)
            segment_end = min(end, measure_end)

            if segment_start >= segment_end:
                continue

            segments.setdefault(measure_index, []).append(
                _Segment(
                    start=segment_start - measure_start,
                    end=segment_end - measure_start,
                    note=note,
                    color=color,
                    tie_from_previous=start < measure_start,
                    tie_to_next=end > measure_end,
                )
            )

    for measure_segments in segments.values():
        measure_segments.sort(key=lambda segment: segment.start)
        for previous, current in pairwise(measure_segments):
            if current.start < previous.end:
                raise ValueError(
                    "notes overlap in one voice; cannot render a single "
                    "monophonic staff"
                )

    return segments


def _measure_voice(
    segments: list[_Segment],
    *,
    voice: int,
    stem: str,
    accidentals: dict[tuple[str, int], int],
    print_rests: bool = True,
) -> list[str]:
    elements = []
    position = 0

    for segment in segments:
        if position < segment.start:
            gap = segment.start - position
            elements.extend(
                _rest(gap, voice=voice)
                if print_rests
                else _forward(gap, voice=voice)
            )

        elements.extend(
            _note(
                segment,
                voice=voice,
                stem=stem,
                accidentals=accidentals,
            )
        )
        position = segment.end

    if position < _STEPS_PER_MEASURE:
        gap = _STEPS_PER_MEASURE - position
        elements.extend(
            _rest(gap, voice=voice)
            if print_rests
            else _forward(gap, voice=voice)
        )

    return elements


def _forward(duration: int, *, voice: int) -> list[str]:
    return [
        (
            f"<forward><duration>{duration}</duration>"
            f"<voice>{voice}</voice></forward>"
        )
    ]


def _note(
    segment: _Segment,
    *,
    voice: int,
    stem: str,
    accidentals: dict[tuple[str, int], int],
) -> list[str]:
    parts = _parts(segment.end - segment.start)
    elements = []

    for index, duration in enumerate(parts):
        tie_stop = segment.tie_from_previous or index > 0
        tie_start = segment.tie_to_next or index < len(parts) - 1
        note_type, dots = _DURATION_TYPES[duration]
        step, alter, octave = _pitch_parts(segment.note.pitch)
        key = (step, octave)
        previous = accidentals.get(key, 0)
        accidental = ""
        if alter != previous:
            if alter == 1:
                accidental = "<accidental>sharp</accidental>"
            elif alter == -1:
                accidental = "<accidental>flat</accidental>"
            else:
                accidental = "<accidental>natural</accidental>"
            accidentals[key] = alter
        tie = ""
        notation = ""

        if tie_stop:
            tie += '<tie type="stop"/>'
            notation += '<tied type="stop"/>'

        if tie_start:
            tie += '<tie type="start"/>'
            notation += '<tied type="start"/>'

        notation_xml = (
            f"<notations>{notation}</notations>" if notation else ""
        )
        dot_xml = "<dot/>" * dots
        elements.append(
            f'<note color="{segment.color}">'
            f"<pitch><step>{step}</step><alter>{alter}</alter>"
            f"<octave>{octave}</octave></pitch>"
            f"{accidental}<duration>{duration}</duration>"
            f"{tie}<voice>{voice}</voice><type>{note_type}</type>"
            f"{dot_xml}<stem>{stem}</stem>{notation_xml}</note>"
        )

    return elements


def _rest(duration: int, *, voice: int) -> list[str]:
    elements = []

    for part in _parts(duration):
        note_type, dots = _DURATION_TYPES[part]
        elements.append(
            "<note><rest/>"
            f"<duration>{part}</duration><voice>{voice}</voice>"
            f"<type>{note_type}</type>{'<dot/>' * dots}</note>"
        )

    return elements


def _parts(duration: int) -> list[int]:
    parts = []

    for part in _DURATION_PARTS:
        while duration >= part:
            parts.append(part)
            duration -= part

    if duration:
        raise ValueError(f"cannot split duration {duration}")

    return parts


def _pitch_parts(pitch: int) -> tuple[str, int, int]:
    octave, pitch_class = divmod(pitch, 12)
    step, alter = _PITCH_PARTS[pitch_class]
    return step, alter, octave - 1


def _render(
    musicxml: str,
    svg_path: Path,
    png_path: Path,
    *,
    match_offsets: bool,
    show_errors: bool = True,
) -> None:
    toolkit = verovio.toolkit()
    if not toolkit.loadData(musicxml):
        raise ValueError("verovio could not load the generated MusicXML")
    toolkit.setOptions(
        {
            "adjustPageHeight": True,
            "footer": "none",
            "pageHeight": 900,
            "pageWidth": 2400,
            "scale": 50,
            "svgViewBox": True,
        }
    )
    svg = _add_legend(
        toolkit.renderToSVG(1),
        match_offsets=match_offsets,
        show_errors=show_errors,
    )
    svg_path.write_text(svg, encoding="utf-8")

    import cairosvg

    view_box = ET.fromstring(svg).attrib["viewBox"].split()
    width = float(view_box[2])
    cairosvg.svg2png(
        bytestring=svg.encode("utf-8"),
        write_to=str(png_path),
        output_width=max(1200, round(width * 2)),
        background_color="white",
    )


def _add_legend(
    svg: str, *, match_offsets: bool, show_errors: bool = True
) -> str:
    ET.register_namespace("", "http://www.w3.org/2000/svg")
    root = ET.fromstring(svg)
    _, _, width, height = (
        float(value) for value in root.attrib["viewBox"].split()
    )
    extra_height = 54 if show_errors else 28
    root.set("viewBox", f"0 0 {width} {height + extra_height}")
    namespace = "{http://www.w3.org/2000/svg}"

    if show_errors:
        entries = (
            (0.03, _BLACK, "black: correct truth"),
            (0.28, _BLUE, "blue: missing truth"),
            (0.53, _RED, "red: extra prediction"),
        )
        for x, color, label in entries:
            text = ET.SubElement(
                root,
                f"{namespace}text",
                {
                    "x": str(width * x),
                    "y": str(height + 20),
                    "fill": color,
                    "font-family": "DejaVu Sans",
                    "font-size": "14",
                },
            )
            text.text = label

        rule_text = (
            "Matched by onset and pitch within the evaluation tolerances; "
            + ("offsets required." if match_offsets else "offsets ignored.")
        )
        rule_y = height + 42
    else:
        rule_text = "Expected output from the dataset label."
        rule_y = height + 20

    rule = ET.SubElement(
        root,
        f"{namespace}text",
        {
            "x": str(width * 0.03),
            "y": str(rule_y),
            "fill": "#444444",
            "font-family": "DejaVu Sans",
            "font-size": "11",
        },
    )
    rule.text = rule_text
    return ET.tostring(root, encoding="unicode")


if __name__ == "__main__":
    main()
