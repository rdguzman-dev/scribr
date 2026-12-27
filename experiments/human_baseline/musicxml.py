"""Engrave a melody as MusicXML and render it to SVG and PNG.

The truth melody is engraved in black. Truth notes in `missing` are blue
and predictions in `extra` are red. Rendering needs the optional
`verovio` and `cairosvg` packages, so those imports happen inside
`render`; building the MusicXML document has no optional dependencies.
"""

import math
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from itertools import pairwise
from pathlib import Path

from scribr.representation import (
    STEPS_PER_BAR,
    STEPS_PER_QUARTER_NOTE,
    Melody,
    Note,
)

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


def musicxml(
    title: str,
    reference: Melody,
    missing: list[Note],
    extra: list[Note],
) -> str:
    """Return a MusicXML score with the transcription errors colored.

    Args:
        title: Work title shown in the score.
        reference: Truth melody, engraved as the upper voice.
        missing: Truth notes to color blue.
        extra: Predicted notes without a truth match, engraved as the
            lower voice in red.

    Returns:
        A MusicXML 4.0 partwise document.
    """
    end = max([reference.duration, *(note.offset for note in extra)])
    beats_per_bar = STEPS_PER_BAR // STEPS_PER_QUARTER_NOTE
    measures = max(4, math.ceil(end / beats_per_bar))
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
                f"<divisions>{STEPS_PER_QUARTER_NOTE}</divisions>"
                "<key><fifths>0</fifths></key>"
                f"<time><beats>{beats_per_bar}</beats>"
                "<beat-type>4</beat-type></time>"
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
                f"<backup><duration>{STEPS_PER_BAR}</duration></backup>"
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
        start = round(note.onset * STEPS_PER_QUARTER_NOTE)
        end = round(note.offset * STEPS_PER_QUARTER_NOTE)
        end = max(end, start + 1)

        for measure_index in range(measures):
            measure_start = measure_index * STEPS_PER_BAR
            measure_end = measure_start + STEPS_PER_BAR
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

    if position < STEPS_PER_BAR:
        gap = STEPS_PER_BAR - position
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


def render_svg(
    musicxml: str,
    *,
    match_offsets: bool,
    show_errors: bool = True,
) -> str:
    """Engrave `musicxml` to an SVG string with Verovio.

    Args:
        musicxml: MusicXML document to engrave.
        match_offsets: Whether the legend says offsets were required.
        show_errors: Whether the legend describes the error colors.

    Returns:
        The engraved SVG document.
    """
    import verovio  # ty: ignore[import-not-found]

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
    return _add_legend(
        toolkit.renderToSVG(1),
        match_offsets=match_offsets,
        show_errors=show_errors,
    )


def render(
    musicxml: str,
    svg_path: Path,
    png_path: Path,
    *,
    match_offsets: bool,
    show_errors: bool = True,
) -> None:
    """Engrave `musicxml` and write SVG and PNG files.

    Args:
        musicxml: MusicXML document to engrave.
        svg_path: Destination for the SVG output.
        png_path: Destination for the PNG output.
        match_offsets: Whether the legend says offsets were required.
        show_errors: Whether the legend describes the error colors.
    """
    svg = render_svg(
        musicxml,
        match_offsets=match_offsets,
        show_errors=show_errors,
    )
    svg_path.write_text(svg, encoding="utf-8")

    import cairosvg  # ty: ignore[import-not-found]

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
