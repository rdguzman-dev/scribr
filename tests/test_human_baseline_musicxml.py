"""Tests for the human-baseline MusicXML engraver."""

import sys
import types
import xml.etree.ElementTree as ET

import pytest

from experiments.human_baseline.musicxml import (
    _parts,
    _pitch_parts,
    musicxml,
    render_svg,
)
from scribr.representation import Melody, Note


def test_parts_split_durations() -> None:
    assert _parts(1) == [1]
    assert _parts(5) == [4, 1]
    assert _parts(12) == [12]
    assert _parts(20) == [16, 4]


def test_pitch_parts_use_midi_pitches() -> None:
    assert _pitch_parts(60) == ("C", 0, 4)
    assert _pitch_parts(61) == ("C", 1, 4)
    assert _pitch_parts(54) == ("F", 1, 3)


def test_musicxml_colors_missing_and_extra_notes() -> None:
    reference = Melody((Note(60, 0.0, 1.0), Note(62, 1.0, 2.0)))
    missing = [reference.notes[1]]
    extra = [Note(64, 4.0, 5.0)]

    root = ET.fromstring(musicxml("A & B", reference, missing, extra))

    assert root.findtext("work/work-title") == "A & B"
    measures = root.findall("part/measure")
    assert len(measures) == 4
    assert measures[0].findtext("attributes/divisions") == "4"

    truth_notes = [
        note
        for note in measures[0].findall("note")
        if note.find("pitch") is not None
    ]
    assert [note.get("color") for note in truth_notes] == [
        "#000000",
        "#0000ff",
    ]
    assert [note.findtext("pitch/step") for note in truth_notes] == [
        "C",
        "D",
    ]
    assert [note.findtext("voice") for note in truth_notes] == ["1", "1"]

    extra_notes = [
        note
        for note in measures[1].findall("note")
        if note.find("pitch") is not None
    ]
    assert len(extra_notes) == 1
    assert extra_notes[0].get("color") == "#ff0000"
    assert extra_notes[0].findtext("pitch/step") == "E"
    assert extra_notes[0].findtext("voice") == "2"
    assert measures[1].findtext("backup/duration") == "16"
    assert measures[1].findtext("forward/duration") == "12"


def test_render_svg_adds_legend_with_fake_verovio(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class FakeToolkit:
        def loadData(self, data: str) -> bool:
            return True

        def setOptions(self, options: dict[str, object]) -> None:
            pass

        def renderToSVG(self, page: int) -> str:
            return (
                '<svg xmlns="http://www.w3.org/2000/svg" '
                'viewBox="0 0 100 50"></svg>'
            )

    monkeypatch.setitem(
        sys.modules,
        "verovio",
        types.SimpleNamespace(toolkit=lambda: FakeToolkit()),
    )

    svg = render_svg(
        "<score-partwise/>",
        match_offsets=False,
        show_errors=False,
    )

    assert "Expected output from the dataset label." in svg
