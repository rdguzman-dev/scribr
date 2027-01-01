"""Versioned output-format parsers produce canonical melodies offline."""

import pytest

from scribr.llm.table import parse_response_for_version
from scribr.representation import Melody, Note


def test_midi_events_parse_and_quantize() -> None:
    text = "midi onset offset\n60 0.24 0.76\n64 1.0 1.5\n"
    assert parse_response_for_version("v4-midi-events", text, 4) == Melody(
        (Note(60, 0.25, 0.75), Note(64, 1.0, 1.5))
    )
    assert parse_response_for_version(
        "v4-midi-events", text, 4, quantize=False
    ) == Melody((Note(60, 0.24, 0.76), Note(64, 1.0, 1.5)))


def test_midi_events_header_only_is_silence() -> None:
    assert (
        parse_response_for_version("v4-midi-events", "midi onset offset", 4) == Melody()
    )


@pytest.mark.parametrize(
    "text",
    [
        "",
        "60 0 1",
        "midi onset offset\nC4 0 1",
        "midi onset offset\n60 0",
        "midi onset offset\n60 1 1",
        "midi onset offset\n20 0 1",
        "midi onset offset\n60 0 5",
        "midi onset offset\n64 1 2\n60 0 1",
    ],
)
def test_midi_events_reject_invalid_tables(text: str) -> None:
    with pytest.raises(ValueError):
        parse_response_for_version("v4-midi-events", text, 4)


def test_step_events_parse_integer_steps_and_origin() -> None:
    text = "midi onset_step offset_step\n60 0 4\n67 6 8\n"
    melody = parse_response_for_version(
        "v5-step-events", text, 3, time_origin_beats=0.25
    )
    assert melody == Melody((Note(60, 0.25, 1.25), Note(67, 1.75, 2.25)))
    assert (
        parse_response_for_version("v5-step-events", "midi onset_step offset_step", 3)
        == Melody()
    )


@pytest.mark.parametrize(
    "text",
    [
        "midi onset offset\n60 0 4",
        "midi onset_step offset_step\n60.0 0 4",
        "midi onset_step offset_step\n60 -1 4",
        "midi onset_step offset_step\n60 4 4",
        "midi onset_step offset_step\n60 0 4",
    ],
)
def test_step_events_reject_invalid_tables(text: str) -> None:
    with pytest.raises(ValueError):
        parse_response_for_version("v5-step-events", text, 0.5)


def test_step_tokens_decode_fixed_64_step_sequence() -> None:
    tokens = ["60", "128", "129", "67", "129"] + ["129"] * 59
    melody = parse_response_for_version("v6-step-tokens", " ".join(tokens), 16)
    assert melody == Melody((Note(60, 0.0, 0.5), Note(67, 0.75, 1.0)))
    assert (
        parse_response_for_version(
            "v6-step-tokens", " ".join(tokens), 16, quantize=False
        )
        == melody
    )
    silence = parse_response_for_version("v6-step-tokens", " ".join(["129"] * 64), 16)
    assert silence == Melody()


@pytest.mark.parametrize(
    "text",
    [
        "",
        " ".join(["129"] * 63),
        " ".join(["129"] * 65),
        " ".join(["128"] + ["129"] * 63),
        " ".join(["20"] + ["129"] * 63),
    ],
)
def test_step_tokens_reject_invalid_sequences(text: str) -> None:
    with pytest.raises(ValueError):
        parse_response_for_version("v6-step-tokens", text, 16)


def test_unknown_format_comes_from_registry() -> None:
    with pytest.raises(ValueError, match="unknown prompt version"):
        parse_response_for_version("missing", "anything", 4)
