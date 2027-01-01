"""Prompting and validation for the shared CSV-like melody format."""

import math
import re

from scribr.representation import (
    DATASET_MAX_PITCH,
    DATASET_MIN_PITCH,
    NOTE_OFF_TOKEN,
    STEPS_PER_QUARTER_NOTE,
    Melody,
    Note,
    decode_pitch_sequence,
    melody_from_text,
    quantize_melody,
)

_FENCE_HEADERS = ("```", "```csv", "```text")
_INTEGER = re.compile(r"[+-]?\d+")
_SEPARATORS = re.compile(r"[\s,]+")
_PITCH_SEQUENCE_LENGTH = 64
_HOLD_TOKEN = 128


def parse_response(
    text: str,
    duration_beats: float,
    *,
    quantize: bool = True,
    time_origin_beats: float = 0.0,
) -> Melody:
    """Parse and validate a model table before optional 0.25-beat rounding.

    A header-only response denotes silence. An absent response is an error.
    A single Markdown fence is tolerated, but prose and invalid rows are not.

    Args:
        text: Completed model response in the shared note-table format.
        duration_beats: Maximum allowed note offset, including audio tails.
        quantize: Round times to the dataset's 16th-note grid.
        time_origin_beats: Leading silence removed from the supplied audio.
            Restore this origin before quantizing onto the original grid.

    Returns:
        A chronological, non-overlapping canonical `Melody`.

    Raises:
        ValueError: If the response is absent, malformed, out of range,
            unordered, overlapping, or extends beyond the audio.
    """
    _validate_duration_and_origin(duration_beats, time_origin_beats)

    table = _strip_fence(text)
    if not table:
        raise ValueError("empty model response; silence requires the header")

    melody = melody_from_text(table)
    return _finish_melody(
        melody,
        duration_beats,
        quantize=quantize,
        time_origin_beats=time_origin_beats,
    )


def parse_response_for_version(
    version: str,
    text: str,
    duration_beats: float,
    *,
    quantize: bool = True,
    time_origin_beats: float = 0.0,
) -> Melody:
    """Parse a response in the output format declared by `version`."""
    from .prompts import get_prompt_version

    output_format = get_prompt_version(version).output_format
    if output_format == "note_table":
        return parse_response(
            text,
            duration_beats,
            quantize=quantize,
            time_origin_beats=time_origin_beats,
        )
    if output_format == "midi_events":
        return _parse_midi_events(
            text,
            duration_beats,
            quantize=quantize,
            time_origin_beats=time_origin_beats,
        )
    if output_format == "step_events":
        return _parse_step_events(
            text,
            duration_beats,
            quantize=quantize,
            time_origin_beats=time_origin_beats,
        )
    if output_format == "step_tokens":
        return _parse_step_tokens(
            text,
            duration_beats,
            quantize=quantize,
            time_origin_beats=time_origin_beats,
        )
    raise ValueError(f"unknown output format {output_format!r}")


def _parse_midi_events(
    text: str,
    duration_beats: float,
    *,
    quantize: bool,
    time_origin_beats: float,
) -> Melody:
    _validate_duration_and_origin(duration_beats, time_origin_beats)
    rows = _format_rows(
        text,
        expected_header=("midi", "onset", "offset"),
        empty_message="empty model response; silence requires the header",
    )
    notes: list[Note] = []
    for fields in rows:
        if len(fields) != 3:
            raise ValueError("each MIDI event row must have 3 fields")
        pitch = _parse_integer(fields[0], "pitch")
        onset = _parse_finite_float(fields[1], "onset")
        offset = _parse_finite_float(fields[2], "offset")
        notes.append(Note(pitch, onset, offset))

    return _finish_melody(
        Melody(tuple(notes)),
        duration_beats,
        quantize=quantize,
        time_origin_beats=time_origin_beats,
    )


def _parse_step_events(
    text: str,
    duration_beats: float,
    *,
    quantize: bool,
    time_origin_beats: float,
) -> Melody:
    _validate_duration_and_origin(duration_beats, time_origin_beats)
    rows = _format_rows(
        text,
        expected_header=("midi", "onset_step", "offset_step"),
        empty_message="empty model response; silence requires the header",
    )
    notes: list[Note] = []
    for fields in rows:
        if len(fields) != 3:
            raise ValueError("each step event row must have 3 fields")
        pitch = _parse_integer(fields[0], "pitch")
        onset_step = _parse_integer(fields[1], "onset_step")
        offset_step = _parse_integer(fields[2], "offset_step")
        if onset_step < 0 or offset_step < 0:
            raise ValueError("step indices must be non-negative")
        if offset_step <= onset_step:
            raise ValueError("offset_step must be greater than onset_step")
        notes.append(
            Note(
                pitch,
                onset_step / STEPS_PER_QUARTER_NOTE,
                offset_step / STEPS_PER_QUARTER_NOTE,
            )
        )

    return _finish_melody(
        Melody(tuple(notes)),
        duration_beats,
        quantize=quantize,
        time_origin_beats=time_origin_beats,
    )


def _parse_step_tokens(
    text: str,
    duration_beats: float,
    *,
    quantize: bool,
    time_origin_beats: float,
) -> Melody:
    _validate_duration_and_origin(duration_beats, time_origin_beats)
    table = _strip_fence(text)
    if not table:
        raise ValueError("empty model response; expected 64 step tokens")
    token_fields = [field for field in _SEPARATORS.split(table) if field]
    if len(token_fields) != _PITCH_SEQUENCE_LENGTH:
        raise ValueError(
            f"expected exactly {_PITCH_SEQUENCE_LENGTH} step tokens, "
            f"got {len(token_fields)}"
        )
    tokens = tuple(_parse_integer(field, "token") for field in token_fields)
    active: int | None = None
    for token in tokens:
        if token == _HOLD_TOKEN:
            if active is None:
                raise ValueError("hold token without an active note")
            continue
        if token == NOTE_OFF_TOKEN:
            active = None
            continue
        if not DATASET_MIN_PITCH <= token <= DATASET_MAX_PITCH:
            raise ValueError(f"invalid dataset pitch token {token}")
        active = token

    return _finish_melody(
        Melody(decode_pitch_sequence(tokens)),
        duration_beats,
        quantize=quantize,
        time_origin_beats=time_origin_beats,
    )


def _validate_duration_and_origin(
    duration_beats: float, time_origin_beats: float
) -> None:
    if not math.isfinite(duration_beats) or duration_beats < 0:
        raise ValueError("duration_beats must be finite and non-negative")
    if not math.isfinite(time_origin_beats) or time_origin_beats < 0:
        raise ValueError("time_origin_beats must be finite and non-negative")


def _strip_fence(text: str) -> str:
    table = text.strip()
    lines = table.splitlines()
    if lines and lines[0].strip().lower() in _FENCE_HEADERS:
        if len(lines) < 3 or lines[-1].strip() != "```":
            raise ValueError("incomplete table fence")
        table = "\n".join(lines[1:-1]).strip()
    return table


def _format_rows(
    text: str,
    *,
    expected_header: tuple[str, ...],
    empty_message: str,
) -> list[list[str]]:
    table = _strip_fence(text)
    if not table:
        raise ValueError(empty_message)
    lines = [line.strip() for line in table.splitlines() if line.strip()]
    header = tuple(
        field.lower() for field in _SEPARATORS.split(lines[0]) if field
    )
    if header != expected_header:
        raise ValueError(
            "expected header " + " ".join(expected_header)
        )
    rows = [
        [field for field in _SEPARATORS.split(line) if field]
        for line in lines[1:]
    ]
    return rows


def _parse_integer(value: str, label: str) -> int:
    if not _INTEGER.fullmatch(value):
        raise ValueError(f"{label} {value!r} is not an integer")
    return int(value)


def _parse_finite_float(value: str, label: str) -> float:
    try:
        parsed = float(value)
    except ValueError:
        raise ValueError(f"{label} {value!r} is not a number") from None
    if not math.isfinite(parsed):
        raise ValueError(f"{label} must be finite")
    return parsed


def _finish_melody(
    melody: Melody,
    duration_beats: float,
    *,
    quantize: bool,
    time_origin_beats: float,
) -> Melody:
    previous_offset = 0.0
    for note in melody:
        if not DATASET_MIN_PITCH <= note.pitch <= DATASET_MAX_PITCH:
            raise ValueError("pitch is outside the dataset range A0-C8")
        if note.onset < previous_offset:
            raise ValueError("notes must be ordered and non-overlapping")
        if note.offset > duration_beats + 1e-6:
            raise ValueError("note extends beyond the audio duration")
        previous_offset = note.offset

    if time_origin_beats:
        melody = Melody(
            tuple(
                Note(
                    note.pitch,
                    note.onset + time_origin_beats,
                    note.offset + time_origin_beats,
                )
                for note in melody
            )
        )

    if not quantize:
        return melody

    return quantize_melody(
        melody, duration_beats + time_origin_beats, tolerance=1e-6
    )
