"""Immutable, single-change prompts for reproducible audio experiments."""

from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType

from scribr.representation import DATASET_MAX_PITCH, DATASET_MIN_PITCH

DEFAULT_PROMPT_VERSION = "v0"

_BASE = """Transcribe the attached monophonic instrumental audio precisely.
Return only a CSV-like table with this header:
pitch, onset, offset
Each following row must contain a scientific pitch name (C4 is MIDI 60,
F#3 and Bb5 are valid), onset, and offset. Pitches must be in A0-C8
(MIDI {minimum}-{maximum}).
Times are quarter-note beats from the FIRST AUDIO SAMPLE, not seconds.
Tempo is {tempo:.12g} BPM; beats = seconds * {tempo:.12g} / 60.
Audio duration is {duration_beats:.12g} beats. All times must be finite,
0 <= onset < offset <= {duration_beats:.12g}.
Use decimal numbers and one row per note, ordered by onset, without overlap.
Preserve initial rests, gaps, and separate re-attacks of the same pitch.
Estimate actual note releases; do not transcribe reverberation or instrument
release tails as extra notes. Do not force timings onto a grid.
For silence, return ONLY the header. Do not include explanations, Markdown,
JSON, MIDI data, or extra columns."""

_TIMING = (
    "\n"
    "Timing check: the attached file is {duration_seconds:.9g} seconds long,\n"
    "which equals {duration_beats:.9g} quarter-note beats at "
    "{tempo:.9g} BPM.\n"
    "One second equals {beats_per_second:.9g} beats. A timestamp of 0.5 "
    "seconds equals\n"
    "{half_second_beats:.9g} beats; a timestamp of 1.0 seconds equals "
    "{beats_per_second:.9g} beats.\n"
    "Use the first FILE SAMPLE as beat zero, including all initial silence.\n"
    "Do not shift the first note to zero unless it starts at the first "
    "sample.\n"
    "Do not shorten note durations by returning seconds instead of beats.\n"
    "Check the timestamp conversion before returning the table."
)


@dataclass(frozen=True, slots=True)
class PromptVersion:
    """A scored template must be retained unchanged, even when it loses."""

    change: str
    hypothesis: str
    templates: Mapping[str, str]

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "templates", MappingProxyType(dict(self.templates))
        )


def _templates(base: str) -> dict[str, str]:
    # Preserve historical text; OpenAI shares Gemini's base instructions.
    return {"gemini": base, "openai": base, "qwen": base + _TIMING}


# v0 preserves existing Qwen/Gemini text byte for byte and defines OpenAI's
# base text. It is the reference arm; its hypothesis is that the current
# instructions set the baseline.
_V0 = PromptVersion(
    "Existing prompt, including Qwen timing instructions.",
    "Establish the baseline before changing the instructions.",
    _templates(_BASE),
)

# v1 changes only the table-request wording, without changing its meaning.
# Its score shift measures sensitivity to a semantically neutral wording
# change.
_V1 = PromptVersion(
    "Reword the table request without changing the required output.",
    "A neutral rewording should not systematically improve note accuracy.",
    _templates(
        _BASE.replace(
            "Return only a CSV-like table with this header:",
            "Output only a CSV-like table using this header:",
        )
    ),
)

# v2 changes only the repeated-attack instruction relative to v0. The
# hypothesis is that emphasizing every audible attack reduces merged or omitted
# notes.
_V2 = PromptVersion(
    "Emphasize counting separate re-attacks, including repeated pitches.",
    "Explicit attack counting will improve recall of repeated notes.",
    _templates(
        _BASE.replace(
            (
                "Preserve initial rests, gaps, and separate re-attacks of the "
                "same pitch."
            ),
            (
                "Count every audible re-attack as a separate note, even when "
                "adjacent\n"
                "notes have the same pitch; preserve initial rests and gaps."
            ),
        )
    ),
)

# v3 adds only a timestamp-check instruction relative to v0. The hypothesis
# is that checking seconds-to-beats conversion improves onset accuracy.
_V3 = PromptVersion(
    "Add a seconds-to-beats check for every returned timestamp.",
    (
        "Checking the conversion for each timestamp will reduce timing-unit "
        "errors."
    ),
    _templates(
        _BASE.replace(
            (
                "Tempo is {tempo:.12g} BPM; beats = seconds * "
                "{tempo:.12g} / 60."
            ),
            (
                "Tempo is {tempo:.12g} BPM; beats = seconds * "
                "{tempo:.12g} / 60.\n"
                "For each timestamp, first estimate seconds from file start, "
                "then\n"
                "apply this conversion and check the resulting onset and "
                "duration."
            ),
        )
    ),
)

PROMPT_VERSIONS: Mapping[str, PromptVersion] = MappingProxyType(
    {
        "v0": _V0,
        "v1-control": _V1,
        "v2-attacks": _V2,
        "v3-timing": _V3,
    }
)


def get_prompt_version(version: str) -> PromptVersion:
    """Reject unknown IDs before materialization or any provider request."""
    if not isinstance(version, str) or version not in PROMPT_VERSIONS:
        raise ValueError(f"unknown prompt version {version!r}")
    return PROMPT_VERSIONS[version]


def transcription_prompt(
    tempo: float,
    duration_beats: float,
    *,
    version: str = DEFAULT_PROMPT_VERSION,
    provider: str = "openai",
) -> str:
    """Render the full versioned prompt using audio timing metadata only."""
    definition = get_prompt_version(version)
    if provider not in definition.templates:
        raise ValueError(f"unknown prompt provider {provider!r}")
    return definition.templates[provider].format(
        minimum=DATASET_MIN_PITCH,
        maximum=DATASET_MAX_PITCH,
        tempo=tempo,
        duration_beats=duration_beats,
        duration_seconds=duration_beats * 60 / tempo,
        beats_per_second=tempo / 60,
        half_second_beats=tempo / 120,
    )
