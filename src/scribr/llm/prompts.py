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


_MIDI_EVENTS = """Transcribe the attached monophonic instrumental audio precisely.
Return only whitespace-separated note rows with this header:
midi onset offset
Each following row must contain an integer MIDI pitch (C4 is MIDI 60;
pitches must be in A0-C8, MIDI {minimum}-{maximum}), then onset and offset.
Onset and offset are continuous quarter-note beats from the FIRST AUDIO
SAMPLE, not seconds. Tempo is {tempo:.12g} BPM; beats = seconds * {tempo:.12g}
/ 60. Audio duration is {duration_beats:.12g} beats. All times must be finite,
0 <= onset < offset <= {duration_beats:.12g}.
Use decimal numbers and one row per note, ordered by onset, without overlap.
Preserve initial rests, gaps, and separate re-attacks of the same pitch.
Estimate actual note releases; do not transcribe reverberation or instrument
release tails as extra notes. Do not force timings onto a grid.
For silence, return ONLY the header. Do not include explanations, Markdown,
JSON, MIDI data, scientific pitch names, or extra columns."""

_STEP_EVENTS = """Transcribe the attached monophonic instrumental audio precisely.
Return only whitespace-separated note rows with this header:
midi onset_step offset_step
Each following row must contain an integer MIDI pitch (C4 is MIDI 60;
pitches must be in A0-C8, MIDI {minimum}-{maximum}), then integer onset_step
and offset_step. Steps use the dataset's 4-steps-per-quarter-note grid
(16th-note steps): beat = step / 4. Step zero is the FIRST AUDIO SAMPLE.
Tempo is {tempo:.12g} BPM; steps = seconds * {tempo:.12g}. Audio duration is
{duration_beats:.12g} beats, so all times must satisfy
0 <= onset_step < offset_step <= floor({duration_beats:.12g} * 4).
Use one row per note, ordered by onset, without overlap.
Preserve initial rests, gaps, and separate re-attacks of the same pitch.
Estimate actual note releases; do not transcribe reverberation or instrument
release tails as extra notes.
For silence, return ONLY the header. Do not include explanations, Markdown,
JSON, MIDI data, scientific pitch names, beats, or extra columns."""

_STEP_TOKENS = """Transcribe the attached monophonic instrumental audio as a fixed-length
dataset pitch sequence. Return ONLY one line of exactly 64 space-separated
integers using the dataset's 4-steps-per-quarter-note grid (16th-note steps):
- 21-108 starts a note at that integer MIDI pitch (C4 is MIDI 60).
- 128 continues the currently sounding note.
- 129 means no note is sounding.
A new pitch token ends the previous note and starts the new one. The 64 tokens
cover the first 16 quarter-note beats (4 bars) from the FIRST AUDIO SAMPLE.
Tempo is {tempo:.12g} BPM; steps = seconds * {tempo:.12g}. Audio duration is
{duration_beats:.12g} beats.
Preserve initial rests, gaps, and separate re-attacks of the same pitch.
Estimate actual note releases; do not transcribe reverberation or instrument
release tails as extra notes.
For silence, return 64 copies of 129. Do not include explanations, Markdown,
JSON, commas, brackets, scientific pitch names, or any other tokens."""


@dataclass(frozen=True, slots=True)
class PromptVersion:
    """A scored template must be retained unchanged, even when it loses."""

    change: str
    hypothesis: str
    templates: Mapping[str, str]
    output_format: str = "note_table"

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "templates", MappingProxyType(dict(self.templates))
        )


def _templates(base: str) -> dict[str, str]:
    # Preserve historical text; OpenAI and Qwen share the base instructions.
    return {"openai": base, "qwen": base + _TIMING}


# v0 preserves existing Qwen text byte for byte and defines OpenAI's base
# text. It is the reference arm; its hypothesis is that the current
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

# v4 changes only the output format to simplified continuous-time MIDI note
# events. The hypothesis is that removing scientific pitch names reduces pitch
# transcription mistakes without changing timing semantics.
_V4 = PromptVersion(
    "Use continuous-time MIDI note rows instead of scientific pitch names.",
    "MIDI numbers will reduce pitch-name errors while preserving timing.",
    _templates(_MIDI_EVENTS),
    output_format="midi_events",
)

# v5 changes only the output format to quantization-aware integer step events.
# The hypothesis is that expressing times in the dataset's native steps removes
# seconds-to-beats conversion and onset drift errors.
_V5 = PromptVersion(
    "Use integer 16th-note step indices instead of decimal beat times.",
    "Native integer steps will reduce timing conversion and onset drift errors.",
    _templates(_STEP_EVENTS),
    output_format="step_events",
)

# v6 changes only the output format to fixed-length 64-step dataset token
# sequences. The hypothesis is that the fixed grid and token vocabulary match
# the quantized target and improve onset and offset alignment.
_V6 = PromptVersion(
    "Use a fixed-length 64-token dataset pitch sequence.",
    (
        "The fixed 64-step token grid will improve quantized onset and "
        "offset accuracy."
    ),
    _templates(_STEP_TOKENS),
    output_format="step_tokens",
)

PROMPT_VERSIONS: Mapping[str, PromptVersion] = MappingProxyType(
    {
        "v0": _V0,
        "v1-control": _V1,
        "v2-attacks": _V2,
        "v3-timing": _V3,
        "v4-midi-events": _V4,
        "v5-step-events": _V5,
        "v6-step-tokens": _V6,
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
