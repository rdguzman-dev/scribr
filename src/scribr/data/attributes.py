"""Human-readable metadata for the dataset's 13 attributes.

Labels and definitions follow the dataset authors' attribute documentation
and `resolv-mir` implementation. Attribute values are computed over the
dataset's 64 quantized 16th-note steps, with pitch quantities normalized by
the 88-note piano range where applicable.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from .example import ATTRIBUTE_NAMES


@dataclass(frozen=True, slots=True)
class AttributeMetadata:
    """Display metadata for one dataset attribute.

    Attributes:
        name: Technical attribute key from `ATTRIBUTE_NAMES`.
        label: Short human-readable column label.
        tooltip: Definition shown as the column tooltip.
    """

    name: str
    label: str
    tooltip: str

    def __post_init__(self) -> None:
        if self.name not in ATTRIBUTE_NAMES:
            raise ValueError(f"unknown attribute {self.name!r}")

        if not self.label.strip():
            raise ValueError(f"attribute {self.name!r} must have a label")

        if not self.tooltip.strip():
            raise ValueError(f"attribute {self.name!r} must have a tooltip")

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> AttributeMetadata:
        """Build attribute metadata from its JSON-compatible mapping."""
        unexpected = set(data) - {"name", "label", "tooltip"}

        if unexpected:
            raise ValueError(
                f"unexpected attribute metadata field(s): "
                f"{', '.join(sorted(unexpected))}"
            )

        return cls(
            name=data["name"],
            label=data["label"],
            tooltip=data["tooltip"],
        )

    def to_dict(self) -> dict[str, str]:
        """Return the metadata as a JSON-compatible mapping."""
        return {
            "name": self.name,
            "label": self.label,
            "tooltip": self.tooltip,
        }


ATTRIBUTE_METADATA: tuple[AttributeMetadata, ...] = (
    AttributeMetadata(
        name="toussaint",
        label="Toussaint Metric",
        tooltip=(
            "Degree of rhythmic syncopation from Toussaint's metric, "
            "computed over two bars with binary onset weighting."
        ),
    ),
    AttributeMetadata(
        name="note_density",
        label="Note Density",
        tooltip=(
            "Number of note onsets divided by the total quantized steps, "
            "with binary onset weighting."
        ),
    ),
    AttributeMetadata(
        name="pitch_range",
        label="Pitch Range",
        tooltip=(
            "Difference between the highest and lowest MIDI pitch, "
            "divided by the 88-pitch piano range."
        ),
    ),
    AttributeMetadata(
        name="contour",
        label="Melodic Contour",
        tooltip=(
            "Sum of absolute pitch changes between adjacent notes, "
            "divided by the 88-pitch piano range."
        ),
    ),
    AttributeMetadata(
        name="note_change_ratio",
        label="Note Change Ratio",
        tooltip=(
            "Number of transitions to a different note divided by the "
            "total quantized steps."
        ),
    ),
    AttributeMetadata(
        name="dynamic_range",
        label="Dynamic Range",
        tooltip=(
            "Difference between the highest and lowest note velocities, "
            "divided by the maximum MIDI velocity."
        ),
    ),
    AttributeMetadata(
        name="len_longest_rep_section",
        label="Longest Repetitive Section",
        tooltip=(
            "Number of notes in the longest section repeated consecutively "
            "at least four times, divided by the total quantized steps."
        ),
    ),
    AttributeMetadata(
        name="repetitive_section_ratio",
        label="Repetitive Section Ratio",
        tooltip=(
            "Number of repetitive sections (repeated consecutively at least "
            "four times) divided by the maximum sections that fit in the "
            "quantized length."
        ),
    ),
    AttributeMetadata(
        name="ratio_hold_note_steps",
        label="Held-Note Step Ratio",
        tooltip=(
            "Ratio of quantized steps spent sustaining a held note to the "
            "total quantized steps."
        ),
    ),
    AttributeMetadata(
        name="ratio_note_off_steps",
        label="Silence Step Ratio",
        tooltip=(
            "Ratio of quantized steps with no note sounding to the total "
            "quantized steps."
        ),
    ),
    AttributeMetadata(
        name="unique_notes_ratio",
        label="Unique Notes Ratio",
        tooltip=(
            "Number of unique MIDI pitches divided by the total quantized "
            "steps times the 88-pitch piano range."
        ),
    ),
    AttributeMetadata(
        name="unique_bigrams_ratio",
        label="Unique Bigrams Ratio",
        tooltip=(
            "Number of unique two-note pitch sequences divided by the total "
            "quantized steps."
        ),
    ),
    AttributeMetadata(
        name="unique_trigrams_ratio",
        label="Unique Trigrams Ratio",
        tooltip=(
            "Number of unique three-note pitch sequences divided by the "
            "total quantized steps."
        ),
    ),
)
