"""Build and validate the official test-split metadata/reference manifest.

The manifest assigns stable five-digit IDs to the official test split in
its existing iteration order. Each record contains its 13 dataset
attributes and its canonical reference `Melody`. Validation rejects
count, attribute, four-bar boundary, empty-reference, note-ordering, and
unexpected completely silent synthesis failures.
"""

from __future__ import annotations

import json
import math
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from ..representation import (
    STEPS_PER_MELODY,
    STEPS_PER_QUARTER_NOTE,
    Melody,
    MelodyExample,
    Note,
    is_on_step_grid,
)
from .attributes import ATTRIBUTE_METADATA, AttributeMetadata
from .example import ATTRIBUTE_NAMES

# The official test split contains exactly this many records.
EXPECTED_TEST_RECORD_COUNT = 22_060

# Four bars of 4/4 at the dataset's 16th-note step quantization.
FOUR_BAR_BEATS = STEPS_PER_MELODY / STEPS_PER_QUARTER_NOTE

# Five-digit, zero-based ordinals: 00000 through 22059.
EXAMPLE_ID_WIDTH = 5

MANIFEST_SCHEMA_VERSION = 1

DATASET_NAME = "4-bars-monophonic-pitchseq"

SPLIT_NAME = "test"

# Cap the inline error preview so a bad full-split build stays readable.
_MAX_REPORTED_ISSUES = 50


@dataclass(frozen=True, slots=True)
class ManifestValidationIssue:
    """One validation failure found while building or loading a manifest.

    Attributes:
        example_id: Affected example ID, or `None` for a manifest-level
            issue.
        field: Attribute, boundary, or manifest field that failed.
        message: Human-readable explanation.
    """

    example_id: str | None
    field: str
    message: str

    def __str__(self) -> str:
        if self.example_id is None:
            return f"{self.field}: {self.message}"

        return f"{self.example_id}: {self.field}: {self.message}"


class ManifestValidationError(ValueError):
    """Raised when a test-split manifest fails validation."""

    def __init__(self, issues: Sequence[ManifestValidationIssue]) -> None:
        self.issues = tuple(issues)
        lines = [str(issue) for issue in self.issues]
        shown = lines[:_MAX_REPORTED_ISSUES]

        if len(lines) > len(shown):
            shown.append(f"... and {len(lines) - len(shown)} more issue(s)")

        detail = "\n".join(f"- {line}" for line in shown)
        super().__init__(
            f"test-split manifest validation failed with "
            f"{len(self.issues)} issue(s):\n{detail}"
        )


@dataclass(frozen=True, slots=True)
class DatasetManifestExample:
    """One test-split example in the dataset manifest.

    Attributes:
        id: Stable five-digit ID assigned from test-split order.
        attributes: The 13 dataset attribute values.
        reference: Canonical reference `Melody`.
    """

    id: str
    attributes: Mapping[str, float]
    reference: Melody

    def __post_init__(self) -> None:
        object.__setattr__(self, "attributes", dict(self.attributes))

    @classmethod
    def from_dict(
        cls,
        data: Mapping[str, Any],
    ) -> DatasetManifestExample:
        """Build an example record from its JSON-compatible mapping."""
        unexpected = set(data) - {"id", "attributes", "reference"}

        if unexpected:
            raise ValueError(
                f"unexpected example field(s): "
                f"{', '.join(sorted(unexpected))}"
            )

        notes = tuple(
            Note(
                pitch=item["pitch"],
                onset=item["onset"],
                offset=item["offset"],
            )
            for item in data["reference"]
        )

        return cls(
            id=data["id"],
            attributes=dict(data["attributes"]),
            reference=Melody(notes),
        )

    def to_dict(self) -> dict[str, Any]:
        """Return the example record as a JSON-compatible mapping."""
        return {
            "id": self.id,
            "attributes": {
                name: float(self.attributes[name])
                for name in ATTRIBUTE_NAMES
            },
            "reference": [
                {
                    "pitch": note.pitch,
                    "onset": note.onset,
                    "offset": note.offset,
                }
                for note in self.reference.notes
            ],
        }


@dataclass(frozen=True, slots=True)
class DatasetManifest:
    """Versioned metadata/reference manifest for the official test split.

    Attributes:
        examples: Ordered example records with IDs `00000` through
            `22059`.
        attribute_metadata: Display labels and tooltips for all 13
            attributes.
        schema_version: Manifest schema version.
        dataset: Dataset identifier.
        split: Dataset split name.
    """

    examples: tuple[DatasetManifestExample, ...]
    attribute_metadata: tuple[AttributeMetadata, ...] = ATTRIBUTE_METADATA
    schema_version: int = MANIFEST_SCHEMA_VERSION
    dataset: str = DATASET_NAME
    split: str = SPLIT_NAME

    def __post_init__(self) -> None:
        object.__setattr__(self, "examples", tuple(self.examples))
        object.__setattr__(
            self, "attribute_metadata", tuple(self.attribute_metadata)
        )

    @property
    def record_count(self) -> int:
        """Number of examples in the manifest."""
        return len(self.examples)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> DatasetManifest:
        """Build a manifest from its JSON-compatible mapping."""
        if data.get("schema_version") != MANIFEST_SCHEMA_VERSION:
            raise ValueError(
                f"unsupported manifest schema_version "
                f"{data.get('schema_version')!r}; expected "
                f"{MANIFEST_SCHEMA_VERSION}"
            )

        examples = tuple(
            DatasetManifestExample.from_dict(item)
            for item in data["examples"]
        )
        record_count = data.get("record_count")

        if record_count != len(examples):
            raise ValueError(
                f"manifest record_count {record_count!r} does not match "
                f"its {len(examples)} examples"
            )

        return cls(
            schema_version=data["schema_version"],
            dataset=data["dataset"],
            split=data["split"],
            attribute_metadata=tuple(
                AttributeMetadata.from_dict(item)
                for item in data["attribute_metadata"]
            ),
            examples=examples,
        )

    def to_dict(self) -> dict[str, Any]:
        """Return the manifest as a JSON-compatible mapping."""
        return {
            "schema_version": self.schema_version,
            "dataset": self.dataset,
            "split": self.split,
            "record_count": self.record_count,
            "attribute_metadata": [
                metadata.to_dict() for metadata in self.attribute_metadata
            ],
            "examples": [
                example.to_dict() for example in self.examples
            ],
        }

    def validate(
        self,
        *,
        expected_count: int = EXPECTED_TEST_RECORD_COUNT,
    ) -> None:
        """Validate this manifest, raising on any issue."""
        issues = _manifest_issues(self, expected_count=expected_count)

        if issues:
            raise ManifestValidationError(issues)

    @classmethod
    def load(
        cls,
        path: str | Path,
        *,
        expected_count: int = EXPECTED_TEST_RECORD_COUNT,
    ) -> DatasetManifest:
        """Load and validate a manifest from a JSON file."""
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        manifest = cls.from_dict(data)
        manifest.validate(expected_count=expected_count)
        return manifest

    def save(self, path: str | Path) -> None:
        """Write the manifest as deterministic, indented JSON."""
        destination = Path(path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        text = json.dumps(self.to_dict(), indent=2) + "\n"
        destination.write_text(text, encoding="utf-8")


def build_test_split_manifest(
    dataset: Iterable[MelodyExample],
    *,
    expected_count: int = EXPECTED_TEST_RECORD_COUNT,
    synthesizer: Callable[[Melody], np.ndarray | Sequence[float]]
    | None = None,
) -> DatasetManifest:
    """Stream a split and build its validated metadata/reference manifest.

    Records are consumed in iteration order without shuffling or
    subsetting and assigned stable IDs `00000`, `00001`, and so on. When
    `synthesizer` is provided, each reference melody is rendered and
    checked for completely silent output.

    Args:
        dataset: Iterable of `MelodyExample` records in existing split
            order.
        expected_count: Required number of records.
        synthesizer: Optional callable that renders a `Melody` to audio
            samples for the silent-synthesis check.

    Returns:
        The validated `DatasetManifest`.

    Raises:
        ManifestValidationError: If any count, metadata, boundary,
            reference, ordering, or synthesis check fails.
    """
    if expected_count < 1:
        raise ValueError("expected_count must be at least 1")

    issues: list[ManifestValidationIssue] = []
    examples: list[DatasetManifestExample] = []

    for index, example in enumerate(dataset):
        example_id = f"{index:0{EXAMPLE_ID_WIDTH}d}"
        attributes, attribute_issues = _attributes_for(
            example.attributes, example_id
        )
        issues.extend(attribute_issues)
        issues.extend(_reference_issues(example.melody, example_id))

        if synthesizer is not None:
            issues.extend(
                _synthesis_issues(example.melody, example_id, synthesizer)
            )

        examples.append(
            DatasetManifestExample(
                id=example_id,
                attributes=attributes,
                reference=example.melody,
            )
        )

    if len(examples) != expected_count:
        issues.append(
            ManifestValidationIssue(
                example_id=None,
                field="record_count",
                message=(
                    f"expected {expected_count} records, "
                    f"got {len(examples)}"
                ),
            )
        )

    if issues:
        raise ManifestValidationError(issues)

    return DatasetManifest(examples=tuple(examples))


def _manifest_issues(
    manifest: DatasetManifest,
    *,
    expected_count: int,
) -> list[ManifestValidationIssue]:
    issues: list[ManifestValidationIssue] = []

    if manifest.schema_version != MANIFEST_SCHEMA_VERSION:
        issues.append(
            ManifestValidationIssue(
                None,
                "schema_version",
                f"expected {MANIFEST_SCHEMA_VERSION}, got "
                f"{manifest.schema_version}",
            )
        )

    if manifest.dataset != DATASET_NAME:
        issues.append(
            ManifestValidationIssue(
                None,
                "dataset",
                f"expected {DATASET_NAME!r}, got {manifest.dataset!r}",
            )
        )

    if manifest.split != SPLIT_NAME:
        issues.append(
            ManifestValidationIssue(
                None,
                "split",
                f"expected {SPLIT_NAME!r}, got {manifest.split!r}",
            )
        )

    issues.extend(_attribute_metadata_issues(manifest.attribute_metadata))

    if manifest.record_count != expected_count:
        issues.append(
            ManifestValidationIssue(
                None,
                "record_count",
                f"expected {expected_count} records, got "
                f"{manifest.record_count}",
            )
        )

    for index, example in enumerate(manifest.examples):
        expected_id = f"{index:0{EXAMPLE_ID_WIDTH}d}"

        if example.id != expected_id:
            issues.append(
                ManifestValidationIssue(
                    example.id,
                    "id",
                    f"expected stable ID {expected_id!r}",
                )
            )

        _, attribute_issues = _attributes_for(
            example.attributes, example.id
        )
        issues.extend(attribute_issues)
        issues.extend(_reference_issues(example.reference, example.id))

    return issues


def _attribute_metadata_issues(
    metadata: Sequence[AttributeMetadata],
) -> list[ManifestValidationIssue]:
    issues: list[ManifestValidationIssue] = []
    names = tuple(item.name for item in metadata)

    if names != ATTRIBUTE_NAMES:
        issues.append(
            ManifestValidationIssue(
                None,
                "attribute_metadata",
                f"expected attribute metadata for {ATTRIBUTE_NAMES}, "
                f"got {names}",
            )
        )

    labels = [item.label for item in metadata]

    if len(set(labels)) != len(labels):
        issues.append(
            ManifestValidationIssue(
                None,
                "attribute_metadata",
                "attribute labels must be unique",
            )
        )

    for item in metadata:
        if not item.label.strip():
            issues.append(
                ManifestValidationIssue(
                    None,
                    f"attribute_metadata.{item.name}",
                    "label must be non-empty",
                )
            )

        if not item.tooltip.strip():
            issues.append(
                ManifestValidationIssue(
                    None,
                    f"attribute_metadata.{item.name}",
                    "tooltip must be non-empty",
                )
            )

    return issues


def _attributes_for(
    attributes: Mapping[str, Any],
    example_id: str,
) -> tuple[dict[str, float], list[ManifestValidationIssue]]:
    issues: list[ManifestValidationIssue] = []
    values: dict[str, float] = {}

    missing = [name for name in ATTRIBUTE_NAMES if name not in attributes]
    unexpected = sorted(set(attributes) - set(ATTRIBUTE_NAMES))

    for name in missing:
        issues.append(
            ManifestValidationIssue(
                example_id,
                f"attributes.{name}",
                "missing attribute",
            )
        )

    for name in unexpected:
        issues.append(
            ManifestValidationIssue(
                example_id,
                f"attributes.{name}",
                "unexpected attribute",
            )
        )

    for name in ATTRIBUTE_NAMES:
        if name not in attributes:
            continue

        raw_value = attributes[name]

        if isinstance(raw_value, bool):
            issues.append(
                ManifestValidationIssue(
                    example_id,
                    f"attributes.{name}",
                    f"value {raw_value!r} is not numeric",
                )
            )
            continue

        try:
            value = float(raw_value)

        except (TypeError, ValueError):
            issues.append(
                ManifestValidationIssue(
                    example_id,
                    f"attributes.{name}",
                    f"value {raw_value!r} is not numeric",
                )
            )
            continue

        if not math.isfinite(value):
            issues.append(
                ManifestValidationIssue(
                    example_id,
                    f"attributes.{name}",
                    f"value {value!r} is not finite",
                )
            )
            continue

        values[name] = value

    return values, issues


def _reference_issues(
    reference: Melody,
    example_id: str,
) -> list[ManifestValidationIssue]:
    issues: list[ManifestValidationIssue] = []

    if not reference.notes:
        issues.append(
            ManifestValidationIssue(
                example_id,
                "reference",
                "reference melody is empty",
            )
        )
        return issues

    previous_offset: float | None = None

    for index, note in enumerate(reference.notes):
        if not is_on_step_grid(note.onset):
            issues.append(
                ManifestValidationIssue(
                    example_id,
                    "reference",
                    f"note {index} onset {note.onset} is not on the "
                    "16th-note step grid",
                )
            )

        if not is_on_step_grid(note.offset):
            issues.append(
                ManifestValidationIssue(
                    example_id,
                    "reference",
                    f"note {index} offset {note.offset} is not on the "
                    "16th-note step grid",
                )
            )

        if note.offset > FOUR_BAR_BEATS:
            issues.append(
                ManifestValidationIssue(
                    example_id,
                    "reference_boundary",
                    f"note {index} (pitch {note.pitch}) ends at beat "
                    f"{note.offset}, beyond the four-bar boundary "
                    f"{FOUR_BAR_BEATS}",
                )
            )

        if previous_offset is not None and note.onset < previous_offset:
            issues.append(
                ManifestValidationIssue(
                    example_id,
                    "reference_order",
                    f"note {index} starts at beat {note.onset} before "
                    f"the previous note ends at {previous_offset}",
                )
            )

        previous_offset = note.offset

    duration = reference.duration

    if duration < FOUR_BAR_BEATS:
        issues.append(
            ManifestValidationIssue(
                example_id,
                "reference_boundary",
                f"reference melody ends at beat {duration}, before the "
                f"four-bar boundary {FOUR_BAR_BEATS}",
            )
        )

    return issues


def _synthesis_issues(
    melody: Melody,
    example_id: str,
    synthesizer: Callable[[Melody], np.ndarray | Sequence[float]],
) -> list[ManifestValidationIssue]:
    samples = np.asarray(synthesizer(melody))

    if samples.size == 0 or not bool(np.any(samples != 0)):
        return [
            ManifestValidationIssue(
                example_id,
                "reference_synthesis",
                "unexpected completely silent reference synthesis",
            )
        ]

    return []
