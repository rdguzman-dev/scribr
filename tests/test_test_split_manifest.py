"""Tests for the versioned test-split manifest and attribute metadata."""

import json
import math
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from scribr.data import (
    ATTRIBUTE_METADATA,
    ATTRIBUTE_NAMES,
    EXPECTED_TEST_RECORD_COUNT,
    FOUR_BAR_BEATS,
    DatasetManifest,
    ManifestValidationError,
    MelodyDataset,
    build_test_split_manifest,
)
from scribr.representation import Melody, MelodyExample, Note
from scripts.build_test_manifest import main as build_main


def _fixture_examples(data_root: Path) -> list[MelodyExample]:
    return list(MelodyDataset(split="test", root=data_root))


def _with_attributes(
    example: MelodyExample,
    attributes: dict[str, float],
) -> MelodyExample:
    return replace(example, attributes=attributes)


def test_attribute_metadata_covers_every_attribute() -> None:
    metadata = list(ATTRIBUTE_METADATA)

    assert tuple(item.name for item in metadata) == ATTRIBUTE_NAMES
    assert all(item.label.strip() for item in metadata)
    assert all(item.tooltip.strip() for item in metadata)
    assert len({item.label for item in metadata}) == len(metadata)
    assert len({item.tooltip for item in metadata}) == len(metadata)
    assert all(
        set(item.to_dict()) == {"name", "label", "tooltip"}
        for item in metadata
    )
    assert all("instrument" not in item.to_dict() for item in metadata)


def test_builds_fixture_manifest_in_stable_order(data_root: Path) -> None:
    examples = _fixture_examples(data_root)
    manifest = build_test_split_manifest(examples, expected_count=4)

    assert manifest.record_count == 4
    assert manifest.schema_version == 1
    assert [item.id for item in manifest.examples] == [
        "00000",
        "00001",
        "00002",
        "00003",
    ]

    for record, source in zip(manifest.examples, examples, strict=True):
        assert tuple(record.attributes) == ATTRIBUTE_NAMES
        assert all(
            isinstance(value, float) and math.isfinite(value)
            for value in record.attributes.values()
        )
        assert record.reference == source.melody
        assert record.reference.duration == FOUR_BAR_BEATS
        assert record.reference.notes[-1].offset == FOUR_BAR_BEATS

    payload = manifest.to_dict()
    assert "instrument" not in payload
    assert all(
        set(item) == {"id", "attributes", "reference"}
        for item in payload["examples"]
    )
    assert all(
        set(item) == {"name", "label", "tooltip"}
        for item in payload["attribute_metadata"]
    )


def test_manifest_save_is_deterministic_and_round_trips(
    tmp_path: Path,
    data_root: Path,
) -> None:
    examples = _fixture_examples(data_root)
    first = build_test_split_manifest(examples, expected_count=4)
    second = build_test_split_manifest(examples, expected_count=4)
    first_path = tmp_path / "first.json"
    second_path = tmp_path / "second.json"

    first.save(first_path)
    second.save(second_path)

    assert first_path.read_bytes() == second_path.read_bytes()
    loaded = DatasetManifest.load(first_path, expected_count=4)
    assert loaded.to_dict() == first.to_dict()
    assert loaded.examples == first.examples


def test_validation_rejects_count_mismatch(data_root: Path) -> None:
    examples = _fixture_examples(data_root)

    with pytest.raises(ManifestValidationError, match="record_count"):
        build_test_split_manifest(examples, expected_count=5)


def test_validation_rejects_missing_attribute(data_root: Path) -> None:
    examples = _fixture_examples(data_root)
    attributes = dict(examples[0].attributes)
    del attributes["toussaint"]
    examples[0] = _with_attributes(examples[0], attributes)

    with pytest.raises(ManifestValidationError, match="toussaint"):
        build_test_split_manifest(examples, expected_count=4)


def test_validation_rejects_unexpected_attribute(data_root: Path) -> None:
    examples = _fixture_examples(data_root)
    attributes = dict(examples[0].attributes)
    attributes["instrument"] = 0.0
    examples[0] = _with_attributes(examples[0], attributes)

    with pytest.raises(ManifestValidationError, match="instrument"):
        build_test_split_manifest(examples, expected_count=4)


@pytest.mark.parametrize("value", [float("nan"), float("inf"), "bad"])
def test_validation_rejects_non_finite_or_non_numeric_attribute(
    data_root: Path,
    value: object,
) -> None:
    examples = _fixture_examples(data_root)
    attributes = dict(examples[0].attributes)
    attributes["note_density"] = value  # type: ignore[assignment]
    examples[0] = _with_attributes(examples[0], attributes)

    with pytest.raises(ManifestValidationError, match="note_density"):
        build_test_split_manifest(examples, expected_count=4)


def test_validation_rejects_empty_reference(data_root: Path) -> None:
    examples = _fixture_examples(data_root)
    examples[0] = replace(examples[0], melody=Melody(()))

    with pytest.raises(ManifestValidationError, match="empty"):
        build_test_split_manifest(examples, expected_count=4)


@pytest.mark.parametrize(
    ("melody", "match"),
    [
        (Melody((Note(60, 15.0, 16.25),)), "four-bar boundary"),
        (Melody((Note(60, 0.0, 15.75),)), "before the four-bar boundary"),
    ],
)
def test_validation_rejects_boundary_failures(
    data_root: Path,
    melody: Melody,
    match: str,
) -> None:
    examples = _fixture_examples(data_root)
    examples[0] = replace(examples[0], melody=melody)

    with pytest.raises(ManifestValidationError, match=match):
        build_test_split_manifest(examples, expected_count=4)


def test_validation_rejects_overlapping_references(data_root: Path) -> None:
    examples = _fixture_examples(data_root)
    melody = Melody((Note(60, 0.0, 8.0), Note(62, 7.0, 16.0)))
    examples[0] = replace(examples[0], melody=melody)

    with pytest.raises(ManifestValidationError, match="reference_order"):
        build_test_split_manifest(examples, expected_count=4)


def test_validation_rejects_unexpected_silent_synthesis(
    data_root: Path,
) -> None:
    examples = _fixture_examples(data_root)

    def silent(melody: Melody) -> np.ndarray:
        return np.zeros(100, dtype=np.float32)

    with pytest.raises(ManifestValidationError, match="silent"):
        build_test_split_manifest(
            examples,
            expected_count=4,
            synthesizer=silent,
        )


def test_validation_accepts_non_silent_synthesis(data_root: Path) -> None:
    examples = _fixture_examples(data_root)

    def audible(melody: Melody) -> np.ndarray:
        return np.ones(100, dtype=np.float32)

    manifest = build_test_split_manifest(
        examples,
        expected_count=4,
        synthesizer=audible,
    )

    assert manifest.record_count == 4


def test_validation_rejects_tampered_saved_manifest(
    tmp_path: Path,
    data_root: Path,
) -> None:
    examples = _fixture_examples(data_root)
    manifest = build_test_split_manifest(examples, expected_count=4)
    payload = manifest.to_dict()
    payload["examples"][0]["attributes"]["contour"] = float("nan")
    path = tmp_path / "dataset.json"
    path.write_text(json.dumps(payload), encoding="utf-8")

    with pytest.raises(ManifestValidationError, match="contour"):
        DatasetManifest.load(path, expected_count=4)


def test_cli_builds_fixture_manifest(
    tmp_path: Path,
    data_root: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("SCRIBR_SOUNDFONT", raising=False)
    output = tmp_path / "nested" / "dataset.json"

    code = build_main(
        [
            "--root",
            str(data_root),
            "--expected-count",
            "4",
            "--output",
            str(output),
        ]
    )

    assert code == 0
    assert output.is_file()
    manifest = DatasetManifest.load(output, expected_count=4)
    assert manifest.record_count == 4


def test_cli_reports_validation_failure(
    tmp_path: Path,
    data_root: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.delenv("SCRIBR_SOUNDFONT", raising=False)
    output = tmp_path / "dataset.json"

    code = build_main(
        [
            "--root",
            str(data_root),
            "--expected-count",
            str(EXPECTED_TEST_RECORD_COUNT),
            "--output",
            str(output),
        ]
    )

    assert code == 1
    assert not output.exists()
    captured = capsys.readouterr()
    assert "record_count" in captured.err
    assert "expected 22060 records, got 4" in captured.err
