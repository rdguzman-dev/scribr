"""Materialize a reproducible set of audio and reference artifacts.

Materialization renders one WAV file and one reference note table per
selected dataset example and records both in a deterministic manifest.
The manifest is the entry point for later scoring: it maps stable
example IDs to files and hashes without embedding absolute paths or
environment-specific metadata.
"""

from __future__ import annotations

import hashlib
import random
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from itertools import islice
from pathlib import Path
from typing import Any

from scribr.data import MelodyDataset
from scribr.data.sampling import reservoir_sample
from scribr.representation import MelodyExample, melody_to_text
from scribr.synthesis import Instrument, Synthesizer
from scribr.wav import write_wav

from .json import read_json, write_json
from .spec import DatasetSpec, ExperimentSpec
from .synthesis import SynthesizerFactory, resolve_soundfont_path

# Version 4 records the dataset index of each example so IDs stay stable
# when a seeded random sample is used. Version 3 selected the first
# `sample_size` records and interpreted `index` as the selection order.
SCHEMA_VERSION = 4


@dataclass(frozen=True, slots=True)
class ManifestExample:
    """One materialized example.

    Attributes:
        id: Stable example ID, `<dataset index>-<instrument>`.
        index: Index of the record in the dataset split.
        instrument: Instrument the example was rendered with.
        program: General MIDI program number of the instrument.
        wav: WAV path relative to the artifacts directory.
        reference: Reference note-table path relative to the artifacts
            directory.
        wav_sha256: SHA-256 hex digest of the WAV file.
        reference_sha256: SHA-256 hex digest of the reference file.
        num_notes: Number of notes in the reference melody.
        group: Optional metric group label overriding the instrument name,
            such as `sine` for a control renderer.
    """

    id: str
    index: int
    instrument: Instrument
    program: int
    wav: str
    reference: str
    wav_sha256: str
    reference_sha256: str
    num_notes: int
    group: str | None = None

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> ManifestExample:
        """Build an example record from its JSON-compatible mapping."""
        return cls(
            id=data["id"],
            index=data["index"],
            instrument=Instrument(data["instrument"]),
            program=data["program"],
            wav=data["wav"],
            reference=data["reference"],
            wav_sha256=data["wav_sha256"],
            reference_sha256=data["reference_sha256"],
            num_notes=data["num_notes"],
            group=data.get("group"),
        )

    def to_dict(self) -> dict[str, Any]:
        """Return the example record as a JSON-compatible mapping."""
        data = {
            "id": self.id,
            "index": self.index,
            "instrument": self.instrument.value,
            "program": self.program,
            "wav": self.wav,
            "reference": self.reference,
            "wav_sha256": self.wav_sha256,
            "reference_sha256": self.reference_sha256,
            "num_notes": self.num_notes,
        }
        if self.group is not None:
            data["group"] = self.group
        return data


@dataclass(frozen=True, slots=True)
class Manifest:
    """Deterministic record of a materialized artifact set."""

    experiment: str
    soundfont_sha256: str | None
    config: ExperimentSpec
    examples: tuple[ManifestExample, ...]
    schema_version: int = SCHEMA_VERSION

    def __post_init__(self) -> None:
        object.__setattr__(self, "examples", tuple(self.examples))

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> Manifest:
        """Build a manifest from its JSON-compatible mapping.

        Schema version 3 is accepted because its prefix and full-split
        selections already used the dataset index as `index`. Only version
        4 can describe a seeded random sample.
        """
        if data["schema_version"] not in (3, SCHEMA_VERSION):
            raise ValueError(
                f"unsupported manifest schema_version "
                f"{data['schema_version']!r}; expected one of "
                f"3, {SCHEMA_VERSION}"
            )

        return cls(
            experiment=data["experiment"],
            soundfont_sha256=data["soundfont_sha256"],
            config=ExperimentSpec.from_dict(data["config"]),
            examples=tuple(
                ManifestExample.from_dict(example)
                for example in data["examples"]
            ),
        )

    def to_dict(self) -> dict[str, Any]:
        """Return the manifest as a JSON-compatible mapping."""
        return {
            "schema_version": self.schema_version,
            "experiment": self.experiment,
            "soundfont_sha256": self.soundfont_sha256,
            "config": self.config.to_dict(),
            "examples": [example.to_dict() for example in self.examples],
        }

    @classmethod
    def load(cls, path: str | Path) -> Manifest:
        """Load a manifest from a JSON file."""
        return cls.from_dict(read_json(path))

    def save(self, path: str | Path) -> None:
        """Write the manifest to a JSON file."""
        write_json(self.to_dict(), path)


def materialize(
    spec: ExperimentSpec,
    artifacts_dir: str | Path,
    *,
    dataset: Iterable[MelodyExample] | None = None,
    synthesizers: Mapping[Instrument, Synthesizer] | None = None,
    soundfont_path: str | Path | None = None,
    force: bool = False,
) -> Manifest:
    """Render each selected example to a WAV and a reference note table.

    Experiments should use `spec` for configuration. The keyword-only
    parameters are intended for testing, dependecy injection, and other
    advanced use cases.

    An existing manifest is reused when it matches `spec`; pass
    `force=True` to rebuild the artifacts. Selection uses the leading
    `spec.dataset.sample_size` records when `seed` is `None`, or a
    seeded random sample of the whole split when it is set. The
    `sampling` field forces prefix selection or a streaming reservoir
    sample instead. Round-robin instrument assignment balances the
    sample across instruments. The entire split is selected when
    `sample_size` is `None`, so identical inputs always produce
    identical artifacts.

    Args:
        spec: Experiment configuration.
        artifacts_dir: Directory holding `manifest.json`, `wav/`, and
            `reference/`.
        dataset: Candidate source, defaulting to
            `MelodyDataset(split=spec.dataset.split)`.
        synthesizers: Per-instrument synthesizers, defaulting to
            FluidSynth synthesizers built from the configured SoundFont.
            If provided, no SoundFont hash will be saved to the
            manifest.
        soundfont_path: SoundFont override; falls back to
            `SCRIBR_SOUNDFONT` when synthesizers are not injected.
        force: Rebuild even when a matching manifest already exists.

    Returns:
        The manifest describing the materialized artifacts.

    Raises:
        ValueError: If the existing manifest was built from a different
            config, or the split has fewer than `sample_size` examples
            when a size is set.
    """
    artifacts = Path(artifacts_dir)
    manifest_path = artifacts / "manifest.json"

    if manifest_path.is_file() and not force:
        manifest = Manifest.load(manifest_path)

        if manifest.config != spec:
            raise ValueError(
                f"{manifest_path} was materialized from a different config; "
                "pass force=True to rebuild"
            )

        print(
            f"Using existing manifest at {manifest_path} "
            "(pass force=True to rebuild)."
        )

        return manifest

    if dataset is None:
        dataset = MelodyDataset(split=spec.dataset.split)

    selected = _select_examples(dataset, spec.dataset)

    if synthesizers is None:
        resolved_soundfont = resolve_soundfont_path(soundfont_path)
        factory = SynthesizerFactory(resolved_soundfont, spec.synthesis)
        synthesizers = {
            instrument: factory(instrument)
            for instrument in spec.instruments
        }
        soundfont_sha256 = _sha256_file(resolved_soundfont)

    else:
        soundfont_sha256 = None

    wav_dir = artifacts / "wav"
    reference_dir = artifacts / "reference"
    wav_dir.mkdir(parents=True, exist_ok=True)
    reference_dir.mkdir(parents=True, exist_ok=True)

    manifest_examples: list[ManifestExample] = []

    for position, (index, example) in enumerate(selected):
        instrument = spec.instruments[position % len(spec.instruments)]
        example_id = f"{index:03d}-{instrument.value}"

        wav_path = wav_dir / f"{example_id}.wav"
        reference_path = reference_dir / f"{example_id}.txt"

        samples = synthesizers[instrument].synthesize(example.melody)
        write_wav(samples, spec.synthesis.sample_rate, wav_path)
        reference_path.write_text(
            melody_to_text(example.melody), encoding="utf-8"
        )

        manifest_examples.append(
            ManifestExample(
                id=example_id,
                index=index,
                instrument=instrument,
                program=instrument.program,
                wav=f"wav/{example_id}.wav",
                reference=f"reference/{example_id}.txt",
                wav_sha256=_sha256_file(wav_path),
                reference_sha256=_sha256_file(reference_path),
                num_notes=len(example.melody),
            )
        )

    manifest = Manifest(
        experiment=spec.experiment,
        soundfont_sha256=soundfont_sha256,
        config=spec,
        examples=tuple(manifest_examples),
    )
    manifest.save(manifest_path)

    return manifest


def _select_examples(
    dataset: Iterable[MelodyExample],
    spec: DatasetSpec,
) -> list[tuple[int, MelodyExample]]:
    """Return `(dataset index, example)` pairs in selection order.

    A seeded draw samples uniformly from the whole split. Reservoir
    sampling does the same in bounded memory, which matters for the
    training split. Round-robin instrument assignment then gives each
    instrument an equal, disjoint random subset, so the materialized
    sample is stratified by instrument. Without a seed, the leading
    records are selected.
    """
    sample_size = spec.sample_size
    if sample_size is None:
        return list(enumerate(dataset))

    if spec.sampling == "reservoir":
        if spec.seed is None:
            raise ValueError("reservoir sampling requires a seed")
        return reservoir_sample(
            enumerate(dataset), sample_size, seed=spec.seed
        )

    if spec.sampling == "prefix" or spec.seed is None:
        selected = list(islice(enumerate(dataset), sample_size))
    else:
        candidates = list(enumerate(dataset))

        if len(candidates) >= sample_size:
            indices = random.Random(spec.seed).sample(
                range(len(candidates)), sample_size
            )
            return [candidates[index] for index in indices]

        selected = candidates

    if len(selected) < sample_size:
        raise ValueError(
            f"{spec.split!r} split contains only {len(selected)} "
            f"example(s); sample_size is {sample_size}"
        )

    return selected


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()

    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1 << 20), b""):
            digest.update(chunk)

    return digest.hexdigest()
