"""Offline timbre-manifest generation with injected synth and sine control."""

import hashlib
from pathlib import Path

import numpy as np

from experiments.common.materialize import Manifest, ManifestExample
from experiments.common.spec import DatasetSpec, ExperimentSpec, SynthesisSpec
from experiments.llm.timbre import TIMBRES, materialize_timbre_manifest
from scribr.representation import Melody, Note, melody_to_text
from scribr.synthesis import Instrument


class FakeSynth:
    def __init__(self, value: float) -> None:
        self.value = value

    def synthesize(self, melody: Melody) -> np.ndarray:
        return np.full(100, self.value, dtype=np.float32)


def _manifest(tmp_path: Path) -> tuple[Manifest, Path]:
    inputs = tmp_path / "inputs"
    inputs.mkdir()
    ref = inputs / "ref.txt"
    ref.write_text(melody_to_text(Melody((Note(60, 0.0, 1.0),))))
    spec = ExperimentSpec(
        "llm_validation",
        DatasetSpec("validation", 1),
        (Instrument.PIANO,),
        SynthesisSpec(sample_rate=100),
    )
    manifest = Manifest(
        "llm_validation",
        None,
        spec,
        (
            ManifestExample(
                "000-piano",
                0,
                Instrument.PIANO,
                0,
                "not-used.wav",
                "ref.txt",
                "a" * 64,
                hashlib.sha256(ref.read_bytes()).hexdigest(),
                1,
            ),
        ),
    )
    return manifest, inputs


def test_timbre_manifest_renders_all_instruments_and_sine(
    tmp_path: Path,
) -> None:
    manifest, inputs = _manifest(tmp_path)
    synthesizers = {
        instrument: FakeSynth(0.1 * (index + 1))
        for index, (_, instrument) in enumerate(TIMBRES)
    }
    output = tmp_path / "timbre"
    result = materialize_timbre_manifest(
        manifest,
        inputs,
        output,
        synthesizers=synthesizers,
    )
    assert result.experiment == "llm_timbre"
    assert len(result.examples) == 5
    assert [example.group for example in result.examples] == [
        "piano",
        "acoustic_guitar",
        "electric_guitar",
        "violin",
        "sine",
    ]
    for example in result.examples:
        assert (output / example.wav).is_file()
        assert (output / example.reference).is_file()
        assert (
            example.wav_sha256
            == hashlib.sha256((output / example.wav).read_bytes()).hexdigest()
        )
    assert (output / "manifest.json").is_file()
    again = tmp_path / "again"
    second = materialize_timbre_manifest(
        manifest, inputs, again, synthesizers=synthesizers
    )
    assert [e.wav_sha256 for e in result.examples] == [
        e.wav_sha256 for e in second.examples
    ]
