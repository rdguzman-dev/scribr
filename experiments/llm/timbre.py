"""Render each reference melody with every timbre for sensitivity checks."""

import argparse
import hashlib
from collections.abc import Mapping
from pathlib import Path

import numpy as np

from experiments.common.artifacts import load_reference
from experiments.common.materialize import Manifest, ManifestExample
from experiments.common.synthesis import (
    SynthesizerFactory,
    resolve_soundfont_path,
)
from scribr.representation import Melody, melody_to_text
from scribr.synthesis import Instrument, Synthesizer, render_sine_control
from scribr.wav import write_wav

TIMBRES = (
    ("piano", Instrument.PIANO),
    ("acoustic_guitar", Instrument.ACOUSTIC_GUITAR),
    ("electric_guitar", Instrument.ELECTRIC_GUITAR),
    ("violin", Instrument.VIOLIN),
)
SINE_TIMBRE = "sine"


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def materialize_timbre_manifest(
    source_manifest: Manifest,
    source_dir: Path,
    output_dir: Path,
    *,
    soundfont_path: str | Path | None = None,
    synthesizers: Mapping[Instrument, Synthesizer] | None = None,
    force: bool = False,
) -> Manifest:
    """Write identical melodies rendered by every timbre and sine control.

    The output is a standard manifest whose example IDs include the
    timbre label and whose metric group is the timbre label. All four
    instrument renders and the pure-sine control share each source
    reference melody.
    """
    output_dir = Path(output_dir)
    manifest_path = output_dir / "manifest.json"
    if manifest_path.is_file() and not force:
        existing = Manifest.load(manifest_path)
        if existing.experiment == "llm_timbre":
            return existing

    synthesis = source_manifest.config.synthesis
    if synthesizers is None:
        resolved = resolve_soundfont_path(soundfont_path)
        factory = SynthesizerFactory(resolved, synthesis)
        synthesizers = {instrument: factory(instrument) for _, instrument in TIMBRES}
        soundfont_sha256: str | None = _sha256_file(resolved)
    else:
        soundfont_sha256 = None

    wav_dir = output_dir / "wav"
    reference_dir = output_dir / "reference"
    wav_dir.mkdir(parents=True, exist_ok=True)
    reference_dir.mkdir(parents=True, exist_ok=True)

    examples: list[ManifestExample] = []
    for source in source_manifest.examples:
        melody = load_reference(source_dir, source)
        reference_text = melody_to_text(melody)
        for timbre, instrument in TIMBRES:
            examples.append(
                _write_example(
                    source,
                    wav_dir,
                    reference_dir,
                    melody,
                    reference_text,
                    timbre,
                    instrument,
                    synthesizers[instrument].synthesize(melody),
                    synthesis.sample_rate,
                )
            )
        examples.append(
            _write_example(
                source,
                wav_dir,
                reference_dir,
                melody,
                reference_text,
                SINE_TIMBRE,
                Instrument.PIANO,
                render_sine_control(
                    melody,
                    sample_rate=synthesis.sample_rate,
                    tempo=synthesis.tempo,
                    velocity=synthesis.velocity,
                    gain=synthesis.gain,
                    release_tail_seconds=synthesis.release_tail_seconds,
                ),
                synthesis.sample_rate,
            )
        )

    config = source_manifest.config
    manifest = Manifest(
        experiment="llm_timbre",
        soundfont_sha256=soundfont_sha256,
        config=config,
        examples=tuple(examples),
    )
    manifest.save(manifest_path)
    return manifest


def _write_example(
    source: ManifestExample,
    wav_dir: Path,
    reference_dir: Path,
    melody: Melody,
    reference_text: str,
    timbre: str,
    instrument: Instrument,
    samples: np.ndarray,
    sample_rate: int,
) -> ManifestExample:
    example_id = f"{source.id}-{timbre}"
    wav_path = wav_dir / f"{example_id}.wav"
    reference_path = reference_dir / f"{example_id}.txt"
    write_wav(samples, sample_rate, wav_path)
    reference_path.write_text(reference_text, encoding="utf-8")
    return ManifestExample(
        id=example_id,
        index=source.index,
        instrument=instrument,
        program=instrument.program,
        wav=wav_path.relative_to(wav_dir.parent).as_posix(),
        reference=reference_path.relative_to(reference_dir.parent).as_posix(),
        wav_sha256=_sha256_file(wav_path),
        reference_sha256=_sha256_file(reference_path),
        num_notes=len(melody),
        group=timbre,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--manifest",
        type=Path,
        required=True,
        help="source manifest whose reference melodies are re-rendered",
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--soundfont", type=Path)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    source = Manifest.load(args.manifest)
    manifest = materialize_timbre_manifest(
        source,
        args.manifest.parent,
        args.output_dir,
        soundfont_path=args.soundfont,
        force=args.force,
    )
    print(
        f"Wrote {args.output_dir / 'manifest.json'} "
        f"with {len(manifest.examples)} examples"
    )


if __name__ == "__main__":
    main()
