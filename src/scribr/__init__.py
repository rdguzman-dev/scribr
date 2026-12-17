"""Automated music transcription for quantized monophonic audio.

The shared infrastructure includes:

- `scribr.data`: lazy access to the TFRecord dataset.
- `scribr.representation`: the canonical symbolic `Melody` type.
- `scribr.midi`: optional MIDI export.
- `scribr.wav`: WAV encoding, decoding, and file export.
- `scribr.synthesis`: on-demand FluidSynth audio rendering.
- `scribr.transcription`: the `Transcriber` protocol shared by approaches.
- `scribr.evaluation`: note-level metrics computed with `mir_eval`.

See `CONTRIBUTING.md` for setup and usage.
"""

__version__ = "0.1.0"


def main() -> None:
    """Entry point for the `scribr` console script."""
    print(
        "Scribr - automated music transcription for quantized monophonic "
        "audio."
    )
    print(
        "See CONTRIBUTING.md for dataset setup, synthesis, and MIDI/WAV "
        "export usage."
    )
