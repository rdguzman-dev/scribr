"""Render one example's input spectrogram and expected sheet music.

The spectrogram uses the same log-mel settings as the log-mel CNN. The
sheet music is the dataset label, with no prediction overlay.

Run the optional sheet-music dependencies with:

    uv run --with verovio --with cairosvg python -m \
        experiments.human_baseline.render_example
"""

import argparse
from pathlib import Path

import librosa
import librosa.display
import matplotlib
import numpy as np

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import torch
import torchaudio
from PIL import Image

from experiments.common.materialize import Manifest
from experiments.human_baseline.render_errors import (
    _MANIFEST,
    _load_recording,
    _musicxml,
    _render,
)
from scribr.deep_learning.logmel_cnn import (
    DEFAULT_F_MAX,
    DEFAULT_F_MIN,
    DEFAULT_HOP_LENGTH,
    DEFAULT_N_FFT,
    DEFAULT_N_MELS,
    DEFAULT_SAMPLE_RATE,
    DEFAULT_TOP_DB,
)

_DIR = Path(__file__).resolve().parent
_DEFAULT_OUTPUT = _DIR / "artifacts" / "error-overlays"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--example-id",
        default="8024-piano",
        help="manifest example ID to render",
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=_MANIFEST,
        help="materialized human-baseline manifest",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=_DEFAULT_OUTPUT,
        help="directory for the generated images",
    )
    args = parser.parse_args()

    manifest = Manifest.load(args.manifest)
    recording = _load_recording(
        manifest, args.manifest.parent, args.example_id
    )
    args.output_dir.mkdir(parents=True, exist_ok=True)

    spectrogram_path = (
        args.output_dir / f"{args.example_id}__input-logmel.png"
    )
    sheet_svg_path = (
        args.output_dir / f"{args.example_id}__expected-sheet.svg"
    )
    sheet_path = args.output_dir / f"{args.example_id}__expected-sheet.png"
    combined_path = (
        args.output_dir / f"{args.example_id}__input-output.png"
    )

    _render_spectrogram(
        recording.audio,
        recording.sample_rate,
        spectrogram_path,
        example_id=args.example_id,
    )
    _render(
        _musicxml(
            f"{args.example_id} - expected output",
            recording.reference,
            [],
            [],
        ),
        sheet_svg_path,
        sheet_path,
        match_offsets=False,
        show_errors=False,
    )
    _combine(spectrogram_path, sheet_path, combined_path)

    print(f"Wrote {spectrogram_path}")
    print(f"Wrote {sheet_path}")
    print(f"Wrote {combined_path}")


def _render_spectrogram(
    audio: np.ndarray,
    sample_rate: int,
    output_path: Path,
    *,
    example_id: str,
) -> None:
    if sample_rate != DEFAULT_SAMPLE_RATE:
        raise ValueError(
            f"expected {DEFAULT_SAMPLE_RATE} Hz audio, got {sample_rate} Hz"
        )

    mel = torchaudio.transforms.MelSpectrogram(
        sample_rate=sample_rate,
        n_fft=DEFAULT_N_FFT,
        hop_length=DEFAULT_HOP_LENGTH,
        n_mels=DEFAULT_N_MELS,
        f_min=DEFAULT_F_MIN,
        f_max=DEFAULT_F_MAX,
    )
    to_db = torchaudio.transforms.AmplitudeToDB(
        stype="power",
        top_db=DEFAULT_TOP_DB,
    )
    waveform = torch.as_tensor(audio, dtype=torch.float32)
    mel_db = to_db(mel(waveform)).numpy()

    figure, axes = plt.subplots(figsize=(12, 5))
    image = librosa.display.specshow(
        mel_db,
        sr=sample_rate,
        hop_length=DEFAULT_HOP_LENGTH,
        x_axis="time",
        y_axis="mel",
        fmin=DEFAULT_F_MIN,
        fmax=DEFAULT_F_MAX,
        cmap="magma",
        ax=axes,
    )
    axes.set_title(f"{example_id}: input log-mel spectrogram")
    axes.set_xlabel("Time (s)")
    axes.set_ylabel("Frequency (Hz)")
    figure.colorbar(image, ax=axes, format="%+2.0f dB", label="Power (dB)")
    figure.tight_layout()
    figure.savefig(output_path, dpi=150)
    plt.close(figure)


def _combine(
    spectrogram_path: Path,
    sheet_path: Path,
    output_path: Path,
) -> None:
    spectrogram = Image.open(spectrogram_path).convert("RGB")
    sheet = Image.open(sheet_path).convert("RGB")
    width = max(spectrogram.width, sheet.width)
    spectrogram = spectrogram.resize(
        (width, round(spectrogram.height * width / spectrogram.width))
    )
    sheet = sheet.resize(
        (width, round(sheet.height * width / sheet.width))
    )
    gap = 40
    combined = Image.new(
        "RGB",
        (width, spectrogram.height + gap + sheet.height),
        "white",
    )
    combined.paste(spectrogram, (0, 0))
    combined.paste(sheet, (0, spectrogram.height + gap))
    combined.save(output_path)


if __name__ == "__main__":
    main()
