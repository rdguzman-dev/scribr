"""Deterministic derived input representations for LLM experiments.

The CQT representation uses a fixed MIDI pitch grid covering the dataset
range and a fixed sixteenth-note time grid derived from the supplied clip's
tempo. It never reads reference notes or dataset metadata.
"""

import hashlib
import io
import math

import librosa
import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

from scribr.representation import (
    DATASET_MAX_PITCH,
    DATASET_MIN_PITCH,
    STEPS_PER_QUARTER_NOTE,
)

INPUT_REPRESENTATIONS = ("audio", "cqt", "audio_cqt")

CQT_BINS_PER_OCTAVE = 12
CQT_N_BINS = DATASET_MAX_PITCH - DATASET_MIN_PITCH + 1
CQT_STEPS_PER_QUARTER_NOTE = STEPS_PER_QUARTER_NOTE
CQT_DYNAMIC_RANGE_DB = 80.0
CQT_TOP_DB = 20.0
CQT_FMIN_HZ = 440.0 * 2.0 ** ((DATASET_MIN_PITCH - 69) / 12.0)


def cqt_grid_metadata() -> dict[str, object]:
    """Return the fixed grid definition recorded alongside input hashes."""
    return {
        "fmin_midi": DATASET_MIN_PITCH,
        "fmax_midi": DATASET_MAX_PITCH,
        "n_bins": CQT_N_BINS,
        "bins_per_octave": CQT_BINS_PER_OCTAVE,
        "steps_per_quarter_note": CQT_STEPS_PER_QUARTER_NOTE,
        "dynamic_range_db": CQT_DYNAMIC_RANGE_DB,
        "top_db": CQT_TOP_DB,
    }


def cqt_hop_length(sample_rate: int, tempo: float) -> int:
    """Return the sample hop for one sixteenth-note grid step."""
    if sample_rate < 1:
        raise ValueError("sample_rate must be positive")
    if not math.isfinite(tempo) or tempo <= 0:
        raise ValueError("tempo must be finite and positive")
    step_seconds = 60.0 / (tempo * CQT_STEPS_PER_QUARTER_NOTE)
    return max(1, round(sample_rate * step_seconds))


def cqt_spectrogram_db(audio: np.ndarray, sample_rate: int, tempo: float) -> np.ndarray:
    """Compute a log-magnitude CQT on the fixed MIDI/sixteenth grid."""
    waveform = np.asarray(audio, dtype=np.float32)
    if waveform.ndim != 1:
        raise ValueError("audio must be a 1-D mono waveform")
    if waveform.size == 0:
        return np.zeros((CQT_N_BINS, 1), dtype=np.float32)

    hop_length = cqt_hop_length(sample_rate, tempo)
    frames = 1 + waveform.size // hop_length
    nyquist = sample_rate / 2.0
    available_bins = (
        0
        if nyquist < CQT_FMIN_HZ
        else math.floor(CQT_BINS_PER_OCTAVE * math.log2(nyquist / CQT_FMIN_HZ))
    )
    n_bins = min(CQT_N_BINS, available_bins)
    magnitude = np.zeros((CQT_N_BINS, frames), dtype=np.float32)
    if n_bins > 0:
        computed = np.abs(
            librosa.cqt(
                y=waveform,
                sr=sample_rate,
                hop_length=hop_length,
                fmin=CQT_FMIN_HZ,
                n_bins=n_bins,
                bins_per_octave=CQT_BINS_PER_OCTAVE,
            )
        )
        columns = min(frames, computed.shape[1])
        magnitude[:n_bins, :columns] = computed[:, :columns]
    magnitude = np.maximum(magnitude, 1e-6)
    db = 20.0 * np.log10(magnitude)
    return np.clip(
        db,
        CQT_TOP_DB - CQT_DYNAMIC_RANGE_DB,
        CQT_TOP_DB,
    ).astype(np.float32)


def render_cqt_png(audio: np.ndarray, sample_rate: int, tempo: float) -> bytes:
    """Render a deterministic PNG of the MIDI-aligned CQT spectrogram."""
    db = cqt_spectrogram_db(audio, sample_rate, tempo)
    frames = db.shape[1]
    step_beats = 1.0 / CQT_STEPS_PER_QUARTER_NOTE
    figure = Figure(figsize=(6.4, 4.8), dpi=100, layout="constrained")
    FigureCanvasAgg(figure)
    axes = figure.add_subplot(1, 1, 1)
    axes.imshow(
        db,
        origin="lower",
        aspect="auto",
        cmap="magma",
        vmin=CQT_TOP_DB - CQT_DYNAMIC_RANGE_DB,
        vmax=CQT_TOP_DB,
        extent=(
            0.0,
            frames * step_beats,
            DATASET_MIN_PITCH - 0.5,
            DATASET_MAX_PITCH + 0.5,
        ),
        interpolation="nearest",
    )
    axes.set_xlabel("time (quarter-note beats)")
    axes.set_ylabel("MIDI pitch")
    axes.set_yticks(
        [pitch for pitch in range(24, 109, 12) if pitch <= DATASET_MAX_PITCH]
    )
    buffer = io.BytesIO()
    figure.savefig(
        buffer,
        format="png",
        dpi=100,
        metadata={"Software": "scribr-cqt-v1"},
    )
    return buffer.getvalue()


def derived_input_hashes(
    audio_sha256: str,
    representation: str,
    *,
    image_png: bytes | None = None,
) -> dict[str, object]:
    """Return provenance hashes for one prepared input representation."""
    hashes: dict[str, object] = {
        "audio_sha256": audio_sha256,
        "input_representation": representation,
    }
    if image_png is not None:
        hashes["cqt_sha256"] = hashlib.sha256(image_png).hexdigest()
    if representation in ("cqt", "audio_cqt"):
        hashes["cqt_grid"] = "fixed-midi-16th-v1"
    return hashes
