"""Deterministic pure-sine control renderer for timbre comparisons."""

import math

import numpy as np

from ..representation.melody import Melody
from .synthesizer import validate_synthesis_parameters


def render_sine_control(
    melody: Melody,
    *,
    sample_rate: int,
    tempo: float,
    velocity: int = 80,
    gain: float = 1.0,
    release_tail_seconds: float = 0.5,
    attack_seconds: float = 0.01,
    release_seconds: float = 0.01,
) -> np.ndarray:
    """Render a melody with pure sine tones and short click-free ramps.

    Note times use the same beat-to-second conversion as `Synthesizer` so
    the control has the same duration and note boundaries as the
    instrument renders.
    """
    validate_synthesis_parameters(
        sample_rate=sample_rate,
        tempo=tempo,
        velocity=velocity,
        gain=gain,
        release_tail_seconds=release_tail_seconds,
    )
    if not math.isfinite(attack_seconds) or attack_seconds < 0:
        raise ValueError("attack_seconds must be finite and non-negative")
    if not math.isfinite(release_seconds) or release_seconds < 0:
        raise ValueError("release_seconds must be finite and non-negative")
    if not melody.notes:
        return np.zeros(0, dtype=np.float32)

    seconds_per_beat = 60.0 / tempo
    last_offset = max(note.offset for note in melody.notes)
    total_frames = round(last_offset * seconds_per_beat * sample_rate) + round(
        release_tail_seconds * sample_rate
    )
    samples = np.zeros(total_frames, dtype=np.float64)
    amplitude = 0.5 * gain * (velocity / 127.0)

    for note in melody.notes:
        start = round(note.onset * seconds_per_beat * sample_rate)
        end = min(
            round(note.offset * seconds_per_beat * sample_rate),
            total_frames,
        )
        if end <= start:
            continue
        count = end - start
        times = np.arange(count, dtype=np.float64) / sample_rate
        frequency = 440.0 * 2.0 ** ((note.pitch - 69) / 12.0)
        tone = amplitude * np.sin(2.0 * math.pi * frequency * times)

        attack_frames = min(round(attack_seconds * sample_rate), count)
        if attack_frames > 0:
            tone[:attack_frames] *= np.linspace(0.0, 1.0, attack_frames, endpoint=False)
        release_frames = min(round(release_seconds * sample_rate), count)
        if release_frames > 0:
            tone[-release_frames:] *= np.linspace(
                1.0, 0.0, release_frames, endpoint=False
            )
        samples[start:end] += tone

    return np.ascontiguousarray(np.clip(samples, -1.0, 1.0), dtype=np.float32)
