"""Offline determinism checks for CQT, hashes, and the sine control."""

import hashlib

import numpy as np
import pytest

from scribr.llm.representations import (
    CQT_N_BINS,
    cqt_hop_length,
    cqt_spectrogram_db,
    derived_input_hashes,
    render_cqt_png,
)
from scribr.representation import Melody, Note
from scribr.synthesis import render_sine_control


def _tone(frequency: float = 440.0, seconds: float = 1.0) -> np.ndarray:
    rate = 22_050
    times = np.arange(round(rate * seconds)) / rate
    return (0.2 * np.sin(2 * np.pi * frequency * times)).astype(np.float32)


def test_cqt_uses_fixed_midi_and_step_grid() -> None:
    audio = _tone()
    db = cqt_spectrogram_db(audio, 22_050, 120.0)
    assert db.shape[0] == CQT_N_BINS == 88
    assert db.shape[1] == len(audio) // cqt_hop_length(22_050, 120.0) + 1
    assert cqt_hop_length(22_050, 120.0) == round(22_050 / 8)


def test_cqt_png_and_hash_are_deterministic() -> None:
    audio = _tone()
    first = render_cqt_png(audio, 22_050, 120.0)
    second = render_cqt_png(audio, 22_050, 120.0)
    assert first == second
    assert first.startswith(b"\x89PNG")
    changed = render_cqt_png(_tone(660.0), 22_050, 120.0)
    assert hashlib.sha256(first).digest() != hashlib.sha256(changed).digest()
    hashes = derived_input_hashes("audio-hash", "audio_cqt", image_png=first)
    assert hashes["cqt_sha256"] == hashlib.sha256(first).hexdigest()
    assert hashes["input_representation"] == "audio_cqt"


def test_sine_control_is_deterministic_and_click_free() -> None:
    melody = Melody((Note(60, 0.0, 1.0), Note(64, 1.0, 2.0)))
    first = render_sine_control(
        melody, sample_rate=8000, tempo=120.0, release_tail_seconds=0.25
    )
    second = render_sine_control(
        melody, sample_rate=8000, tempo=120.0, release_tail_seconds=0.25
    )
    assert first.dtype == np.float32
    assert first.ndim == 1
    assert np.array_equal(first, second)
    assert np.max(np.abs(first)) > 0.1
    assert first[0] == pytest.approx(0.0)
    # 2 beats at 120 BPM = 1 s, plus the 0.25 s tail.
    assert first.size == 10_000
    assert render_sine_control(Melody(), sample_rate=8000, tempo=120.0).size == 0


@pytest.mark.parametrize(
    "kwargs",
    [
        {"sample_rate": 0, "tempo": 120.0},
        {"sample_rate": 8000, "tempo": 0.0},
        {"sample_rate": 8000, "tempo": 120.0, "attack_seconds": -1},
    ],
)
def test_sine_control_validates_parameters(kwargs: dict[str, object]) -> None:
    with pytest.raises(ValueError):
        render_sine_control(Melody((Note(60, 0, 1),)), **kwargs)
