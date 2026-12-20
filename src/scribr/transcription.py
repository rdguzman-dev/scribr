"""The inference contract shared by all transcription approaches.

`Transcriber` is the seam between an approach and everything that
consumes it (evaluation, demos, future tooling). The contract fixes the
audio format and the output type so that the algorithmic, deep learning,
and LLM approaches stay interchangeable.
"""

import math
from typing import Protocol

import numpy as np

from .representation import Melody


def validate_transcription_inputs(
    audio: np.ndarray,
    sample_rate: int,
    tempo: float,
) -> np.ndarray:
    """Validate inputs shared by all transcription approaches.

    Args:
        audio: Mono floating-point waveform in `[-1, 1]`.
        sample_rate: Positive integer sample rate in Hz.
        tempo: Finite positive tempo in BPM.

    Returns:
        The waveform as a NumPy array.

    Raises:
        ValueError: If any input is invalid.
    """
    if (
        isinstance(sample_rate, bool)
        or not isinstance(sample_rate, int)
        or sample_rate < 1
    ):
        raise ValueError("sample_rate must be a positive integer")

    if isinstance(tempo, bool) or not math.isfinite(tempo) or tempo <= 0:
        raise ValueError("tempo must be finite and positive")

    waveform = np.asarray(audio)
    if waveform.ndim != 1:
        raise ValueError("audio must be a 1-D mono waveform")
    if not np.issubdtype(waveform.dtype, np.floating):
        raise ValueError("audio must contain floating-point samples")
    if not np.all(np.isfinite(waveform)):
        raise ValueError("audio must contain only finite samples")
    if waveform.size and np.max(np.abs(waveform)) > 1:
        raise ValueError("audio samples must be in [-1, 1]")

    return waveform


class Transcriber(Protocol):
    """Audio in, canonical `Melody` out.

    An approach can do anything internally (spectral analysis, a neural
    network, an LLM prompt) as long as `transcribe` accepts raw synthesis
    output and returns notes in the canonical units.
    """

    def transcribe(
        self,
        audio: np.ndarray,
        sample_rate: int,
        tempo: float,
    ) -> Melody:
        """Transcribe one monophonic melody from audio.

        Args:
            audio: Mono `float32` waveform in `[-1, 1]`, exactly as
                produced by `Synthesizer.synthesize`.
            sample_rate: Sample rate of `audio` in Hz.
            tempo: Tempo the audio was rendered at, in BPM. `Melody`
                times are quarter-note beats, so an approach needs the
                tempo to convert its own time estimates to beats.

        Returns:
            Estimated melody. Times are quarter-note beats measured from
            the first sample of `audio`, matching the reference melodies
            produced by `scribr.data`. An empty `Melody` is the valid
            estimate for silence.
        """
        ...
