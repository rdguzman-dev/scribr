"""`Transcriber` backed by a per-step pitch-sequence classifier.

Inference is three steps: extract natural-length features from the
audio, stretch them onto the tempo grid the model was trained on,
and decode the per-step class predictions with the dataset codec. The
model only ever sees the training feature layout.
"""

from collections.abc import Callable, Sequence

import numpy as np
import torch
import torch.nn.functional as F
import torchaudio
from torch import Tensor, nn

from ...representation import Melody
from ...synthesis.synthesizer import DEFAULT_TEMPO_BPM
from ...transcription import validate_transcription_inputs
from .features import FeatureExtractor, fix_length
from .targets import melody_from_classes, predicted_classes


class DeepLearningTranscriber:
    """Transcribe mono audio into a `Melody` with a pitch-sequence model.

    Args:
        model: Trained model returning joint logits or `FactorizedLogits`.
        features: Feature extractor the model was trained with.
        training_tempo: Tempo in BPM used during training. Audio
            rendered at another tempo is resampled onto that grid.
        device: Torch device to run inference on.
        decode: Maps per-step class indices to a `Melody`. Defaults to
            the dataset pitch-sequence codec.
    """

    def __init__(
        self,
        model: nn.Module,
        features: FeatureExtractor,
        *,
        training_tempo: float = DEFAULT_TEMPO_BPM,
        device: str | torch.device = "cpu",
        decode: Callable[[Sequence[int]], Melody] = melody_from_classes,
    ) -> None:
        if training_tempo <= 0:
            raise ValueError("training_tempo must be positive")

        self.features = features
        self.training_tempo = float(training_tempo)
        self.device = torch.device(device)
        self.decode = decode
        self.model = model.to(self.device).eval()

    def transcribe(
        self,
        audio: np.ndarray,
        sample_rate: int,
        tempo: float,
    ) -> Melody:
        """Transcribe one melody from its synthesized audio.

        Args:
            audio: Mono `float32` waveform in `[-1, 1]`.
            sample_rate: Sample rate of `audio` in Hz.
            tempo: Tempo the audio was rendered at, in BPM.

        Returns:
            Estimated melody on the dataset's step grid.
        """
        waveform = torch.as_tensor(
            validate_transcription_inputs(audio, sample_rate, tempo),
            dtype=torch.float32,
        )

        if waveform.numel() == 0:
            return Melody(())

        if sample_rate != self.features.sample_rate:
            waveform = torchaudio.functional.resample(
                waveform,
                sample_rate,
                self.features.sample_rate,
            )

        features = self.features.spectrogram(waveform)

        if tempo != self.training_tempo:
            features = _stretch_tempo(features, tempo / self.training_tempo)

        if self.features.num_frames is not None:
            features = fix_length(features, self.features.num_frames)

        with torch.no_grad():
            logits = self.model(features.unsqueeze(0).to(self.device))

        classes = predicted_classes(logits)

        return self.decode(classes[0].tolist())


def _stretch_tempo(features: Tensor, factor: float) -> Tensor:
    """Resample the time axis so `tempo` maps onto the training grid."""
    length = max(1, round(features.shape[-1] * factor))

    return F.interpolate(
        features.unsqueeze(0),
        size=length,
        mode="linear",
        align_corners=False,
    ).squeeze(0)
