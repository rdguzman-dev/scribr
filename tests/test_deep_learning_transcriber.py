"""Tests for the deep learning transcriber."""

import numpy as np
import pytest
import torch
from torch import nn

from scribr.deep_learning.common import (
    NUM_CLASSES,
    NUM_PITCH_CLASSES,
    NUM_STATE_CLASSES,
    DeepLearningTranscriber,
    FactorizedLogits,
    factorized_targets,
    pitch_sequence_to_classes,
)
from scribr.deep_learning.logmel_cnn import LogMelSpectrogram
from scribr.representation import (
    HOLD_TOKEN,
    NOTE_OFF_TOKEN,
    Melody,
    decode_pitch_sequence,
)


class StubModel(nn.Module):
    """Return fixed logits that decode to a known token sequence."""

    def __init__(self, sequence: tuple[int, ...]) -> None:
        super().__init__()
        self.register_buffer(
            "classes",
            torch.tensor(
                pitch_sequence_to_classes(sequence), dtype=torch.long
            ),
        )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        batch = features.shape[0]
        steps = self.classes.numel()
        logits = torch.zeros(batch, steps, NUM_CLASSES)
        index = self.classes.view(1, steps, 1).expand(batch, steps, 1)

        return logits.scatter(2, index, 1.0)


class FactorizedStubModel(nn.Module):
    """Return fixed pitch and state logits for a known token sequence."""

    def __init__(self, sequence: tuple[int, ...]) -> None:
        super().__init__()
        classes = torch.tensor(pitch_sequence_to_classes(sequence))
        pitch, state = factorized_targets(classes)
        self.register_buffer("pitch", pitch)
        self.register_buffer("state", state)

    def forward(self, features: torch.Tensor) -> FactorizedLogits:
        batch = features.shape[0]
        steps = self.pitch.numel()
        pitch_logits = torch.zeros(batch, steps, NUM_PITCH_CLASSES)
        state_logits = torch.zeros(batch, steps, NUM_STATE_CLASSES)
        pitch_index = (
            self.pitch.clamp_min(0)
            .view(1, steps, 1)
            .expand(batch, steps, 1)
        )
        state_index = self.state.view(1, steps, 1).expand(batch, steps, 1)

        return FactorizedLogits(
            pitch=pitch_logits.scatter(2, pitch_index, 1.0),
            state=state_logits.scatter(2, state_index, 1.0),
        )


def tiny_features() -> LogMelSpectrogram:
    return LogMelSpectrogram(
        sample_rate=22_050,
        n_fft=256,
        hop_length=64,
        n_mels=16,
        f_min=27.5,
        f_max=8_000.0,
        top_db=80.0,
        num_frames=8,
    )


def stub_transcriber(sequence: tuple[int, ...]) -> DeepLearningTranscriber:
    return DeepLearningTranscriber(
        StubModel(sequence),
        tiny_features(),
        training_tempo=120.0,
        device="cpu",
    )


def test_predictions_decode_through_the_codec() -> None:
    sequence = (60, HOLD_TOKEN, 62, NOTE_OFF_TOKEN)
    transcriber = stub_transcriber(sequence)
    audio = np.zeros(4096, dtype=np.float32)

    melody = transcriber.transcribe(audio, 22_050, 120.0)

    assert melody == Melody(decode_pitch_sequence(sequence))


def test_factorized_predictions_decode_through_the_codec() -> None:
    sequence = (60, HOLD_TOKEN, 60, NOTE_OFF_TOKEN)
    transcriber = DeepLearningTranscriber(
        FactorizedStubModel(sequence),
        tiny_features(),
        training_tempo=120.0,
        device="cpu",
    )

    melody = transcriber.transcribe(
        np.zeros(4096, dtype=np.float32),
        22_050,
        120.0,
    )

    assert melody == Melody(decode_pitch_sequence(sequence))


def test_empty_audio_transcribes_to_an_empty_melody() -> None:
    transcriber = stub_transcriber((60, NOTE_OFF_TOKEN))

    assert transcriber.transcribe(np.zeros(0), 22_050, 120.0) == Melody(())


def test_model_is_switched_to_eval_mode() -> None:
    model = StubModel((60, NOTE_OFF_TOKEN))
    model.train()

    DeepLearningTranscriber(model, tiny_features(), device="cpu")

    assert not model.training


@pytest.mark.parametrize(
    ("sample_rate", "tempo"),
    [(22_050, 60.0), (44_100, 120.0), (16_000, 90.0)],
)
def test_sample_rate_and_tempo_mismatches_are_handled(
    sample_rate: int,
    tempo: float,
) -> None:
    transcriber = stub_transcriber((60, NOTE_OFF_TOKEN))
    audio = np.zeros(sample_rate, dtype=np.float32)

    melody = transcriber.transcribe(audio, sample_rate, tempo)

    assert isinstance(melody, Melody)


def test_invalid_training_tempo_raises() -> None:
    with pytest.raises(ValueError):
        DeepLearningTranscriber(
            StubModel((60,)),
            tiny_features(),
            training_tempo=0.0,
        )


@pytest.mark.parametrize(
    ("audio", "sample_rate", "tempo"),
    [
        (np.zeros((2, 8), dtype=np.float32), 22_050, 120.0),
        (np.zeros(8, dtype=np.int16), 22_050, 120.0),
        (np.array([np.nan], dtype=np.float32), 22_050, 120.0),
        (np.array([np.inf], dtype=np.float32), 22_050, 120.0),
        (np.array([1.1], dtype=np.float32), 22_050, 120.0),
        (np.zeros(8, dtype=np.float32), 0, 120.0),
        (np.zeros(8, dtype=np.float32), True, 120.0),
        (np.zeros(8, dtype=np.float32), 22_050, 0.0),
        (np.zeros(8, dtype=np.float32), 22_050, float("nan")),
        (np.zeros(8, dtype=np.float32), 22_050, float("inf")),
    ],
)
def test_invalid_inputs_raise(
    audio: np.ndarray, sample_rate: int, tempo: float
) -> None:
    transcriber = stub_transcriber((60,))

    with pytest.raises(ValueError):
        transcriber.transcribe(audio, sample_rate, tempo)


def test_custom_decoder_is_used() -> None:
    decoded: list[tuple[int, ...]] = []

    def decode(classes: tuple[int, ...]) -> Melody:
        decoded.append(tuple(classes))

        return Melody(())

    transcriber = DeepLearningTranscriber(
        StubModel((60, NOTE_OFF_TOKEN)),
        tiny_features(),
        training_tempo=120.0,
        device="cpu",
        decode=decode,
    )

    melody = transcriber.transcribe(
        np.zeros(4096, dtype=np.float32), 22_050, 120.0
    )

    assert melody == Melody(())
    assert decoded
