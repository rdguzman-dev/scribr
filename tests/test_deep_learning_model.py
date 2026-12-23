"""Tests for the pitch-sequence CNN."""

from typing import Any

import pytest
import torch

from scribr.deep_learning.common import (
    NUM_CLASSES,
    NUM_PITCH_CLASSES,
    NUM_STATE_CLASSES,
)
from scribr.deep_learning.logmel_cnn import (
    DEFAULT_NUM_FRAMES,
    FactorizedPitchSequenceCNN,
    PitchSequenceCNN,
)


def tiny_model(**overrides: Any) -> PitchSequenceCNN:
    defaults = {
        "n_mels": 16,
        "channels": (4, 8),
        "steps": 8,
        "dropout": 0.0,
    }
    defaults.update(overrides)

    return PitchSequenceCNN(**defaults)


def tiny_factorized_model(**overrides: Any) -> FactorizedPitchSequenceCNN:
    defaults = {
        "n_mels": 16,
        "channels": (4, 8),
        "steps": 8,
        "dropout": 0.0,
    }
    defaults.update(overrides)

    return FactorizedPitchSequenceCNN(**defaults)


def test_forward_shape_from_three_dimensional_input() -> None:
    model = tiny_model()
    logits = model(torch.randn(2, 16, 40))

    assert logits.shape == (2, 8, NUM_CLASSES)


def test_forward_shape_from_four_dimensional_input() -> None:
    model = tiny_model()
    logits = model(torch.randn(2, 1, 16, 40))

    assert logits.shape == (2, 8, NUM_CLASSES)


def test_default_temporal_context_preserves_the_baseline() -> None:
    model = tiny_model()

    assert model.temporal_context == "none"
    assert model.temporal_sequence is None
    assert model.output_channels == model.channels[-1]
    assert not any(
        name.startswith("temporal_sequence.")
        for name in model.state_dict()
    )


@pytest.mark.parametrize("frequency_reduction", ["mean", "learned"])
def test_gradients_reach_every_parameter(
    frequency_reduction: str,
) -> None:
    model = tiny_model(frequency_reduction=frequency_reduction)
    logits = model(torch.randn(2, 16, 40))

    logits.square().mean().backward()

    for name, parameter in model.named_parameters():
        assert parameter.grad is not None, name

    if frequency_reduction == "learned":
        assert model.frequency_attention is not None
        weight_grad = model.frequency_attention.weight.grad
        assert weight_grad is not None
        assert torch.any(weight_grad != 0)


def test_learned_frequency_reduction_starts_at_mean_pooling() -> None:
    torch.manual_seed(7)
    baseline = tiny_model().eval()
    torch.manual_seed(7)
    learned = tiny_model(frequency_reduction="learned").eval()
    features = torch.randn(2, 16, 40)

    torch.testing.assert_close(learned(features), baseline(features))


def test_factorized_forward_shapes() -> None:
    model = tiny_factorized_model()

    logits = model(torch.randn(2, 1, 16, 40))

    assert logits.pitch.shape == (2, 8, NUM_PITCH_CLASSES)
    assert logits.state.shape == (2, 8, NUM_STATE_CLASSES)


def test_bigru_forward_shapes() -> None:
    model = tiny_model(temporal_context="bigru", temporal_hidden_size=3)

    logits = model(torch.randn(2, 16, 40))

    assert logits.shape == (2, 8, NUM_CLASSES)
    assert model.temporal_sequence is not None
    assert model.temporal_sequence.bidirectional
    assert model.temporal_sequence.hidden_size == 3
    assert model.classifier[-1].in_features == 6


def test_factorized_bigru_forward_shapes() -> None:
    model = tiny_factorized_model(
        temporal_context="bigru",
        temporal_hidden_size=3,
    )

    logits = model(torch.randn(2, 1, 16, 40))

    assert logits.pitch.shape == (2, 8, NUM_PITCH_CLASSES)
    assert logits.state.shape == (2, 8, NUM_STATE_CLASSES)
    assert model.pitch_classifier[-1].in_features == 6
    assert model.state_classifier[-1].in_features == 6


@pytest.mark.parametrize("frequency_reduction", ["mean", "learned"])
def test_factorized_gradients_reach_every_parameter(
    frequency_reduction: str,
) -> None:
    model = tiny_factorized_model(frequency_reduction=frequency_reduction)
    logits = model(torch.randn(2, 16, 40))

    (logits.pitch.square().mean() + logits.state.square().mean()).backward()

    for name, parameter in model.named_parameters():
        assert parameter.grad is not None, name


def test_bigru_gradients_reach_every_parameter() -> None:
    model = tiny_model(temporal_context="bigru", temporal_hidden_size=3)

    model(torch.randn(2, 16, 40)).square().mean().backward()

    for name, parameter in model.named_parameters():
        assert parameter.grad is not None, name


def test_steps_can_differ_from_the_input_length() -> None:
    model = tiny_model(steps=64)
    logits = model(torch.randn(1, 16, DEFAULT_NUM_FRAMES))

    assert logits.shape == (1, 64, NUM_CLASSES)


@pytest.mark.parametrize(
    "overrides",
    [
        {"n_mels": 0},
        {"channels": ()},
        {"channels": (4, 0)},
        {"steps": 0},
        {"dropout": 1.0},
        {"dropout": -0.1},
        {"frequency_reduction": "max"},
        {"temporal_context": "gru"},
        {"temporal_hidden_size": 0},
    ],
)
def test_invalid_model_parameters_raise(overrides: dict) -> None:
    with pytest.raises(ValueError):
        tiny_model(**overrides)
