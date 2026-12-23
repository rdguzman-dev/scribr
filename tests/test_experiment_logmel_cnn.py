"""Tests for the log-mel CNN experiment builders."""

from pathlib import Path

import pytest

from experiments.deep_learning.common.spec import TrainingConfig
from experiments.deep_learning.logmel_cnn.pipeline import (
    build_features,
    build_model,
)
from scribr.deep_learning.logmel_cnn import (
    DEFAULT_NUM_FRAMES,
    DEFAULT_TEMPORAL_HIDDEN_SIZE,
    FactorizedPitchSequenceCNN,
    LogMelSpectrogram,
    PitchSequenceCNN,
)

CONFIG_PATH = (
    Path(__file__).resolve().parents[1]
    / "experiments"
    / "deep_learning"
    / "logmel_cnn"
    / "config.json"
)


def test_committed_config_uses_2000_validation_melodies_for_selection() -> None:
    config = TrainingConfig.load(CONFIG_PATH)

    assert config.validation.split == "validation"
    assert config.validation.max_examples == 2_000
    assert config.validation.seed == 42
    assert config.optimization.metric_examples == 2_000


def test_committed_config_uses_a_long_validation_f_schedule() -> None:
    config = TrainingConfig.load(CONFIG_PATH)

    assert config.dataset.max_examples == 10_000
    assert config.optimization.epochs == 100
    assert config.optimization.early_stopping_patience == 20
    assert config.optimization.primary_instrument is None


def test_committed_config_builds_features_and_model() -> None:
    config = TrainingConfig.load(CONFIG_PATH)
    features = build_features(config.features)
    model = build_model(config.model, config.features)

    assert isinstance(features, LogMelSpectrogram)
    assert features.sample_rate == config.synthesis.sample_rate
    assert features.n_mels == config.features["n_mels"]
    assert features.num_frames == DEFAULT_NUM_FRAMES
    assert isinstance(model, PitchSequenceCNN)
    assert model.channels == tuple(config.model["channels"])
    assert model.frequency_reduction == "mean"
    assert model.temporal_context == "none"
    assert model.temporal_hidden_size == DEFAULT_TEMPORAL_HIDDEN_SIZE
    assert model.temporal_sequence is None


def test_model_builder_supports_factorized_output() -> None:
    config = TrainingConfig.load(CONFIG_PATH)
    model = build_model(
        {**config.model, "output_encoding": "factorized"},
        config.features,
    )

    assert isinstance(model, FactorizedPitchSequenceCNN)
    assert model.pitch_classifier[-1].out_features == 88
    assert model.state_classifier[-1].out_features == 3


def test_model_builder_supports_bigru_for_both_output_encodings() -> None:
    config = TrainingConfig.load(CONFIG_PATH)
    spec = {
        **config.model,
        "temporal_context": "bigru",
        "temporal_hidden_size": 7,
    }

    joint = build_model(spec, config.features)
    factorized = build_model(
        {**spec, "output_encoding": "factorized"},
        config.features,
    )

    assert isinstance(joint, PitchSequenceCNN)
    assert joint.temporal_sequence is not None
    assert joint.temporal_sequence.bidirectional
    assert joint.temporal_sequence.hidden_size == 7
    assert isinstance(factorized, FactorizedPitchSequenceCNN)
    assert factorized.temporal_sequence is not None
    assert factorized.temporal_sequence.hidden_size == 7


def test_model_builder_defaults_legacy_configs_to_no_recurrence() -> None:
    config = TrainingConfig.load(CONFIG_PATH)
    model_spec = {
        key: value
        for key, value in config.model.items()
        if key not in {"temporal_context", "temporal_hidden_size"}
    }

    model = build_model(model_spec, config.features)

    assert model.temporal_context == "none"
    assert model.temporal_hidden_size == DEFAULT_TEMPORAL_HIDDEN_SIZE
    assert model.temporal_sequence is None


def test_model_builder_rejects_unknown_output_encoding() -> None:
    config = TrainingConfig.load(CONFIG_PATH)

    with pytest.raises(ValueError, match="output_encoding"):
        build_model(
            {**config.model, "output_encoding": "unknown"},
            config.features,
        )


def test_model_builder_supports_learned_frequency_reduction() -> None:
    config = TrainingConfig.load(CONFIG_PATH)
    model = build_model(
        {**config.model, "frequency_reduction": "learned"},
        config.features,
    )

    assert model.frequency_reduction == "learned"
    assert model.frequency_attention is not None


def test_model_builder_defaults_legacy_configs_to_mean_pooling() -> None:
    config = TrainingConfig.load(CONFIG_PATH)
    model_spec = {
        key: value
        for key, value in config.model.items()
        if key != "frequency_reduction"
    }

    model = build_model(model_spec, config.features)

    assert model.frequency_reduction == "mean"
    assert model.frequency_attention is None
