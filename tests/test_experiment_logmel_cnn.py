"""Tests for the log-mel CNN experiment builders."""

from pathlib import Path

from experiments.deep_learning.common.spec import TrainingConfig
from experiments.deep_learning.logmel_cnn.pipeline import (
    build_features,
    build_model,
)
from scribr.deep_learning.logmel_cnn import (
    DEFAULT_NUM_FRAMES,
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
