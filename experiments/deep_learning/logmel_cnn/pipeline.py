"""Feature and model construction for the log-mel CNN experiment."""

from collections.abc import Mapping
from typing import Any

from scribr.deep_learning.logmel_cnn import (
    DEFAULT_TEMPORAL_HIDDEN_SIZE,
    FactorizedPitchSequenceCNN,
    LogMelSpectrogram,
    PitchSequenceCNN,
)
from scribr.representation import STEPS_PER_MELODY


def build_features(spec: Mapping[str, Any]) -> LogMelSpectrogram:
    """Build the feature extractor described by `spec`."""
    return LogMelSpectrogram(**spec)


def build_model(
    spec: Mapping[str, Any],
    features: Mapping[str, Any],
) -> PitchSequenceCNN | FactorizedPitchSequenceCNN:
    """Build the model described by `spec` for `features["n_mels"]`."""
    output_encoding = spec.get("output_encoding", "joint")
    model_class = {
        "joint": PitchSequenceCNN,
        "factorized": FactorizedPitchSequenceCNN,
    }.get(output_encoding)

    if model_class is None:
        raise ValueError(
            "output_encoding must be 'joint' or 'factorized', got "
            f"{output_encoding!r}"
        )

    return model_class(
        n_mels=features["n_mels"],
        channels=spec["channels"],
        steps=STEPS_PER_MELODY,
        dropout=spec["dropout"],
        frequency_reduction=spec.get("frequency_reduction", "mean"),
        temporal_context=spec.get("temporal_context", "none"),
        temporal_hidden_size=spec.get(
            "temporal_hidden_size", DEFAULT_TEMPORAL_HIDDEN_SIZE
        ),
    )
