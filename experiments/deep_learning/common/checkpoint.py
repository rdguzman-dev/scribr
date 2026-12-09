"""Load a training checkpoint and rebuild its experiment components."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

import torch
from torch import nn

from scribr.deep_learning.common import FeatureExtractor

from .spec import TrainingConfig

BuildFeatures = Callable[[Mapping[str, Any]], FeatureExtractor]
BuildModel = Callable[[Mapping[str, Any], Mapping[str, Any]], nn.Module]


def load_checkpoint(
    path: Path,
    *,
    build_features: BuildFeatures,
    build_model: BuildModel,
) -> tuple[TrainingConfig, FeatureExtractor, nn.Module]:
    """Load `path` and rebuild its features and model on CPU."""
    payload = torch.load(path, map_location="cpu", weights_only=True)
    config = TrainingConfig.from_dict(payload["config"])
    features = build_features(config.features)
    model = build_model(config.model, config.features)
    model.load_state_dict(payload["model_state_dict"])

    return config, features, model
