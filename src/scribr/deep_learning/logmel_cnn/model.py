"""Convolutional models for per-step pitch-sequence classification.

The input is a log-mel spectrogram. The joint model produces one 90-class
logit vector per dataset step; the factorized model separates 88-class
pitch identity from three-class note state. Both share the same small
convolutional trunk, frequency pooling, temporal convolution, and optional
bidirectional sequence context.
"""

from collections.abc import Sequence

import torch.nn.functional as F
from torch import Tensor, nn

from ...representation import STEPS_PER_MELODY
from ..common.targets import (
    NUM_CLASSES,
    NUM_PITCH_CLASSES,
    NUM_STATE_CLASSES,
    FactorizedLogits,
)
from .features import DEFAULT_N_MELS

DEFAULT_CHANNELS = (32, 64, 128, 256)
DEFAULT_DROPOUT = 0.1
DEFAULT_TEMPORAL_HIDDEN_SIZE = 128


class _PitchSequenceTrunk(nn.Module):
    frequency_attention: nn.Conv2d | None

    def __init__(
        self,
        *,
        n_mels: int,
        channels: Sequence[int],
        steps: int,
        frequency_reduction: str,
        temporal_context: str = "none",
        temporal_hidden_size: int = DEFAULT_TEMPORAL_HIDDEN_SIZE,
    ) -> None:
        super().__init__()

        if n_mels < 1:
            raise ValueError("n_mels must be at least 1")

        channels = tuple(int(channel) for channel in channels)

        if not channels:
            raise ValueError("channels must contain at least one block")

        if any(channel < 1 for channel in channels):
            raise ValueError("channels must be positive")

        if steps < 1:
            raise ValueError("steps must be at least 1")

        if frequency_reduction not in {"mean", "learned"}:
            raise ValueError("frequency_reduction must be 'mean' or 'learned'")

        if temporal_context not in {"none", "bigru"}:
            raise ValueError("temporal_context must be 'none' or 'bigru'")

        if temporal_hidden_size < 1:
            raise ValueError("temporal_hidden_size must be positive")

        blocks: list[nn.Module] = []
        in_channels = 1

        for index, out_channels in enumerate(channels):
            # The last block keeps time resolution so the temporal
            # convolution and the step pooling still see fine detail.
            pool = (2, 1) if index == len(channels) - 1 else (2, 2)
            blocks.append(_conv_block(in_channels, out_channels, pool))
            in_channels = out_channels

        self.n_mels = int(n_mels)
        self.steps = int(steps)
        self.channels = channels
        self.frequency_reduction = frequency_reduction
        self.temporal_context = temporal_context
        self.temporal_hidden_size = int(temporal_hidden_size)
        self.blocks = nn.Sequential(*blocks)
        self.temporal = nn.Sequential(
            nn.Conv1d(channels[-1], channels[-1], kernel_size=5, padding=2),
            nn.ReLU(),
        )
        self.temporal_sequence = (
            nn.GRU(
                input_size=channels[-1],
                hidden_size=temporal_hidden_size,
                batch_first=True,
                bidirectional=True,
            )
            if temporal_context == "bigru"
            else None
        )
        self.output_channels = (
            2 * temporal_hidden_size
            if temporal_context == "bigru"
            else channels[-1]
        )

    def _init_frequency_attention(self) -> None:
        self.frequency_attention = (
            nn.Conv2d(self.channels[-1], 1, kernel_size=1, bias=False)
            if self.frequency_reduction == "learned"
            else None
        )

        if self.frequency_attention is not None:
            # Uniform attention makes learned pooling start at the mean.
            nn.init.zeros_(self.frequency_attention.weight)

    def _step_features(self, features: Tensor) -> Tensor:
        if features.ndim == 3:
            features = features.unsqueeze(1)

        hidden = self.blocks(features)

        if self.frequency_attention is None:
            hidden = hidden.mean(dim=2)
        else:
            attention = F.softmax(self.frequency_attention(hidden), dim=2)
            hidden = (hidden * attention).sum(dim=2)

        hidden = self.temporal(hidden)
        # Resample to the step grid. `adaptive_avg_pool1d` would be
        # equivalent, but MPS does not implement it for the
        # non-divisible sizes that arise here.
        hidden = F.interpolate(
            hidden,
            size=self.steps,
            mode="linear",
            align_corners=False,
        )

        hidden = hidden.transpose(1, 2)
        if self.temporal_sequence is not None:
            hidden, _ = self.temporal_sequence(hidden)

        return hidden


class PitchSequenceCNN(_PitchSequenceTrunk):
    """Map a log-mel spectrogram to one distribution over step classes.

    Args:
        n_mels: Number of mel channels in the input.
        channels: Output channels of each convolutional block. The last
            block keeps its time resolution and only pools frequency.
        steps: Number of dataset steps to predict.
        num_classes: Size of the per-step class vocabulary.
        dropout: Dropout probability before the classifier.
        frequency_reduction: `mean` for uniform frequency pooling or
            `learned` for content-dependent frequency attention.
        temporal_context: `none` to keep the convolutional baseline or
            `bigru` to add a one-layer bidirectional GRU over step features.
        temporal_hidden_size: Hidden size per GRU direction.

    Raises:
        ValueError: If `channels` is empty or a validation constraint
            is violated.
    """

    def __init__(
        self,
        *,
        n_mels: int = DEFAULT_N_MELS,
        channels: Sequence[int] = DEFAULT_CHANNELS,
        steps: int = STEPS_PER_MELODY,
        num_classes: int = NUM_CLASSES,
        dropout: float = DEFAULT_DROPOUT,
        frequency_reduction: str = "mean",
        temporal_context: str = "none",
        temporal_hidden_size: int = DEFAULT_TEMPORAL_HIDDEN_SIZE,
    ) -> None:
        if num_classes < 1:
            raise ValueError("num_classes must be at least 1")

        if not 0.0 <= dropout < 1.0:
            raise ValueError("dropout must be in [0, 1)")

        super().__init__(
            n_mels=n_mels,
            channels=channels,
            steps=steps,
            frequency_reduction=frequency_reduction,
            temporal_context=temporal_context,
            temporal_hidden_size=temporal_hidden_size,
        )
        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(self.output_channels, num_classes),
        )
        # Keep classifier initialization ahead of attention initialization
        # so mean and learned pooling start from identical classifier weights.
        self._init_frequency_attention()

    def forward(self, features: Tensor) -> Tensor:
        """Predict per-step class logits.

        Args:
            features: `(batch, n_mels, time)` or
                `(batch, 1, n_mels, time)` log-mel features.

        Returns:
            A `(batch, steps, num_classes)` float tensor of logits.
        """
        return self.classifier(self._step_features(features))


class FactorizedPitchSequenceCNN(_PitchSequenceTrunk):
    """Share the CNN trunk between pitch and note-state classifiers.

    Args:
        n_mels: Number of mel channels in the input.
        channels: Output channels of each convolutional block.
        steps: Number of dataset steps to predict.
        dropout: Dropout probability before each classifier.
        frequency_reduction: `mean` for uniform frequency pooling or
            `learned` for content-dependent frequency attention.
        temporal_context: `none` to keep the convolutional baseline or
            `bigru` to add a one-layer bidirectional GRU over step features.
        temporal_hidden_size: Hidden size per GRU direction.

    Raises:
        ValueError: If a validation constraint is violated.
    """

    def __init__(
        self,
        *,
        n_mels: int = DEFAULT_N_MELS,
        channels: Sequence[int] = DEFAULT_CHANNELS,
        steps: int = STEPS_PER_MELODY,
        dropout: float = DEFAULT_DROPOUT,
        frequency_reduction: str = "mean",
        temporal_context: str = "none",
        temporal_hidden_size: int = DEFAULT_TEMPORAL_HIDDEN_SIZE,
    ) -> None:
        if not 0.0 <= dropout < 1.0:
            raise ValueError("dropout must be in [0, 1)")

        super().__init__(
            n_mels=n_mels,
            channels=channels,
            steps=steps,
            frequency_reduction=frequency_reduction,
            temporal_context=temporal_context,
            temporal_hidden_size=temporal_hidden_size,
        )
        self.pitch_classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(self.output_channels, NUM_PITCH_CLASSES),
        )
        self.state_classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(self.output_channels, NUM_STATE_CLASSES),
        )
        self._init_frequency_attention()

    def forward(self, features: Tensor) -> FactorizedLogits:
        """Predict pitch and note-state logits for every dataset step."""
        hidden = self._step_features(features)

        return FactorizedLogits(
            pitch=self.pitch_classifier(hidden),
            state=self.state_classifier(hidden),
        )


def _conv_block(
    in_channels: int,
    out_channels: int,
    pool: tuple[int, int],
) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),
        nn.BatchNorm2d(out_channels),
        nn.ReLU(),
        nn.MaxPool2d(pool),
    )
