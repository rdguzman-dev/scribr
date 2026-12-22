"""Class mappings between dataset tokens and model targets.

The joint encoding maps the 88 playable pitches to classes `0-87`,
`HOLD` to `88`, and `NOTE_OFF` to `89`. The factorized encoding separates
pitch identity from a three-class note state (`ONSET`, `HOLD`, or
`NOTE_OFF`). Pitch targets carry the active pitch through `HOLD` steps
and are ignored at `NOTE_OFF` steps. Both encodings decode through the
dataset codec, so training targets and decoded melodies cannot drift
apart.
"""

from collections.abc import Sequence
from dataclasses import dataclass

import torch
from torch import Tensor

from ...representation import (
    DATASET_MAX_PITCH,
    DATASET_MIN_PITCH,
    HOLD_TOKEN,
    NOTE_OFF_TOKEN,
    Melody,
    MelodyExample,
    decode_pitch_sequence,
)

NUM_PITCH_CLASSES = DATASET_MAX_PITCH - DATASET_MIN_PITCH + 1
HOLD_CLASS = NUM_PITCH_CLASSES
NOTE_OFF_CLASS = NUM_PITCH_CLASSES + 1
NUM_CLASSES = NUM_PITCH_CLASSES + 2

ONSET_STATE_CLASS = 0
HOLD_STATE_CLASS = 1
NOTE_OFF_STATE_CLASS = 2
NUM_STATE_CLASSES = 3
PITCH_IGNORE_INDEX = -100


@dataclass(frozen=True, slots=True)
class FactorizedLogits:
    """Pitch and note-state logits with matching batch and step axes."""

    pitch: Tensor
    state: Tensor


@dataclass(frozen=True, slots=True)
class FactorizedClassWeights:
    """Inverse-frequency weights for the two factorized output heads."""

    pitch: Tensor
    state: Tensor

    def to(self, device: str | torch.device) -> "FactorizedClassWeights":
        """Move both weight tensors to `device`."""
        return FactorizedClassWeights(
            self.pitch.to(device),
            self.state.to(device),
        )


def token_to_class(token: int) -> int:
    """Convert a dataset pitch-sequence token to a class index.

    Args:
        token: Pitch (`21-108`), `HOLD_TOKEN`, or `NOTE_OFF_TOKEN`.

    Raises:
        ValueError: If the token is not a valid dataset token.
    """
    if token == HOLD_TOKEN:
        return HOLD_CLASS

    if token == NOTE_OFF_TOKEN:
        return NOTE_OFF_CLASS

    if DATASET_MIN_PITCH <= token <= DATASET_MAX_PITCH:
        return token - DATASET_MIN_PITCH

    raise ValueError(
        f"token {token} is not a dataset pitch-sequence token; expected "
        f"a pitch in [{DATASET_MIN_PITCH}, {DATASET_MAX_PITCH}], "
        f"{HOLD_TOKEN}, or {NOTE_OFF_TOKEN}"
    )


def class_to_token(index: int) -> int:
    """Convert a class index back to a dataset token.

    Args:
        index: Class index in `[0, NUM_CLASSES)`.

    Raises:
        ValueError: If the index is out of range.
    """
    if not 0 <= index < NUM_CLASSES:
        raise ValueError(
            f"class {index} is outside [0, {NUM_CLASSES})"
        )

    if index == HOLD_CLASS:
        return HOLD_TOKEN

    if index == NOTE_OFF_CLASS:
        return NOTE_OFF_TOKEN

    return DATASET_MIN_PITCH + index


def pitch_sequence_to_classes(sequence: Sequence[int]) -> tuple[int, ...]:
    """Convert a dataset pitch sequence to class indices."""
    return tuple(token_to_class(token) for token in sequence)


def classes_to_pitch_sequence(classes: Sequence[int]) -> tuple[int, ...]:
    """Convert class indices back to a dataset pitch sequence."""
    return tuple(class_to_token(index) for index in classes)


def melody_from_classes(classes: Sequence[int]) -> Melody:
    """Decode per-step class indices into a `Melody`."""
    return Melody(decode_pitch_sequence(classes_to_pitch_sequence(classes)))


def factorized_targets(targets: Tensor) -> tuple[Tensor, Tensor]:
    """Convert joint class targets to pitch and note-state targets.

    Active pitches are propagated through `HOLD` steps. Pitch targets at
    `NOTE_OFF` steps use `PITCH_IGNORE_INDEX`, which cross entropy
    ignores. A `HOLD` without a preceding onset also has an ignored pitch
    target, matching the dataset codec's treatment of that malformed
    sequence.
    """
    if targets.ndim == 0 or targets.shape[-1] == 0:
        raise ValueError("targets must have a non-empty step dimension")

    if targets.numel() and bool(
        ((targets < 0) | (targets >= NUM_CLASSES)).any()
    ):
        raise ValueError("targets must contain joint pitch-sequence classes")

    state_targets = torch.full_like(targets, ONSET_STATE_CLASS)
    state_targets[targets == HOLD_CLASS] = HOLD_STATE_CLASS
    state_targets[targets == NOTE_OFF_CLASS] = NOTE_OFF_STATE_CLASS

    positions = torch.arange(
        targets.shape[-1],
        device=targets.device,
    ).expand_as(targets)
    missing = torch.full_like(targets, -1)
    last_onset = torch.cummax(
        torch.where(targets < NUM_PITCH_CLASSES, positions, missing),
        dim=-1,
    ).values
    last_offset = torch.cummax(
        torch.where(targets == NOTE_OFF_CLASS, positions, missing),
        dim=-1,
    ).values
    active = last_onset > last_offset
    onset_pitches = targets.gather(-1, last_onset.clamp_min(0))
    pitch_targets = torch.where(
        active,
        onset_pitches,
        torch.full_like(targets, PITCH_IGNORE_INDEX),
    )

    return pitch_targets, state_targets


def predicted_classes(logits: Tensor | FactorizedLogits) -> Tensor:
    """Convert joint or factorized logits to joint class predictions."""
    if isinstance(logits, Tensor):
        return logits.argmax(dim=-1)

    if logits.pitch.ndim != 3 or logits.state.ndim != 3:
        raise ValueError(
            "pitch and state logits must have batch, step, and class axes"
        )

    if logits.pitch.shape[:-1] != logits.state.shape[:-1]:
        raise ValueError("pitch and state logits must have matching steps")

    if logits.pitch.shape[-1] != NUM_PITCH_CLASSES:
        raise ValueError(
            f"pitch logits must have {NUM_PITCH_CLASSES} classes"
        )

    if logits.state.shape[-1] != NUM_STATE_CLASSES:
        raise ValueError(
            f"state logits must have {NUM_STATE_CLASSES} classes"
        )

    pitch = logits.pitch.argmax(dim=-1)
    state = logits.state.argmax(dim=-1)
    classes = torch.where(
        state == HOLD_STATE_CLASS,
        torch.full_like(pitch, HOLD_CLASS),
        pitch,
    )

    return torch.where(
        state == NOTE_OFF_STATE_CLASS,
        torch.full_like(pitch, NOTE_OFF_CLASS),
        classes,
    )


def class_weights(
    examples: Sequence[MelodyExample],
    *,
    power: float = 0.5,
) -> Tensor:
    """Return tempered inverse-frequency weights for training targets.

    The raw weight is `count ** -power`, normalized to mean one.
    `power=1` is full inverse frequency, which over-corrects the
    pitch-sequence vocabulary: `HOLD` and `NOTE_OFF` together are the
    majority, and rare pitch tokens get weights large enough to push
    the model toward isolated notes. `power=0.5` tempers that
    correction, and `power=0` is uniform. Weights come from the subset
    the run actually sees, so they are reproducible from the config
    and subset fingerprint.

    The normalization is cosmetic: the weighted loss divides by the
    batch weight sum, so any common scale gives the same gradients.
    """
    counts = torch.zeros(NUM_CLASSES, dtype=torch.float64)

    for example in examples:
        for token in example.pitch_sequence:
            counts[token_to_class(token)] += 1.0

    return _normalized_weights(counts, power).to(torch.float32)


def factorized_class_weights(
    examples: Sequence[MelodyExample],
    *,
    power: float = 0.5,
) -> FactorizedClassWeights:
    """Return tempered inverse-frequency weights for each output head.

    Pitch counts include both onsets and holds, so sustained pitches
    contribute to pitch identity without being confused with note state.
    Each head's weights are normalized to mean one independently.
    """
    pitch_counts = torch.zeros(NUM_PITCH_CLASSES, dtype=torch.float64)
    state_counts = torch.zeros(NUM_STATE_CLASSES, dtype=torch.float64)

    for example in examples:
        active_pitch: int | None = None

        for token in example.pitch_sequence:
            if token == NOTE_OFF_TOKEN:
                state_counts[NOTE_OFF_STATE_CLASS] += 1.0
                active_pitch = None
                continue

            if token == HOLD_TOKEN:
                state_counts[HOLD_STATE_CLASS] += 1.0
            else:
                active_pitch = token_to_class(token)
                state_counts[ONSET_STATE_CLASS] += 1.0

            if active_pitch is not None:
                pitch_counts[active_pitch] += 1.0

    return FactorizedClassWeights(
        pitch=_normalized_weights(pitch_counts, power).to(torch.float32),
        state=_normalized_weights(state_counts, power).to(torch.float32),
    )


def _normalized_weights(counts: Tensor, power: float) -> Tensor:
    counts.clamp_min_(1.0)
    weights = counts.pow(-power)

    return weights / weights.mean()


def token_group_masks(
    targets: Tensor,
) -> tuple[tuple[str, Tensor], ...]:
    """Return `(name, mask)` pairs for the validation token groups."""
    return (
        ("pitch", targets < NUM_PITCH_CLASSES),
        ("hold", targets == HOLD_CLASS),
        ("note_off", targets == NOTE_OFF_CLASS),
    )
