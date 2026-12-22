"""Tests for the pitch-sequence class mapping."""

import pytest
import torch

from scribr.deep_learning.common import (
    HOLD_CLASS,
    HOLD_STATE_CLASS,
    NOTE_OFF_CLASS,
    NOTE_OFF_STATE_CLASS,
    NUM_CLASSES,
    NUM_PITCH_CLASSES,
    NUM_STATE_CLASSES,
    ONSET_STATE_CLASS,
    PITCH_IGNORE_INDEX,
    FactorizedLogits,
    class_to_token,
    class_weights,
    classes_to_pitch_sequence,
    factorized_class_weights,
    factorized_targets,
    melody_from_classes,
    pitch_sequence_to_classes,
    predicted_classes,
    token_group_masks,
    token_to_class,
)
from scribr.representation import (
    DATASET_MAX_PITCH,
    DATASET_MIN_PITCH,
    HOLD_TOKEN,
    NOTE_OFF_TOKEN,
    Melody,
    MelodyExample,
    decode_pitch_sequence,
)


def test_every_dataset_token_round_trips() -> None:
    tokens = [
        *range(DATASET_MIN_PITCH, DATASET_MAX_PITCH + 1),
        HOLD_TOKEN,
        NOTE_OFF_TOKEN,
    ]

    for token in tokens:
        assert class_to_token(token_to_class(token)) == token


def test_vocabulary_boundaries() -> None:
    assert NUM_PITCH_CLASSES == 88
    assert NUM_CLASSES == 90
    assert token_to_class(DATASET_MIN_PITCH) == 0
    assert token_to_class(DATASET_MAX_PITCH) == 87
    assert token_to_class(HOLD_TOKEN) == HOLD_CLASS == 88
    assert token_to_class(NOTE_OFF_TOKEN) == NOTE_OFF_CLASS == 89


@pytest.mark.parametrize("token", [0, 20, 109, 127, 130])
def test_invalid_token_raises(token: int) -> None:
    with pytest.raises(ValueError):
        token_to_class(token)


@pytest.mark.parametrize("index", [-1, NUM_CLASSES])
def test_invalid_class_raises(index: int) -> None:
    with pytest.raises(ValueError):
        class_to_token(index)


def test_sequence_conversion_round_trips() -> None:
    sequence = (60, HOLD_TOKEN, 62, NOTE_OFF_TOKEN, 129)

    assert classes_to_pitch_sequence(
        pitch_sequence_to_classes(sequence)
    ) == sequence


def test_melody_from_classes_matches_the_codec() -> None:
    sequence = (60, 128, 62, 129)
    classes = pitch_sequence_to_classes(sequence)

    assert melody_from_classes(classes) == Melody(
        decode_pitch_sequence(sequence)
    )


def test_class_weights_temper_the_inverse_frequency_correction() -> None:
    examples = [
        MelodyExample(
            Melody(),
            pitch_sequence=(60, HOLD_TOKEN, HOLD_TOKEN, HOLD_TOKEN),
        )
    ]
    inverse = class_weights(examples, power=1.0)
    tempered = class_weights(examples, power=0.5)
    uniform = class_weights(examples, power=0.0)

    pitch = token_to_class(60)
    hold = HOLD_CLASS

    assert float(uniform.mean()) == pytest.approx(1.0)
    assert float(tempered.mean()) == pytest.approx(1.0)
    assert uniform[pitch] == pytest.approx(1.0)
    assert uniform[hold] == pytest.approx(1.0)
    assert inverse[hold] < tempered[hold] < 1.0
    assert 1.0 < tempered[pitch] < inverse[pitch]


def test_factorized_targets_propagate_pitch_and_note_state() -> None:
    sequence = (
        60,
        HOLD_TOKEN,
        60,
        HOLD_TOKEN,
        NOTE_OFF_TOKEN,
        62,
        NOTE_OFF_TOKEN,
    )
    targets = torch.tensor(pitch_sequence_to_classes(sequence))

    pitch, state = factorized_targets(targets)

    pitch_60 = token_to_class(60)
    pitch_62 = token_to_class(62)
    assert pitch.tolist() == [
        pitch_60,
        pitch_60,
        pitch_60,
        pitch_60,
        PITCH_IGNORE_INDEX,
        pitch_62,
        PITCH_IGNORE_INDEX,
    ]
    assert state.tolist() == [
        ONSET_STATE_CLASS,
        HOLD_STATE_CLASS,
        ONSET_STATE_CLASS,
        HOLD_STATE_CLASS,
        NOTE_OFF_STATE_CLASS,
        ONSET_STATE_CLASS,
        NOTE_OFF_STATE_CLASS,
    ]


def test_factorized_predictions_preserve_repeated_note_onsets() -> None:
    sequence = (
        60,
        HOLD_TOKEN,
        60,
        HOLD_TOKEN,
        NOTE_OFF_TOKEN,
        62,
        NOTE_OFF_TOKEN,
    )
    targets = torch.tensor(pitch_sequence_to_classes(sequence))
    pitch_targets, state_targets = factorized_targets(targets)
    steps = targets.numel()
    pitch_logits = torch.zeros(1, steps, NUM_PITCH_CLASSES)
    state_logits = torch.zeros(1, steps, NUM_STATE_CLASSES)
    pitch_logits.scatter_(
        2,
        pitch_targets.clamp_min(0).view(1, steps, 1),
        1.0,
    )
    state_logits.scatter_(2, state_targets.view(1, steps, 1), 1.0)

    classes = predicted_classes(FactorizedLogits(pitch_logits, state_logits))

    assert classes[0].tolist() == targets.tolist()
    assert melody_from_classes(classes[0].tolist()) == Melody(
        decode_pitch_sequence(sequence)
    )


def test_factorized_class_weights_count_active_pitch_during_holds() -> None:
    onset = MelodyExample(Melody(), pitch_sequence=(60,))
    sustained = MelodyExample(
        Melody(),
        pitch_sequence=(60, HOLD_TOKEN, HOLD_TOKEN),
    )

    onset_weights = factorized_class_weights([onset], power=1.0)
    sustained_weights = factorized_class_weights([sustained], power=1.0)

    pitch = token_to_class(60)
    assert sustained_weights.pitch[pitch] < onset_weights.pitch[pitch]
    assert float(sustained_weights.pitch.mean()) == pytest.approx(1.0)
    assert float(sustained_weights.state.mean()) == pytest.approx(1.0)


def test_factorized_targets_reject_invalid_joint_classes() -> None:
    with pytest.raises(ValueError, match="joint pitch-sequence"):
        factorized_targets(torch.tensor([NUM_CLASSES]))

    with pytest.raises(ValueError, match="step dimension"):
        factorized_targets(torch.tensor(0))

    with pytest.raises(ValueError, match="non-empty step dimension"):
        factorized_targets(torch.empty(2, 0, dtype=torch.long))


def test_token_group_masks_partition_the_vocabulary() -> None:
    targets = torch.tensor(
        [0, HOLD_CLASS, NOTE_OFF_CLASS, NUM_PITCH_CLASSES - 1]
    )
    masks = dict(token_group_masks(targets))

    assert masks["pitch"].tolist() == [True, False, False, True]
    assert masks["hold"].tolist() == [False, True, False, False]
    assert masks["note_off"].tolist() == [False, False, True, False]
