"""Checks on the improved model (colloquium section 4.2): the posture loss must be
computed only on windows whose true label is Sitting or Standing - zero
contribution from any other window."""

import torch

from src.models.tcn_gru_improved import TCNGRUImproved, combined_loss, posture_targets

SITTING_IDX = 3  # label 4, zero-indexed
STANDING_IDX = 4  # label 5, zero-indexed
WALKING_IDX = 0  # label 1, zero-indexed


def test_posture_mask_selects_only_sitting_and_standing():
    labels = torch.tensor([WALKING_IDX, SITTING_IDX, STANDING_IDX, 1, 2, 5])
    _, mask = posture_targets(labels)
    expected_mask = torch.tensor([False, True, True, False, False, False])
    assert torch.equal(mask, expected_mask)


def test_posture_target_values():
    labels = torch.tensor([SITTING_IDX, STANDING_IDX])
    target, _mask = posture_targets(labels)
    assert target[0].item() == 0  # Sitting -> 0
    assert target[1].item() == 1  # Standing -> 1


def test_non_posture_batch_falls_back_to_six_class_loss_only():
    """If a batch has zero Sitting/Standing windows, the posture term must
    contribute nothing (not crash, not silently include unrelated windows)."""
    torch.manual_seed(0)
    model = TCNGRUImproved()
    x = torch.randn(4, 128, 9)
    labels = torch.tensor([WALKING_IDX, 1, 2, 5])  # no Sitting/Standing at all

    six_logits, posture_logits = model(x)
    loss_with_lambda = combined_loss(six_logits, posture_logits, labels, lam=1.0)

    six_class_loss_fn = torch.nn.CrossEntropyLoss()
    expected = six_class_loss_fn(six_logits, labels)
    assert torch.isclose(loss_with_lambda, expected)


def test_lambda_zero_matches_six_class_loss_only():
    torch.manual_seed(0)
    model = TCNGRUImproved()
    x = torch.randn(8, 128, 9)
    labels = torch.tensor([WALKING_IDX, SITTING_IDX, STANDING_IDX, 1, 2, 5, SITTING_IDX, STANDING_IDX])

    six_logits, posture_logits = model(x)
    loss_lambda_zero = combined_loss(six_logits, posture_logits, labels, lam=0.0)

    six_class_loss_fn = torch.nn.CrossEntropyLoss()
    expected = six_class_loss_fn(six_logits, labels)
    assert torch.isclose(loss_lambda_zero, expected)


def test_output_shapes():
    model = TCNGRUImproved()
    x = torch.randn(4, 128, 9)
    six_logits, posture_logits = model(x)
    assert six_logits.shape == (4, 6)
    assert posture_logits.shape == (4, 2)
