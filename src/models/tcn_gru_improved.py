"""Improved TCN-GRU (colloquium section 4.2): same backbone as the baseline, plus a
small auxiliary head that only predicts Sitting-vs-Standing. Both heads share
the TCN+GRU feature extractor; only the final decision layer is duplicated.
At inference time only the six-class head is used.
"""

import torch
from torch import nn

from src.data.load import ACTIVITY_NAMES
from src.models.tcn_gru_baseline import GRU_HIDDEN, N_CLASSES, TCNGRUBackbone

SITTING_LABEL = 4
STANDING_LABEL = 5


class TCNGRUImproved(nn.Module):
    def __init__(self):
        super().__init__()
        self.backbone = TCNGRUBackbone()
        self.six_class_head = nn.Linear(GRU_HIDDEN, N_CLASSES)
        self.posture_head = nn.Linear(GRU_HIDDEN, 2)  # 0 = Sitting, 1 = Standing

    def forward(self, x: torch.Tensor):
        features = self.backbone(x)
        six_class_logits = self.six_class_head(features)
        posture_logits = self.posture_head(features)
        return six_class_logits, posture_logits


def posture_targets(six_class_labels_zero_indexed: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Map six-class (0-indexed, 0..5) labels to a binary Sitting/Standing
    target and a mask selecting which windows are actually Sitting or
    Standing (colloquium section 4.2: the posture loss is computed only on those
    windows, not all six activities)."""
    sitting_idx = SITTING_LABEL - 1
    standing_idx = STANDING_LABEL - 1
    mask = (six_class_labels_zero_indexed == sitting_idx) | (six_class_labels_zero_indexed == standing_idx)
    # 0 for Sitting, 1 for Standing; value is meaningless where mask is False
    posture_target = (six_class_labels_zero_indexed == standing_idx).long()
    return posture_target, mask


def combined_loss(six_class_logits: torch.Tensor, posture_logits: torch.Tensor,
                   labels_zero_indexed: torch.Tensor, lam: float) -> torch.Tensor:
    """L_total = L_six-class + lambda * L_posture (colloquium section 4.2),
    L_posture computed only over Sitting/Standing windows."""
    six_class_loss_fn = nn.CrossEntropyLoss()
    six_class_loss = six_class_loss_fn(six_class_logits, labels_zero_indexed)

    posture_target, mask = posture_targets(labels_zero_indexed)
    if mask.sum() == 0:
        return six_class_loss

    posture_loss_fn = nn.CrossEntropyLoss()
    posture_loss = posture_loss_fn(posture_logits[mask], posture_target[mask])
    return six_class_loss + lam * posture_loss
