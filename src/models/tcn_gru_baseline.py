"""TCN-GRU reproduction of Raja Sekaran et al. (2024), per colloquium section 4.1.1.

Architecture (from the paper's Table 2, reproduced from the description, not
their code - they did not publish it):
  1. One TCN block: 4 causal residual sub-blocks, dilation rates 1/2/4/8,
     32 filters, kernel size 2, dropout 0.05.
  2. MaxPool1d(kernel_size=4) over the time axis.
  3. 2 stacked, uni-directional GRU layers, 128 units each.
  4. Global average pooling over time, then a linear 6-way head.

Input shape: (batch, 128, 9) - 128 timesteps, 9 channels (fixed order in
src/data/load.py). Internally transposed to (batch, channels, time) for the
Conv1d layers, as PyTorch expects.
"""

import torch
import torch.nn.functional as F
from torch import nn

N_CHANNELS = 9
N_CLASSES = 6
TCN_FILTERS = 32
KERNEL_SIZE = 2
DILATIONS = (1, 2, 4, 8)
DROPOUT = 0.05
GRU_HIDDEN = 128
POOL_SIZE = 4


class CausalResidualBlock(nn.Module):
    """One dilated causal residual sub-block: two causal convs + dropout,
    with a residual (1x1-projected if channel count changes) skip connection.
    """

    def __init__(self, in_channels: int, out_channels: int, dilation: int):
        super().__init__()
        self.pad = (KERNEL_SIZE - 1) * dilation
        self.conv1 = nn.Conv1d(in_channels, out_channels, KERNEL_SIZE, dilation=dilation)
        self.conv2 = nn.Conv1d(out_channels, out_channels, KERNEL_SIZE, dilation=dilation)
        self.dropout = nn.Dropout(DROPOUT)
        self.activation = nn.ReLU()
        self.skip = None
        if in_channels != out_channels:
            self.skip = nn.Conv1d(in_channels, out_channels, kernel_size=1)

    def _causal_conv(self, conv: nn.Conv1d, x: torch.Tensor) -> torch.Tensor:
        x = F.pad(x, (self.pad, 0))  # pad left only -> output stays causal
        return conv(x)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x if self.skip is None else self.skip(x)
        out = self.activation(self._causal_conv(self.conv1, x))
        out = self.dropout(out)
        out = self.activation(self._causal_conv(self.conv2, out))
        out = self.dropout(out)
        return self.activation(out + residual)


class TCNBlock(nn.Module):
    """The "one TCN block" of colloquium section 4.1.1: a stack of causal residual
    sub-blocks, one per dilation rate."""

    def __init__(self, in_channels: int, filters: int, dilations=DILATIONS):
        super().__init__()
        blocks = []
        channels = in_channels
        for dilation in dilations:
            blocks.append(CausalResidualBlock(channels, filters, dilation))
            channels = filters
        self.blocks = nn.ModuleList(blocks)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for block in self.blocks:
            x = block(x)
        return x


class TCNGRUBackbone(nn.Module):
    """Shared feature extractor: TCN -> MaxPool -> 2-layer GRU -> GAP.

    Returns the pooled feature vector (batch, GRU_HIDDEN), so both the
    baseline's single head and the improved model's two heads can reuse it.
    """

    def __init__(self):
        super().__init__()
        self.tcn = TCNBlock(N_CHANNELS, TCN_FILTERS)
        self.pool = nn.MaxPool1d(kernel_size=POOL_SIZE)
        self.gru = nn.GRU(input_size=TCN_FILTERS, hidden_size=GRU_HIDDEN,
                           num_layers=2, batch_first=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (batch, time=128, channels=9) -> (batch, channels, time) for Conv1d
        h = self.tcn(x.transpose(1, 2))          # (batch, 32, 128)
        h = self.pool(h)                          # (batch, 32, 32)
        h = h.transpose(1, 2)                      # (batch, 32, 32) -> (batch, time, channels) for GRU
        g, _ = self.gru(h)                         # (batch, time', 128)
        return g.mean(dim=1)                        # global average pool over time -> (batch, 128)


class TCNGRUBaseline(nn.Module):
    """The published model exactly as described (colloquium section 4.1.1), single
    six-class softmax head. Returns raw logits; use nn.CrossEntropyLoss
    (which applies log-softmax internally) rather than a separate softmax."""

    def __init__(self):
        super().__init__()
        self.backbone = TCNGRUBackbone()
        self.head = nn.Linear(GRU_HIDDEN, N_CLASSES)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        features = self.backbone(x)
        return self.head(features)


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
