"""Checks on the TCN-GRU reproduction (colloquium section 4.1.1) before trusting any
training run: parameter count near the paper's ~180k, causality of the TCN
(a future timestep must not affect an earlier timestep's output), and that
training actually reduces loss on a small subset."""

import torch
from torch import nn

from src.models.tcn_gru_baseline import TCNGRUBaseline, count_parameters


def test_parameter_count_close_to_paper():
    model = TCNGRUBaseline()
    n_params = count_parameters(model)
    # Raja Sekaran et al. (2024) report "about 180,000 parameters" for this
    # architecture description; allow some slack since they did not publish
    # exact layer-by-layer numbers.
    assert 150_000 <= n_params <= 210_000, (
        f"Parameter count {n_params} is far from the paper's ~180k - re-check "
        "the architecture reading in colloquium section 4.1.1 before training."
    )


def test_output_shape():
    model = TCNGRUBaseline()
    x = torch.randn(4, 128, 9)
    out = model(x)
    assert out.shape == (4, 6)


def test_tcn_causality():
    """Perturbing a late timestep must not change an earlier timestep's TCN
    output - this is what "causal" means and is the whole point of the
    left-only padding in CausalResidualBlock."""
    model = TCNGRUBaseline()
    model.eval()

    x = torch.randn(1, 128, 9)
    x_perturbed = x.clone()
    x_perturbed[:, 100:, :] += 5.0  # perturb only late timesteps (>= index 100)

    with torch.no_grad():
        h = model.backbone.tcn(x.transpose(1, 2))
        h_perturbed = model.backbone.tcn(x_perturbed.transpose(1, 2))

    # outputs at early timesteps (well before the perturbation, after
    # accounting for the largest dilation's receptive field) must be
    # unaffected by the later perturbation
    early_cutoff = 50
    assert torch.allclose(h[:, :, :early_cutoff], h_perturbed[:, :, :early_cutoff], atol=1e-5)


def test_training_reduces_loss():
    torch.manual_seed(0)
    model = TCNGRUBaseline()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
    loss_fn = nn.CrossEntropyLoss()

    x = torch.randn(16, 128, 9)
    y = torch.randint(0, 6, (16,))

    losses = []
    for _ in range(20):
        optimizer.zero_grad()
        logits = model(x)
        loss = loss_fn(logits, y)
        loss.backward()
        optimizer.step()
        losses.append(loss.item())

    assert losses[-1] < losses[0]
