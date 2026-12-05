"""
Unit tests for losses.py — SupConLoss's core contract (same-family pairs
pulled together, cross-family pushed apart, degenerate batches handled) and
the GRL lambda schedule.
"""
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # src/
from caos.losses import SupConLoss, arch_adversarial_loss, grl_lambda_schedule


def test_supcon_loss_is_finite_and_nonnegative_typical_batch():
    torch.manual_seed(0)
    z = F.normalize(torch.randn(12, 16), dim=1)
    y = torch.tensor([0, 0, 0, 1, 1, 1, 2, 2, 2, 3, 3, 3])
    loss_fn = SupConLoss(temperature=0.1)
    loss = loss_fn(z, y)
    assert torch.isfinite(loss)
    assert loss.item() >= 0


def test_supcon_loss_lower_for_tightly_clustered_same_class():
    """Tight, well-separated clusters per class should yield a smaller SupCon
    loss than the same labels applied to random noise embeddings."""
    torch.manual_seed(1)
    loss_fn = SupConLoss(temperature=0.1)
    y = torch.tensor([0, 0, 0, 0, 1, 1, 1, 1])

    # Well-clustered: class 0 near [1,0,...], class 1 near [0,1,...]
    base = torch.zeros(8, 16)
    base[:4, 0] = 1.0
    base[4:, 1] = 1.0
    z_clustered = F.normalize(base + 0.01 * torch.randn(8, 16), dim=1)

    # Random: no relationship to labels
    z_random = F.normalize(torch.randn(8, 16), dim=1)

    loss_clustered = loss_fn(z_clustered, y)
    loss_random = loss_fn(z_random, y)
    assert loss_clustered.item() < loss_random.item()


def test_supcon_loss_handles_no_positives_without_crashing():
    """Every sample its own class (no positives anywhere) must not raise/NaN."""
    torch.manual_seed(2)
    z = F.normalize(torch.randn(6, 8), dim=1)
    y = torch.arange(6)  # all distinct classes
    loss_fn = SupConLoss(temperature=0.1)
    loss = loss_fn(z, y)
    assert torch.isfinite(loss)
    assert loss.item() == pytest.approx(0.0, abs=1e-6)


def test_supcon_loss_is_differentiable():
    torch.manual_seed(3)
    z_raw = torch.randn(10, 8, requires_grad=True)
    y = torch.tensor([0, 0, 1, 1, 2, 2, 0, 1, 2, 0])
    z = F.normalize(z_raw, dim=1)
    loss_fn = SupConLoss(temperature=0.1)
    loss = loss_fn(z, y)
    loss.backward()
    assert z_raw.grad is not None
    assert torch.isfinite(z_raw.grad).all()


def test_arch_adversarial_loss_matches_cross_entropy():
    torch.manual_seed(4)
    logits = torch.randn(10, 3)
    labels = torch.randint(0, 3, (10,))
    loss = arch_adversarial_loss(logits, labels)
    expected = torch.nn.functional.cross_entropy(logits, labels)
    assert torch.allclose(loss, expected)


def test_grl_lambda_schedule_endpoints_and_monotonic():
    start = grl_lambda_schedule(0.0)
    mid = grl_lambda_schedule(0.5)
    end = grl_lambda_schedule(1.0)
    assert start == pytest.approx(0.0, abs=1e-6)
    assert 0.0 < mid < end <= 1.0
    assert end == pytest.approx(1.0, abs=1e-3)
