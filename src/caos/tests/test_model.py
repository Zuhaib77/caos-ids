"""
Unit tests for model.py — forward-pass shapes, the L2-normalized embedding
invariant every downstream piece (SupCon, prototypes) depends on, the GRL's
gradient-reversal property, and the EMA prototype update.
"""
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # src/
from caos.model import CAOSIDS, GradientReversalLayer, CAOSEncoder


N_PCAP, N_SAR, N_CLASSES, N_ARCHS = 39, 256, 5, 3


@pytest.fixture
def model():
    torch.manual_seed(0)
    return CAOSIDS(n_pcap=N_PCAP, n_sar=N_SAR, n_known_classes=N_CLASSES, n_archs=N_ARCHS,
                    embed_dim=32, pcap_hidden=16, sar_hidden=32, fusion_hidden=16)


def _toy_batch(batch_size=8):
    torch.manual_seed(1)
    x_pcap = torch.randn(batch_size, N_PCAP)
    x_sar = torch.randn(batch_size, N_SAR)
    y = torch.randint(0, N_CLASSES, (batch_size,))
    arch = torch.randint(0, N_ARCHS, (batch_size,))
    return x_pcap, x_sar, y, arch


def test_forward_shapes(model):
    x_pcap, x_sar, y, arch = _toy_batch()
    z, logits, arch_logits = model(x_pcap, x_sar)
    assert z.shape == (8, 32)
    assert logits.shape == (8, N_CLASSES)
    assert arch_logits.shape == (8, N_ARCHS)


def test_embeddings_are_l2_normalized(model):
    x_pcap, x_sar, y, arch = _toy_batch()
    model.eval()
    with torch.no_grad():
        z, _, _ = model(x_pcap, x_sar)
    norms = z.norm(dim=1)
    assert torch.allclose(norms, torch.ones_like(norms), atol=1e-5)


def test_grl_forward_is_identity():
    grl = GradientReversalLayer(lambd=1.0)
    x = torch.randn(4, 8, requires_grad=True)
    out = grl(x)
    assert torch.allclose(out, x)


def test_grl_reverses_and_scales_gradient():
    x = torch.randn(4, 8, requires_grad=True)
    grl = GradientReversalLayer(lambd=2.0)
    out = grl(x)
    loss = out.sum()
    loss.backward()
    # d(sum(x))/dx = 1 everywhere; GRL should flip sign and scale by lambd
    assert torch.allclose(x.grad, torch.full_like(x, -2.0))


def test_grl_lambda_is_mutable(model):
    model.set_grl_lambda(0.0)
    assert model.grl.lambd == 0.0
    model.set_grl_lambda(0.75)
    assert model.grl.lambd == 0.75


def test_prototype_update_initializes_and_tracks_class_mean(model):
    torch.manual_seed(2)
    z = F.normalize(torch.randn(20, model.embed_dim), dim=1)
    y = torch.tensor([0] * 10 + [1] * 10)
    assert not model.proto_initialized[0]
    model.update_prototypes(z, y)
    assert bool(model.proto_initialized[0])
    assert bool(model.proto_initialized[1])
    # class-0 prototype should be closer (cosine) to class-0 mean than class-1's
    proto0 = model.prototypes[0]
    mean0 = F.normalize(z[y == 0].mean(dim=0, keepdim=True), dim=1).squeeze(0)
    mean1 = F.normalize(z[y == 1].mean(dim=0, keepdim=True), dim=1).squeeze(0)
    assert (proto0 @ mean0) > (proto0 @ mean1)


def test_prototype_update_is_ema_not_overwrite(model):
    # NOTE: an exactly-antipodal second batch is a degenerate case for this
    # test — normalize(0.9*u + 0.1*(-u)) == normalize(0.8*u) == u for any
    # momentum > 0.5, so direction never visibly moves even though the EMA
    # math is correct. Use an ORTHOGONAL second direction instead, where
    # partial movement is actually observable.
    d = model.embed_dim
    v1 = torch.zeros(d); v1[0] = 1.0
    v2 = torch.zeros(d); v2[1] = 1.0  # orthogonal to v1

    y1 = torch.zeros(4, dtype=torch.long)
    model.update_prototypes(v1.unsqueeze(0).repeat(4, 1), y1)
    proto_after_first = model.prototypes[0].clone()
    assert torch.allclose(proto_after_first, v1, atol=1e-5)

    model.update_prototypes(v2.unsqueeze(0).repeat(4, 1), y1)
    proto_after_second = model.prototypes[0].clone()

    # Moved away from pure v1 ...
    assert not torch.allclose(proto_after_second, proto_after_first, atol=1e-3)
    # ... but (momentum=0.9) not snapped fully onto v2 either — v1 stays dominant.
    assert not torch.allclose(proto_after_second, v2, atol=1e-3)
    assert proto_after_second[0] > proto_after_second[1]


def test_open_set_scores_shapes_and_finite(model):
    x_pcap, x_sar, y, arch = _toy_batch()
    model.eval()
    with torch.no_grad():
        z, logits, _ = model(x_pcap, x_sar)
        model.update_prototypes(z, y)
        min_dist, energy, msp = model.open_set_scores(z, logits)
    assert min_dist.shape == (8,)
    assert energy.shape == (8,)
    assert msp.shape == (8,)
    assert torch.isfinite(min_dist).all()
    assert torch.isfinite(energy).all()
    assert torch.isfinite(msp).all()
    assert (msp >= 0).all() and (msp <= 1).all()  # 1 - max_softmax, bounded [0,1]
    # cosine distance is bounded in [0, 2]
    assert (min_dist >= -1e-5).all() and (min_dist <= 2 + 1e-5).all()


def test_encoder_alone_matches_full_model_embedding(model):
    """CAOSEncoder is reused standalone by CAOSIDS.encoder — sanity check the wiring."""
    x_pcap, x_sar, y, arch = _toy_batch()
    model.eval()
    with torch.no_grad():
        z_full, _, _ = model(x_pcap, x_sar)
        z_direct = model.encoder(x_pcap, x_sar)
    assert torch.allclose(z_full, z_direct)
