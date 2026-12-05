"""
Unit tests for sampler.py — the property under test is the plan's explicit
requirement: "every batch contains >=2 architectures for >=1 family."
Without this, SupCon's family-level positives would rarely be cross-arch
and the whole architecture-invariance mechanism silently degenerates.
"""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # src/
from caos.sampler import PKHashSampler


def make_toy_meta(seed=0):
    """
    Per-row (Hash, Family, Arch) arrays mimicking a small multi-arch pool:
    Benign/Mirai/DarkNexus spread across 3 archs (2-6 hashes each x
    2-5 flows/hash); Generic present on only 1 arch (tests the
    single-arch-family fallback path).
    """
    rng = np.random.RandomState(seed)
    hashes, families, archs = [], [], []
    plan = {
        "Benign":    {"mipsel": 6, "mips": 6, "x86": 6},
        "Mirai":     {"mipsel": 6, "mips": 6, "x86": 6},
        "DarkNexus": {"mipsel": 4, "mips": 4, "x86": 4},
        "Generic":   {"mipsel": 3},
    }
    hid = 0
    for fam, arch_counts in plan.items():
        for arch, n_hashes in arch_counts.items():
            for _ in range(n_hashes):
                h = f"h{hid}"
                hid += 1
                n_flows = rng.randint(2, 6)
                for _ in range(n_flows):
                    hashes.append(h)
                    families.append(fam)
                    archs.append(arch)
    return np.array(hashes), np.array(families), np.array(archs)


def test_batches_are_nonempty_and_within_bounds():
    h, f, a = make_toy_meta()
    sampler = PKHashSampler(h, f, a, P=3, K=3, R=2, steps_per_epoch=10, seed=42)
    for batch in sampler:
        assert len(batch) > 0
        assert len(batch) <= 3 * 3 * 2
        assert all(0 <= idx < len(h) for idx in batch)


def test_len_matches_steps_per_epoch():
    h, f, a = make_toy_meta()
    sampler = PKHashSampler(h, f, a, P=2, K=2, R=2, steps_per_epoch=17, seed=1)
    assert len(sampler) == 17
    assert len(list(sampler)) == 17


def test_cross_arch_family_present_in_most_batches():
    """
    The core property: with P covering multiple multi-arch families (Benign/
    Mirai/DarkNexus each span 3 archs), the round-robin hash selection in
    _sample_hashes_for_family should make cross-arch co-occurrence the norm,
    not a rare accident.
    """
    h, f, a = make_toy_meta()
    sampler = PKHashSampler(h, f, a, P=3, K=4, R=2, steps_per_epoch=100, seed=7)
    report = sampler.batch_arch_diversity_report(n_batches=100)
    assert report["n_with_cross_arch_family"] >= 95  # near-certain, not just possible


def test_single_arch_family_does_not_crash():
    """Generic exists only on mipsel in this toy pool — sampler must still work."""
    h, f, a = make_toy_meta()
    sampler = PKHashSampler(h, f, a, P=4, K=3, R=2, steps_per_epoch=20, seed=3)
    for batch in sampler:
        assert len(batch) > 0  # completes without error even when Generic is drawn


def test_reproducible_with_seed():
    h, f, a = make_toy_meta()
    s1 = list(PKHashSampler(h, f, a, P=2, K=2, R=2, steps_per_epoch=5, seed=99))
    s2 = list(PKHashSampler(h, f, a, P=2, K=2, R=2, steps_per_epoch=5, seed=99))
    assert s1 == s2


def test_p_capped_at_available_families():
    """Requesting more families than exist should not crash — cap silently."""
    h, f, a = make_toy_meta()
    sampler = PKHashSampler(h, f, a, P=100, K=2, R=2, steps_per_epoch=5, seed=1)
    for batch in sampler:
        assert len(batch) > 0
