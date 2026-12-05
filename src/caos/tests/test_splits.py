"""
Unit tests for splits.py — the property these tests protect is the one the
whole project depends on: no experiment Hash ever spans train/val/test, and
an open-set held-out family never leaks into train/val.

Run: venv312/Scripts/python -m pytest src/caos/tests/ -v
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # src/
from caos.splits import (
    same_arch_split, cross_arch_split, open_set_split,
    assert_disjoint_splits, relabel_unknown, UNKNOWN_LABEL,
)


def make_toy_df(seed=0):
    """
    Synthetic multi-arch dataset: 4 archs, several families with varied
    hash counts (including forced-train singletons/doubletons), and a
    Tsunami-like family that exists ONLY on one arch (arm-equivalent).
    """
    rng = np.random.RandomState(seed)
    rows = []
    families_per_arch = {
        "mipsel": {"Benign": 40, "Mirai": 30, "DarkNexus": 6, "Gafgyt": 4, "Generic": 2},
        "mips":   {"Benign": 40, "Mirai": 30, "DarkNexus": 6, "Gafgyt": 4, "Generic": 1},
        "x86":    {"Benign": 40, "Mirai": 30, "DarkNexus": 6, "Gafgyt": 2, "Generic": 3},
        "arm":    {"Benign": 40, "Mirai": 30, "DarkNexus": 8, "Tsunami": 3},
    }
    hash_counter = 0
    for arch, fam_counts in families_per_arch.items():
        for fam, n_hashes in fam_counts.items():
            for _ in range(n_hashes):
                h = f"h{hash_counter}"
                hash_counter += 1
                n_flows = rng.randint(2, 6)
                for _ in range(n_flows):
                    rows.append({
                        "Hash": h, "MalwareFamily": fam, "Arch": arch,
                        "feat1": rng.randn(),
                    })
    return pd.DataFrame(rows)


@pytest.fixture
def df():
    return make_toy_df()


def test_same_arch_split_disjoint(df):
    split = same_arch_split(df, arch="mipsel", test_size=0.2, val_size=0.1, seed=42)
    assert_disjoint_splits(split)  # should not raise
    # every hash in mipsel accounted for exactly once across train/val/test
    mipsel_hashes = set(df.loc[df["Arch"] == "mipsel", "Hash"].unique())
    covered = split["train_hashes"] | split["val_hashes"] | split["test_hashes"]
    assert covered == mipsel_hashes


def test_same_arch_split_forces_small_classes_to_train(df):
    split = same_arch_split(df, arch="mipsel", test_size=0.2, val_size=0.1, seed=42)
    # Generic has 2 hashes on mipsel -> below min_hashes_to_stratify=3 -> forced train
    generic_hashes = set(df.loc[(df["Arch"] == "mipsel") & (df["MalwareFamily"] == "Generic"), "Hash"])
    assert generic_hashes.issubset(split["train_hashes"])
    assert generic_hashes.isdisjoint(split["val_hashes"])
    assert generic_hashes.isdisjoint(split["test_hashes"])


def test_cross_arch_split_test_arch_fully_held_out(df):
    split = cross_arch_split(df, train_archs=["mipsel", "mips"], test_arch="x86",
                              val_size=0.1, seed=42)
    assert_disjoint_splits(split)
    x86_hashes = set(df.loc[df["Arch"] == "x86", "Hash"].unique())
    # ALL of x86 is test — none of it leaks into train or val
    assert x86_hashes == split["test_hashes"]
    assert x86_hashes.isdisjoint(split["train_hashes"])
    assert x86_hashes.isdisjoint(split["val_hashes"])
    # train/val only ever come from the train archs
    trainval_hashes = split["train_hashes"] | split["val_hashes"]
    trainval_source_archs = set(
        df.loc[df["Hash"].isin(trainval_hashes), "Arch"].unique()
    )
    assert trainval_source_archs <= {"mipsel", "mips"}


def test_open_set_lofo_excludes_family_from_train_val(df):
    split = open_set_split(
        df, held_out_family="DarkNexus", base_split_fn=same_arch_split,
        arch="mipsel", test_size=0.2, val_size=0.1, seed=42,
    )
    assert_disjoint_splits(split)
    dn_hashes = set(df.loc[(df["Arch"] == "mipsel") & (df["MalwareFamily"] == "DarkNexus"), "Hash"])
    assert dn_hashes.isdisjoint(split["train_hashes"])
    assert dn_hashes.isdisjoint(split["val_hashes"])
    assert dn_hashes == split["unknown_hashes"]
    assert dn_hashes.issubset(split["test_hashes"])


def test_open_set_natively_unseen_family_needs_no_filtering(df):
    """Tsunami exists ONLY on arm; held out via cross_arch to arm."""
    split = open_set_split(
        df, held_out_family="Tsunami", base_split_fn=cross_arch_split,
        train_archs=["mipsel", "mips", "x86"], test_arch="arm", val_size=0.1, seed=42,
    )
    assert_disjoint_splits(split)
    tsunami_hashes = set(df.loc[df["MalwareFamily"] == "Tsunami", "Hash"])
    assert len(tsunami_hashes) == 3
    assert tsunami_hashes == split["unknown_hashes"]
    assert tsunami_hashes.isdisjoint(split["train_hashes"])
    assert tsunami_hashes.isdisjoint(split["val_hashes"])


def test_relabel_unknown(df):
    split = open_set_split(
        df, held_out_family="DarkNexus", base_split_fn=same_arch_split,
        arch="mipsel", test_size=0.2, val_size=0.1, seed=42,
    )
    y_relabelled = relabel_unknown(df["MalwareFamily"], df["Hash"], split["unknown_hashes"])
    unknown_rows = y_relabelled == UNKNOWN_LABEL
    assert set(df.loc[unknown_rows, "Hash"].unique()) == split["unknown_hashes"]
    # original DarkNexus label is gone wherever relabelled
    assert not ((y_relabelled == "DarkNexus")).any() or \
        set(df.loc[y_relabelled == "DarkNexus", "Hash"]).isdisjoint(split["unknown_hashes"])


def test_reproducible_with_same_seed(df):
    s1 = same_arch_split(df, arch="mipsel", test_size=0.2, val_size=0.1, seed=42)
    s2 = same_arch_split(df, arch="mipsel", test_size=0.2, val_size=0.1, seed=42)
    assert s1["train_hashes"] == s2["train_hashes"]
    assert s1["val_hashes"] == s2["val_hashes"]
    assert s1["test_hashes"] == s2["test_hashes"]


def test_different_seed_gives_different_split(df):
    s1 = same_arch_split(df, arch="mipsel", test_size=0.2, val_size=0.1, seed=42)
    s2 = same_arch_split(df, arch="mipsel", test_size=0.2, val_size=0.1, seed=43)
    assert s1["test_hashes"] != s2["test_hashes"]
