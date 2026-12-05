"""
Unit tests for arch_scaler.py (per-architecture standardisation).

Run: venv312/Scripts/python -m pytest src/caos/tests/test_arch_scaler.py -v
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # src/
from caos.arch_scaler import ArchStandardScaler, fit_arch_standardiser


def _df():
    rng = np.random.RandomState(0)
    rows = []
    for arch, mu, sd in [("a", 0.0, 1.0), ("b", 50.0, 3.0), ("c", -20.0, 0.5)]:
        x = rng.normal(mu, sd, size=(200, 2))
        d = pd.DataFrame(x, columns=["f0", "f1"])
        d["Arch"] = arch
        d["const"] = 7.0
        rows.append(d)
    return pd.concat(rows, ignore_index=True)


def test_each_architecture_is_standardised_to_zero_mean_unit_variance():
    df = _df()
    sc = ArchStandardScaler()
    for a in ["a", "b", "c"]:
        sc.fit_arch(a, df.loc[df.Arch == a, ["f0", "f1"]].to_numpy())
    out = sc.transform_with_arch(df[["f0", "f1"]].to_numpy(), df.Arch.to_numpy())
    for a in ["a", "b", "c"]:
        block = out[(df.Arch == a).to_numpy()]
        assert np.allclose(block.mean(axis=0), 0, atol=1e-9)
        assert np.allclose(block.std(axis=0), 1, atol=1e-9)


def test_constant_feature_maps_to_zero_not_nan():
    df = _df()
    sc = ArchStandardScaler().fit_arch("a", df.loc[df.Arch == "a", ["const"]].to_numpy())
    out = sc.transform_with_arch(df.loc[df.Arch == "a", ["const"]].to_numpy(),
                                 df.loc[df.Arch == "a", "Arch"].to_numpy())
    assert np.isfinite(out).all() and np.allclose(out, 0)


def test_unfitted_architecture_raises():
    sc = ArchStandardScaler().fit_arch("a", np.zeros((3, 2)))
    with pytest.raises(KeyError):
        sc.transform_with_arch(np.zeros((1, 2)), np.array(["z"]))


def test_fit_uses_train_rows_for_train_arch_and_test_rows_for_unseen_arch():
    df = _df()
    train_mask = (df.Arch == "a") & (df.index % 2 == 0)
    test_mask = df.Arch == "c"
    sc = fit_arch_standardiser(df, ["f0", "f1"], train_mask, test_mask)
    assert set(sc.params) == {"a", "c"}
    expect = df.loc[train_mask, ["f0", "f1"]].to_numpy().mean(axis=0)
    assert np.allclose(sc.params["a"][0], expect)
    expect_c = df.loc[test_mask, ["f0", "f1"]].to_numpy().mean(axis=0)
    assert np.allclose(sc.params["c"][0], expect_c)


def test_plain_transform_is_refused():
    with pytest.raises(RuntimeError):
        ArchStandardScaler().transform(np.zeros((1, 1)))
