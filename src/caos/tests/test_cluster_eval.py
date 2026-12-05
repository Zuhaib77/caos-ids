"""
Unit tests for cluster_eval.py: hash-cluster bootstrap, design effect,
paired deltas and label-free threshold rules, on synthetic data with known
properties.

Run: venv312/Scripts/python -m pytest src/caos/tests/test_cluster_eval.py -v
"""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # src/
from caos import cluster_eval as ce


def _record(n_hash_known=40, n_hash_unk=20, flows=30, sep=2.0, hash_sd=1.0,
            flow_sd=0.1, seed=0):
    """Synthetic hash-clustered scores: each hash has a latent mean; flows add
    small noise, so flows within a hash are strongly correlated."""
    rng = np.random.RandomState(seed)
    means = np.concatenate([rng.normal(0, hash_sd, n_hash_known),
                            rng.normal(sep, hash_sd, n_hash_unk)])
    unk_h = np.concatenate([np.zeros(n_hash_known, bool), np.ones(n_hash_unk, bool)])
    hash_f = np.repeat(np.arange(len(means)), flows).astype(str)
    score_f = np.repeat(means, flows) + rng.normal(0, flow_sd, len(means) * flows)
    unk_f = np.repeat(unk_h, flows)
    return {
        "score_h": means, "unk_h": unk_h,
        "yt_h": np.zeros(len(means), int), "yp_h": np.zeros(len(means), int),
        "hashes": np.arange(len(means)).astype(str),
        "score_f": score_f, "unk_f": unk_f, "hash_f": hash_f, "threshold": 1.645,
    }


def test_bootstrap_ci_brackets_point_estimate():
    ci = ce.cluster_bootstrap_ci(_record(), n_boot=200, seed=1)
    a = ci["auroc"]
    assert a["ci_low"] <= a["point"] <= a["ci_high"]
    assert 0.5 < a["point"] <= 1.0


def test_bootstrap_requires_both_classes():
    rec = _record()
    rec["unk_h"] = np.zeros_like(rec["unk_h"])
    assert ce.cluster_bootstrap_ci(rec, n_boot=20) == {}


def test_design_effect_exceeds_one_for_clustered_scores():
    out = ce.design_effect_auroc(_record(flows=40), n_boot=60, seed=2)
    assert out["design_effect"] > 5
    assert out["ess"] < out["n_flows"] / 5
    assert out["se_cluster"] > out["se_iid"]


def test_design_effect_near_one_without_clustering():
    # flow noise dominates the (zero) hash-level spread -> flows ~ independent
    rec = _record(hash_sd=1e-6, flow_sd=1.0, sep=0.0, flows=40)
    rec["score_f"] = np.random.RandomState(3).normal(size=len(rec["score_f"]))
    out = ce.design_effect_auroc(rec, n_boot=80, seed=3)
    assert 0.3 < out["design_effect"] < 3.0


def test_paired_delta_identical_models_is_zero():
    a = _record()
    out = ce.paired_bootstrap_delta(a, dict(a), "auroc", n_boot=100)
    assert out["delta"] == pytest.approx(0.0)
    assert not out["excludes_zero"]


def test_paired_delta_detects_better_model():
    a = _record(sep=3.0)
    b = dict(a)
    rng = np.random.RandomState(4)
    b["score_h"] = rng.normal(size=len(a["score_h"]))  # uninformative
    out = ce.paired_bootstrap_delta(a, b, "auroc", n_boot=200)
    assert out["delta"] > 0.2 and out["excludes_zero"]


def test_paired_delta_rejects_different_hash_sets():
    a = _record()
    b = dict(a)
    b["hashes"] = np.array([f"x{i}" for i in range(len(a["hashes"]))])
    assert ce.paired_bootstrap_delta(a, b) is None


def test_oscr_tie_aware_matches_reference_without_ties_and_ignores_order():
    from caos.metrics import oscr
    rng = np.random.RandomState(7)
    n = 300
    s = rng.normal(size=n)
    u = rng.rand(n) < 0.2
    yt = rng.randint(0, 3, n)
    yp = np.where(rng.rand(n) < 0.7, yt, rng.randint(0, 3, n))
    assert ce.oscr_tie_aware(s, u, yt, yp) == pytest.approx(oscr(s, u, yt, yp))
    # heavy ties: result independent of row order
    s_t = np.round(s, 0)
    base = ce.oscr_tie_aware(s_t, u, yt, yp)
    order = np.argsort(u, kind="stable")  # known first, then unknown
    assert ce.oscr_tie_aware(s_t[order], u[order], yt[order], yp[order]) == pytest.approx(base)


def test_target_quantile_rule_fixes_alarm_budget():
    rec = _record(n_hash_unk=0 + 2, sep=0.0)
    thr = ce.target_quantile_threshold(rec["score_h"], 0.95)
    out = ce.evaluate_rule(rec, thr)
    assert 0.03 <= out["overall_reject_rate"] <= 0.08


def test_otsu_separates_bimodal_scores():
    rng = np.random.RandomState(5)
    s = np.concatenate([rng.normal(0, 0.3, 500), rng.normal(5, 0.3, 500)])
    assert 1.0 < ce.otsu_threshold(s) < 4.0


def test_evaluate_rule_informedness_is_udr_minus_false_alarm():
    rec = _record(sep=6.0)
    out = ce.evaluate_rule(rec, threshold=3.0)
    assert out["informedness"] == pytest.approx(out["udr"] - out["known_reject_rate"])
    assert out["informedness"] > 0.8


def _cal_df(spec):
    """spec: {(unit, rule): (informedness, known_reject_rate)} -> long frame, 2 seeds.
    A fold whose informedness is None is closed-set (no unknown hashes)."""
    import pandas as pd
    rows = []
    for (unit, rule), (inf, krr) in spec.items():
        for seed in (0, 1):
            rows.append({"exp": "X", "unit": unit, "model": "m", "seed": seed, "rule": rule,
                         "n_unknown_hashes": 0 if inf is None else 5,
                         "known_reject_rate": krr + 0.01 * seed,
                         "udr": float("nan") if inf is None else inf + krr,
                         "informedness": float("nan") if inf is None else inf})
    return pd.DataFrame(rows)


DEP = "val_known_only (deployed)"


def test_lofo_selection_excludes_heldout_fold_and_deployed_rule():
    # otsu looks best on the held-out fold A only; on the other folds quantile wins.
    spec = {}
    for unit, o, q in (("A", 0.9, 0.1), ("B", 0.1, 0.4), ("C", 0.1, 0.4)):
        spec[(unit, DEP)] = (0.99, 0.5)          # deployed is excluded despite its score
        spec[(unit, "target_otsu")] = (o, 0.05)
        spec[(unit, "target_quantile_95")] = (q, 0.05)
    out = ce.lofo_rule_selection(_cal_df(spec))
    a = out[out.unit == "A"].iloc[0]
    assert a.selected_rule == "target_quantile_95"
    assert a.sel_informedness_mean == pytest.approx(0.1)
    assert a.dep_informedness_mean == pytest.approx(0.99)


def test_lofo_fallback_to_quantile_when_none_meets_false_alarm_cap():
    spec = {}
    for unit in ("A", "B"):
        spec[(unit, DEP)] = (0.5, 0.5)
        spec[(unit, "target_otsu")] = (0.9, 0.4)
        spec[(unit, "target_quantile_95")] = (0.0, 0.3)
        spec[(unit, "target_median_mad")] = (0.5, 0.3)
    out = ce.lofo_rule_selection(_cal_df(spec), max_false_alarm=0.10)
    assert set(out.selected_rule) == {"target_quantile_95"}


def test_lofo_closed_set_fold_constrains_others_but_not_objective():
    spec = {}
    for unit in ("A", "B"):
        spec[(unit, DEP)] = (0.5, 0.5)
        spec[(unit, "target_otsu")] = (0.8, 0.05)
        spec[(unit, "target_quantile_95")] = (0.2, 0.05)
    # closed-set fold: otsu false-alarms heavily there, quantile does not
    spec[("C", DEP)] = (None, 0.5)
    spec[("C", "target_otsu")] = (None, 0.60)
    spec[("C", "target_quantile_95")] = (None, 0.05)
    out = ce.lofo_rule_selection(_cal_df(spec), max_false_alarm=0.10)
    assert out[out.unit == "A"].iloc[0].selected_rule == "target_quantile_95"
    c = out[out.unit == "C"].iloc[0]
    assert c.selected_rule == "target_otsu"          # chosen on unknown folds A, B only
    assert np.isnan(c.sel_informedness_mean)
    assert c.sel_known_reject_rate_mean == pytest.approx(0.605)
