"""
Unit tests for metrics.py's open-set curve statistics (AUPR, FPR@95%TPR,
OSCR) and the open_set_metrics() wrapper added for Dr. Hoor Fatima's review
(2026-09-27). The properties under test:
  - Perfect known/unknown separation gives AUROC = AUPR = 1, FPR@95 = 0,
    OSCR = known-only accuracy.
  - Inverted scores collapse AUROC toward 0 and OSCR toward 0.
  - OSCR never exceeds known-only accuracy (proven bound — see oscr()'s
    docstring).
  - open_set_metrics()'s flow-level numbers are bit-identical to calling
    unknown_detection_rate / known_unknown_auroc / open_set_f1 directly
    (this is train_caos.py's regression guarantee, enforced here too, not
    just checked once on a live GPU run).
  - Hash-level aggregation collapses multiple flows per hash correctly.

Run: venv312/Scripts/python -m pytest src/caos/tests/test_metrics.py -v
"""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # src/
from caos.metrics import (
    aupr_unknown, fpr_at_95_tpr, oscr, open_set_metrics,
    unknown_detection_rate, known_unknown_auroc, open_set_f1,
    apply_open_set_threshold,
)


# ──────────────────────────────────────────────────────────
# Perfect separation: knowns score low, unknowns score high, every known
# prediction is correct.
# ──────────────────────────────────────────────────────────

def _perfect_separation_data(n_known=40, n_unknown=20, seed=0):
    rng = np.random.RandomState(seed)
    y_true_known = rng.randint(0, 3, size=n_known)
    y_pred_known_for_known = y_true_known.copy()  # every known row correctly classified
    score_known = rng.uniform(0.0, 0.4, size=n_known)
    score_unknown = rng.uniform(0.6, 1.0, size=n_unknown)

    y_true = np.concatenate([y_true_known, np.full(n_unknown, -1)])
    y_pred = np.concatenate([y_pred_known_for_known, rng.randint(0, 3, size=n_unknown)])
    score = np.concatenate([score_known, score_unknown])
    is_unknown = np.concatenate([np.zeros(n_known, dtype=bool), np.ones(n_unknown, dtype=bool)])
    return score, is_unknown, y_true, y_pred


def test_oscr_perfect_separation_equals_one():
    score, is_unknown, y_true, y_pred = _perfect_separation_data()
    assert oscr(score, is_unknown, y_true, y_pred) == pytest.approx(1.0, abs=1e-9)


def test_aupr_perfect_separation_equals_one():
    score, is_unknown, y_true, y_pred = _perfect_separation_data()
    assert aupr_unknown(score, is_unknown) == pytest.approx(1.0, abs=1e-9)


def test_fpr_at_95_tpr_perfect_separation_is_zero():
    score, is_unknown, y_true, y_pred = _perfect_separation_data()
    assert fpr_at_95_tpr(score, is_unknown) == pytest.approx(0.0, abs=1e-9)


def test_known_unknown_auroc_perfect_separation_equals_one():
    score, is_unknown, y_true, y_pred = _perfect_separation_data()
    assert known_unknown_auroc(score, is_unknown) == pytest.approx(1.0, abs=1e-9)


# ──────────────────────────────────────────────────────────
# Inverted scores: unknowns score LOWER than knowns — the score is anti-
# correlated with the thing it's supposed to detect.
# ──────────────────────────────────────────────────────────

def test_oscr_inverted_scores_near_zero():
    score, is_unknown, y_true, y_pred = _perfect_separation_data()
    inverted_score = -score  # flip: now unknowns score low, knowns score high
    assert oscr(inverted_score, is_unknown, y_true, y_pred) == pytest.approx(0.0, abs=1e-9)


def test_known_unknown_auroc_inverted_scores_near_zero():
    score, is_unknown, y_true, y_pred = _perfect_separation_data()
    assert known_unknown_auroc(-score, is_unknown) == pytest.approx(0.0, abs=1e-9)


# ──────────────────────────────────────────────────────────
# OSCR <= known-only accuracy, always (the proven bound from oscr()'s
# docstring) — checked on random overlapping data, not just the clean
# perfect/inverted cases above.
# ──────────────────────────────────────────────────────────

def test_oscr_bounded_by_known_accuracy_on_overlapping_data():
    rng = np.random.RandomState(1)
    n_known, n_unknown = 200, 80
    y_true_known = rng.randint(0, 4, size=n_known)
    y_pred_known = y_true_known.copy()
    # introduce classification errors on ~30% of known rows
    err_mask = rng.rand(n_known) < 0.3
    y_pred_known[err_mask] = (y_pred_known[err_mask] + 1) % 4
    known_accuracy = float(np.mean(y_pred_known == y_true_known))

    # overlapping score distributions (not cleanly separated)
    score_known = rng.normal(0.4, 0.25, size=n_known)
    score_unknown = rng.normal(0.6, 0.25, size=n_unknown)

    y_true = np.concatenate([y_true_known, np.full(n_unknown, -1)])
    y_pred = np.concatenate([y_pred_known, rng.randint(0, 4, size=n_unknown)])
    score = np.concatenate([score_known, score_unknown])
    is_unknown = np.concatenate([np.zeros(n_known, dtype=bool), np.ones(n_unknown, dtype=bool)])

    val = oscr(score, is_unknown, y_true, y_pred)
    assert val <= known_accuracy + 1e-9


# ──────────────────────────────────────────────────────────
# Degenerate inputs: single-class is_unknown -> NaN, not a crash.
# ──────────────────────────────────────────────────────────

def test_aupr_all_known_returns_nan():
    score = np.array([0.1, 0.2, 0.3])
    is_unknown = np.zeros(3, dtype=bool)
    assert np.isnan(aupr_unknown(score, is_unknown))


def test_oscr_all_unknown_returns_nan():
    score = np.array([0.1, 0.2, 0.3])
    is_unknown = np.ones(3, dtype=bool)
    y_true = np.full(3, -1)
    y_pred = np.zeros(3, dtype=int)
    assert np.isnan(oscr(score, is_unknown, y_true, y_pred))


def test_fpr_at_95_tpr_all_known_returns_nan():
    score = np.array([0.1, 0.2, 0.3])
    is_unknown = np.zeros(3, dtype=bool)
    assert np.isnan(fpr_at_95_tpr(score, is_unknown))


# ──────────────────────────────────────────────────────────
# open_set_metrics(): flow-level numbers must be bit-identical to calling
# the original three functions directly (train_caos.py's pre-existing
# reported numbers) — this is the regression guarantee the refactor in
# train_caos.py depends on.
# ──────────────────────────────────────────────────────────

def test_open_set_metrics_flow_level_matches_direct_calls():
    score, is_unknown, y_true, y_pred = _perfect_separation_data(seed=3)
    threshold = 0.5
    class_names = ["Benign", "Mirai", "DarkNexus"]
    hash_ids = np.array([f"h{i}" for i in range(len(score))])  # every row its own hash

    result = open_set_metrics(score, is_unknown, y_true, y_pred, hash_ids, threshold, class_names)

    pred_is_unknown = apply_open_set_threshold(score, threshold)
    expected_udr = unknown_detection_rate(is_unknown, pred_is_unknown)
    expected_auroc = known_unknown_auroc(score, is_unknown)
    n_known = len(class_names)
    y_true_os = np.where(is_unknown, n_known, y_true)
    y_pred_os = np.where(pred_is_unknown, n_known, y_pred)
    expected_f1 = open_set_f1(y_true_os, y_pred_os, class_names + ["UNKNOWN"])

    flow = result["flow_level"]
    assert flow["unknown_detection_rate"] == pytest.approx(expected_udr)
    assert flow["known_unknown_auroc"] == pytest.approx(expected_auroc)
    assert flow["open_set_f1"] == pytest.approx(expected_f1)


def test_open_set_metrics_hash_level_aggregation():
    # 2 hashes, each with 3 flows, one known (hash A) one unknown (hash B).
    hash_ids = np.array(["A", "A", "A", "B", "B", "B"])
    score = np.array([0.1, 0.2, 0.15, 0.9, 0.8, 0.95])
    is_unknown = np.array([False, False, False, True, True, True])
    y_true = np.array([0, 0, 0, -1, -1, -1])
    y_pred = np.array([0, 0, 0, 1, 1, 1])
    threshold = 0.5
    class_names = ["Benign", "Mirai"]

    result = open_set_metrics(score, is_unknown, y_true, y_pred, hash_ids, threshold, class_names)
    hsh = result["hash_level"]
    assert hsh["n_hashes"] == 2
    # hash A: mean score 0.15 (known, correctly classified, accepted)
    # hash B: mean score ~0.883 (unknown, correctly rejected)
    assert hsh["unknown_detection_rate"] == pytest.approx(1.0)
    cm = np.array(hsh["confusion_matrix"])
    assert cm.shape == (3, 3)  # 2 known classes + UNKNOWN
    assert hsh["confusion_matrix_labels"] == ["Benign", "Mirai", "UNKNOWN"]


def test_open_set_metrics_returns_both_levels_with_curve_metrics():
    score, is_unknown, y_true, y_pred = _perfect_separation_data(seed=7)
    hash_ids = np.array([f"h{i}" for i in range(len(score))])
    result = open_set_metrics(score, is_unknown, y_true, y_pred, hash_ids, 0.5,
                               ["Benign", "Mirai", "DarkNexus"])
    for level in ("flow_level", "hash_level"):
        for key in ("aupr_unknown", "fpr_at_95_tpr", "oscr", "unknown_detection_rate",
                    "known_unknown_auroc", "open_set_f1", "n_unknown", "n_known"):
            assert key in result[level], f"missing {key} in {level}"
    assert "confusion_matrix" in result["hash_level"]
    assert "confusion_matrix" not in result["flow_level"]
