"""
metrics.py — Closed-set + open-set evaluation, computed at BOTH flow level and
hash level.

Why hash level matters: a single experiment hash contributes thousands of
correlated PCAP flows (e.g. one DarkNexus run ~ hundreds of flows from one
execution). Flow-level metrics on 9,938 DarkNexus flows overstate confidence
badly when those flows come from only 50 independent hashes (see
results/caos/census.csv). Hash-level metrics — one verdict per hash via
majority vote over its flows — report the honest N and are what this
project's per-class conclusions should be based on; flow-level numbers are
reported alongside for comparability with the earlier PCAP-SAR paper, not as
the headline claim.

src/evaluate.py in this repo is empty (0 bytes) — this module is written
fresh rather than reviving it.
"""
from collections import Counter

import numpy as np
import pandas as pd
from sklearn.metrics import (
    f1_score, precision_score, recall_score, matthews_corrcoef,
    roc_auc_score, average_precision_score, confusion_matrix,
)

from caos.splits import UNKNOWN_LABEL


# ──────────────────────────────────────────────────────────
# Flow -> hash aggregation
# ──────────────────────────────────────────────────────────

def hash_level_majority_vote(y_pred: np.ndarray, hash_ids: np.ndarray) -> dict:
    """Majority-vote flow-level predictions up to one verdict per hash.
    Returns {hash_id: predicted_class}."""
    df = pd.DataFrame({"hash": hash_ids, "pred": y_pred})
    out = {}
    for h, group in df.groupby("hash"):
        out[h] = Counter(group["pred"]).most_common(1)[0][0]
    return out


def to_hash_level(y_true: np.ndarray, y_pred: np.ndarray, hash_ids: np.ndarray) -> tuple:
    """
    Collapse flow-level arrays to hash-level arrays: one true label (assumed
    constant within a hash — true by construction of the fusion pipeline)
    and one majority-vote predicted label per unique hash.
    Returns (y_true_hash, y_pred_hash, unique_hashes) — all length = n_hashes.
    """
    df = pd.DataFrame({"hash": hash_ids, "true": y_true, "pred": y_pred})
    true_per_hash = df.groupby("hash")["true"].agg(lambda s: Counter(s).most_common(1)[0][0])
    pred_per_hash = df.groupby("hash")["pred"].agg(lambda s: Counter(s).most_common(1)[0][0])
    hashes = true_per_hash.index.to_numpy()
    return true_per_hash.to_numpy(), pred_per_hash.to_numpy(), hashes


# ──────────────────────────────────────────────────────────
# Closed-set metrics
# ──────────────────────────────────────────────────────────

def false_positive_rate(y_true: np.ndarray, y_pred: np.ndarray, cls: int) -> float:
    """FPR for one class in a one-vs-rest sense: FP / (FP + TN)."""
    y_true_bin = (y_true == cls)
    y_pred_bin = (y_pred == cls)
    fp = int(np.sum((~y_true_bin) & y_pred_bin))
    tn = int(np.sum((~y_true_bin) & (~y_pred_bin)))
    return fp / (fp + tn) if (fp + tn) > 0 else 0.0


def closed_set_metrics(y_true: np.ndarray, y_pred: np.ndarray, class_names: list,
                        y_score: np.ndarray = None, labels: list = None) -> dict:
    """
    y_score, if given: (n_samples, n_classes) predicted probabilities, used
    for PR-AUC / ROC-AUC (one-vs-rest, macro-averaged over `labels`).
    labels: which class indices to include (e.g. exclude classes absent from
    this split/test set, matching the "evaluable_classes" convention already
    used in results/metrics/fusion_dual_metrics.json).
    """
    if labels is None:
        labels = sorted(set(y_true.tolist()) | set(y_pred.tolist()))

    per_class_f1 = f1_score(y_true, y_pred, labels=labels, average=None, zero_division=0)
    per_class_p = precision_score(y_true, y_pred, labels=labels, average=None, zero_division=0)
    per_class_r = recall_score(y_true, y_pred, labels=labels, average=None, zero_division=0)
    per_class_support = {int(c): int(np.sum(y_true == c)) for c in labels}
    per_class_fpr = {int(c): false_positive_rate(y_true, y_pred, c) for c in labels}

    out = {
        "macro_f1": float(f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(y_true, y_pred, labels=labels, average="weighted", zero_division=0)),
        "mcc": float(matthews_corrcoef(y_true, y_pred)) if len(set(y_true.tolist())) > 1 else float("nan"),
        "macro_fpr": float(np.mean(list(per_class_fpr.values()))),
        "per_class": {
            class_names[c]: {
                "f1": float(per_class_f1[i]),
                "precision": float(per_class_p[i]),
                "recall": float(per_class_r[i]),
                "fpr": per_class_fpr[c],
                "n_support": per_class_support[c],
            }
            for i, c in enumerate(labels)
        },
        "evaluable_classes": [class_names[c] for c in labels],
        "n_samples": int(len(y_true)),
    }

    if y_score is not None:
        try:
            y_true_bin = np.zeros((len(y_true), y_score.shape[1]))
            for i, c in enumerate(y_true):
                y_true_bin[i, c] = 1
            sub = y_true_bin[:, labels]
            score_sub = y_score[:, labels]
            valid = sub.sum(axis=0) > 0  # a class needs >=1 positive to score AUC
            if valid.sum() >= 2:
                out["roc_auc_macro"] = float(roc_auc_score(sub[:, valid], score_sub[:, valid],
                                                             average="macro", multi_class="ovr"))
                out["pr_auc_macro"] = float(average_precision_score(sub[:, valid], score_sub[:, valid],
                                                                      average="macro"))
        except ValueError:
            pass  # degenerate split (e.g. single class present) — leave AUC keys absent

    return out


def closed_set_metrics_both_levels(y_true: np.ndarray, y_pred: np.ndarray, hash_ids: np.ndarray,
                                    class_names: list, y_score: np.ndarray = None,
                                    labels: list = None) -> dict:
    flow = closed_set_metrics(y_true, y_pred, class_names, y_score=y_score, labels=labels)
    yth, yph, hashes = to_hash_level(y_true, y_pred, hash_ids)
    hsh = closed_set_metrics(yth, yph, class_names, y_score=None, labels=labels)
    hsh["n_hashes"] = int(len(hashes))
    return {"flow_level": flow, "hash_level": hsh}


# ──────────────────────────────────────────────────────────
# Bootstrap CIs (over hashes — the true independent unit)
# ──────────────────────────────────────────────────────────

def bootstrap_hash_macro_f1_ci(y_true_hash: np.ndarray, y_pred_hash: np.ndarray,
                                labels: list, n_boot: int = 1000, seed: int = 42,
                                alpha: float = 0.05) -> dict:
    """Percentile bootstrap CI for hash-level macro-F1, resampling HASHES
    (the independent unit — see module docstring)."""
    rng = np.random.RandomState(seed)
    n = len(y_true_hash)
    boot_scores = np.empty(n_boot)
    for b in range(n_boot):
        idx = rng.randint(0, n, size=n)
        boot_scores[b] = f1_score(y_true_hash[idx], y_pred_hash[idx],
                                   labels=labels, average="macro", zero_division=0)
    lo, hi = np.percentile(boot_scores, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return {"point": float(f1_score(y_true_hash, y_pred_hash, labels=labels,
                                     average="macro", zero_division=0)),
            "ci_low": float(lo), "ci_high": float(hi), "n_boot": n_boot, "n_hashes": n}


# ──────────────────────────────────────────────────────────
# Open-set metrics
# ──────────────────────────────────────────────────────────

def unknown_detection_rate(is_unknown_true: np.ndarray, is_unknown_pred: np.ndarray) -> float:
    """Recall for the UNKNOWN class: of truly-unknown samples, how many were flagged unknown."""
    true_unknown = is_unknown_true.astype(bool)
    if true_unknown.sum() == 0:
        return float("nan")
    return float(np.mean(is_unknown_pred[true_unknown].astype(bool)))


def open_set_f1(y_true: np.ndarray, y_pred: np.ndarray, class_names_with_unknown: list) -> float:
    """Macro-F1 over known classes + UNKNOWN, all treated as ordinary classes."""
    labels = list(range(len(class_names_with_unknown)))
    return float(f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0))


def known_unknown_auroc(open_set_score: np.ndarray, is_unknown_true: np.ndarray) -> float:
    """AUROC for separating known vs unknown using a continuous open-set
    score (higher = more likely unknown). Needs both classes present."""
    if len(set(is_unknown_true.tolist())) < 2:
        return float("nan")
    return float(roc_auc_score(is_unknown_true, open_set_score))


def calibrate_threshold_at_known_tpr(open_set_score_known_val: np.ndarray,
                                      target_known_tpr: float = 0.95) -> float:
    """
    Calibrate the UNKNOWN-rejection threshold on KNOWN-ONLY validation data,
    at the score value below which `target_known_tpr` fraction of known
    validation samples fall (i.e. accepted as known). NEVER call this with
    data containing unknowns — see model.py / plan's open-set sanity check.
    """
    return float(np.percentile(open_set_score_known_val, 100 * target_known_tpr))


def apply_open_set_threshold(open_set_score: np.ndarray, threshold: float) -> np.ndarray:
    """True where score exceeds the calibrated threshold -> predicted UNKNOWN."""
    return open_set_score > threshold


# ──────────────────────────────────────────────────────────
# Open-set curve metrics (Dr. Hoor Fatima's review, 2026-09-27): AUPR, OSCR,
# FPR@95%TPR — threshold-CURVE statistics computed from the TEST score
# distribution directly, exactly as AUROC already is. This is a different
# thing from `unknown_detection_rate` above, which reports the single fixed
# operating point actually deployed (the threshold calibrated on KNOWN-ONLY
# VAL data at 95% known-TPR — see calibrate_threshold_at_known_tpr). Both are
# reported: the curve statistics characterize how separable the score is in
# principle, the fixed threshold is what a real deployment would use.
# ──────────────────────────────────────────────────────────

def aupr_unknown(open_set_score: np.ndarray, is_unknown_true: np.ndarray) -> float:
    """Average precision (area under PR curve) for detecting UNKNOWN as the
    positive class, using the continuous open-set score directly (higher =
    more likely unknown)."""
    if len(set(is_unknown_true.tolist())) < 2:
        return float("nan")
    return float(average_precision_score(is_unknown_true.astype(int), open_set_score))


def fpr_at_95_tpr(open_set_score: np.ndarray, is_unknown_true: np.ndarray,
                   target_known_tpr: float = 0.95) -> float:
    """
    Standard OOD-detection FPR95 (Hendrycks & Gimpel 2017): pick the
    threshold, from this TEST distribution's OWN known-score percentile,
    at which `target_known_tpr` fraction of KNOWN test samples are accepted
    (i.e. known-class recall = 95%), then report what fraction of UNKNOWN
    test samples are *also* accepted at that same threshold (false
    acceptance). This is a curve-summary statistic like AUROC — it is NOT
    the same number as `1 - unknown_detection_rate` at the deployed
    val-calibrated threshold, because that threshold is fit on validation
    data, not on this test fold's own distribution.
    """
    is_unknown_true = is_unknown_true.astype(bool)
    known_mask = ~is_unknown_true
    if known_mask.sum() == 0 or is_unknown_true.sum() == 0:
        return float("nan")
    thr = np.percentile(open_set_score[known_mask], 100 * target_known_tpr)
    return float(np.mean(open_set_score[is_unknown_true] <= thr))


def oscr(open_set_score: np.ndarray, is_unknown_true: np.ndarray,
         y_true_known: np.ndarray, y_pred_known: np.ndarray) -> float:
    """
    Open-Set Classification Rate (Dhamija, Gunther & Boult 2018): area under
    the curve of CCR(tau) [fraction of KNOWN samples both correctly
    classified AND accepted] vs FPR(tau) [fraction of UNKNOWN samples
    accepted], swept over every threshold tau. Computed in one O(n log n)
    pass by sorting all rows by score ascending (accepted = score <= tau, as
    tau sweeps from -inf upward) and cumulatively summing, rather than a
    naive O(n^2) per-threshold loop (infeasible at flow level: tens of
    thousands of rows).

    OSCR <= plain known-class accuracy always: CCR(tau) is non-decreasing
    and CCR(tau=+inf) [FPR=1, everything accepted] equals exactly the known-
    only accuracy, so the area under CCR over FPR in [0, 1] cannot exceed it.
    """
    is_unknown_true = is_unknown_true.astype(bool)
    known_mask = ~is_unknown_true
    n_known = int(known_mask.sum())
    n_unknown = int(is_unknown_true.sum())
    if n_known == 0 or n_unknown == 0:
        return float("nan")

    correct = np.zeros(len(open_set_score), dtype=bool)
    correct[known_mask] = (y_pred_known[known_mask] == y_true_known[known_mask])

    order = np.argsort(open_set_score, kind="mergesort")
    known_correct_sorted = (correct & known_mask)[order]
    unknown_sorted = is_unknown_true[order]

    ccr_cum = np.concatenate([[0.0], np.cumsum(known_correct_sorted) / n_known])
    fpr_cum = np.concatenate([[0.0], np.cumsum(unknown_sorted) / n_unknown])
    return float(np.trapz(ccr_cum, fpr_cum))


def _hash_level_open_set_arrays(score: np.ndarray, is_unknown: np.ndarray,
                                 y_true_known: np.ndarray, y_pred_known: np.ndarray,
                                 hash_ids: np.ndarray) -> tuple:
    """Aggregate flow-level open-set arrays to one row per hash: score ->
    mean, is_unknown -> first (constant per hash by construction), y_true/
    y_pred -> majority vote (matches to_hash_level's convention)."""
    df = pd.DataFrame({"hash": hash_ids, "score": score, "is_unknown": is_unknown,
                        "y_true": y_true_known, "y_pred": y_pred_known})
    g = df.groupby("hash")
    score_h = g["score"].mean()
    is_unknown_h = g["is_unknown"].first().astype(bool)
    y_true_h = g["y_true"].agg(lambda s: Counter(s).most_common(1)[0][0])
    y_pred_h = g["y_pred"].agg(lambda s: Counter(s).most_common(1)[0][0])
    hashes = score_h.index.to_numpy()
    return (score_h.to_numpy(), is_unknown_h.to_numpy(),
            y_true_h.to_numpy(), y_pred_h.to_numpy(), hashes)


def open_set_metrics(score: np.ndarray, is_unknown: np.ndarray, y_true_known: np.ndarray,
                      y_pred_known: np.ndarray, hash_ids: np.ndarray, threshold: float,
                      class_names: list) -> dict:
    """
    Full open-set evaluation block, at BOTH flow and hash level (see module
    docstring for why hash level matters). Wraps the existing deployed-
    threshold metrics (unknown_detection_rate, known_unknown_auroc,
    open_set_f1) together with the new curve-summary statistics (aupr_unknown,
    fpr_at_95_tpr, oscr) added for Dr. Hoor Fatima's review, plus a hash-
    level confusion matrix (not computed at flow level — same information,
    just scaled up by ~flows-per-hash, so it adds nothing there).

    is_unknown: bool array. y_true_known: known-class index, -1 for unknown
    rows (compared only where is_unknown is False). y_pred_known: predicted
    known-class index for EVERY row regardless of truth (e.g. logits.argmax
    — a real classifier always outputs some known-class prediction). score:
    continuous open-set signal, higher = more likely unknown (same
    convention as model.py's open_set_scores / the ensembled combined score).
    threshold: the KNOWN-ONLY-VAL-calibrated threshold (95% known-TPR) used
    for unknown_detection_rate/open_set_f1 — the single deployed operating
    point, distinct from fpr_at_95_tpr/oscr which sweep every threshold on
    the TEST distribution itself (see those functions' docstrings).
    """
    n_known = len(class_names)
    class_names_with_unknown = list(class_names) + [UNKNOWN_LABEL]
    labels_os = list(range(n_known + 1))

    def _level(score, is_unknown, y_true_known, y_pred_known):
        pred_is_unknown = apply_open_set_threshold(score, threshold)
        y_true_os = np.where(is_unknown, n_known, y_true_known)
        y_pred_os = np.where(pred_is_unknown, n_known, y_pred_known)
        return {
            "unknown_detection_rate": unknown_detection_rate(is_unknown, pred_is_unknown),
            "known_unknown_auroc": known_unknown_auroc(score, is_unknown),
            "open_set_f1": open_set_f1(y_true_os, y_pred_os, class_names_with_unknown),
            "aupr_unknown": aupr_unknown(score, is_unknown),
            "fpr_at_95_tpr": fpr_at_95_tpr(score, is_unknown),
            "oscr": oscr(score, is_unknown, y_true_known, y_pred_known),
            "n_unknown": int(np.sum(is_unknown)),
            "n_known": int(np.sum(~is_unknown)),
        }, pred_is_unknown, y_true_os, y_pred_os

    flow, _, _, _ = _level(score, is_unknown, y_true_known, y_pred_known)

    score_h, is_unknown_h, y_true_h, y_pred_h, hashes = _hash_level_open_set_arrays(
        score, is_unknown, y_true_known, y_pred_known, hash_ids)
    hsh, pred_is_unknown_h, y_true_os_h, y_pred_os_h = _level(
        score_h, is_unknown_h, y_true_h, y_pred_h)
    hsh["n_hashes"] = int(len(hashes))
    hsh["confusion_matrix"] = confusion_matrix(y_true_os_h, y_pred_os_h, labels=labels_os).tolist()
    hsh["confusion_matrix_labels"] = class_names_with_unknown

    return {"flow_level": flow, "hash_level": hsh}
