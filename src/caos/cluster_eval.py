"""
cluster_eval.py — Cluster-aware open-set evaluation and label-free threshold
calibration, computed from the per-sample prediction dumps written by
train_caos.py (results/caos/predictions/<exp_id>/<unit_key>.npz).

Two analyses, neither requiring any retraining:

1. Pseudo-replication quantification. Thousands of flows share one experiment
   hash, so flow-level resampling treats correlated rows as independent. The
   variance of a flow-level AUROC under a flow bootstrap (iid assumption) is
   compared with its variance under a hash-cluster bootstrap (the true
   independent unit). The ratio is the design effect, and n_flows / design
   effect is the effective sample size.

2. Threshold calibration rules evaluated on the target-architecture score
   distribution without labels: the deployed known-only-validation threshold
   versus transductive rules (target quantile, two-component mixture / Otsu).
"""
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from caos.metrics import (
    aupr_unknown, fpr_at_95_tpr, oscr, known_unknown_auroc,
    _hash_level_open_set_arrays,
)


# ──────────────────────────────────────────────────────────
# Loading
# ──────────────────────────────────────────────────────────

def load_prediction(path, score_key: str = "score_ensemble") -> dict:
    """Load one .npz dump and aggregate to hash level (mean score per hash,
    majority-vote class), mirroring metrics.open_set_metrics."""
    # allow_pickle is required only for the object-dtype `known_classes` array;
    # the files are written by this repository's own train_caos.py (trusted).
    d = np.load(path, allow_pickle=True)
    score_h, unk_h, yt_h, yp_h, hashes = _hash_level_open_set_arrays(
        d[score_key], d["is_unknown"], d["y_true_known"], d["y_pred_known"], d["hash_ids"])
    out = {
        "score_h": score_h, "unk_h": unk_h, "yt_h": yt_h, "yp_h": yp_h, "hashes": hashes,
        "score_f": d[score_key], "unk_f": d["is_unknown"].astype(bool),
        "hash_f": d["hash_ids"],
        "threshold": float(d["threshold"][0]) if "threshold" in d.files else float("nan"),
    }
    return out


# ──────────────────────────────────────────────────────────
# Cluster bootstrap
# ──────────────────────────────────────────────────────────

def _stratified_hash_resample(unk_h: np.ndarray, rng) -> np.ndarray:
    """Resample hashes with replacement within the known and unknown strata,
    keeping both classes present in every replicate (AUROC needs both)."""
    idx_known = np.flatnonzero(~unk_h)
    idx_unk = np.flatnonzero(unk_h)
    return np.concatenate([
        rng.choice(idx_known, size=len(idx_known), replace=True),
        rng.choice(idx_unk, size=len(idx_unk), replace=True),
    ])


def oscr_tie_aware(score, is_unknown, y_true_known, y_pred_known) -> float:
    """OSCR with tied scores grouped into one threshold step (linear
    interpolation inside a tie group). metrics.oscr orders ties by array
    position; that is harmless for the original arrays (differences below
    0.003 on the saved predictions) but biases a bootstrap, where resampling
    places all known samples before all unknown ones. Here the result does not
    depend on row order."""
    u = np.asarray(is_unknown, bool)
    kn = ~u
    n_known, n_unknown = int(kn.sum()), int(u.sum())
    if n_known == 0 or n_unknown == 0:
        return float("nan")
    correct = np.zeros(len(score), bool)
    correct[kn] = np.asarray(y_pred_known)[kn] == np.asarray(y_true_known)[kn]
    uniq, inv = np.unique(score, return_inverse=True)
    ccr = np.bincount(inv, weights=correct.astype(float), minlength=len(uniq))
    fpr = np.bincount(inv, weights=u.astype(float), minlength=len(uniq))
    ccr_cum = np.concatenate([[0.0], np.cumsum(ccr) / n_known])
    fpr_cum = np.concatenate([[0.0], np.cumsum(fpr) / n_unknown])
    return float(np.trapz(ccr_cum, fpr_cum))


METRIC_FNS = {
    "auroc": lambda s, u, yt, yp: known_unknown_auroc(s, u),
    "aupr": lambda s, u, yt, yp: aupr_unknown(s, u),
    "fpr95": lambda s, u, yt, yp: fpr_at_95_tpr(s, u),
    "oscr": lambda s, u, yt, yp: oscr_tie_aware(s, u, yt, yp),
}


def cluster_bootstrap_ci(rec: dict, n_boot: int = 1000, seed: int = 0,
                         alpha: float = 0.05) -> dict:
    """Percentile CIs for hash-level open-set metrics, resampling hashes
    (stratified by known / unknown)."""
    s, u, yt, yp = rec["score_h"], rec["unk_h"], rec["yt_h"], rec["yp_h"]
    if u.sum() < 2 or (~u).sum() < 2:
        return {}
    rng = np.random.RandomState(seed)
    reps = {k: np.empty(n_boot) for k in METRIC_FNS}
    for b in range(n_boot):
        i = _stratified_hash_resample(u, rng)
        for k, fn in METRIC_FNS.items():
            reps[k][b] = fn(s[i], u[i], yt[i], yp[i])
    out = {}
    for k, fn in METRIC_FNS.items():
        lo, hi = np.nanpercentile(reps[k], [100 * alpha / 2, 100 * (1 - alpha / 2)])
        out[k] = {"point": float(fn(s, u, yt, yp)), "ci_low": float(lo),
                  "ci_high": float(hi), "se": float(np.nanstd(reps[k]))}
    out["n_hashes"] = int(len(s))
    out["n_unknown_hashes"] = int(u.sum())
    return out


def paired_bootstrap_delta(rec_a: dict, rec_b: dict, metric: str = "auroc",
                           n_boot: int = 1000, seed: int = 0) -> dict:
    """Paired hash-cluster bootstrap of metric(A) - metric(B). Both records
    must cover the identical hash set (same seed, same split); otherwise the
    comparison is not paired and None is returned."""
    if set(rec_a["hashes"]) != set(rec_b["hashes"]):
        return None
    order_b = pd.Series(np.arange(len(rec_b["hashes"])), index=rec_b["hashes"])
    ib = order_b.loc[rec_a["hashes"]].to_numpy()
    sa, sb = rec_a["score_h"], rec_b["score_h"][ib]
    u, yta, ypa = rec_a["unk_h"], rec_a["yt_h"], rec_a["yp_h"]
    ytb, ypb = rec_b["yt_h"][ib], rec_b["yp_h"][ib]
    if u.sum() < 2 or (~u).sum() < 2:
        return None
    fn = METRIC_FNS[metric]
    rng = np.random.RandomState(seed)
    d = np.empty(n_boot)
    for b in range(n_boot):
        i = _stratified_hash_resample(u, rng)
        d[b] = fn(sa[i], u[i], yta[i], ypa[i]) - fn(sb[i], u[i], ytb[i], ypb[i])
    point = fn(sa, u, yta, ypa) - fn(sb, u, ytb, ypb)
    lo, hi = np.nanpercentile(d, [2.5, 97.5])
    return {"delta": float(point), "ci_low": float(lo), "ci_high": float(hi),
            "excludes_zero": bool(lo > 0 or hi < 0)}


# ──────────────────────────────────────────────────────────
# Pseudo-replication / design effect
# ──────────────────────────────────────────────────────────

def design_effect_auroc(rec: dict, n_boot: int = 200, seed: int = 0,
                        max_flows: int = 60000) -> dict:
    """Design effect of the flow-level AUROC.

    var_iid     : variance of flow AUROC when flows are resampled independently
    var_cluster : variance of flow AUROC when whole hashes are resampled
    deff = var_cluster / var_iid ; ESS = n_flows / deff
    Flows are subsampled uniformly (preserving hash membership) to bound cost.
    """
    s, u, h = rec["score_f"], rec["unk_f"], rec["hash_f"]
    if u.sum() < 2 or (~u).sum() < 2:
        return {}
    rng = np.random.RandomState(seed)
    if len(s) > max_flows:
        keep = rng.choice(len(s), size=max_flows, replace=False)
        s, u, h = s[keep], u[keep], h[keep]
    n = len(s)
    point = roc_auc_score(u, s)

    iid = np.empty(n_boot)
    for b in range(n_boot):
        i = rng.randint(0, n, size=n)
        iid[b] = roc_auc_score(u[i], s[i]) if 0 < u[i].sum() < n else np.nan

    codes, uniq = pd.factorize(h)
    members = [np.flatnonzero(codes == k) for k in range(len(uniq))]
    hash_unk = np.array([u[m[0]] for m in members])
    kn = np.flatnonzero(~hash_unk)
    un = np.flatnonzero(hash_unk)
    clu = np.empty(n_boot)
    for b in range(n_boot):
        pick = np.concatenate([rng.choice(kn, len(kn)), rng.choice(un, len(un))])
        i = np.concatenate([members[k] for k in pick])
        clu[b] = roc_auc_score(u[i], s[i])

    v_iid, v_clu = np.nanvar(iid, ddof=1), np.nanvar(clu, ddof=1)
    deff = v_clu / v_iid if v_iid > 0 else float("nan")
    return {"flow_auroc": float(point), "var_iid": float(v_iid), "var_cluster": float(v_clu),
            "design_effect": float(deff), "n_flows": int(n),
            "n_hashes": int(len(uniq)), "ess": float(n / deff) if deff > 0 else float("nan"),
            "se_iid": float(np.sqrt(v_iid)), "se_cluster": float(np.sqrt(v_clu))}


# ──────────────────────────────────────────────────────────
# Label-free threshold calibration rules (hash-level scores)
# ──────────────────────────────────────────────────────────

def otsu_threshold(scores: np.ndarray, n_bins: int = 128) -> float:
    """Otsu's between-class-variance maximiser on the target score histogram."""
    lo, hi = np.percentile(scores, [1, 99])
    if hi <= lo:
        return float(np.median(scores))
    hist, edges = np.histogram(np.clip(scores, lo, hi), bins=n_bins)
    p = hist / hist.sum()
    centers = (edges[:-1] + edges[1:]) / 2
    w0 = np.cumsum(p)
    m = np.cumsum(p * centers)
    mt = m[-1]
    with np.errstate(divide="ignore", invalid="ignore"):
        between = (mt * w0 - m) ** 2 / (w0 * (1 - w0))
    # An empty gap between two modes gives a plateau of equal maxima; the
    # midpoint of that plateau is the natural separating value.
    best = np.nanmax(between)
    return float(np.mean(centers[np.isclose(between, best, rtol=1e-9, atol=0)]))


def robust_shift_threshold(scores: np.ndarray, val_threshold: float,
                           z_val: float = 1.645) -> float:
    """Re-centre and re-scale the deployed threshold using the robust location
    and scale (median, MAD) of the unlabeled target scores. Scores are
    z-normalised on known-validation statistics, so the validation threshold
    corresponds to roughly z_val standard deviations above the validation
    mean (0). The target's median/MAD estimate where the bulk of known
    samples now sit."""
    med = np.median(scores)
    mad = 1.4826 * np.median(np.abs(scores - med))
    if mad <= 0:
        return float(val_threshold)
    return float(med + z_val * mad)


def target_quantile_threshold(scores: np.ndarray, q: float = 0.95) -> float:
    return float(np.quantile(scores, q))


CALIBRATION_RULES = {
    "val_known_only (deployed)": lambda s, thr: thr,
    "target_quantile_95": lambda s, thr: target_quantile_threshold(s, 0.95),
    "target_median_mad": lambda s, thr: robust_shift_threshold(s, thr),
    "target_otsu": lambda s, thr: otsu_threshold(s),
}


def evaluate_rule(rec: dict, threshold: float) -> dict:
    """Hash-level operating-point statistics for one threshold.

    known_reject_rate : fraction of known hashes flagged UNKNOWN (false alarms)
    udr               : fraction of unknown hashes flagged UNKNOWN (NaN if none)
    informedness      : udr - known_reject_rate (Youden's J; NaN if no unknowns)
    """
    s, u = rec["score_h"], rec["unk_h"]
    flagged = s > threshold
    krr = float(flagged[~u].mean()) if (~u).any() else float("nan")
    udr = float(flagged[u].mean()) if u.any() else float("nan")
    return {"threshold": float(threshold), "known_reject_rate": krr, "udr": udr,
            "informedness": udr - krr if u.any() else float("nan"),
            "overall_reject_rate": float(flagged.mean())}


# ──────────────────────────────────────────────────────────
# Out-of-sample (leave-one-fold-out) calibration rule selection
# ──────────────────────────────────────────────────────────

DEPLOYED_RULE = "val_known_only (deployed)"
FALLBACK_RULE = "target_quantile_95"


def lofo_rule_selection(cal_df: pd.DataFrame, objective: str = "informedness",
                        max_false_alarm: float = 0.10) -> pd.DataFrame:
    """Choose a label-free threshold rule without peeking at the evaluated fold.

    Picking the best rule per fold on that fold's own labels is optimistic. For
    each held-out fold (and model) the rule is chosen on the OTHER folds: the
    label-free target rules (deployed rule excluded) are ranked by the mean of
    `objective` over other folds that contain unknowns, subject to a mean
    known-reject rate over ALL other folds (closed-set folds included, since
    they carry no objective but do measure false alarms) of at most
    `max_false_alarm`; FALLBACK_RULE is used when none qualifies. The chosen
    rule's numbers on the held-out fold (mean/SD over seeds) are reported next
    to the deployed rule's. Fold means are averaged over seeds first so that
    every fold weighs equally.
    """
    df = cal_df if "model" in cal_df else cal_df.assign(model="all")
    metrics = (objective, "known_reject_rate", "udr")
    out = []
    for model, d in df.groupby("model", sort=False):
        folds = list(d.groupby(["exp", "unit"], sort=False).groups)
        fm = d.groupby(["exp", "unit", "rule"])[[objective, "known_reject_rate"]].mean()
        for exp, unit in folds:
            rest = [f for f in folds if f != (exp, unit)]
            best, best_val = FALLBACK_RULE, -np.inf
            for rule in d.rule.unique():
                if rule == DEPLOYED_RULE:
                    continue
                sub = [fm.loc[(e, u, rule)] for e, u in rest if (e, u, rule) in fm.index]
                if not sub:
                    continue
                krr = np.nanmean([s.known_reject_rate for s in sub])
                obj = np.nanmean([s[objective] for s in sub]) \
                    if not all(np.isnan(s[objective]) for s in sub) else np.nan
                if krr <= max_false_alarm and obj > best_val:
                    best, best_val = rule, obj
            row = {"model": model, "exp": exp, "unit": unit, "selected_rule": best,
                   "n_unknown_hashes": int(d[(d.exp == exp) & (d.unit == unit)]
                                           .n_unknown_hashes.max())}
            for tag, rule in (("sel", best), ("dep", DEPLOYED_RULE)):
                r = d[(d.exp == exp) & (d.unit == unit) & (d.rule == rule)]
                for m in metrics:
                    row[f"{tag}_{m}_mean"] = float(r[m].mean()) if r[m].notna().any() else float("nan")
                    row[f"{tag}_{m}_sd"] = float(r[m].std(ddof=1)) if r[m].notna().sum() > 1 else float("nan")
            out.append(row)
    return pd.DataFrame(out)
