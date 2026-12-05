"""
run_cluster_eval.py — Runs the cluster-aware open-set evaluation and the
label-free calibration comparison over every saved prediction dump and writes
CSV summaries to results/caos/cluster_eval/.

Usage (from ids-benchmark/):
    venv312/Scripts/python src/caos/run_cluster_eval.py [--n-boot 1000]
    # cheap add-ons only, no 1000-replicate CIs:
    venv312/Scripts/python src/caos/run_cluster_eval.py --only deff --deff-all-models
    venv312/Scripts/python src/caos/run_cluster_eval.py --only drift,lofo
"""
import argparse
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from caos import cluster_eval as ce

PRED_ROOT = Path("results/caos/predictions")
OUT_ROOT = Path("results/caos/cluster_eval")

MODEL_SUFFIX = {"": "caos", "mlp_baseline": "mlp", "rf": "rf", "xgboost": "xgboost", "lgbm": "lgbm"}
OPEN_SET_EXPS = ["E5a_lofo", "E5b_unseen_arch_family"]
CLOSED_EXPS = ["E3_unseen_x86", "E4_unseen_mips"]


def _parse_dir(name: str):
    exp, _, suf = name.partition("__")
    return exp, MODEL_SUFFIX.get(suf, suf)


def _parse_file(fname: str):
    m = re.match(r"(?:(family_[^_]+(?:_[^_]+)*?)__)?seed_(\d+)", fname)
    fam, seed = m.group(1), int(m.group(2))
    return (fam or "all"), seed


def collect():
    rows = []
    for d in sorted(PRED_ROOT.iterdir()):
        exp, model = _parse_dir(d.name)
        for f in sorted(d.glob("*.npz")):
            unit, seed = _parse_file(f.name)
            rows.append({"exp": exp, "model": model, "unit": unit, "seed": seed, "path": f})
    return pd.DataFrame(rows)


STEPS = ("ci", "deltas", "cal", "deff", "drift", "lofo")
DRIFT_FOLDS = [("E3_unseen_x86", "all"), ("E4_unseen_mips", "all"),
               ("E5b_unseen_arch_family", "family_DarkNexus")]
DEPLOYED = ce.DEPLOYED_RULE


def threshold_drift(cal_df: pd.DataFrame) -> pd.DataFrame:
    """Known-reject rate of the deployed rule per (model, target-architecture fold):
    mean and SD over seeds. Shows how the validation-calibrated threshold drifts
    when the target architecture differs from the training ones."""
    d = cal_df[cal_df.rule == DEPLOYED]
    rows = []
    for model, m in d.groupby("model", sort=False):
        for exp, unit in DRIFT_FOLDS:
            f = m[(m.exp == exp) & (m.unit == unit)]
            if f.empty:
                continue
            rows.append({"model": model, "exp": exp, "unit": unit, "n_seeds": len(f),
                         "known_reject_rate_mean": f.known_reject_rate.mean(),
                         "known_reject_rate_sd": f.known_reject_rate.std(ddof=1)})
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--n-boot-deff", type=int, default=200)
    ap.add_argument("--deff-all-models", action="store_true",
                    help="design effect for every model -> design_effect_all_models.csv")
    ap.add_argument("--only", default=",".join(STEPS[:4]),
                    help="comma list of steps from " + ",".join(STEPS) +
                         " (default: ci,deltas,cal,deff = the original full run; "
                         "drift and lofo read calibration_rules.csv and are cheap)")
    args = ap.parse_args()
    steps = set(args.only.split(","))
    if bad := steps - set(STEPS):
        ap.error(f"unknown step(s): {sorted(bad)}")
    OUT_ROOT.mkdir(parents=True, exist_ok=True)

    need_idx = steps & {"ci", "deltas", "cal", "deff"}
    idx = collect() if need_idx else None
    cache = {}

    def rec(path):
        if path not in cache:
            cache[path] = ce.load_prediction(path)
        return cache[path]

    os_idx = idx[idx.exp.isin(OPEN_SET_EXPS)] if idx is not None else None
    n = {}

    # ---- 1. cluster CIs (open-set folds) ---------------------------------
    if "ci" in steps:
        ci_rows = []
        for r in os_idx.itertuples():
            x = rec(r.path)
            if x["unk_h"].sum() < 2:
                continue
            ci = ce.cluster_bootstrap_ci(x, n_boot=args.n_boot, seed=r.seed)
            if not ci:
                continue
            row = {"exp": r.exp, "unit": r.unit, "model": r.model, "seed": r.seed,
                   "n_hashes": ci["n_hashes"], "n_unknown_hashes": ci["n_unknown_hashes"]}
            for k in ("auroc", "aupr", "fpr95", "oscr"):
                row[k] = ci[k]["point"]; row[k + "_lo"] = ci[k]["ci_low"]
                row[k + "_hi"] = ci[k]["ci_high"]; row[k + "_se"] = ci[k]["se"]
            ci_rows.append(row)
        ci_df = pd.DataFrame(ci_rows)
        ci_df.to_csv(OUT_ROOT / "open_set_cluster_ci.csv", index=False)
        n["ci rows"] = len(ci_df)

    # ---- 2. design effect (CAOS only, or every model with --deff-all-models)
    if "deff" in steps:
        deff_rows = []
        for r in os_idx.itertuples():
            if r.model != "caos" and not args.deff_all_models:
                continue
            x = rec(r.path)
            if x["unk_h"].sum() < 2 or (~x["unk_h"]).sum() < 2:
                continue
            de = ce.design_effect_auroc(x, n_boot=args.n_boot_deff, seed=r.seed)
            if de:
                h_auroc = ce.METRIC_FNS["auroc"](x["score_h"], x["unk_h"], x["yt_h"], x["yp_h"])
                deff_rows.append({"exp": r.exp, "unit": r.unit, "model": r.model, "seed": r.seed,
                                  "hash_auroc": float(h_auroc), **de})
        deff_all = pd.DataFrame(deff_rows)
        if args.deff_all_models:
            deff_all.to_csv(OUT_ROOT / "design_effect_all_models.csv", index=False)
        if not args.deff_all_models or "ci" in steps:
            # design_effect.csv keeps its original columns (CAOS only, no model column)
            deff_all[deff_all.model == "caos"].drop(columns="model").to_csv(
                OUT_ROOT / "design_effect.csv", index=False)
        n["deff rows"] = len(deff_all)

    # ---- 3. paired CAOS-vs-baseline deltas -------------------------------
    if "deltas" in steps:
        delta_rows = []
        caos = os_idx[os_idx.model == "caos"]
        for r in caos.itertuples():
            a = rec(r.path)
            if a["unk_h"].sum() < 2:
                continue
            for m in ("mlp", "rf", "xgboost", "lgbm"):
                b = os_idx[(os_idx.exp == r.exp) & (os_idx.unit == r.unit)
                           & (os_idx.seed == r.seed) & (os_idx.model == m)]
                if b.empty:
                    continue
                for metric in ("auroc", "oscr"):
                    d = ce.paired_bootstrap_delta(a, rec(b.iloc[0].path), metric,
                                                  n_boot=args.n_boot, seed=r.seed)
                    if d:
                        delta_rows.append({"exp": r.exp, "unit": r.unit, "seed": r.seed,
                                           "baseline": m, "metric": metric, **d})
        delta_df = pd.DataFrame(delta_rows)
        delta_df.to_csv(OUT_ROOT / "paired_deltas.csv", index=False)
        n["delta rows"] = len(delta_df)

    # ---- 4. calibration rules (closed-set + open-set folds, CAOS and all) -
    if "cal" in steps:
        cal_rows = []
        for r in idx[idx.exp.isin(CLOSED_EXPS + OPEN_SET_EXPS)].itertuples():
            x = rec(r.path)
            for rule, fn in ce.CALIBRATION_RULES.items():
                thr = fn(x["score_h"], x["threshold"])
                cal_rows.append({"exp": r.exp, "unit": r.unit, "model": r.model, "seed": r.seed,
                                 "rule": rule, "n_hashes": len(x["score_h"]),
                                 "n_unknown_hashes": int(x["unk_h"].sum()),
                                 **ce.evaluate_rule(x, thr)})
        pd.DataFrame(cal_rows).to_csv(OUT_ROOT / "calibration_rules.csv", index=False)
        n["calibration rows"] = len(cal_rows)

    # ---- 5/6. threshold drift and leave-one-fold-out rule selection ------
    if steps & {"drift", "lofo"}:
        cal_df = pd.read_csv(OUT_ROOT / "calibration_rules.csv")
        if "drift" in steps:
            dr = threshold_drift(cal_df)
            dr.to_csv(OUT_ROOT / "threshold_drift.csv", index=False)
            n["drift rows"] = len(dr)
        if "lofo" in steps:
            lo = ce.lofo_rule_selection(cal_df)
            lo.to_csv(OUT_ROOT / "calibration_lofo.csv", index=False)
            n["lofo rows"] = len(lo)

    print("  ".join(f"{k}: {v}" for k, v in n.items()))


if __name__ == "__main__":
    main()
