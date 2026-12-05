"""
summarise_compute.py — summaries of the queued compute jobs (cwd = ids-benchmark/).

  archstd_E5b   -> results/caos/arch_std/E5b_summary.csv
                   per seed: hash AUROC with and without per-architecture standardisation,
                   paired hash-cluster bootstrap delta, deployed-threshold known-reject rate
  dose_real_E3  -> results/caos/dose_response_real/summary.csv (per seed) and summary_by_k.csv
                   hash macro-F1, Mirai / Benign F1 (hash level), SD over seeds
Only seeds whose units are complete are included; missing units are listed, not imputed.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from caos.atomic_io import read_json_or_none  # noqa: E402
from caos.cluster_eval import (cluster_bootstrap_ci, evaluate_rule, load_prediction,  # noqa: E402
                               paired_bootstrap_delta)

PRED = Path("results/caos/predictions")
FAM = "DarkNexus"


def e5b(n_boot=1000):
    rows = []
    for seed in (42, 43, 44, 45, 46):
        new = PRED / "E5b_unseen_arch_family__archstd" / f"family_{FAM}__seed_{seed}.npz"
        old = PRED / "E5b_unseen_arch_family" / f"family_{FAM}__seed_{seed}.npz"
        if not (new.exists() and old.exists()):
            print(f"E5b seed {seed}: missing ({'new' if not new.exists() else 'baseline'})")
            continue
        rn, ro = load_prediction(new), load_prediction(old)
        cn, co = cluster_bootstrap_ci(rn, n_boot), cluster_bootstrap_ci(ro, n_boot)
        d = paired_bootstrap_delta(rn, ro, "auroc", n_boot) or {}
        jn = read_json_or_none(f"results/caos/arch_std/E5b_unseen_arch_family/family_{FAM}__seed_{seed}.json") or {}
        jo = read_json_or_none(f"results/caos/checkpoints/E5b_unseen_arch_family/family_{FAM}__seed_{seed}.json") or {}
        f1 = lambda j: j.get("closed_set", {}).get("hash_level", {}).get("macro_f1")  # noqa: E731
        en, eo = evaluate_rule(rn, rn["threshold"]), evaluate_rule(ro, ro["threshold"])
        rows.append({
            "seed": seed, "auroc_archstd": cn["auroc"]["point"], "auroc_archstd_lo": cn["auroc"]["ci_low"],
            "auroc_archstd_hi": cn["auroc"]["ci_high"], "auroc_baseline": co["auroc"]["point"],
            "delta": d.get("delta"), "delta_lo": d.get("ci_low"), "delta_hi": d.get("ci_high"),
            "delta_excludes_zero": d.get("excludes_zero"),
            "known_reject_archstd": en["known_reject_rate"], "known_reject_baseline": eo["known_reject_rate"],
            "udr_archstd": en["udr"], "udr_baseline": eo["udr"],
            "macro_f1_archstd": f1(jn), "macro_f1_baseline": f1(jo),
            "n_unknown_hashes": cn["n_unknown_hashes"], "n_hashes": cn["n_hashes"]})
    df = pd.DataFrame(rows)
    if len(df):
        df.to_csv("results/caos/arch_std/E5b_summary.csv", index=False)
        print(df.drop(columns=["auroc_archstd_lo", "auroc_archstd_hi", "delta_lo", "delta_hi"]).round(3).to_string(index=False))
        print(f"mean delta AUROC {df.delta.mean():+.3f} (SD {df.delta.std():.3f}); "
              f"CI excludes 0 in {int(df.delta_excludes_zero.sum())}/{len(df)} seeds")
    return df


DOSE_DIRS = (("E3", "E3_unseen_x86"), ("E4", "E4_unseen_mips"))


def dose(root="results/caos/dose_response_real", pred=None):
    """Per-seed and per-k summaries of the full-model dose-response, E3 and E4. Missing units are skipped."""
    root, pred = Path(root), Path(pred) if pred else PRED
    rows = []
    for proto, sub in DOSE_DIRS:
        for f in sorted((root / sub).glob("*__seed_*.json")):
            j = read_json_or_none(f)
            if j is None:
                continue
            kind, k, seed = j.get("kind", "k"), j["k_removed"], j["seed"]
            npz = pred / f"dose_real_{proto}__{kind}{k}" / f"seed_{seed}.npz"
            if not npz.exists():
                continue
            r = load_prediction(npz)
            # allow_pickle is needed only for the object-dtype `known_classes` array; the file
            # was written by this repository's own train_caos.py (trusted, local).
            classes = list(np.load(npz, allow_pickle=True)["known_classes"])
            keep = ~r["unk_h"]
            yt, yp = r["yt_h"][keep], r["yp_h"][keep]
            per = f1_score(yt, yp, labels=list(range(len(classes))), average=None, zero_division=0)
            rec = {"protocol": proto, "kind": kind, "k": k, "seed": seed, "n_features": j["n_features"],
                   "macro_f1": j["closed_set"]["hash_level"]["macro_f1"]}
            rec.update({f"f1_{c}": float(v) for c, v in zip(classes, per)})
            rows.append(rec)
    if not rows:
        return pd.DataFrame()
    df = pd.DataFrame(rows).sort_values(["protocol", "kind", "k", "seed"]).reset_index(drop=True)
    df.to_csv(root / "summary.csv", index=False)
    keys = ["protocol", "kind", "k"]
    cols = [c for c in df.columns if c not in (*keys, "seed", "n_features")]
    g = df.groupby(keys)[cols].agg(["mean", "std"])
    g.columns = [f"{a}_{b}" for a, b in g.columns]
    g.insert(0, "n_seeds", df.groupby(keys).size())
    g.to_csv(root / "summary_by_k.csv")
    show = ["n_seeds", "macro_f1_mean", "macro_f1_std"] + [c for c in ("f1_Mirai_mean", "f1_Benign_mean") if c in g]
    for proto, gp in g.groupby(level="protocol"):
        print(f"[{proto}]")
        print(gp[show].droplevel("protocol").round(3).to_string())
    return df


if __name__ == "__main__":
    e5b()
    print()
    dose()
