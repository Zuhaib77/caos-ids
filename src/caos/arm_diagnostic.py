"""
arm_diagnostic.py — Why does open-set detection fail on the unseen ARM
architecture (E5b)? Uses only the saved prediction dumps; no retraining.

For each open-set signal (ensemble, prototype distance, energy, 1-MSP) it
reports the hash-level known-vs-unknown AUROC on the cross-architecture ARM
fold (E5b) and on the same-architecture reference fold (E5a, same family
withheld). For the ensemble score, which is z-normalised on known-only
validation statistics, it also reports the mean hash score of each known class
and of the unknown family in validation standard deviations, and the fraction
flagged at the deployed threshold. A shift of the known classes towards the
unknown side shows up directly as a positive mean.

Run from ids-benchmark/:  venv312/Scripts/python src/caos/arm_diagnostic.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from caos.cluster_eval import load_prediction  # noqa: E402
from caos.metrics import known_unknown_auroc  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
PRED = ROOT / "results" / "caos" / "predictions"
OUT = ROOT / "results" / "caos" / "cluster_eval"
SIGNALS = {"score_ensemble": "Ensemble", "min_dist": "Prototype distance",
           "energy": "Energy", "msp": "1 - max softmax"}
FOLDS = [("E5a_lofo", "family_DarkNexus", "same-arch"),
         ("E5b_unseen_arch_family", "family_DarkNexus", "ARM (unseen)"),
         ("E5b_unseen_arch_family", "family_Tsunami", "ARM (unseen)")]
SEEDS = range(42, 47)


def run():
    auc_rows, cls_rows = [], []
    for exp, unit, scope in FOLDS:
        for seed in SEEDS:
            path = PRED / exp / f"{unit}__seed_{seed}.npz"
            # allow_pickle: object-dtype class names in this repo's own train_caos.py dumps (trusted).
            known_classes = list(np.load(path, allow_pickle=True)["known_classes"])
            for key, name in SIGNALS.items():
                rec = load_prediction(path, score_key=key)
                auc_rows.append({"exp": exp, "unit": unit, "scope": scope, "seed": seed,
                                 "signal": name,
                                 "n_known": int((~rec["unk_h"]).sum()),
                                 "n_unknown": int(rec["unk_h"].sum()),
                                 "auroc": known_unknown_auroc(rec["score_h"], rec["unk_h"])})
                if key != "score_ensemble":
                    continue
                s, u, yt, thr = rec["score_h"], rec["unk_h"], rec["yt_h"], rec["threshold"]
                groups = [("UNKNOWN", u)] + [(str(known_classes[int(c)]), (~u) & (yt == c))
                                             for c in np.unique(yt[~u])]
                for cname, m in groups:
                    if m.sum() == 0:
                        continue
                    cls_rows.append({"exp": exp, "unit": unit, "scope": scope, "seed": seed,
                                     "class": cname, "n_hashes": int(m.sum()),
                                     "mean_score_sd": float(s[m].mean()),
                                     "flagged": float((s[m] > thr).mean()),
                                     "threshold_sd": thr})
    auc = pd.DataFrame(auc_rows)
    cls = pd.DataFrame(cls_rows)
    OUT.mkdir(parents=True, exist_ok=True)
    auc.to_csv(OUT / "arm_diagnostic_auroc.csv", index=False)
    cls.to_csv(OUT / "arm_diagnostic_classes.csv", index=False)

    # Self-check: the ensemble hash-level AUROC on DarkNexus->ARM must match the
    # value already reported in the paper (0.51, Table open_set_comparison).
    ens = auc[(auc.unit == "family_DarkNexus") & (auc.scope != "same-arch")
              & (auc.signal == "Ensemble")].auroc.mean()
    assert abs(ens - 0.51) < 0.015, f"ensemble ARM AUROC {ens:.3f} does not reproduce 0.51"

    # population SD (ddof=0), the convention of the paper's other open-set tables
    pop_sd = lambda s: s.std(ddof=0)
    auc_s = auc.groupby(["unit", "scope", "signal"]).auroc.agg(mean="mean", std=pop_sd).reset_index()
    cls_s = (cls.groupby(["unit", "scope", "class"])
             .agg(n=("n_hashes", "mean"), score=("mean_score_sd", "mean"),
                  score_sd=("mean_score_sd", pop_sd), flagged=("flagged", "mean"),
                  flagged_sd=("flagged", pop_sd), thr=("threshold_sd", "mean"))
             .reset_index())
    print(auc_s.to_string(index=False))
    print(cls_s.to_string(index=False))
    auc_s.to_csv(OUT / "arm_diagnostic_auroc_summary.csv", index=False)
    cls_s.to_csv(OUT / "arm_diagnostic_classes_summary.csv", index=False)


if __name__ == "__main__":
    run()
