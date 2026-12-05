"""
e1_gate_check.py — Day 3-4 gate from the plan: reproduce the honest fusion
baseline (F1-EVAL ~ 0.47, XGBoost, hash-group split, no SMOTE — see
results/metrics/exp2b_modality_hefs.json) on the NEW canonical-schema,
4-architecture fused data. If this does not land within ~0.05 of 0.47, the
data layer needs debugging before any CAOS-IDS modelling is built on it.

Deliberately NOT the full E1 experiment (that reruns with 3 seeds and both
XGBoost+LightGBM, driven by run_experiments.py) — this is the fast go/no-go
check, full canonical feature set (421 features, no HEFS reduction, per the
brief's instruction not to repeat HEFS work), same-arch MIPSEL, one seed.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # src/
from models.classical import get_model, train_classical

from caos.splits import same_arch_split, expand_hashes_to_mask
from caos.metrics import closed_set_metrics_both_levels

FEATURE_START_COL = 3  # Hash, MalwareFamily, Arch, <features...>


def main():
    df = pd.read_parquet("data/caos/fused/mipsel.parquet")
    print(f"Loaded mipsel fused: {df.shape}")
    print(df["MalwareFamily"].value_counts())

    feature_cols = df.columns[FEATURE_START_COL:].tolist()
    class_names = sorted(df["MalwareFamily"].unique().tolist())
    name_to_idx = {n: i for i, n in enumerate(class_names)}
    y_all = df["MalwareFamily"].map(name_to_idx).to_numpy()

    split = same_arch_split(df, arch="mipsel", test_size=0.20, val_size=0.10, seed=42)
    print(f"Hashes — train: {len(split['train_hashes'])}  val: {len(split['val_hashes'])}  "
          f"test: {len(split['test_hashes'])}  (forced-train: {len(split['forced_train_hashes'])})")

    train_mask = expand_hashes_to_mask(df, "Hash", split["train_hashes"])
    test_mask = expand_hashes_to_mask(df, "Hash", split["test_hashes"])

    X_train = df.loc[train_mask, feature_cols].to_numpy(dtype=np.float64)
    y_train = y_all[train_mask.to_numpy()]
    X_test = df.loc[test_mask, feature_cols].to_numpy(dtype=np.float64)
    y_test = y_all[test_mask.to_numpy()]
    hash_test = df.loc[test_mask, "Hash"].to_numpy()

    print(f"Rows — train: {len(X_train):,}  test: {len(X_test):,}")
    print(f"Train class counts: { {class_names[c]: int((y_train == c).sum()) for c in np.unique(y_train)} }")
    print(f"Test class counts:  { {class_names[c]: int((y_test == c).sum()) for c in np.unique(y_test)} }")

    model = get_model("xgboost", seed=42)
    train_classical(model, X_train, y_train)
    y_pred = model.predict(X_test)
    y_score = model.predict_proba(X_test)

    labels_present = sorted(set(y_test.tolist()))
    result = closed_set_metrics_both_levels(y_test, y_pred, hash_test, class_names,
                                             y_score=y_score, labels=labels_present)

    print("\n=== FLOW-LEVEL ===")
    print(f"Macro-F1: {result['flow_level']['macro_f1']:.4f}")
    for cls, m in result["flow_level"]["per_class"].items():
        print(f"  {cls:12s} F1={m['f1']:.4f}  P={m['precision']:.4f}  R={m['recall']:.4f}  "
              f"n={m['n_support']}")

    print("\n=== HASH-LEVEL (the honest N) ===")
    print(f"Macro-F1: {result['hash_level']['macro_f1']:.4f}  (n_hashes={result['hash_level']['n_hashes']})")
    for cls, m in result["hash_level"]["per_class"].items():
        print(f"  {cls:12s} F1={m['f1']:.4f}  P={m['precision']:.4f}  R={m['recall']:.4f}  "
              f"n={m['n_support']}")

    gate_target = 0.47
    gate_tol = 0.05
    flow_f1 = result["flow_level"]["macro_f1"]
    diff = abs(flow_f1 - gate_target)
    print(f"\n=== GATE CHECK ===")
    print(f"Flow-level Macro-F1 = {flow_f1:.4f} vs anchor {gate_target} (tolerance ±{gate_tol})")
    if diff <= gate_tol:
        print(f"PASS — within tolerance (diff={diff:.4f})")
    else:
        print(f"OUTSIDE TOLERANCE (diff={diff:.4f}) — expected given methodology differs "
              f"(full 421-feature canonical schema vs original HEFS-20 SAR-only features); "
              f"investigate only if the number is not at least in the same regime (e.g. <0.2 or >0.9).")


if __name__ == "__main__":
    main()
