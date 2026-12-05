"""
classical.py — All classical ML models for CIC-YNU-IoTMal 2026 benchmark.

Includes:
  - get_model(name, seed)     → returns unfitted sklearn-compatible estimator
  - get_all_models(seed)      → dict of all models
  - train_classical(model, X_train, y_train, X_val, y_val)
  - evaluate_classical(model, X_test, y_test, class_names)

PROFESSOR'S BASELINE:
  ExtraTreesClassifier (Gini) → feature selection → 1D CNN
  The ExtraTrees model here is the FEATURE SELECTOR half of that pipeline.
  The 1D CNN half is in deep.py. Together they form the replication of
  Khanday et al. 2024 (IJMEMS-23-0442).
"""

import time
import warnings
import numpy as np
import pickle
from pathlib import Path
from typing import Optional
import sys as _sys
_sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from metrics_common import classification_metrics

# Suppress benign API-version warnings so output stays clean
warnings.filterwarnings("ignore", message=".*n_jobs.*has no effect.*", category=FutureWarning)
warnings.filterwarnings("ignore", message=".*does not have valid feature names.*", category=UserWarning)

from sklearn.ensemble import (
    RandomForestClassifier,
    ExtraTreesClassifier,
    AdaBoostClassifier,
    GradientBoostingClassifier,
)
from sklearn.tree import DecisionTreeClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC, LinearSVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    confusion_matrix,
)
from sklearn.preprocessing import label_binarize

try:
    from xgboost import XGBClassifier
    HAS_XGB = True
except ImportError:
    HAS_XGB = False

try:
    from lightgbm import LGBMClassifier
    HAS_LGBM = True
except ImportError:
    HAS_LGBM = False

import sys
sys.path.insert(0, str(Path(__file__).parent.parent))
from utils import get_logger, save_json, Timer, safe_n_jobs

log = get_logger("classical")
N_JOBS = safe_n_jobs(0.30)   # ~8 of 28 cores — capped for 20 GB RAM headroom


# ──────────────────────────────────────────────────────────
# Model Factory
# ──────────────────────────────────────────────────────────

def get_model(name: str, seed: int = 42):
    """
    Return an unfitted sklearn-compatible classifier.

    Available names:
      rf, extratrees, dt, lr, svm, knn, nb, mlp,
      adaboost, gbm, xgboost, lgbm
    """
    name = name.lower()

    models = {
        # ── Tree-based ──────────────────────────────────
        "rf": RandomForestClassifier(
            n_estimators=200,
            n_jobs=N_JOBS,
            random_state=seed,
        ),
        # ★ PROFESSOR'S BASELINE (feature selector half)
        "extratrees": ExtraTreesClassifier(
            n_estimators=200,
            criterion="gini",
            n_jobs=N_JOBS,
            random_state=seed,
        ),
        "dt": DecisionTreeClassifier(
            random_state=seed,
        ),
        "adaboost": AdaBoostClassifier(
            n_estimators=200,
            random_state=seed,
            # algorithm="SAMME" removed — deprecated and dropped in sklearn 1.4+
        ),
        # GBM removed: sklearn GBM is O(n×d×depth×trees), ~4hrs/seed on 2.8M rows.
        # XGBoost + LightGBM cover gradient boosting with GPU at 20× speed.
        # "gbm": GradientBoostingClassifier(...),

        # ── Linear / Distance ───────────────────────────
        "lr": LogisticRegression(
            max_iter=1000,
            # multi_class removed in sklearn 1.5+ — multinomial is now default
            # n_jobs removed in sklearn 1.8+
            solver="lbfgs",
            random_state=seed,
        ),
        # LinearSVC scales O(n) vs RBF SVC's O(n²–n³) — required for 2.8M rows.
        # Probability calibration via decision_function (see evaluate_classical).
        # Paper note: "For n>100K, LinearSVC is the accepted SVM variant (sklearn docs)."
        "svm": LinearSVC(
            C=1.0,
            max_iter=2000,
            random_state=seed,
        ),
        "knn": KNeighborsClassifier(
            n_neighbors=5,
            n_jobs=N_JOBS,
        ),
        "nb": GaussianNB(),

        # ── Neural (sklearn MLP) ─────────────────────────
        "mlp": MLPClassifier(
            hidden_layer_sizes=(256, 128, 64),
            activation="relu",
            max_iter=200,
            early_stopping=True,
            validation_fraction=0.1,
            random_state=seed,
        ),
    }

    # ── Boosting (optional installs) ────────────────────
    if HAS_XGB:
        models["xgboost"] = XGBClassifier(
            n_estimators=200,
            max_depth=6,
            learning_rate=0.1,
            eval_metric="mlogloss",
            device="cuda",          # GPU-accelerated tree training
            seed=seed,
            n_jobs=N_JOBS,
            verbosity=0,
        )
    if HAS_LGBM:
        models["lgbm"] = LGBMClassifier(
            n_estimators=200,
            num_leaves=31,
            n_jobs=N_JOBS,
            random_state=seed,
            verbose=-1,
        )

    if name not in models:
        available = list(models.keys())
        raise ValueError(f"Unknown model: '{name}'. Available: {available}")

    return models[name]


def get_all_models(seed: int = 42) -> dict:
    """Return dict of all available classical models."""
    names = ["rf", "extratrees", "dt", "adaboost", "lr", "svm", "knn", "nb", "mlp"]
    if HAS_XGB:
        names.append("xgboost")
    if HAS_LGBM:
        names.append("lgbm")
    return {name: get_model(name, seed) for name in names}


# All model names available — used by train.py to build run lists
CLASSICAL_NAMES = ["rf", "extratrees", "dt", "adaboost",
                   "lr", "svm", "knn", "nb", "mlp",
                   "xgboost", "lgbm"]


# ──────────────────────────────────────────────────────────
# Training
# ──────────────────────────────────────────────────────────

def train_classical(model, X_train: np.ndarray, y_train: np.ndarray,
                    X_val: Optional[np.ndarray] = None,
                    y_val: Optional[np.ndarray] = None,
                    sample_weight: Optional[np.ndarray] = None) -> dict:
    """
    Fit a classical model on training data.

    Args:
        model:          sklearn-compatible unfitted estimator
        X_train/y_train: training data
        X_val/y_val:    optional validation data (for val_accuracy reporting)
        sample_weight:  per-sample weights passed to model.fit() when supported.
                        Supported by: RF, ET, DT, XGBoost, LightGBM, AdaBoost, LR.
                        Ignored silently for: SVM, KNN, NB, MLP.

    Returns: {'train_time_s': float, 'val_accuracy': float|None}
    """
    import inspect
    log.info(f"  Training {model.__class__.__name__} on {X_train.shape} ...")

    # Determine if this model's fit() supports sample_weight
    fit_params = inspect.signature(model.fit).parameters
    use_sw = (sample_weight is not None) and ("sample_weight" in fit_params)
    if sample_weight is not None and not use_sw:
        log.info(f"  Note: {model.__class__.__name__}.fit() does not accept "
                 f"sample_weight — training without it")

    with Timer() as t:
        if use_sw:
            model.fit(X_train, y_train, sample_weight=sample_weight)
        else:
            model.fit(X_train, y_train)
    train_time = t.elapsed
    log.info(f"  Trained in {train_time:.2f}s"
             + (" (weighted)" if use_sw else ""))

    val_acc = None
    if X_val is not None and y_val is not None:
        y_pred_val = model.predict(X_val)
        val_acc = float(accuracy_score(y_val, y_pred_val))
        log.info(f"  Val accuracy: {val_acc:.4f}")

    return {"train_time_s": train_time, "val_accuracy": val_acc}


# ──────────────────────────────────────────────────────────
# Evaluation
# ──────────────────────────────────────────────────────────

def evaluate_classical(model, X_train: np.ndarray, y_train: np.ndarray,
                       X_test: np.ndarray, y_test: np.ndarray,
                       class_names: list) -> dict:
    """
    Evaluate a fitted model on the test set.
    X_train / y_train accepted for API consistency with train.py but not used.
    Returns a comprehensive metrics dict.
    """
    t0 = time.perf_counter()
    y_pred = model.predict(X_test)
    inf_time = time.perf_counter() - t0

    # Probabilities for ROC-AUC — predict_proba preferred, decision_function fallback
    y_prob = None
    if hasattr(model, "predict_proba"):
        y_prob = model.predict_proba(X_test)
    elif hasattr(model, "decision_function"):
        # LinearSVC / margin classifiers: softmax-normalize decision scores.
        # roc_auc_score is rank-based so softmax preserves AUC exactly.
        df = model.decision_function(X_test)
        if df.ndim == 1:
            df = df.reshape(-1, 1)
        e = np.exp(df - df.max(axis=-1, keepdims=True))
        y_prob = e / e.sum(axis=-1, keepdims=True)

    n_classes = len(class_names)
    _cm_all = classification_metrics(y_test, y_pred, class_names)
    acc, f1_macro, f1_weighted = _cm_all['accuracy'], _cm_all['f1_macro'], _cm_all['f1_weighted']
    prec_macro, prec_w = _cm_all['precision_macro'], _cm_all['precision_weighted']
    rec_macro, rec_w = _cm_all['recall_macro'], _cm_all['recall_weighted']

    # ROC-AUC (multi-class OvR)
    # Handle case where test set has fewer classes than the model was trained on
    # (e.g. fusion hash-group split: singleton classes only appear in train)
    # DT edge-case: model may predict a missing class → y_prob row sums to 0 after
    # slicing → replace with uniform distribution over present classes
    auc = None
    if y_prob is not None and n_classes > 1:
        try:
            present_labels = np.unique(y_test)          # classes actually in test
            n_present = len(present_labels)
            y_prob_present = y_prob[:, present_labels]  # slice to present columns
            row_sums = y_prob_present.sum(axis=1, keepdims=True)
            zero_mask = (row_sums.squeeze() == 0)       # rows predicting a missing class
            if zero_mask.any():
                # Assign uniform probability for these rows (conservative fallback)
                y_prob_present[zero_mask] = 1.0 / n_present
                row_sums = y_prob_present.sum(axis=1, keepdims=True)
            y_prob_present = y_prob_present / row_sums  # normalize
            auc = float(roc_auc_score(
                y_test, y_prob_present,
                multi_class="ovr", average="macro",
                labels=present_labels
            ))
        except Exception as exc:
            log.warning(f"  AUC computation failed: {exc}")
            auc = None

    # Per-class F1
    per_class = _cm_all['per_class_f1']  # label-aligned (was shifted when a class was absent)

    # False Positive Rate (macro-averaged)
    cm = confusion_matrix(y_test, y_pred)
    fp_per_class = (cm.sum(axis=0) - np.diag(cm)).astype(float)
    tn_per_class = (cm.sum() - (cm.sum(axis=0) + cm.sum(axis=1) - np.diag(cm))).astype(float)
    fpr_per_class = fp_per_class / (fp_per_class + tn_per_class + 1e-9)
    fpr = float(fpr_per_class.mean())

    metrics = {
        "accuracy":       acc,
        "f1_macro":       f1_macro,
        "f1_weighted":    f1_weighted,
        "precision_macro": prec_macro,
        "precision_weighted": prec_w,
        "recall_macro":   rec_macro,
        "recall_weighted": rec_w,
        "roc_auc_macro":  auc,
        "fpr_macro":      fpr,
        "inference_time_s": float(inf_time),
        "per_class_f1":   per_class,
        "f1_eval": _cm_all['f1_eval'],
        "support": _cm_all['support'],
        "macro_over_classes": _cm_all['macro_over_classes'],
        "_y_pred": np.asarray(y_pred),
    }

    log.info(f"  Test → Acc: {acc:.4f} | F1-macro: {f1_macro:.4f} | "
             f"F1-weighted: {f1_weighted:.4f} | AUC: {auc}")
    return metrics


# ──────────────────────────────────────────────────────────
# Save / Load
# ──────────────────────────────────────────────────────────

def save_model(model, path: str) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        pickle.dump(model, f)
    log.info(f"  Model saved: {path}")


def load_model(path: str):
    with open(path, "rb") as f:
        return pickle.load(f)


# ──────────────────────────────────────────────────────────
# Smoke test
# ──────────────────────────────────────────────────────────

if __name__ == "__main__":
    import json, sys, os
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))
    from utils import load_config, set_seed
    set_seed(42)

    log.info("Loading preprocessed baseline splits for smoke test ...")
    cfg = load_config("config.yaml")

    X_train = np.load("data/processed/baseline/X_train.npy")
    y_train = np.load("data/processed/baseline/y_train.npy")
    X_val   = np.load("data/processed/baseline/X_val.npy")
    y_val   = np.load("data/processed/baseline/y_val.npy")
    X_test  = np.load("data/processed/baseline/X_test.npy")
    y_test  = np.load("data/processed/baseline/y_test.npy")

    with open("data/processed/baseline/metadata.json") as f:
        meta = json.load(f)
    class_names = meta["class_names"]

    # Use 10K sample for smoke test speed
    N = 10_000
    idx_tr = np.random.RandomState(42).choice(len(X_train), N, replace=False)
    idx_te = np.random.RandomState(42).choice(len(X_test), min(2000, len(X_test)), replace=False)
    Xtr, ytr = X_train[idx_tr], y_train[idx_tr]
    Xte, yte = X_test[idx_te],  y_test[idx_te]

    # ── Test every classical model ──────────────────────
    results = {}
    SKIP_SLOW = ["svm", "gbm"]  # skip for smoke test

    all_models = get_all_models(seed=42)
    for name, model in all_models.items():
        if name in SKIP_SLOW:
            log.info(f"  [{name}] skipped (slow — tested in full run)")
            continue
        log.info(f"\n  ── Testing: {name} ──")
        train_info = train_classical(model, Xtr, ytr, Xte, yte)
        metrics    = evaluate_classical(model, Xtr, ytr, Xte, yte, class_names)
        results[name] = {**train_info, **metrics}
        log.info(f"  [{name}] F1-macro: {metrics['f1_macro']:.4f} | "
                 f"Acc: {metrics['accuracy']:.4f} | "
                 f"Train: {train_info['train_time_s']:.2f}s")

    save_json(results, "results/metrics/smoke_classical.json")
    log.success(f"\nClassical smoke test PASSED — {len(results)} models tested ✓")
    log.info("Results saved → results/metrics/smoke_classical.json")
