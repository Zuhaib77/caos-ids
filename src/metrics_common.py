"""Single source of truth for classification metrics in the benchmark pipeline.

Why this exists: per-class F1 used to be computed with `f1_score(average=None)` and
zipped onto the full class list. sklearn only returns the labels present in
y_true and y_pred, so when a class (e.g. Agent) was absent from the fusion test set every
name shifted by one position. Three different "F1-EVAL" definitions were also in use.
All metric code now goes through this module.
"""
import numpy as np
from sklearn.metrics import f1_score, precision_score, recall_score

# F1-EVAL: macro-F1 over the classes with enough test hashes to be evaluable.
# Agent and Rudedevil have a single hash (train only); Generic has too few test hashes
# for a stable per-class score. Fixed by name, so the definition never depends on the run.
EVAL_CLASSES = ("Benign", "DarkNexus", "Gafgyt", "Mirai")


def present_labels(y_true) -> np.ndarray:
    """Integer labels with at least one test sample."""
    return np.unique(np.asarray(y_true))


def per_class_f1(y_true, y_pred, class_names) -> dict:
    """F1 per class name, correctly aligned; classes absent from y_true are omitted."""
    labels = present_labels(y_true)
    scores = f1_score(y_true, y_pred, labels=labels, average=None, zero_division=0)
    return {class_names[int(l)]: float(s) for l, s in zip(labels, scores)}


def support(y_true, class_names) -> dict:
    labels, counts = np.unique(np.asarray(y_true), return_counts=True)
    return {class_names[int(l)]: int(c) for l, c in zip(labels, counts)}


def f1_eval(per_class: dict) -> float:
    """Mean F1 over EVAL_CLASSES. Raises if any evaluable class is missing from the test set."""
    missing = [c for c in EVAL_CLASSES if c not in per_class]
    if missing:
        raise ValueError(f"F1-EVAL undefined: evaluable classes absent from test set: {missing}")
    return float(np.mean([per_class[c] for c in EVAL_CLASSES]))


def classification_metrics(y_true, y_pred, class_names) -> dict:
    """Macro/weighted scores over classes present in the test set, plus per-class F1 and F1-EVAL.

    Macro averages use labels=present test classes, so a model that predicts a class absent
    from the test set is penalised through precision on the present classes, not by an extra 0 term.
    """
    labels = present_labels(y_true)
    kw = dict(labels=labels, zero_division=0)
    pc = per_class_f1(y_true, y_pred, class_names)
    try:
        f1e = f1_eval(pc)
    except ValueError:
        f1e = None  # e.g. row-split experiments where the evaluable set differs; caller decides
    return {
        "accuracy": float(np.mean(np.asarray(y_true) == np.asarray(y_pred))),
        "f1_macro": float(f1_score(y_true, y_pred, average="macro", **kw)),
        "f1_weighted": float(f1_score(y_true, y_pred, average="weighted", **kw)),
        "precision_macro": float(precision_score(y_true, y_pred, average="macro", **kw)),
        "precision_weighted": float(precision_score(y_true, y_pred, average="weighted", **kw)),
        "recall_macro": float(recall_score(y_true, y_pred, average="macro", **kw)),
        "recall_weighted": float(recall_score(y_true, y_pred, average="weighted", **kw)),
        "per_class_f1": pc,
        "support": support(y_true, class_names),
        "f1_eval": f1e,
        "f1_eval_classes": list(EVAL_CLASSES),
        "macro_over_classes": [class_names[int(l)] for l in labels],
    }
