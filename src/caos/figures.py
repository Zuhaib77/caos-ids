"""
figures.py — Publication figures from results/caos/*.json, matching the
existing pipeline's figure conventions (src/figures/_common.py style: 300 DPI,
PDF+PNG pairs) without importing that module (it's tied to the original
pipeline's matplotlib rcParams setup which this repo's CLAUDE.md says to
leave untouched).

Each function is defensive about missing experiments (an experiment that
hasn't finished / wasn't run yet is skipped with a log line, not a crash) —
this module is meant to be re-run incrementally as results/caos/*.json fills
in during the E1-E7 background run, not only once at the very end.

Usage:
    python src/caos/figures.py --results-dir results/caos --out-dir results/caos/figures
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # src/
from utils import get_logger

log = get_logger("figures")

plt = None  # imported lazily so this module can be unit-tested without a display backend


def _plt():
    global plt
    if plt is None:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as _plt_module
        _plt_module.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11,
                                      "savefig.dpi": 300, "savefig.bbox": "tight"})
        plt = _plt_module
    return plt


def _load(results_dir: Path, name: str):
    path = results_dir / f"{name}.json"
    if not path.exists():
        log.warning(f"Skipping figures needing {name}.json — not found (experiment not run yet)")
        return None
    return json.loads(path.read_text())


def _save(fig, out_dir: Path, name: str):
    out_dir.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(out_dir / f"{name}.{ext}")
    log.info(f"Saved {name}.{{png,pdf}}")
    _plt().close(fig)


# ──────────────────────────────────────────────────────────
# fig_e1_baseline — classical baseline per-class F1 with hash counts
# ──────────────────────────────────────────────────────────

def fig_e1_baseline(results_dir: Path, out_dir: Path):
    data = _load(results_dir, "E1_baseline")
    if not data:
        return
    plt = _plt()

    rows = []
    for r in data:
        for level in ("flow_level", "hash_level"):
            for cls, m in r["closed_set"][level]["per_class"].items():
                rows.append({"model": r["model"], "seed": r["seed"], "level": level,
                             "class": cls, "f1": m["f1"], "n": m["n_support"]})
    df = pd.DataFrame(rows)
    hash_df = df[df["level"] == "hash_level"]
    agg = hash_df.groupby(["model", "class"]).agg(f1_mean=("f1", "mean"), f1_std=("f1", "std"),
                                                    n=("n", "first")).reset_index()

    models = agg["model"].unique()
    classes = sorted(agg["class"].unique())
    fig, ax = plt.subplots(figsize=(9, 5))
    width = 0.8 / len(models)
    x = np.arange(len(classes))
    for i, model in enumerate(models):
        sub = agg[agg["model"] == model].set_index("class").reindex(classes)
        ax.bar(x + i * width, sub["f1_mean"], width, yerr=sub["f1_std"].fillna(0),
               label=model, capsize=3)
    ax.set_xticks(x + width * (len(models) - 1) / 2)
    labels = [f"{c}\n(n={int(agg[agg['class']==c]['n'].iloc[0])})" for c in classes]
    ax.set_xticklabels(labels)
    ax.set_ylabel("Hash-level F1 (mean ± std over seeds)")
    ax.set_title("E1: Baseline per-class F1 — hash-level, with supporting hash count")
    ax.legend()
    ax.set_ylim(0, 1.05)
    _save(fig, out_dir, "fig_e1_baseline_per_class")


# ──────────────────────────────────────────────────────────
# fig_cross_arch — E2/E3/E4 macro-F1 comparison, same-arch vs unseen-arch
# ──────────────────────────────────────────────────────────

def fig_cross_arch(results_dir: Path, out_dir: Path):
    entries = []
    for exp_id, label in [("E2_contrastive", "MIPSEL→MIPSEL"),
                           ("E3_unseen_x86", "Train+→x86 (unseen)"),
                           ("E4_unseen_mips", "Train+→MIPS (unseen)")]:
        data = _load(results_dir, exp_id)
        if not data:
            continue
        for r in data:
            f1 = r.get("closed_set", {}).get("flow_level", {}).get("macro_f1")
            if f1 is not None:
                entries.append({"condition": label, "seed": r["seed"], "macro_f1": f1})
    if not entries:
        log.warning("Skipping fig_cross_arch — no E2/E3/E4 results found")
        return
    plt = _plt()
    df = pd.DataFrame(entries)
    agg = df.groupby("condition")["macro_f1"].agg(["mean", "std"]).reindex(
        [c for c in ["MIPSEL→MIPSEL", "Train+→x86 (unseen)", "Train+→MIPS (unseen)"]
         if c in df["condition"].unique()])

    fig, ax = plt.subplots(figsize=(7, 5))
    ax.bar(agg.index, agg["mean"], yerr=agg["std"].fillna(0), capsize=4,
           color=["#4C72B0", "#DD8452", "#DD8452"][:len(agg)])
    ax.set_ylabel("Macro-F1 (flow-level, mean ± std over seeds)")
    ax.set_title("CAOS-IDS: same-architecture vs unseen-architecture generalisation")
    ax.set_ylim(0, 1.0)
    for i, (m, s) in enumerate(zip(agg["mean"], agg["std"].fillna(0))):
        ax.text(i, m + s + 0.02, f"{m:.3f}", ha="center")
    _save(fig, out_dir, "fig_cross_arch_generalisation")


# ──────────────────────────────────────────────────────────
# fig_open_set — E5a/E5b unknown detection rate + AUROC per held-out family
# ──────────────────────────────────────────────────────────

def fig_open_set(results_dir: Path, out_dir: Path):
    rows = []
    for exp_id in ("E5a_lofo", "E5b_unseen_arch_family"):
        data = _load(results_dir, exp_id)
        if not data:
            continue
        for family, runs in data.items():
            for r in runs:
                os_ = r.get("open_set", {})
                if os_:
                    rows.append({
                        "experiment": exp_id, "family": family, "seed": r["seed"],
                        "udr": os_.get("unknown_detection_rate"),
                        "auroc": os_.get("known_unknown_auroc"),
                        "open_set_f1": os_.get("open_set_f1"),
                        "n_unknown_hashes": os_.get("n_unknown_hashes"),
                    })
    if not rows:
        log.warning("Skipping fig_open_set — no E5a/E5b results found")
        return
    plt = _plt()
    df = pd.DataFrame(rows)
    agg = df.groupby(["experiment", "family"]).agg(
        udr_mean=("udr", "mean"), udr_std=("udr", "std"),
        auroc_mean=("auroc", "mean"), auroc_std=("auroc", "std"),
        n=("n_unknown_hashes", "first"),
    ).reset_index()
    # Disambiguate: DarkNexus appears in both E5a (same-arch LOFO) and E5b
    # (cross-arch, on ARM) with very different hash counts and behaviour —
    # a bare "DarkNexus" label would conflate two different experiments.
    exp_short = {"E5a_lofo": "same-arch", "E5b_unseen_arch_family": "cross-arch→ARM"}
    agg["label"] = (agg["family"] + " (" + agg["experiment"].map(exp_short).fillna(agg["experiment"]) + ")"
                    + "\n(n=" + agg["n"].astype(str) + " hashes)")

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    x = np.arange(len(agg))
    axes[0].bar(x, agg["udr_mean"], yerr=agg["udr_std"].fillna(0), capsize=4, color="#55A868")
    axes[0].set_xticks(x); axes[0].set_xticklabels(agg["label"], rotation=20, ha="right")
    axes[0].set_ylabel("Unknown Detection Rate"); axes[0].set_ylim(0, 1.05)
    axes[0].set_title("Open-set recall per held-out family")

    axes[1].bar(x, agg["auroc_mean"], yerr=agg["auroc_std"].fillna(0), capsize=4, color="#C44E52")
    axes[1].axhline(0.5, color="gray", linestyle="--", linewidth=1, label="chance")
    axes[1].set_xticks(x); axes[1].set_xticklabels(agg["label"], rotation=20, ha="right")
    axes[1].set_ylabel("Known-vs-Unknown AUROC"); axes[1].set_ylim(0, 1.05)
    axes[1].set_title("Open-set separability per held-out family")
    axes[1].legend()

    fig.tight_layout()
    _save(fig, out_dir, "fig_open_set_detection")


# ──────────────────────────────────────────────────────────
# fig_ablation — E6 component contribution, macro-F1 delta from full model
# ──────────────────────────────────────────────────────────

def _ablation_delta_fig(data: dict, title: str, out_name: str, out_dir: Path, log_label: str):
    plt = _plt()
    rows = []
    for variant, runs in data.items():
        for r in runs:
            f1 = r.get("closed_set", {}).get("flow_level", {}).get("macro_f1")
            if f1 is not None:
                rows.append({"variant": variant, "seed": r["seed"], "macro_f1": f1})
    if not rows:
        log.warning(f"Skipping {out_name} — {log_label} results present but empty")
        return
    df = pd.DataFrame(rows)
    agg = df.groupby("variant")["macro_f1"].agg(["mean", "std"])
    if "full" not in agg.index:
        log.warning(f"Skipping {out_name} — no 'full' variant to compare against")
        return
    full_mean = agg.loc["full", "mean"]
    agg["delta"] = agg["mean"] - full_mean
    agg = agg.drop(index="full").sort_values("delta")

    fig, ax = plt.subplots(figsize=(8, max(3, len(agg) * 0.8 + 1.5)))
    colors = ["#C44E52" if d < 0 else "#55A868" for d in agg["delta"]]
    ax.barh(agg.index, agg["delta"], xerr=agg["std"].fillna(0), color=colors, capsize=3)
    ax.axvline(0, color="black", linewidth=0.8)
    ax.set_xlabel(f"Δ Flow-level Macro-F1 vs full model (full = {full_mean:.3f})")
    ax.set_title(title)
    fig.tight_layout()
    _save(fig, out_dir, out_name)


def fig_ablation(results_dir: Path, out_dir: Path):
    data = _load(results_dir, "E6_ablation")
    if not data:
        return
    _ablation_delta_fig(
        data, "E6: Component ablation, same-arch MIPSEL — contribution of each piece",
        "fig_ablation_deltas", out_dir, "E6_ablation")


def fig_e6b_cross_arch_ablation(results_dir: Path, out_dir: Path):
    """
    GRL/SupCon's contribution to CROSS-arch generalisation specifically —
    E6's same-arch ablation cannot measure this (see config_caos.yaml's
    E6b_cross_arch_ablation description: a single training architecture
    makes the arch-discriminator task degenerate, so no_grl there is a
    tautological null result, not evidence GRL doesn't help).
    """
    data = _load(results_dir, "E6b_cross_arch_ablation")
    if not data:
        return
    _ablation_delta_fig(
        data, "E6b: Component ablation, cross-arch (train MIPSEL+MIPS → test x86)\n"
              "— the test E6 structurally cannot run",
        "fig_e6b_cross_arch_ablation", out_dir, "E6b_cross_arch_ablation")


# ──────────────────────────────────────────────────────────
# fig_efficiency — E7 summary table as a figure (params, latency, memory)
# ──────────────────────────────────────────────────────────

def fig_efficiency(results_dir: Path, out_dir: Path):
    data = _load(results_dir, "E7_efficiency")
    if not data:
        return
    plt = _plt()

    labels = ["Parameters", "Model size (MB)", "Latency (ms/sample)", "Peak GPU mem (MB)"]
    values = [data["n_parameters"], data["model_size_mb"],
              data["inference_latency_ms_per_sample"], data.get("peak_gpu_memory_mb") or 0]

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.axis("off")
    table = ax.table(cellText=[[l, f"{v:,.4f}" if isinstance(v, float) else f"{v:,}"]
                                for l, v in zip(labels, values)],
                      colLabels=["Metric", "Value"], loc="center", cellLoc="left")
    table.auto_set_font_size(False)
    table.set_fontsize(11)
    table.scale(1, 1.8)
    ax.set_title("E7: CAOS-IDS efficiency profile", pad=20)
    _save(fig, out_dir, "fig_efficiency_summary")



# ──────────────────────────────────────────────────────────
# fig_leakage — architecture-identity leakage: which features were excluded
# and why (Dr. Hoor Fatima's review, 2026-09-27: "feature leakage analysis")
# ──────────────────────────────────────────────────────────

def fig_leakage(results_dir: Path, out_dir: Path):
    path = results_dir / "arch_leakage_scores.csv"
    if not path.exists():
        log.warning("Skipping fig_leakage — arch_leakage_scores.csv not found")
        return
    plt = _plt()
    df = pd.read_csv(path).sort_values("leakage_score", ascending=False).reset_index(drop=True)
    threshold = 0.85
    excluded = df["leakage_score"] > threshold

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    axes[0].plot(np.arange(len(df)), df["leakage_score"], color="#4C72B0", linewidth=1.2)
    axes[0].axhline(threshold, color="#C44E52", linestyle="--", linewidth=1,
                     label=f"exclusion threshold ({threshold})")
    axes[0].fill_between(np.arange(len(df)), df["leakage_score"], threshold,
                          where=excluded, color="#C44E52", alpha=0.25)
    axes[0].set_xlabel("Feature rank (421 candidate features, sorted)")
    axes[0].set_ylabel("Leakage score (between-arch variance fraction)")
    axes[0].set_title(f"{int(excluded.sum())}/{len(df)} features exceed threshold")
    axes[0].legend()

    colors = np.where(excluded, "#C44E52", "#55A868")
    axes[1].scatter(df["within_arch_var"].clip(lower=1e-12), df["between_arch_var"].clip(lower=1e-12),
                     c=colors, s=14, alpha=0.7)
    axes[1].set_xscale("log")
    axes[1].set_yscale("log")
    lims = [min(axes[1].get_xlim()[0], axes[1].get_ylim()[0]),
            max(axes[1].get_xlim()[1], axes[1].get_ylim()[1])]
    axes[1].plot(lims, lims, color="gray", linestyle=":", linewidth=1, label="equal variance")
    axes[1].set_xlim(lims); axes[1].set_ylim(lims)
    axes[1].set_xlabel("Within-architecture variance (log scale)")
    axes[1].set_ylabel("Between-architecture variance (log scale)")
    axes[1].set_title("Excluded (red) vs kept (green) features")
    axes[1].legend(handles=[
        plt.Line2D([0], [0], marker="o", color="w", markerfacecolor="#C44E52", markersize=7, label="excluded"),
        plt.Line2D([0], [0], marker="o", color="w", markerfacecolor="#55A868", markersize=7, label="kept"),
    ])

    fig.suptitle("Architecture-identity leakage: features encoding host/VM configuration, not malware behaviour")
    fig.tight_layout()
    _save(fig, out_dir, "fig_leakage")


# ──────────────────────────────────────────────────────────
# fig_arch_wise — closed-set Macro-F1 by test architecture, all models
# (Dr. Hoor Fatima's review: "architecture-wise performance")
# ──────────────────────────────────────────────────────────

def _load_baseline(results_dir: Path, target_exp_id: str, model_name: str):
    path = results_dir / "baselines" / f"{target_exp_id}__{model_name}.json"
    if not path.exists():
        return None
    return json.loads(path.read_text())


def fig_arch_wise(results_dir: Path, out_dir: Path):
    """
    Hash-level known-class Macro-F1, mean +/- std over seeds, one group of
    bars per test architecture (MIPSEL same-arch, x86, MIPS, ARM), one bar
    per model (RF, XGBoost, LightGBM, plain MLP baseline, CAOS-IDS).

    MIPSEL's classical-model numbers come from E1_baseline.json directly
    (E1 IS the classical same-arch experiment — same split protocol as E2)
    rather than results/caos/baselines/, which only exists for the
    E3/E4/E5a/E5b targets the --baselines runner was pointed at.
    """
    plt = _plt()
    model_labels = {"rf": "RF", "xgboost": "XGBoost", "lgbm": "LightGBM",
                     "mlp_baseline": "Plain MLP", "caos": "CAOS-IDS"}
    rows = []

    def _f1s(runs):
        return [r["closed_set"]["hash_level"]["macro_f1"] for r in runs if "closed_set" in r]

    # MIPSEL (same-arch): CAOS-IDS from E2, classical models from E1's own dispatch.
    e2_runs = _load(results_dir, "E2_contrastive") or []
    if f1s := _f1s(e2_runs):
        rows.append({"condition": "MIPSEL (same-arch)", "model": "caos",
                      "f1_mean": np.mean(f1s), "f1_std": np.std(f1s)})
    e1_data = _load(results_dir, "E1_baseline") or []
    for model_name in ("rf", "xgboost", "lgbm"):
        if f1s := _f1s(r for r in e1_data if r["model"] == model_name):
            rows.append({"condition": "MIPSEL (same-arch)", "model": model_name,
                          "f1_mean": np.mean(f1s), "f1_std": np.std(f1s)})

    # x86 (E3) / MIPS (E4): closed-set, no held-out family.
    for cond_label, exp_id in [("x86 (unseen)", "E3_unseen_x86"),
                                ("MIPS (unseen)", "E4_unseen_mips")]:
        if f1s := _f1s(_load(results_dir, exp_id) or []):
            rows.append({"condition": cond_label, "model": "caos",
                          "f1_mean": np.mean(f1s), "f1_std": np.std(f1s)})
        for model_name in ("rf", "xgboost", "lgbm", "mlp_baseline"):
            if model_name == "mlp_baseline":
                runs = _load_baseline(results_dir, exp_id, "mlp_baseline") or []
            else:
                runs = _load_baseline(results_dir, exp_id, model_name) or []
            if f1s := _f1s(runs):
                rows.append({"condition": cond_label, "model": model_name,
                              "f1_mean": np.mean(f1s), "f1_std": np.std(f1s)})

    # ARM (E5b, DarkNexus-out fold): open-set experiment, known-class slice.
    exp_id, held_out, cond_label = "E5b_unseen_arch_family", "DarkNexus", "ARM (unseen, DarkNexus-out)"
    e5b_data = _load(results_dir, exp_id) or {}
    if f1s := _f1s(e5b_data.get(held_out, [])):
        rows.append({"condition": cond_label, "model": "caos",
                      "f1_mean": np.mean(f1s), "f1_std": np.std(f1s)})
    for model_name in ("rf", "xgboost", "lgbm", "mlp_baseline"):
        baseline_data = _load_baseline(results_dir, exp_id, model_name) or {}
        if f1s := _f1s(baseline_data.get(held_out, [])):
            rows.append({"condition": cond_label, "model": model_name,
                          "f1_mean": np.mean(f1s), "f1_std": np.std(f1s)})

    if not rows:
        log.warning("Skipping fig_arch_wise — no closed-set results found for any condition")
        return
    df = pd.DataFrame(rows)
    all_conditions = ["MIPSEL (same-arch)", "x86 (unseen)", "MIPS (unseen)",
                       "ARM (unseen, DarkNexus-out)"]
    cond_order = [c for c in all_conditions if c in df["condition"].unique()]
    model_order = [m for m in ("rf", "xgboost", "lgbm", "mlp_baseline", "caos") if m in df["model"].unique()]

    fig, ax = plt.subplots(figsize=(11, 5.5))
    width = 0.8 / max(1, len(model_order))
    x = np.arange(len(cond_order))
    palette = {"rf": "#8172B2", "xgboost": "#CCB974", "lgbm": "#64B5CD",
               "mlp_baseline": "#DD8452", "caos": "#4C72B0"}
    for i, model in enumerate(model_order):
        sub = df[df["model"] == model].set_index("condition").reindex(cond_order)
        ax.bar(x + i * width, sub["f1_mean"], width, yerr=sub["f1_std"].fillna(0),
               label=model_labels.get(model, model), capsize=3, color=palette.get(model))
    ax.set_xticks(x + width * (len(model_order) - 1) / 2)
    ax.set_xticklabels(cond_order, rotation=10, ha="right")
    ax.set_ylabel("Hash-level known-class macro-F1 (mean ± SD over seeds)")
    ax.set_title("Closed-set performance by test architecture, all models")
    ax.set_ylim(0, 1.05)
    ax.legend(ncol=len(model_order))
    fig.tight_layout()
    _save(fig, out_dir, "fig_arch_wise")


# ──────────────────────────────────────────────────────────
# fig_confusion — hash-level confusion matrices from saved predictions
# (Dr. Hoor Fatima's review: "confusion matrices")
# ──────────────────────────────────────────────────────────

def _prediction_unit_key(model: str, seed: int, held_out: str = None) -> str:
    """
    Matches run_experiments.py's two different unit-key conventions: CAOS-IDS
    and the plain-MLP baseline go through run_caos_closed/run_caos_open_set
    (unit_key has no model suffix — one model per exp_id), while RF/XGBoost/
    LightGBM go through run_classical (unit_key DOES carry a __model_<name>
    suffix, since one exp_id can hold several models — e.g. E1's own native
    dispatch). Getting this wrong means _load_predictions silently returns
    None for every classical-model unit (found while reviewing the open-set
    curves figure: only the CAOS-IDS line was ever rendering).
    """
    base = f"family_{held_out}__seed_{seed}" if held_out else f"seed_{seed}"
    if model in ("caos", "mlp_baseline"):
        return base
    return f"{base}__model_{model}"


def _load_predictions(results_dir: Path, exp_id: str, unit_key: str):
    path = results_dir / "predictions" / exp_id / f"{unit_key}.npz"
    if not path.exists():
        return None
    # allow_pickle=True: reading our own object-dtype `known_classes` array
    # back — a file this same pipeline wrote, not an untrusted external
    # source.
    return np.load(path, allow_pickle=True)


def _confusion_from_predictions(npz) -> tuple:
    """Hash-level confusion matrix aggregated over all flows in one .npz
    (majority vote per hash, matching metrics.py's to_hash_level convention).
    Returns (matrix, labels).

    The PREDICTED-unknown column must come from the model's actual decision
    (score_ensemble > threshold, exactly matching metrics.apply_open_set_
    threshold) — not from echoing the TRUE is_unknown flag, which an earlier
    version of this function did by mistake. That bug made every truly-
    unknown row's predicted bucket trivially equal its true bucket,
    producing a confusion matrix that showed perfect unknown-detection by
    construction regardless of what the model actually predicted (caught by
    inspecting the first real confusion-matrix figure: the UNKNOWN row/column
    were suspiciously, impossibly clean)."""
    from collections import Counter
    hash_ids = npz["hash_ids"]
    y_true, y_pred = npz["y_true_known"], npz["y_pred_known"]
    is_unknown = npz["is_unknown"] if "is_unknown" in npz.files else np.zeros(len(y_true), dtype=bool)
    known_classes = list(npz["known_classes"])
    n_known = len(known_classes)
    labels = known_classes + ["UNKNOWN"]

    if "score_ensemble" in npz.files and "threshold" in npz.files:
        threshold = float(npz["threshold"][0])
        pred_is_unknown = npz["score_ensemble"] > threshold
    else:
        pred_is_unknown = np.zeros(len(y_true), dtype=bool)

    df = pd.DataFrame({"hash": hash_ids, "true": np.where(is_unknown, n_known, y_true),
                        "pred": np.where(pred_is_unknown, n_known, y_pred)})
    true_h = df.groupby("hash")["true"].agg(lambda s: Counter(s).most_common(1)[0][0])
    pred_h = df.groupby("hash")["pred"].agg(lambda s: Counter(s).most_common(1)[0][0])

    from sklearn.metrics import confusion_matrix
    cm = confusion_matrix(true_h, pred_h, labels=list(range(n_known + 1)))
    return cm, labels


def _plot_confusion(ax, cm, labels, title):
    row_sums = cm.sum(axis=1, keepdims=True)
    cm_norm = np.divide(cm, row_sums, out=np.zeros_like(cm, dtype=float), where=row_sums > 0)
    im = ax.imshow(cm_norm, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(labels))); ax.set_xticklabels(labels, rotation=45, ha="right")
    ax.set_yticks(range(len(labels))); ax.set_yticklabels(labels)
    ax.set_xlabel("Predicted"); ax.set_ylabel("True")
    ax.set_title(title)
    for i in range(len(labels)):
        for j in range(len(labels)):
            if cm[i, j] > 0:
                ax.text(j, i, str(cm[i, j]), ha="center", va="center",
                        color="white" if cm_norm[i, j] > 0.5 else "black", fontsize=12)
    return im


_CONFUSION_SPECS_PAPER = [
    ("CAOS-IDS, x86 (E3)", "E3_unseen_x86", None, "caos"),
    ("XGBoost, x86 (E3 baseline)", "E3_unseen_x86__xgboost", None, "xgboost"),
    ("CAOS-IDS, ARM DarkNexus-out (E5b)", "E5b_unseen_arch_family", "DarkNexus", "caos"),
]

_CONFUSION_SPECS_REPORT = [
    ("CAOS-IDS, x86 (E3)", "E3_unseen_x86", None, "caos"),
    ("CAOS-IDS, MIPS (E4)", "E4_unseen_mips", None, "caos"),
    ("CAOS-IDS, MIPSEL DarkNexus-out (E5a)", "E5a_lofo", "DarkNexus", "caos"),
    ("CAOS-IDS, MIPSEL Gafgyt-out (E5a)", "E5a_lofo", "Gafgyt", "caos"),
    ("CAOS-IDS, ARM Tsunami-out (E5b)", "E5b_unseen_arch_family", "Tsunami", "caos"),
    ("CAOS-IDS, ARM DarkNexus-out (E5b)", "E5b_unseen_arch_family", "DarkNexus", "caos"),
]


def _fig_confusion_impl(results_dir: Path, out_dir: Path, specs: list, out_name: str, ncols: int = 3):
    """Shared implementation: hash-level confusion matrices, summed over all
    5 seeds, for a given list of (title, exp_id, held_out, model) panels."""
    plt = _plt()
    panels = []
    seeds = [42, 43, 44, 45, 46]

    for title, exp_id, held_out, model in specs:
        cm_total, labels = None, None
        for s in seeds:
            unit_key = _prediction_unit_key(model, s, held_out)
            npz = _load_predictions(results_dir, exp_id, unit_key)
            if npz is None:
                continue
            cm, labels = _confusion_from_predictions(npz)
            cm_total = cm if cm_total is None else cm_total + cm
        if cm_total is not None:
            panels.append((title, cm_total, labels))

    if not panels:
        log.warning(f"Skipping {out_name} — no prediction .npz files found yet")
        return

    nrows = (len(panels) + ncols - 1) // ncols
    ncols_eff = min(ncols, len(panels))
    plt.rcParams["font.size"] = 14  # paper readability (reviewer request); restored after saving
    fig, axes = plt.subplots(nrows, ncols_eff, figsize=(5.5 * ncols_eff, 5 * nrows), squeeze=False)
    axes_flat = axes.flatten()
    for ax, (title, cm, labels) in zip(axes_flat, panels):
        _plot_confusion(ax, cm, labels, title)
    for ax in axes_flat[len(panels):]:
        ax.axis("off")
    fig.suptitle("Hash-level confusion matrices (summed over five seeds, row-normalised colour)")
    fig.tight_layout()
    _save(fig, out_dir, out_name)
    plt.rcParams["font.size"] = 11


def fig_confusion(results_dir: Path, out_dir: Path):
    """Curated 3-panel version for the paper: CAOS-IDS vs its strongest
    closed-set baseline on E3, plus CAOS-IDS's best-powered open-set fold."""
    _fig_confusion_impl(results_dir, out_dir, _CONFUSION_SPECS_PAPER, "fig_confusion", ncols=3)


def fig_confusion_extended(results_dir: Path, out_dir: Path):
    """Fuller 6-panel version for the report: CAOS-IDS across every
    closed-set cross-arch condition and every open-set fold with n>=20."""
    _fig_confusion_impl(results_dir, out_dir, _CONFUSION_SPECS_REPORT, "fig_confusion_extended", ncols=3)


# ──────────────────────────────────────────────────────────
# fig_open_set_curves — ROC and PR curves for well-powered open-set folds
# (Dr. Hoor Fatima's review: "open-set ROC/PR curves")
# ──────────────────────────────────────────────────────────

def fig_open_set_curves(results_dir: Path, out_dir: Path):
    """ROC + PR, one column per fold with >=20 unknown hashes (E5a DarkNexus
    39, E5a Gafgyt 21, E5b DarkNexus 88 — Generic (4) and Tsunami (3) are too
    small for a stable curve and are excluded here, reported only as a table
    row with n flagged)."""
    from sklearn.metrics import roc_curve, precision_recall_curve

    plt = _plt()
    folds = [("E5a_lofo", "DarkNexus", "same-arch\nDarkNexus (n=39)"),
             ("E5a_lofo", "Gafgyt", "same-arch\nGafgyt (n=21)"),
             ("E5b_unseen_arch_family", "DarkNexus", "cross-arch→ARM\nDarkNexus (n=88)")]
    model_names = ["caos", "rf", "xgboost", "lgbm", "mlp_baseline"]
    model_labels = {"caos": "CAOS-IDS", "rf": "RF", "xgboost": "XGBoost",
                     "lgbm": "LightGBM", "mlp_baseline": "Plain MLP"}
    palette = {"caos": "#4C72B0", "rf": "#8172B2", "xgboost": "#CCB974",
               "lgbm": "#64B5CD", "mlp_baseline": "#DD8452"}
    seeds = [42, 43, 44, 45, 46]

    fold_curves = {}
    for exp_id, held_out, fold_label in folds:
        for model in model_names:
            source_exp_id = exp_id if model == "caos" else f"{exp_id}__{model}"
            all_scores, all_labels = [], []
            for s in seeds:
                unit_key = _prediction_unit_key(model, s, held_out)
                npz = _load_predictions(results_dir, source_exp_id, unit_key)
                if npz is None:
                    continue
                all_scores.append(npz["score_ensemble"])
                all_labels.append(npz["is_unknown"])
            if all_scores:
                fold_curves.setdefault(fold_label, {})[model] = (
                    np.concatenate(all_scores), np.concatenate(all_labels))

    if not fold_curves:
        log.warning("Skipping fig_open_set_curves — no prediction .npz files found yet")
        return

    fold_labels = [f[2] for f in folds if f[2] in fold_curves]
    plt.rcParams["font.size"] = 14  # paper readability (reviewer request); restored after saving
    fig, axes = plt.subplots(2, len(fold_labels), figsize=(5.5 * len(fold_labels), 9), squeeze=False)
    for col, fold_label in enumerate(fold_labels):
        for model, (score, is_unknown) in fold_curves[fold_label].items():
            if len(set(is_unknown.tolist())) < 2:
                continue
            fpr, tpr, _ = roc_curve(is_unknown, score)
            axes[0, col].plot(fpr, tpr, label=model_labels.get(model, model),
                               color=palette.get(model))
            prec, rec, _ = precision_recall_curve(is_unknown, score)
            axes[1, col].plot(rec, prec, label=model_labels.get(model, model),
                               color=palette.get(model))
        axes[0, col].plot([0, 1], [0, 1], color="gray", linestyle=":", linewidth=1)
        axes[0, col].set_title(fold_label)
        axes[0, col].set_xlabel("FPR"); axes[0, col].set_ylabel("TPR")
        axes[1, col].set_xlabel("Recall"); axes[1, col].set_ylabel("Precision")
        axes[0, col].set_xlim(0, 1); axes[0, col].set_ylim(0, 1.02)
        axes[1, col].set_xlim(0, 1); axes[1, col].set_ylim(0, 1.02)
    axes[0, 0].legend(fontsize=12)
    fig.suptitle("Open-set ROC (top) and PR (bottom) curves — flow-level, all seeds pooled")
    fig.tight_layout()
    _save(fig, out_dir, "fig_open_set_curves")
    plt.rcParams["font.size"] = 11


def fig_dose_response(results_dir: Path, out_dir: Path):
    """Hash-level macro-F1 against the number of leakage-ranked features removed
    (dose_response.py): XGBoost and MLP, E3 and E4, with a random-removal control."""
    base = results_dir / "dose_response"
    files = {"XGBoost": base / "dose_response.csv", "MLP": base / "dose_response_mlp.csv"}
    if not all(p.exists() for p in files.values()):
        log.warning("Skipping fig_dose_response — run dose_response.py (xgb and mlp) first")
        return
    p = _plt()
    protocols = ["E3 (MIPSEL+MIPS to x86)", "E4 (MIPSEL+x86 to MIPS)"]
    styles = {"ranked": ("#1b6ca8", "-", "o", "Leakage-ranked removal"),
              "random": ("#8c8c8c", "--", "s", "Random removal (control)"),
              "ranked+arch-zscore": ("#c0561f", "-", "^", "Ranked removal + per-architecture z-score")}
    fig, axes = p.subplots(2, 2, figsize=(10, 7), sharex=True)
    for j, (model, path) in enumerate(files.items()):
        d = pd.read_csv(path)
        d = d[d.variant.isin(styles)]
        for i, proto in enumerate(protocols):
            ax = axes[i, j]
            for var, (col, ls, mk, lab) in styles.items():
                s = d[(d.protocol == proto) & (d.variant == var)]
                g = s.groupby("k").macro_f1.agg(["mean", "std"]).reset_index()
                ax.errorbar(g.k, g["mean"], yerr=g["std"].fillna(0), color=col, ls=ls, marker=mk,
                            ms=4, lw=1.4, capsize=2, label=lab)
            ax.axvline(44, color="k", lw=0.8, ls=":")
            ax.set_title(f"{model}: {proto}", fontsize=10)
            ax.set_ylabel("Hash-level macro-F1")
            ax.set_ylim(0, 0.8)
            ax.grid(alpha=0.25)
    for ax in axes[1]:
        ax.set_xlabel("Features removed (k)")
    axes[0, 0].legend(fontsize=8, loc="lower right")
    fig.suptitle("Architecture-leakage dose-response (dotted line: the 44 features excluded)",
                 fontsize=11)
    fig.tight_layout()
    _save(fig, out_dir, "fig_dose_response")


def fig_dose_response_real(results_dir: Path, out_dir: Path):
    """Hash-level macro-F1 of the full CAOS-IDS on unseen x86 (E3) and unseen MIPS (E4) against the
    number of features removed: leakage-ranked vs random removal (summary.csv of compute_unit)."""
    path = results_dir / "dose_response_real" / "summary.csv"
    if not path.exists():
        log.warning("Skipping fig_dose_response_real - run the dose_real_E3 compute job first")
        return
    d = pd.read_csv(path)
    if "protocol" not in d:
        d["protocol"] = "E3"
    titles = {"E3": "MIPSEL+MIPS to x86 (E3)", "E4": "MIPSEL+x86 to MIPS (E4)"}
    protos = [q for q in ("E3", "E4") if (d.protocol == q).any()]
    p = _plt()
    fig, axes = p.subplots(1, len(protos), figsize=(10, 3.2) if len(protos) > 1 else (6.5, 3.2),
                           sharey=True, squeeze=False)
    styles = {"k": ("#1b6ca8", "-", "o", "Leakage-ranked removal"),
              "rand": ("#8c8c8c", "--", "s", "Random removal (control)")}
    for ax, proto in zip(axes[0], protos):
        dp = d[d.protocol == proto]
        for kind, (col, ls, mk, lab) in styles.items():
            s = dp[dp.kind == kind]
            if kind == "rand":  # random control has no k=0 point; it shares the unfiltered start
                s = pd.concat([dp[(dp.kind == "k") & (dp.k == 0)].assign(kind="rand"), s])
            if s.empty:
                continue
            g = s.groupby("k").macro_f1.agg(["mean", "std"]).reset_index()
            ax.errorbar(g.k, g["mean"], yerr=g["std"].fillna(0), color=col, ls=ls, marker=mk, ms=5,
                        lw=1.4, capsize=3, label=lab)
            ax.scatter(s.k, s.macro_f1, color=col, s=9, alpha=0.35, zorder=1)
        ax.axvline(44, color="k", lw=0.8, ls=":")
        ax.set_xlabel("Features removed (k)")
        ax.set_title(titles[proto], fontsize=10)
        ax.set_ylim(0, 0.7)
        ax.grid(alpha=0.25)
    axes[0][0].set_ylabel("Hash-level macro-F1")
    axes[0][-1].legend(fontsize=8, loc="upper right")
    fig.suptitle("Full CAOS-IDS, five seeds (dotted line: the 44 features excluded)", fontsize=10)
    fig.tight_layout()
    _save(fig, out_dir, "fig_dose_response_real")


def fig_pseudoreplication(results_dir: Path, out_dir: Path):
    """Hash-level AUROC with 95% cluster-bootstrap interval against flow-level AUROC
    for CAOS-IDS, one point pair per fold (run_cluster_eval.py output)."""
    base = results_dir / "cluster_eval"
    if not (base / "design_effect.csv").exists() or not (base / "open_set_cluster_ci.csv").exists():
        log.warning("Skipping fig_pseudoreplication — run run_cluster_eval.py first")
        return
    de = pd.read_csv(base / "design_effect.csv")
    ci = pd.read_csv(base / "open_set_cluster_ci.csv")
    ci = ci[ci.model == "caos"]
    labels = {("E5a_lofo", "family_DarkNexus"): "same-arch\nDarkNexus",
              ("E5a_lofo", "family_Gafgyt"): "same-arch\nGafgyt",
              ("E5b_unseen_arch_family", "family_DarkNexus"): "to ARM\nDarkNexus"}
    p = _plt()
    fig, ax = p.subplots(figsize=(6.5, 4))
    for i, ((exp, unit), lab) in enumerate(labels.items()):
        c = ci[(ci.exp == exp) & (ci.unit == unit)]
        d = de[(de.exp == exp) & (de.unit == unit)]
        if c.empty or d.empty:
            continue
        h = c.auroc.mean()
        ax.errorbar([i - 0.12], [h], yerr=[[h - c.auroc_lo.mean()], [c.auroc_hi.mean() - h]],
                    fmt="o", color="#1b6ca8", capsize=4, label="Hash level, 95% cluster CI" if i == 0 else None)
        f = d.flow_auroc.mean()
        ax.errorbar([i + 0.12], [f], yerr=[[1.96 * d.se_iid.mean()], [1.96 * d.se_iid.mean()]],
                    fmt="s", color="#c0561f", capsize=4,
                    label="Flow level, 95% interval assuming independent flows" if i == 0 else None)
    ax.axhline(0.5, color="k", lw=0.8, ls=":")
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(list(labels.values()))
    ax.set_ylabel("Open-set AUROC (CAOS-IDS)")
    ax.set_ylim(0.2, 1.15)
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8, loc="upper left")
    ax.set_title("Flow-level intervals are too narrow and the flow-level estimate\n"
                 "can fall on either side of the hash-level value", fontsize=10)
    fig.tight_layout()
    _save(fig, out_dir, "fig_pseudoreplication")


ALL_FIGURES = [fig_e1_baseline, fig_cross_arch, fig_open_set, fig_ablation,
               fig_e6b_cross_arch_ablation, fig_efficiency, fig_leakage,
               fig_arch_wise, fig_confusion, fig_confusion_extended, fig_open_set_curves,
               fig_dose_response, fig_dose_response_real, fig_pseudoreplication]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--results-dir", default="results/caos")
    ap.add_argument("--out-dir", default="results/caos/figures")
    args = ap.parse_args()

    results_dir, out_dir = Path(args.results_dir), Path(args.out_dir)
    for fn in ALL_FIGURES:
        try:
            fn(results_dir, out_dir)
        except Exception as e:
            log.error(f"{fn.__name__} failed: {e}")


if __name__ == "__main__":
    main()
