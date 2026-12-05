"""
tables.py — LaTeX table fragments for the report/paper, generated from
results/caos/*.json (same pattern as the existing, reused-as-a-model
src/generate_paper_tables.py — read JSON, emit .tex, never hand-transcribe
a number into a document).

Usage:
    python src/caos/tables.py --out-dir results/caos/tables

Each function writes one self-contained .tex fragment (a `table` environment
with `tabular` inside, using booktabs) meant to be input directly via LaTeX's
\\input{} command.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # src/
from utils import get_logger

log = get_logger("tables")


def _load(results_dir: Path, name: str):
    path = results_dir / f"{name}.json"
    if not path.exists():
        log.warning(f"Skipping tables needing {name}.json — not found")
        return None
    return json.loads(path.read_text())


def _write(out_dir: Path, name: str, tex: str):
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / f"{name}.tex").write_text(tex, encoding="utf-8")
    log.info(f"Wrote {name}.tex")


def _esc(s: str) -> str:
    return str(s).replace("_", "\\_")


# ──────────────────────────────────────────────────────────
# Census summary (Table 1)
# ──────────────────────────────────────────────────────────

def table_census_summary(results_dir: Path, out_dir: Path):
    path = results_dir / "census_summary.csv"
    if not path.exists():
        log.warning("Skipping table_census_summary — census_summary.csv not found")
        return
    df = pd.read_csv(path)
    rows = "\n".join(
        f"{_esc(r.family)} & {int(r.total_fusible_hashes_all_archs)} \\\\"
        for r in df.itertuples()
    )
    tex = r"""\begin{table}[!htb]
\centering
\caption{Total fusible experiment hashes per malware family, summed across all four architectures (MIPSEL, MIPS, x86, ARM). Outside Benign and Mirai, every family has fewer than 220 hashes of total evidence.}
\label{tab:census}
\begin{tabular}{lr}
\toprule
\textbf{Family} & \textbf{Total fusible hashes} \\
\midrule
""" + rows + r"""
\bottomrule
\end{tabular}
\end{table}
"""
    _write(out_dir, "census_summary", tex)


# ──────────────────────────────────────────────────────────
# E1 baseline
# ──────────────────────────────────────────────────────────

def table_e1_baseline(results_dir: Path, out_dir: Path):
    data = _load(results_dir, "E1_baseline")
    if not data:
        return
    rows = []
    for model in sorted(set(r["model"] for r in data)):
        runs = [r for r in data if r["model"] == model]
        flow_f1 = np.mean([r["closed_set"]["flow_level"]["macro_f1"] for r in runs])
        hash_f1 = np.mean([r["closed_set"]["hash_level"]["macro_f1"] for r in runs])
        hash_f1_std = np.std([r["closed_set"]["hash_level"]["macro_f1"] for r in runs])
        n_seeds = len(runs)
        rows.append(f"{_esc(model)} & {flow_f1:.3f} & {hash_f1:.3f} \\textpm{{}} {hash_f1_std:.3f} & {n_seeds} \\\\")
    tex = r"""\begin{table*}[!t]
\centering
\caption{E1: classical baseline (Random Forest, XGBoost, LightGBM) on the canonical 377-feature schema, same-architecture MIPSEL, hash-group split, no SMOTE.}
\label{tab:e1}
\begin{tabular}{lccc}
\toprule
\textbf{Model} & \textbf{Flow-level Macro-F1} & \textbf{Hash-level Macro-F1} & \textbf{Seeds} \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}
\end{table*}
"""
    _write(out_dir, "e1_baseline", tex)

    # Per-class breakdown (hash-level, first seed, with support)
    r0 = data[0]
    rows = []
    for cls, m in r0["closed_set"]["hash_level"]["per_class"].items():
        rows.append(f"{_esc(cls)} & {m['f1']:.3f} & {m['precision']:.3f} & {m['recall']:.3f} & {m['n_support']} \\\\")
    tex2 = r"""\begin{table*}[!t]
\centering
\caption{E1 (""" + _esc(r0["model"]) + r""", seed """ + str(r0["seed"]) + r"""): per-class hash-level results, with supporting hash count. Classes with few hashes carry correspondingly wide uncertainty.}
\label{tab:e1-perclass}
\begin{tabular}{lcccc}
\toprule
\textbf{Class} & \textbf{F1} & \textbf{Precision} & \textbf{Recall} & \textbf{n (hashes)} \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}
\end{table*}
"""
    _write(out_dir, "e1_per_class", tex2)


# ──────────────────────────────────────────────────────────
# E2/E3/E4 closed-set cross-arch summary
# ──────────────────────────────────────────────────────────

def table_cross_arch_summary(results_dir: Path, out_dir: Path):
    rows = []
    for exp_id, label in [("E2_contrastive", "MIPSEL$\\to$MIPSEL (same-arch)"),
                           ("E3_unseen_x86", "MIPSEL+MIPS$\\to$x86 (unseen)"),
                           ("E4_unseen_mips", "MIPSEL+x86$\\to$MIPS (unseen)")]:
        data = _load(results_dir, exp_id)
        if not data:
            continue
        f1s = [r["closed_set"]["flow_level"]["macro_f1"] for r in data if "closed_set" in r]
        gaps = [r["diagnostics"].get("val_test_gap_stable_classes") for r in data
                if r.get("diagnostics", {}).get("val_test_gap_stable_classes") is not None]
        if not f1s:
            continue
        mean_f1, std_f1 = np.mean(f1s), np.std(f1s)
        mean_gap = np.mean(gaps) if gaps else float("nan")
        rows.append(f"{label} & {mean_f1:.3f} \\textpm{{}} {std_f1:.3f} & {mean_gap:.3f} & {len(f1s)} \\\\")
    if not rows:
        log.warning("Skipping table_cross_arch_summary — no E2/E3/E4 results")
        return
    tex = r"""\begin{table*}[!t]
\centering
\caption{CAOS-IDS closed-set flow-level Macro-F1 across same-architecture and cross-architecture conditions. The stable-class val/test gap diagnoses checkpoint-selection reliability specifically (see the discussion of engineering findings), not overall accuracy.}
\label{tab:cross-arch}
\begin{tabular}{lccc}
\toprule
\textbf{Condition} & \textbf{Macro-F1} & \textbf{Val/test gap} & \textbf{Seeds} \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}
\end{table*}
"""
    _write(out_dir, "cross_arch_summary", tex)


# ──────────────────────────────────────────────────────────
# E5a/E5b open-set summary
# ──────────────────────────────────────────────────────────

def table_open_set_summary(results_dir: Path, out_dir: Path):
    rows = []
    for exp_id, label in [("E5a_lofo", "same-arch LOFO"), ("E5b_unseen_arch_family", "cross-arch$\\to$ARM")]:
        data = _load(results_dir, exp_id)
        if not data:
            continue
        for family, runs in data.items():
            udrs = [r["open_set"]["unknown_detection_rate"] for r in runs if "open_set" in r]
            aurocs = [r["open_set"]["known_unknown_auroc"] for r in runs if "open_set" in r]
            n_hashes = runs[0]["open_set"]["n_unknown_hashes"] if runs and "open_set" in runs[0] else "?"
            if not udrs:
                continue
            rows.append(f"{_esc(family)} & {label} & {n_hashes} & "
                        f"{np.mean(udrs):.3f} \\textpm{{}} {np.std(udrs):.3f} & "
                        f"{np.mean(aurocs):.3f} \\textpm{{}} {np.std(aurocs):.3f} & {len(udrs)} \\\\")
    if not rows:
        log.warning("Skipping table_open_set_summary — no E5a/E5b results")
        return
    tex = r"""\begin{table*}[!t]
\centering
\caption{Open-set detection results per held-out family. n is the number of held-out (unknown) test hashes, the independent sample size for these estimates. UDR = Unknown Detection Rate; AUROC = known-vs-unknown separability.}
\label{tab:open-set}
\begin{tabular}{llcccc}
\toprule
\textbf{Family} & \textbf{Protocol} & \textbf{n (hashes)} & \textbf{UDR} & \textbf{AUROC} & \textbf{Seeds} \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}
\end{table*}
"""
    _write(out_dir, "open_set_summary", tex)


# ──────────────────────────────────────────────────────────
# E6 / E6b ablation
# ──────────────────────────────────────────────────────────

def _ablation_table(data: dict, caption: str, label: str, out_name: str, out_dir: Path):
    rows = []
    full_mean = None
    variant_stats = {}
    for variant, runs in data.items():
        f1s = [r["closed_set"]["flow_level"]["macro_f1"] for r in runs if "closed_set" in r]
        if not f1s:
            continue
        variant_stats[variant] = (np.mean(f1s), np.std(f1s))
        if variant == "full":
            full_mean = np.mean(f1s)
    if full_mean is None:
        log.warning(f"Skipping {out_name} — no 'full' variant")
        return
    for variant, (mean, std) in sorted(variant_stats.items(), key=lambda kv: kv[1][0], reverse=True):
        delta = mean - full_mean if variant != "full" else 0.0
        delta_str = "--" if variant == "full" else f"{delta:+.3f}".replace("-", r"\textminus{}")
        disp = _VARIANT_LABELS.get(variant, variant.replace("_", " "))
        rows.append(f"{_esc(disp)} &{mean:.3f} \\textpm{{}} {std:.3f} & {delta_str} \\\\")
    tex = r"""\begin{table}[!htb]
\centering
\caption{""" + caption + r"""}
\label{""" + label + r"""}
\begin{tabular}{lcc}
\toprule
\textbf{Variant} & \textbf{Macro-F1} & \textbf{$\Delta$ vs full} \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}
\end{table}
"""
    _write(out_dir, out_name, tex)


def table_e6_ablation(results_dir: Path, out_dir: Path):
    data = _load(results_dir, "E6_ablation")
    if data:
        _ablation_table(data,
            "E6: component ablation, same-architecture MIPSEL.",
            "tab:e6", "e6_ablation", out_dir)


def table_e6b_ablation(results_dir: Path, out_dir: Path):
    data = _load(results_dir, "E6b_cross_arch_ablation")
    if data:
        _ablation_table(data,
            "E6b: component ablation across architectures (training on MIPSEL+MIPS, testing on x86), which E6 cannot measure.",
            "tab:e6b", "e6b_ablation", out_dir)


# ──────────────────────────────────────────────────────────
# E7 efficiency
# ──────────────────────────────────────────────────────────

def table_e7_efficiency(results_dir: Path, out_dir: Path):
    data = _load(results_dir, "E7_efficiency")
    if not data:
        return
    tex = r"""\begin{table}[!htb]
\centering
\caption{CAOS-IDS inference efficiency profile.}
\label{tab:e7}
\begin{tabular}{lr}
\toprule
\textbf{Metric} & \textbf{Value} \\
\midrule
Parameters & """ + f"{data['n_parameters']:,}" + r""" \\
Model size on disk & """ + f"{data['model_size_mb']:.3f}\\,MB" + r""" \\
Inference latency (per sample) & """ + f"{data['inference_latency_ms_per_sample']:.4f}\\,ms" + r""" \\
Peak GPU memory & """ + f"{data.get('peak_gpu_memory_mb', 0):.1f}\\,MB" + r""" \\
\bottomrule
\end{tabular}
\end{table}
"""
    _write(out_dir, "e7_efficiency", tex)


# ──────────────────────────────────────────────────────────
# Protocol table (Dr. Hoor Fatima's review, 2026-09-27): train arch, test
# arch, known/unknown families, hash counts — one row per experiment (or
# per held-out family, for the open-set experiments).
# ──────────────────────────────────────────────────────────

def _load_baseline_json(results_dir: Path, target_exp_id: str, model_name: str):
    path = results_dir / "baselines" / f"{target_exp_id}__{model_name}.json"
    if not path.exists():
        return None
    return json.loads(path.read_text())


def table_protocol(results_dir: Path, out_dir: Path):
    rows = []
    ALL_5 = "All 5"  # Benign, Mirai, DarkNexus, Gafgyt, Generic — spelled out once in the caption

    def _hash_counts(r):
        return (r.get("n_train_hashes", "--"), r.get("n_val_hashes", "--"), r.get("n_test_hashes", "--"))

    specs = [
        ("E1/E2", "MIPSEL", "MIPSEL", ALL_5, "--", "E2_contrastive", None),
        ("E3", "MIPSEL+MIPS", "x86", ALL_5, "--", "E3_unseen_x86", None),
        ("E4", "MIPSEL+x86", "MIPS", ALL_5, "--", "E4_unseen_mips", None),
    ]
    for label, train_archs, test_arch, known, unknown, exp_id, held_out in specs:
        data = _load(results_dir, exp_id)
        if not data:
            continue
        r42 = next((r for r in data if r["seed"] == 42), data[0])
        ntr, nva, nte = _hash_counts(r42)
        rows.append(f"{label} & {train_archs} & {test_arch} & {known} & {unknown} & "
                    f"{ntr} / {nva} / {nte} & -- \\\\")

    for exp_id, label, train_archs, test_arch, known in [
        ("E5a_lofo", "E5a", "MIPSEL", "MIPSEL", "4 of 5 (1 held out)"),
        ("E5b_unseen_arch_family", "E5b", "MIPSEL+MIPS+x86", "ARM", ALL_5),
    ]:
        data = _load(results_dir, exp_id)
        if not data:
            continue
        for family, runs in data.items():
            r42 = next((r for r in runs if r["seed"] == 42), runs[0] if runs else None)
            if r42 is None:
                continue
            ntr, nva, nte = _hash_counts(r42)
            n_unk = r42.get("open_set", {}).get("n_unknown_hashes", "--")
            rows.append(f"{label} & {train_archs} & {test_arch} & {known} & {_esc(family)} & "
                        f"{ntr} / {nva} / {nte} & {n_unk} \\\\")

    if not rows:
        log.warning("Skipping table_protocol — no experiment results found")
        return
    tex = r"""\begin{table*}[!t]
\centering
\footnotesize
\caption{Experiment protocol: training/testing architectures, known and unknown (held-out) families, and hash counts (seed 42; other seeds differ by at most a few hashes due to the random hash-grouped split). ``All 5'' = Benign, Mirai, DarkNexus, Gafgyt, Generic. Train/Val/Test hash counts are the independent sample sizes each closed-set result rests on; the Unknown column is the held-out family's test-only hash count for open-set experiments.}
\label{tab:protocol}
\resizebox{\ifdim\width>\linewidth\linewidth\else\width\fi}{!}{%
\begin{tabular}{llll l cc}
\toprule
\textbf{Exp} & \textbf{Train arch(s)} & \textbf{Test arch} & \textbf{Known} & \textbf{Unknown} & \textbf{Train/Val/Test hashes} & \textbf{Unk.\ hashes} \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}%
}
\end{table*}
"""
    _write(out_dir, "protocol", tex)


# ──────────────────────────────────────────────────────────
# Closed-set model comparison (RF / XGBoost / LightGBM / plain MLP / CAOS-IDS)
# across architecture conditions.
# ──────────────────────────────────────────────────────────

def table_closed_set_comparison(results_dir: Path, out_dir: Path):
    model_labels = {"rf": "RF", "xgboost": "XGBoost", "lgbm": "LightGBM",
                     "mlp_baseline": "Plain MLP", "caos": "CAOS-IDS"}

    def _f1_mean_std(runs):
        f1s = [r["closed_set"]["hash_level"]["macro_f1"] for r in runs if "closed_set" in r]
        return (np.mean(f1s), np.std(f1s), len(f1s)) if f1s else None

    conditions = []  # (label, {model: (mean, std, n)})

    e2 = _load(results_dir, "E2_contrastive") or []
    e1 = _load(results_dir, "E1_baseline") or []
    stats = {}
    if s := _f1_mean_std(e2):
        stats["caos"] = s
    for m in ("rf", "xgboost", "lgbm"):
        if s := _f1_mean_std([r for r in e1 if r["model"] == m]):
            stats[m] = s
    if stats:
        conditions.append(("MIPSEL (same-arch)", stats))

    for label, exp_id in [("x86 (unseen)", "E3_unseen_x86"), ("MIPS (unseen)", "E4_unseen_mips")]:
        stats = {}
        if s := _f1_mean_std(_load(results_dir, exp_id) or []):
            stats["caos"] = s
        for m in ("rf", "xgboost", "lgbm", "mlp_baseline"):
            if s := _f1_mean_std(_load_baseline_json(results_dir, exp_id, m) or []):
                stats[m] = s
        if stats:
            conditions.append((label, stats))

    exp_id, held_out = "E5b_unseen_arch_family", "DarkNexus"
    e5b = _load(results_dir, exp_id) or {}
    stats = {}
    if s := _f1_mean_std(e5b.get(held_out, [])):
        stats["caos"] = s
    for m in ("rf", "xgboost", "lgbm", "mlp_baseline"):
        baseline = _load_baseline_json(results_dir, exp_id, m) or {}
        if s := _f1_mean_std(baseline.get(held_out, [])):
            stats[m] = s
    if stats:
        conditions.append(("ARM (unseen, DarkNexus-out)", stats))

    if not conditions:
        log.warning("Skipping table_closed_set_comparison — no results found")
        return

    model_order = ["rf", "xgboost", "lgbm", "mlp_baseline", "caos"]
    header = " & ".join([r"\textbf{Condition}"] + [f"\\textbf{{{model_labels[m]}}}" for m in model_order]) + r" \\"
    rows = []
    for label, stats in conditions:
        best_model = max(stats, key=lambda m: stats[m][0]) if stats else None
        cells = [label]
        for m in model_order:
            if m not in stats:
                cells.append("--")
                continue
            mean, std, n = stats[m]
            cell = f"{mean:.3f} \\textpm{{}} {std:.3f}"
            if m == best_model:
                cell = r"\textbf{" + cell + "}"
            cells.append(cell)
        rows.append(" & ".join(cells) + r" \\")

    tex = r"""\begin{table*}[!t]
\centering
\caption{Closed-set hash-level macro-F1 (mean \textpm{} standard deviation over five seeds), all models, on identical protocols. Best model per row in bold.}
\label{tab:closed-set-comparison}
\resizebox{\ifdim\width>\linewidth\linewidth\else\width\fi}{!}{%
\begin{tabular}{l""" + "c" * len(model_order) + r"""}
\toprule
""" + header + r"""
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}%
}
\end{table*}
"""
    _write(out_dir, "closed_set_comparison", tex)


# ──────────────────────────────────────────────────────────
# Open-set model comparison: AUROC, AUPR, FPR@95, OSCR, UDR, Known-F1, n
# ──────────────────────────────────────────────────────────

_VARIANT_LABELS = {
    "full": "full",
    "no_supcon": "no SupCon",
    "no_grl": "no GRL",
    "no_class_weighting": "no class weighting",
    "sar_only": "SAR only",
    "pcap_only": "PCAP only",
}

_OPEN_SET_FOLDS = [
    ("E5a_lofo", "DarkNexus", "same-arch DarkNexus"),
    ("E5a_lofo", "Gafgyt", "same-arch Gafgyt"),
    ("E5a_lofo", "Generic", r"same-arch Generic (n\textless{}50)"),
    ("E5b_unseen_arch_family", "Tsunami", r"$\to$ARM Tsunami (n\textless{}50)"),
    ("E5b_unseen_arch_family", "DarkNexus", r"$\to$ARM DarkNexus"),
]


def _open_set_comparison_impl(results_dir: Path, out_dir: Path, level: str,
                               out_name: str, label: str, level_desc: str):
    """Shared implementation for the hash-level (paper + report) and
    flow-level (report appendix) open-set comparison tables — same folds,
    same models, same metrics, differing only in which level of
    open_set_metrics()'s output (metrics.py) is read."""
    model_labels = {"caos": "CAOS-IDS", "rf": "RF", "xgboost": "XGBoost",
                     "lgbm": "LightGBM", "mlp_baseline": "Plain MLP"}

    def _os_block(r):
        return r["open_set"][level] if level else r["open_set"]

    def _row_for(runs, known_f1_source=None):
        if not runs:
            return None
        os_runs = [_os_block(r) for r in runs if "open_set" in r]
        if not os_runs:
            return None
        n = runs[0]["open_set"]["n_unknown_hashes"]
        closed_runs = known_f1_source if known_f1_source is not None else runs
        closed_level = level or "flow_level"
        known_f1s = [r["closed_set"][closed_level]["macro_f1"] for r in closed_runs if "closed_set" in r]
        return {
            "auroc": (np.mean([o["known_unknown_auroc"] for o in os_runs]),
                      np.std([o["known_unknown_auroc"] for o in os_runs])),
            "aupr": (np.mean([o["aupr_unknown"] for o in os_runs]),
                     np.std([o["aupr_unknown"] for o in os_runs])),
            "fpr95": (np.mean([o["fpr_at_95_tpr"] for o in os_runs]),
                      np.std([o["fpr_at_95_tpr"] for o in os_runs])),
            "oscr": (np.mean([o["oscr"] for o in os_runs]), np.std([o["oscr"] for o in os_runs])),
            "udr": (np.mean([o["unknown_detection_rate"] for o in os_runs]),
                    np.std([o["unknown_detection_rate"] for o in os_runs])),
            "known_f1": (np.mean(known_f1s), np.std(known_f1s)) if known_f1s else (float("nan"), float("nan")),
            "n": n,
        }

    all_rows = []
    for exp_id, family, fold_label in _OPEN_SET_FOLDS:
        data = _load(results_dir, exp_id) or {}
        caos_runs = data.get(family, [])
        row = _row_for(caos_runs)
        if row:
            all_rows.append((fold_label, "caos", row))
        for m in ("rf", "xgboost", "lgbm", "mlp_baseline"):
            baseline_data = _load_baseline_json(results_dir, exp_id, m) or {}
            m_runs = baseline_data.get(family, [])
            row = _row_for(m_runs)
            if row:
                all_rows.append((fold_label, m, row))

    if not all_rows:
        log.warning(f"Skipping {out_name} — no open-set results found")
        return

    rows_tex = []
    prev_fold = None
    for fold_label, model, row in all_rows:
        shown_fold = fold_label if fold_label != prev_fold else ""
        if prev_fold is not None and fold_label != prev_fold:
            rows_tex.append(r"\midrule")
        prev_fold = fold_label
        rows_tex.append(
            f"{shown_fold} & {model_labels.get(model, model)} & {row['n']} & "
            f"{row['auroc'][0]:.2f}\\textpm{{}}{row['auroc'][1]:.2f} & "
            f"{row['aupr'][0]:.2f}\\textpm{{}}{row['aupr'][1]:.2f} & "
            f"{row['fpr95'][0]:.2f}\\textpm{{}}{row['fpr95'][1]:.2f} & "
            f"{row['oscr'][0]:.2f}\\textpm{{}}{row['oscr'][1]:.2f} & "
            f"{row['udr'][0]:.2f}\\textpm{{}}{row['udr'][1]:.2f} & "
            f"{row['known_f1'][0]:.2f}\\textpm{{}}{row['known_f1'][1]:.2f} \\\\")

    tex = r"""\begin{table*}[!t]
\centering
\footnotesize
\setlength{\tabcolsep}{4pt}
\caption{Open-set detection, """ + level_desc + r""", mean \textpm{} standard deviation over five seeds. n is the held-out family's independent test-hash count (Generic and Tsunami have n\textless{}50, so the intervals for these families are wide). AUROC/AUPR/FPR@95\%TPR/OSCR are threshold-curve statistics from the test distribution itself; UDR is the deployed operating point (threshold calibrated on known-only validation data); Known-F1 is closed-set macro-F1 on the known classes in the same test split, at the same level.}
\label{""" + label + r"""}
\resizebox{\ifdim\width>\linewidth\linewidth\else\width\fi}{!}{%
\begin{tabular}{llccccccc}
\toprule
\textbf{Fold} & \textbf{Model} & \textbf{n} & \textbf{AUROC} & \textbf{AUPR} & \textbf{FPR@95} & \textbf{OSCR} & \textbf{UDR} & \textbf{Known-F1} \\
\midrule
""" + "\n".join(rows_tex) + r"""
\bottomrule
\end{tabular}%
}
\end{table*}
"""
    _write(out_dir, out_name, tex)


def table_open_set_comparison(results_dir: Path, out_dir: Path):
    _open_set_comparison_impl(results_dir, out_dir, "hash_level", "open_set_comparison",
                               "tab:open-set-comparison", "hash level")


def table_open_set_comparison_flow(results_dir: Path, out_dir: Path):
    """Flow-level twin of table_open_set_comparison, for the report's
    appendix — lets a reader see directly how much flow-level evaluation
    overstates the hash-level numbers (Section 'Flow-Level Metrics
    Overstate...' in the results chapter)."""
    _open_set_comparison_impl(results_dir, out_dir, None, "open_set_comparison_flow",
                               "tab:open-set-comparison-flow", "flow level")


# ──────────────────────────────────────────────────────────
# Cluster-aware evaluation tables (cluster_eval.py / run_cluster_eval.py)
# ──────────────────────────────────────────────────────────

_FOLD_LABELS = {
    ("E5a_lofo", "family_DarkNexus"): "same-arch DarkNexus",
    ("E5a_lofo", "family_Gafgyt"): "same-arch Gafgyt",
    ("E5b_unseen_arch_family", "family_DarkNexus"): "\\textrightarrow{}ARM DarkNexus",
}
_MODEL_ORDER = [("caos", "CAOS-IDS"), ("mlp", "Plain MLP"), ("rf", "RF"),
                ("xgboost", "XGBoost"), ("lgbm", "LightGBM")]


def _pm(series, nd=2):
    # Text-mode minus: a bare hyphen is not a minus sign in typeset tables.
    m = f"{series.mean():.{nd}f}".replace("-", r"\textminus{}")
    return f"{m}\\textpm{{}}{series.std(ddof=1):.{nd}f}"


def _cluster_csv(results_dir: Path, name: str):
    path = results_dir / "cluster_eval" / name
    if not path.exists():
        log.warning(f"Skipping table needing {name} — run run_cluster_eval.py first")
        return None
    return pd.read_csv(path)


def table_cluster_ci(results_dir: Path, out_dir: Path):
    ci = _cluster_csv(results_dir, "open_set_cluster_ci.csv")
    dl = _cluster_csv(results_dir, "paired_deltas.csv")
    if ci is None or dl is None:
        return
    dl = dl[dl.metric == "auroc"]
    rows = []
    for (exp, unit), label in _FOLD_LABELS.items():
        fold = ci[(ci.exp == exp) & (ci.unit == unit)]
        if fold.empty:
            continue
        first = True
        for key, name in _MODEL_ORDER:
            m = fold[fold.model == key]
            if m.empty:
                continue
            n = int(m.n_hashes.iloc[0])
            nu = int(m.n_unknown_hashes.iloc[0])
            if key == "caos":
                paired = "---"
            else:
                d = dl[(dl.exp == exp) & (dl.unit == unit) & (dl.baseline == key)]
                if d.empty:
                    paired = "---"
                else:
                    paired = (f"{d.delta.mean():+.2f} ".replace("-", r"\textminus{}") +
                              f"({int(d.excludes_zero.sum())}/{len(d)})")
            rows.append(
                f"{label if first else ''} & {name} & {n if first else ''} & {nu if first else ''} & "
                f"{_pm(m.auroc)} & [{m.auroc_lo.mean():.2f}, {m.auroc_hi.mean():.2f}] & "
                f"{paired} \\\\")
            first = False
        rows.append("\\midrule")
    rows = rows[:-1]
    body = "\n".join(rows)
    tex = (
        "\\begin{table}[!htb]\n\\centering\n\\footnotesize\n\\setlength{\\tabcolsep}{3pt}\n"
        "\\caption{Hash-level open-set AUROC with 95\\% hash-cluster bootstrap "
        "intervals (1000 replicates, hashes resampled within the known and unknown strata, "
        "mean over five seeds). The final column gives the mean paired AUROC difference "
        "(CAOS-IDS minus the row model) and, in parentheses, the number of seeds whose paired "
        "interval excludes zero. Folds with fewer than 20 unknown hashes are omitted.}\n"
        "\\label{tab:cluster-ci}\n"
        "\\resizebox{\\ifdim\\width>\\linewidth\\linewidth\\else\\width\\fi}{!}{%\n"
        "\\begin{tabular}{llrrccc}\n\\toprule\n"
        "\\textbf{Fold} & \\textbf{Model} & \\textbf{n} & \\textbf{n\\textsubscript{unk}} & "
        "\\textbf{AUROC} & \\textbf{95\\% CI} & "
        "$\\Delta$\\textbf{AUROC} \\\\\n\\midrule\n"
        f"{body}\n\\bottomrule\n\\end{{tabular}}}}\n\\end{{table}}\n")
    _write(out_dir, "cluster_ci", tex)


def table_design_effect(results_dir: Path, out_dir: Path):
    de = _cluster_csv(results_dir, "design_effect.csv")
    if de is None:
        return
    labels = dict(_FOLD_LABELS)
    labels[("E5a_lofo", "family_Generic")] = "same-arch Generic"
    labels[("E5b_unseen_arch_family", "family_Tsunami")] = "\\textrightarrow{}ARM Tsunami"
    rows = []
    for (exp, unit), label in labels.items():
        d = de[(de.exp == exp) & (de.unit == unit)]
        if d.empty:
            continue
        rows.append(
            f"{label} & {d.n_hashes.mean():.0f} & {d.hash_auroc.mean():.2f} & "
            f"{d.flow_auroc.mean():.2f} & {d.se_iid.mean():.3f} & {d.se_cluster.mean():.3f} & "
            f"{d.design_effect.mean():.0f} & {d.ess.mean():.0f} \\\\")
    tex = (
        "\\begin{table}[!htb]\n\\centering\n\\footnotesize\n\\setlength{\\tabcolsep}{4pt}\n"
        "\\caption{Pseudo-replication in flow-level open-set evaluation for CAOS-IDS "
        "(mean over five seeds). SE\\textsubscript{iid} is the bootstrap standard error of the "
        "flow-level AUROC when flows are resampled independently; SE\\textsubscript{cluster} "
        "resamples whole hashes. The design effect is the variance ratio, and the effective "
        "sample size is the number of flows divided by it. Flows were uniformly subsampled to "
        "60{,}000 per run, which lowers the design effect relative to the full data.}\n"
        "\\label{tab:design-effect}\n"
        "\\resizebox{\\ifdim\\width>\\linewidth\\linewidth\\else\\width\\fi}{!}{%\n"
        "\\begin{tabular}{lrcccccc}\n\\toprule\n"
        "\\textbf{Fold} & \\textbf{Hashes} & \\textbf{AUROC\\textsubscript{hash}} & "
        "\\textbf{AUROC\\textsubscript{flow}} & \\textbf{SE\\textsubscript{iid}} & "
        "\\textbf{SE\\textsubscript{cluster}} & \\textbf{Design effect} & \\textbf{ESS} \\\\\n"
        "\\midrule\n" + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}}\n\\end{table}\n")
    _write(out_dir, "design_effect", tex)


_RULE_LABELS = [("val_known_only (deployed)", "Deployed (known-only validation)"),
                ("target_quantile_95", "Target quantile (5\\% alarm budget)"),
                ("target_otsu", "Target Otsu"),
                ("target_median_mad", "Target median/MAD")]
_CAL_FOLDS = [("E3_unseen_x86", "all", "\\textrightarrow{}x86 (closed set)"),
              ("E4_unseen_mips", "all", "\\textrightarrow{}MIPS (closed set)"),
              ("E5a_lofo", "family_DarkNexus", "same-arch DarkNexus"),
              ("E5a_lofo", "family_Gafgyt", "same-arch Gafgyt"),
              ("E5b_unseen_arch_family", "family_DarkNexus", "\\textrightarrow{}ARM DarkNexus")]


def table_calibration_rules(results_dir: Path, out_dir: Path):
    cal = _cluster_csv(results_dir, "calibration_rules.csv")
    if cal is None:
        return
    cal = cal[cal.model == "caos"]
    rows = []
    for exp, unit, label in _CAL_FOLDS:
        first = True
        for rule, rname in _RULE_LABELS:
            r = cal[(cal.exp == exp) & (cal.unit == unit) & (cal.rule == rule)]
            if r.empty:
                continue
            udr = "---" if r.udr.isna().all() else _pm(r.udr)
            inf = "---" if r.informedness.isna().all() else _pm(r.informedness)
            rows.append(f"{label if first else ''} & {rname} & {_pm(r.known_reject_rate)} & "
                        f"{udr} & {inf} \\\\")
            first = False
        rows.append("\\midrule")
    rows = rows[:-1]
    tex = (
        "\\begin{table}[!htb]\n\\centering\n\\footnotesize\n\\setlength{\\tabcolsep}{4pt}\n"
        "\\caption{Label-free threshold calibration for the CAOS-IDS open-set score, "
        "hash level, mean \\textpm{} standard deviation over five seeds. Known-rejection rate is the fraction "
        "of known hashes flagged UNKNOWN (false alarms); UDR is the fraction of unknown hashes "
        "flagged; informedness is UDR minus known-rejection rate (zero indicates no "
        "discrimination at the chosen operating point). Closed-set folds contain no unknown "
        "hashes.}\n\\label{tab:calibration}\n"
        "\\resizebox{\\ifdim\\width>\\linewidth\\linewidth\\else\\width\\fi}{!}{%\n"
        "\\begin{tabular}{llccc}\n\\toprule\n"
        "\\textbf{Fold} & \\textbf{Threshold rule} & \\textbf{Known rejected} & "
        "\\textbf{UDR} & \\textbf{Informedness} \\\\\n\\midrule\n"
        + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}}\n\\end{table}\n")
    _write(out_dir, "calibration_rules", tex)


def _pm_ms(mean, sd, nd=2):
    """mean +- SD from precomputed columns; '---' when undefined."""
    if pd.isna(mean):
        return "---"
    m = f"{mean:.{nd}f}".replace("-", r"\textminus{}")
    return m if pd.isna(sd) else f"{m}\\textpm{{}}{sd:.{nd}f}"


_DEFF_FOLDS = list(_FOLD_LABELS.items()) + [
    (("E5a_lofo", "family_Generic"), "same-arch Generic"),
    (("E5b_unseen_arch_family", "family_Tsunami"), "\\textrightarrow{}ARM Tsunami")]


def table_design_effect_all_models(results_dir: Path, out_dir: Path):
    de = _cluster_csv(results_dir, "design_effect_all_models.csv")
    if de is None:
        return
    rows = []
    for (exp, unit), label in _DEFF_FOLDS:
        cells = []
        for key, _ in _MODEL_ORDER:
            d = de[(de.exp == exp) & (de.unit == unit) & (de.model == key)]
            cells.append("---" if d.empty else
                         f"{d.design_effect.mean():.0f} ({d.ess.mean():.0f})")
        rows.append(f"{label} & " + " & ".join(cells) + " \\\\")
    tex = (
        "\\begin{table}[!htb]\n\\centering\n\\footnotesize\n\\setlength{\\tabcolsep}{4pt}\n"
        "\\caption{Design effect of the flow-level open-set AUROC for every model, with the "
        "effective sample size in parentheses (mean over five seeds). The design effect is the "
        "ratio of the hash-cluster bootstrap variance to the independent-flow bootstrap variance, "
        "and the effective sample size is the number of flows divided by it. Flows were uniformly "
        "subsampled to 60{,}000 per run.}\n"
        "\\label{tab:design-effect-all}\n"
        "\\resizebox{\\ifdim\\width>\\linewidth\\linewidth\\else\\width\\fi}{!}{%\n"
        "\\begin{tabular}{l" + "c" * len(_MODEL_ORDER) + "}\n\\toprule\n"
        "\\textbf{Fold} & " + " & ".join(f"\\textbf{{{n}}}" for _, n in _MODEL_ORDER) +
        " \\\\\n\\midrule\n" + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}}\n\\end{table}\n")
    _write(out_dir, "design_effect_all_models", tex)


_DRIFT_FOLDS = [("E3_unseen_x86", "all", "\\textrightarrow{}x86"),
                ("E4_unseen_mips", "all", "\\textrightarrow{}MIPS"),
                ("E5b_unseen_arch_family", "family_DarkNexus", "\\textrightarrow{}ARM")]


def table_threshold_drift(results_dir: Path, out_dir: Path):
    dr = _cluster_csv(results_dir, "threshold_drift.csv")
    if dr is None:
        return
    rows = []
    for key, name in _MODEL_ORDER:
        cells = []
        for exp, unit, _ in _DRIFT_FOLDS:
            r = dr[(dr.model == key) & (dr.exp == exp) & (dr.unit == unit)]
            cells.append("---" if r.empty else
                         _pm_ms(r.known_reject_rate_mean.iloc[0], r.known_reject_rate_sd.iloc[0]))
        rows.append(f"{name} & " + " & ".join(cells) + " \\\\")
    tex = (
        "\\begin{table}[!htb]\n\\centering\n\\footnotesize\n\\setlength{\\tabcolsep}{4pt}\n"
        "\\caption{Deployed-rule known-reject rate by target architecture and model: the fraction "
        "of known hashes flagged UNKNOWN at the threshold calibrated on known validation hashes "
        "of the training architectures, mean \\textpm{} standard deviation over five seeds. "
        "The ARM column uses the DarkNexus-withheld fold. Values near zero or near one "
        "indicate a threshold that does not transfer to the target architecture.}\n"
        "\\label{tab:drift}\n"
        "\\resizebox{\\ifdim\\width>\\linewidth\\linewidth\\else\\width\\fi}{!}{%\n"
        "\\begin{tabular}{lccc}\n\\toprule\n"
        "\\textbf{Model} & " + " & ".join(f"\\textbf{{{l}}}" for _, _, l in _DRIFT_FOLDS) +
        " \\\\\n\\midrule\n" + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}}\n\\end{table}\n")
    _write(out_dir, "threshold_drift", tex)


_RULE_SHORT = {"target_quantile_95": "Target quantile", "target_otsu": "Target Otsu",
               "target_median_mad": "Target median/MAD",
               "val_known_only (deployed)": "Deployed"}


def table_calibration_lofo(results_dir: Path, out_dir: Path):
    lo = _cluster_csv(results_dir, "calibration_lofo.csv")
    if lo is None:
        return
    lo = lo[lo.model == "caos"]
    labels = {(e, u): l for e, u, l in _CAL_FOLDS}
    labels[("E5a_lofo", "family_Generic")] = "same-arch Generic"
    labels[("E5b_unseen_arch_family", "family_Tsunami")] = "\\textrightarrow{}ARM Tsunami"
    rows = []
    for (exp, unit), label in labels.items():
        r = lo[(lo.exp == exp) & (lo.unit == unit)]
        if r.empty:
            continue
        r = r.iloc[0]
        rows.append(
            f"{label} & {_RULE_SHORT.get(r.selected_rule, _esc(r.selected_rule))} & "
            f"{_pm_ms(r.sel_informedness_mean, r.sel_informedness_sd)} & "
            f"{_pm_ms(r.dep_informedness_mean, r.dep_informedness_sd)} & "
            f"{_pm_ms(r.sel_known_reject_rate_mean, r.sel_known_reject_rate_sd)} & "
            f"{_pm_ms(r.dep_known_reject_rate_mean, r.dep_known_reject_rate_sd)} \\\\")
    tex = (
        "\\begin{table}[!htb]\n\\centering\n\\footnotesize\n\\setlength{\\tabcolsep}{4pt}\n"
        "\\caption{Out-of-sample threshold-rule selection for CAOS-IDS. For each held-out fold the "
        "label-free rule with the highest mean informedness on the other folds is chosen, subject "
        "to a mean known-reject rate of at most 0.10 over all other folds, closed-set folds "
        "included (target quantile if none qualifies); the deployed rule is never a candidate. "
        "Hash level, mean \\textpm{} standard deviation over five seeds. Informedness is "
        "undefined for closed-set folds.}\n"
        "\\label{tab:calibration-lofo}\n"
        "\\resizebox{\\ifdim\\width>\\linewidth\\linewidth\\else\\width\\fi}{!}{%\n"
        "\\begin{tabular}{llcccc}\n\\toprule\n"
        " & & \\multicolumn{2}{c}{\\textbf{Informedness}} & "
        "\\multicolumn{2}{c}{\\textbf{Known rejected}} \\\\\n"
        "\\cmidrule(lr){3-4}\\cmidrule(lr){5-6}\n"
        "\\textbf{Held-out fold} & \\textbf{Selected rule} & \\textbf{Selected} & "
        "\\textbf{Deployed} & \\textbf{Selected} & \\textbf{Deployed} \\\\\n\\midrule\n"
        + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}}\n\\end{table}\n")
    _write(out_dir, "calibration_lofo", tex)


def table_dose_real(results_dir: Path, out_dir: Path):
    path = results_dir / "dose_response_real" / "summary.csv"
    if not path.exists():
        return
    d = pd.read_csv(path)
    if "protocol" not in d:
        d["protocol"] = "E3"
    labels = {"E3": r"\textrightarrow{}x86 (E3)", "E4": r"\textrightarrow{}MIPS (E4)"}
    rows = []
    for proto in ("E3", "E4"):
        for kind, label in (("k", "Leakage-ranked"), ("rand", "Random")):
            sub = d[(d.protocol == proto) & (d.kind == kind)]
            if sub.empty:
                continue
            if rows:
                rows.append(r"\midrule")
            for k in sorted(sub.k.unique()):
                s = sub[sub.k == k]
                sd = s.macro_f1.std()
                sd = 0.0 if pd.isna(sd) else sd
                rows.append(rf"{labels[proto]} & {label} & {k} & {len(s)} & ${s.macro_f1.mean():.3f}\pm{sd:.3f}$ & "
                            rf"{s.f1_Mirai.mean():.2f} & {s.f1_Benign.mean():.2f} \\")
    tex = (
        "\\begin{table}[!htb]\n\\centering\n\\footnotesize\n\\setlength{\\tabcolsep}{4pt}\n"
        "\\caption{Full CAOS-IDS on unseen x86 (E3) and unseen MIPS (E4) after removing $k$ features, "
        "hash level, mean$\\pm$SD over seeds 42--46. "
        "Leakage-ranked removal drops the $k$ most "
        "architecture-identifying features; the random control drops $k$ features chosen at random "
        "(a different subset per seed). Per-family F1 is shown for Mirai and Benign; the other three "
        "families score at or near zero in most conditions.}\n"
        "\\label{tab:dose-real}\n"
        "\\resizebox{\\ifdim\\width>\\linewidth\\linewidth\\else\\width\\fi}{!}{%\n"
        "\\begin{tabular}{llrrccc}\n\\toprule\n"
        "\\textbf{Protocol} & \\textbf{Removal} & \\textbf{$k$} & \\textbf{Seeds} & \\textbf{Macro-F1} & "
        "\\textbf{F1 Mirai} & \\textbf{F1 Benign} \\\\\n\\midrule\n"
        + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}}\n\\end{table}\n")
    _write(out_dir, "dose_real", tex)


def _sgn(x: float) -> str:
    """Signed 2-decimal number with a text minus (mathptmx renders the math minus as a stray glyph)."""
    return f"+{x:.2f}" if x >= 0 else rf"\textminus{{}}{-x:.2f}"


def table_archstd_e5b(results_dir: Path, out_dir: Path):
    path = results_dir / "arch_std" / "E5b_summary.csv"
    if not path.exists():
        return
    d = pd.read_csv(path)
    rows = []
    for _, r in d.iterrows():
        rows.append(rf"{int(r.seed)} & {r.auroc_baseline:.2f} & {r.auroc_archstd:.2f} & "
                    rf"{_sgn(r.delta)} [{_sgn(r.delta_lo)}, {_sgn(r.delta_hi)}] & "
                    rf"{100 * r.known_reject_baseline:.0f}\% & {100 * r.known_reject_archstd:.0f}\% & "
                    rf"{100 * r.udr_baseline:.0f}\% & {100 * r.udr_archstd:.0f}\% \\")
    tex = (
        "\\begin{table}[!htb]\n\\centering\n\\footnotesize\n\\setlength{\\tabcolsep}{4pt}\n"
        "\\caption{Per-architecture standardisation on the open-set protocol E5b (DarkNexus withheld, "
        "unseen ARM), hash level. $\\Delta$ is the paired hash-cluster bootstrap difference in AUROC "
        "(standardised minus baseline) with its 95\\% interval. The last four columns give the share of "
        "known and of unknown hashes flagged unknown at the deployed threshold.}\n"
        "\\label{tab:archstd-e5b}\n"
        "\\resizebox{\\ifdim\\width>\\linewidth\\linewidth\\else\\width\\fi}{!}{%\n"
        "\\begin{tabular}{rcccrrrr}\n\\toprule\n"
        " & \\multicolumn{2}{c}{\\textbf{AUROC}} & & \\multicolumn{2}{c}{\\textbf{Known flagged}} & "
        "\\multicolumn{2}{c}{\\textbf{Unknown flagged}} \\\\\n"
        "\\cmidrule(lr){2-3}\\cmidrule(lr){5-6}\\cmidrule(lr){7-8}\n"
        "\\textbf{Seed} & base & std. & \\textbf{$\\Delta$ [95\\% CI]} & base & std. & base & std. \\\\\n"
        "\\midrule\n" + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}}\n\\end{table}\n")
    _write(out_dir, "archstd_e5b", tex)


ALL_TABLES = [table_dose_real, table_archstd_e5b, table_census_summary, table_e1_baseline, table_cross_arch_summary,
              table_open_set_summary, table_e6_ablation, table_e6b_ablation,
              table_e7_efficiency, table_protocol, table_closed_set_comparison,
              table_open_set_comparison, table_open_set_comparison_flow,
              table_cluster_ci, table_design_effect, table_calibration_rules,
              table_design_effect_all_models, table_threshold_drift, table_calibration_lofo]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--results-dir", default="results/caos")
    ap.add_argument("--out-dir", default="results/caos/tables")
    args = ap.parse_args()

    results_dir, out_dir = Path(args.results_dir), Path(args.out_dir)
    for fn in ALL_TABLES:
        try:
            fn(results_dir, out_dir)
        except Exception as e:
            log.error(f"{fn.__name__} failed: {e}")


if __name__ == "__main__":
    main()
