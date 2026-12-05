"""
run_experiments.py — CLI driver for E1-E7, reading config_caos.yaml.

Usage:
    python src/caos/run_experiments.py --config config_caos.yaml --exp E1_baseline
    python src/caos/run_experiments.py --config config_caos.yaml --all

Each experiment's results are written to results/caos/<exp_id>.json.

Pause / resume: safe to Ctrl+C or kill at any point. Every individual
training/eval unit (one seed, or one held-out-family+seed, or one
ablation-variant+seed) is checkpointed to
results/caos/checkpoints/<exp_id>/<unit_key>.json the moment it finishes —
see checkpoint.py. Relaunching the SAME command (`--all` or the same
`--exp`) resumes automatically: experiments whose final result already
exists are skipped instantly, and an interrupted experiment picks back up
after its last completed unit rather than restarting. Nothing about resuming
needs a special flag — it's the default. Pass --force to ignore checkpoints
and rerun from scratch (e.g. after a config change that should invalidate
old results — pair it with --clean-checkpoints <exp_id> first so stale unit
checkpoints don't get resumed from by a later non---force run).
"""
import argparse
import gc
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # src/
from utils import get_logger, save_json
from models.classical import get_model, train_classical

from caos.splits import expand_hashes_to_mask
from caos.metrics import (
    closed_set_metrics_both_levels, open_set_metrics, calibrate_threshold_at_known_tpr,
)
from caos.train_caos import load_fused, build_split, train_one_run, DEVICE
from caos import checkpoint as ckpt

log = get_logger("run_experiments")
RESULTS_DIR = Path("results/caos")


def _base_train_cfg(cfg: dict) -> dict:
    """Flatten config_caos.yaml's nested sections into train_one_run's flat cfg dict."""
    m, s, t, l, o = cfg["model"], cfg["sampler"], cfg["training"], cfg["losses"], cfg["open_set"]
    return {
        "embed_dim": m["embed_dim"], "pcap_hidden": m["pcap_hidden"],
        "sar_hidden": m["sar_hidden"], "fusion_hidden": m["fusion_hidden"], "dropout": m["dropout"],
        "sampler_P": s["P"], "sampler_K": s["K"], "sampler_R": s["R"], "steps_per_epoch": s["steps_per_epoch"],
        "epochs": t["epochs"], "early_stopping_patience": t["early_stopping_patience"],
        "lr": t["lr"], "weight_decay": t["weight_decay"], "scaler": t["scaler"],
        "class_weighted_ce": t["class_weighted_ce"], "class_weight_damping": t["class_weight_damping"],
        "temperature": l["temperature"], "lambda_sc": l["lambda_sc"], "lambda_adv": l["lambda_adv"],
        "grl_max_lambda": l["grl_max_lambda"], "open_set_target_tpr": o["target_known_tpr"],
    }


def _resolve_split_kwargs(cfg: dict, exp_cfg: dict) -> dict:
    """Merge per-experiment split_kwargs (arch / train_archs+test_arch) with the
    global test_size/val_size — same_arch modes accept test_size, cross_arch
    modes do not (their test set is the whole held-out architecture)."""
    kwargs = dict(exp_cfg["split_kwargs"])
    kwargs["val_size"] = cfg["split"]["val_size"]
    if exp_cfg["split_mode"] in ("same_arch", "open_set_same_arch"):
        kwargs["test_size"] = cfg["split"]["test_size"]
        kwargs["min_hashes_to_stratify"] = cfg["split"]["min_hashes_to_stratify"]
    else:
        kwargs["min_hashes_to_stratify"] = cfg["split"]["min_hashes_to_stratify"]
    return kwargs


# ──────────────────────────────────────────────────────────
# E1 — classical baseline (XGBoost / LightGBM), no CAOS-IDS model
# ──────────────────────────────────────────────────────────

# NOT a fix applied to classical.py's get_model() defaults — see the
# investigation below for why. Diagnostic run (2026-09-14) found XGBoost
# hitting TRAIN macro-F1 = 1.0000 on every class, including classes with
# only 3-27 training hashes. Tried regularizing (max_depth 6->4, subsample
# 1.0->0.8, colsample_bytree 1.0->0.8, reg_lambda 1->2, min_child_weight
# 1->3): train F1 stayed EXACTLY 1.0000 regardless, and test macro-F1
# measurably WORSENED (e.g. seed=43 hash-level: 0.610 -> 0.520). Root cause
# isolated via a PCAP-only vs SAR-only ablation on the same split/seed:
#   PCAP-only: train_hash_f1=0.443  test_hash_f1=0.476  (NO gap)
#   SAR-only:  train_hash_f1=1.000  test_hash_f1=0.586  (full memorization)
# This confirms the gap is not model-capacity overfitting at all — it is the
# SAR-features-as-hash-identity-proxy issue already documented in
# honest_project_review.md: SAR values are aggregated per-hash and are
# therefore near-constant within a hash, so ANY reasonable classifier can
# trivially achieve near-perfect TRAIN fit by keying on a hash's SAR
# "fingerprint" rather than genuine malware-family behaviour. Reducing tree
# capacity can't fix a separability property of the feature space itself,
# and doing so only costs real test performance. classical.py's defaults are
# used unmodified for E1; the diagnostic below exists to make this dataset
# characteristic visible in every run rather than to "fix" it further.
E1_REGULARIZATION = {}  # intentionally empty — see comment above


def _predict_proba_full(model, X: np.ndarray, n_classes: int) -> np.ndarray:
    """
    model.predict_proba(X) only has one column per class the model actually
    saw in y_train (sklearn infers classes_ from the training labels), but
    class_names/the label space here can be WIDER than that: a family can
    be a legitimate "known" class in this fold's framing yet have zero
    training hashes on the train architectures (e.g. Tsunami is ARM-only,
    so it never appears in train for ANY fold whose test architecture is
    ARM, including the DarkNexus-held-out fold, where Tsunami is not itself
    the family being held out). CAOS-IDS's CE head doesn't hit this —
    its output width is a fixed hyperparameter (n_known_classes), not
    inferred from which classes happened to appear in a training batch —
    so this padding is what keeps the classical-model path from crashing
    (verified: IndexError in metrics.closed_set_metrics, found running the
    first real E5b DarkNexus-fold baseline) and keeps it evaluated on the
    SAME label space as CAOS-IDS rather than silently narrower.
    A class with zero training examples gets an all-zero probability
    column here — it can never be the argmax, so the model (correctly)
    never predicts it, exactly as an untrained CE output would behave.
    """
    raw = model.predict_proba(X)
    full = np.zeros((X.shape[0], n_classes), dtype=raw.dtype)
    for col_idx, cls_idx in enumerate(model.classes_):
        full[:, cls_idx] = raw[:, col_idx]
    return full


def _train_eval_classical_unit(df: pd.DataFrame, feature_cols: list, exp_cfg: dict, cfg: dict,
                                seed: int, model_name: str, held_out_family: str = None,
                                pred_path: Path = None) -> dict:
    """
    One classical-model train+eval unit: fits `model_name` on the split
    `build_split(df, exp_cfg['split_mode'], ...)` produces for this seed
    (and held_out_family, for open-set protocols), evaluates closed-set
    metrics, and — if this protocol has any UNKNOWN-relabelled test rows —
    open-set metrics too, via the SAME open_set_metrics() CAOS-IDS uses, so
    the two are directly comparable.

    Open-set score for a classical model = 1 - max(predict_proba) (maximum
    softmax/probability, the standard classical-model open-set baseline),
    thresholded via the SAME known-only-val 95%-TPR calibration CAOS-IDS
    uses (metrics.calibrate_threshold_at_known_tpr) — never fit on data
    containing unknowns.

    Generalises the original E1-only version (which called same_arch_split
    directly) to any split_mode build_split supports, so this single
    function backs both E1's own dispatch (type: classical, same-arch,
    RF/XGBoost/LightGBM) and the --baselines runner that puts these same
    models on E3/E4/E5a/E5b's exact protocol for comparison against
    CAOS-IDS (Dr. Hoor Fatima's review, 2026-09-27).
    """
    split_kwargs = _resolve_split_kwargs(cfg, exp_cfg)
    if held_out_family is not None:
        split = build_split(df, exp_cfg["split_mode"], seed=seed,
                             held_out_family=held_out_family, **split_kwargs)
        class_names = sorted(f for f in df["MalwareFamily"].unique().tolist()
                              if f != held_out_family)
    else:
        split = build_split(df, exp_cfg["split_mode"], seed=seed, **split_kwargs)
        class_names = sorted(df["MalwareFamily"].unique().tolist())
    name_to_idx = {n: i for i, n in enumerate(class_names)}
    unknown_hashes = split.get("unknown_hashes", set())

    def _rows(mask):
        sub = df.loc[mask]
        X = sub[feature_cols].to_numpy(dtype=np.float32)
        is_unk = sub["Hash"].isin(unknown_hashes).to_numpy()
        y = np.array([name_to_idx.get(f, -1) for f in sub["MalwareFamily"]], dtype=np.int64)
        y[is_unk] = -1
        return X, y, is_unk, sub["Hash"].to_numpy()

    train_mask = expand_hashes_to_mask(df, "Hash", split["train_hashes"])
    val_mask = expand_hashes_to_mask(df, "Hash", split["val_hashes"])
    test_mask = expand_hashes_to_mask(df, "Hash", split["test_hashes"])
    X_train, y_train, _, hash_train = _rows(train_mask)
    X_val, y_val, is_unk_val, hash_val = _rows(val_mask)
    X_test, y_test, is_unk_test, hash_test = _rows(test_mask)
    # held_out_family's hashes are excluded from train/val by construction
    # (splits.py's open_set_split) — assert rather than silently training
    # on the -1 sentinel if that ever stops being true.
    assert (y_train >= 0).all(), "unexpected UNKNOWN rows leaked into classical-model train"

    t0 = time.perf_counter()
    model = get_model(model_name, seed=seed)
    if model_name in E1_REGULARIZATION:
        model.set_params(**E1_REGULARIZATION[model_name])
    train_classical(model, X_train, y_train)

    known_mask_test = ~is_unk_test
    y_pred_known_test = model.predict(X_test)
    y_score_test = (_predict_proba_full(model, X_test, len(class_names))
                     if hasattr(model, "predict_proba") else None)
    closed = closed_set_metrics_both_levels(
        y_test[known_mask_test], y_pred_known_test[known_mask_test], hash_test[known_mask_test],
        class_names, y_score=y_score_test[known_mask_test] if y_score_test is not None else None,
        labels=sorted(set(y_test[known_mask_test].tolist())))

    # Train-vs-test diagnostic (see E1_REGULARIZATION comment above) —
    # persisted on every run so a future config/data change that
    # reintroduces memorization is visible without rerunning by hand.
    y_pred_train = model.predict(X_train)
    train_metrics = closed_set_metrics_both_levels(
        y_train, y_pred_train, hash_train, class_names, labels=sorted(set(y_train.tolist())))
    train_test_gap = train_metrics["hash_level"]["macro_f1"] - closed["hash_level"]["macro_f1"]

    result = {
        "seed": seed, "model": model_name, "elapsed_s": time.perf_counter() - t0,
        "held_out_family": held_out_family,
        "n_train_hashes": int(pd.Series(hash_train).nunique()),
        "n_val_hashes": int(pd.Series(hash_val).nunique()),
        "n_test_hashes": int(pd.Series(hash_test).nunique()),
        # Nested under "closed_set" (not spread flat, as the ORIGINAL E1-only
        # version of this function did) so classical-model results share
        # CAOS-IDS's own schema (train_caos.py's train_one_run also nests
        # under "closed_set") — this is what lets tables.py/figures.py read
        # both with one code path for the closed-set comparison table.
        "closed_set": closed,
        "diagnostics": {
            "train_hash_macro_f1": train_metrics["hash_level"]["macro_f1"],
            "test_hash_macro_f1": closed["hash_level"]["macro_f1"],
            "train_test_hash_macro_f1_gap": float(train_test_gap),
            # NOT an overfitting flag in the usual sense — see
            # E1_REGULARIZATION's comment above. train_hash_macro_f1 near
            # 1.0 is EXPECTED for any SAR-inclusive model on this dataset
            # (SAR is aggregated per-hash, so training hashes are near-
            # trivially separable by construction) and is not fixable via
            # capacity regularization — confirmed by a PCAP-only vs SAR-only
            # ablation showing PCAP-only has ~zero train/test gap. Trust
            # test_hash_macro_f1 (computed on entirely unseen hashes); this
            # field just makes the known dataset characteristic visible in
            # every run's output.
            "note": "train_hash_macro_f1 near 1.0 reflects SAR-as-hash-identity "
                    "structure (see honest_project_review.md), not model overfitting "
                    "— test_hash_macro_f1 is the metric that reflects generalization.",
        },
    }

    # Threshold/MSP score and the prediction dump are computed unconditionally
    # (not just when this protocol has unknowns) — mirrors train_one_run's
    # CAOS-IDS path, which always writes predictions. Without this, a purely
    # closed-set baseline (e.g. XGBoost on E3, which has no held_out_family)
    # never gets a .npz at all, and fig_confusion silently has nothing to
    # draw for it (found while reviewing the first real confusion-matrix
    # figure — the XGBoost-on-E3 panel the plan calls for was just missing).
    y_score_val = (_predict_proba_full(model, X_val, len(class_names))
                    if hasattr(model, "predict_proba") else None)
    if y_score_val is not None and (~is_unk_val).sum() > 0:
        msp_val = 1.0 - y_score_val.max(axis=1)
        threshold = calibrate_threshold_at_known_tpr(
            msp_val[~is_unk_val], target_known_tpr=cfg["open_set"]["target_known_tpr"])
    else:
        threshold = float("inf")
    msp_test = (1.0 - y_score_test.max(axis=1)) if y_score_test is not None \
        else np.zeros(len(X_test))

    if is_unk_test.sum() > 0:
        os_metrics = open_set_metrics(msp_test, is_unk_test, y_test, y_pred_known_test,
                                       hash_test, threshold, class_names)
        result["open_set_threshold"] = float(threshold)
        result["open_set"] = {
            **os_metrics["flow_level"],
            "n_unknown_hashes": int(pd.Series(hash_test[is_unk_test]).nunique()),
            "n_unknown_rows": int(is_unk_test.sum()),
            "held_out_family": held_out_family,
            "hash_level": os_metrics["hash_level"],
        }

    if pred_path is not None:
        pred_path = Path(pred_path)
        pred_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            pred_path, y_true_known=y_test.astype(np.int32),
            y_pred_known=y_pred_known_test.astype(np.int32),
            is_unknown=is_unk_test.astype(bool), hash_ids=hash_test.astype(str),
            score_ensemble=msp_test.astype(np.float32),
            threshold=np.array([threshold], dtype=np.float32),
            known_classes=np.array(class_names, dtype=object))

    return result


def run_classical(cfg: dict, exp_cfg: dict, exp_id: str, force: bool = False):
    """CLI-facing driver for E1's dispatch (type: classical): loops
    held_out_families (if any — none for E1 itself) x models x seeds,
    checkpointing each (family, model, seed) unit independently. See
    _train_eval_classical_unit for the actual train/eval logic, shared with
    the --baselines runner below.

    Return shape mirrors run_caos_closed/run_caos_open_set's own convention:
    a flat list when there are no held_out_families (E1's own dispatch —
    unchanged, still a plain list, matching every existing consumer of
    E1_baseline.json), or a dict keyed by family when there are (the
    --baselines runner's use, on E5a/E5b targets) — WITHOUT this, a single
    flat list would silently interleave e.g. Tsunami and DarkNexus units
    together with no separation, unlike run_caos_open_set's MLP-baseline
    results for the exact same target experiment.
    """
    df = load_fused(Path(cfg["data"]["fused_dir"]), exp_cfg["archs_needed"])
    feature_cols = df.columns[3:].tolist()
    held_out_families = exp_cfg.get("held_out_families")
    families_to_run = held_out_families or [None]

    results_by_family = {h: [] for h in families_to_run}
    for held_out_family in families_to_run:
        for model_name in exp_cfg["models"]:
            for seed in cfg["seeds_multi"]:
                unit_key = (f"family_{held_out_family}__seed_{seed}__model_{model_name}"
                            if held_out_family else f"seed_{seed}__model_{model_name}")
                pred_path = ckpt.prediction_path(exp_id, unit_key)
                # Always required now — _train_eval_classical_unit writes a
                # prediction .npz unconditionally (not just for open-set
                # units), so a checkpoint from before that fix existed is
                # correctly treated as incomplete and recomputed.
                required = [str(pred_path)]

                def _compute(seed=seed, model_name=model_name, held_out_family=held_out_family,
                             pred_path=pred_path):
                    return _train_eval_classical_unit(
                        df, feature_cols, exp_cfg, cfg, seed, model_name,
                        held_out_family=held_out_family, pred_path=pred_path)

                row = ckpt.run_or_resume_unit(exp_id, unit_key, _compute, force=force, log=log,
                                               required_artifacts=required)
                results_by_family[held_out_family].append(row)
                d = row["diagnostics"]
                log.info(f"[{exp_id}] {unit_key} "
                         f"train_hash_f1={d['train_hash_macro_f1']:.4f} "
                         f"test_hash_f1={d['test_hash_macro_f1']:.4f} "
                         f"gap={d['train_test_hash_macro_f1_gap']:.4f} ({row['elapsed_s']:.1f}s)")
    del df
    gc.collect()
    if held_out_families is None:
        return results_by_family[None]
    return results_by_family


# ──────────────────────────────────────────────────────────
# Baselines: put RF/XGBoost/LightGBM + a plain fused MLP (CAOS-IDS with
# SupCon/GRL disabled) on an EXISTING experiment's exact protocol, for
# head-to-head comparison against that experiment's own CAOS-IDS numbers
# (Dr. Hoor Fatima's review, 2026-09-27). Results live in a separate
# results/caos/baselines/ tree — never overwrites the target experiment's
# own results/caos/<target_exp_id>.json.
# ──────────────────────────────────────────────────────────

def run_baselines_for_experiment(cfg: dict, target_exp_id: str, force: bool = False) -> dict:
    target_cfg = cfg["experiments"][target_exp_id]
    all_baseline_results = {}
    baselines_dir = RESULTS_DIR / "baselines"
    baselines_dir.mkdir(parents=True, exist_ok=True)

    for model_name in cfg["baselines"]["classical_models"]:
        sub_id = f"{target_exp_id}__{model_name}"
        classical_exp_cfg = {**target_cfg, "models": [model_name]}
        log.info(f"\n{'=' * 60}\n[baseline] {sub_id}\n{'=' * 60}")
        results = run_classical(cfg, classical_exp_cfg, sub_id, force=force)
        save_json(results, str(baselines_dir / f"{sub_id}.json"))
        all_baseline_results[model_name] = results

    mlp_sub_id = f"{target_exp_id}__mlp_baseline"
    mlp_overrides = cfg["baselines"]["mlp_overrides"]
    log.info(f"\n{'=' * 60}\n[baseline] {mlp_sub_id}\n{'=' * 60}")
    if target_cfg.get("held_out_families"):
        mlp_results = run_caos_open_set(cfg, target_cfg, mlp_sub_id, force=force,
                                         cfg_overrides=mlp_overrides)
    else:
        mlp_results = run_caos_closed(cfg, target_cfg, mlp_sub_id, cfg_overrides=mlp_overrides,
                                       force=force)
    save_json(mlp_results, str(baselines_dir / f"{mlp_sub_id}.json"))
    all_baseline_results["mlp_baseline"] = mlp_results

    return all_baseline_results


# ──────────────────────────────────────────────────────────
# E2/E3/E4 — CAOS-IDS, closed-set cross-arch
# ──────────────────────────────────────────────────────────

def run_caos_closed(cfg: dict, exp_cfg: dict, exp_id: str, cfg_overrides: dict = None,
                     force: bool = False, dump_predictions: bool = True) -> list:
    """
    dump_predictions=False (used by run_E6_ablation): ablation variants
    don't need per-sample prediction dumps (the plan's Part A only wants
    them for the headline closed/open-set experiments), and — more
    importantly — E6/E6b's existing seed-42/43/44 checkpoints predate the
    prediction-dump feature and have no matching .npz, so REQUIRING one
    for those checkpoints to count as resumable would force an unwanted
    recompute of already-finished units. With dump_predictions=False no
    artifact is written or required, so those old checkpoints resume as
    they always have.
    """
    unit_keys = [f"seed_{s}" for s in cfg["seeds_multi"]]
    pred_paths = {k: ckpt.prediction_path(exp_id, k) for k in unit_keys} if dump_predictions else {}
    if not force and all(ckpt.load_unit(exp_id, k) is not None
                          and (not dump_predictions or pred_paths[k].exists())
                          for k in unit_keys):
        log.info(f"[{exp_id}]: all {len(unit_keys)} seeds already checkpointed, resuming without reload")
        return [ckpt.load_unit(exp_id, k) for k in unit_keys]

    train_cfg = {**_base_train_cfg(cfg), **(cfg_overrides or {})}
    schema = json.loads(Path(cfg["data"]["schema_path"]).read_text())
    df = load_fused(Path(cfg["data"]["fused_dir"]), exp_cfg["archs_needed"])
    known_classes = sorted(df["MalwareFamily"].unique().tolist())
    split_kwargs = _resolve_split_kwargs(cfg, exp_cfg)

    all_results = []
    for seed in cfg["seeds_multi"]:
        unit_key = f"seed_{seed}"
        pred_path = pred_paths.get(unit_key)

        def _compute(seed=seed, pred_path=pred_path):
            split = build_split(df, exp_cfg["split_mode"], seed=seed, **split_kwargs)
            res, model = train_one_run(df, schema, split, known_classes, train_cfg, seed,
                                        pred_path=pred_path)
            del model
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            res["exp_id"] = exp_id
            return res

        required = [str(pred_path)] if dump_predictions else None
        res = ckpt.run_or_resume_unit(exp_id, unit_key, _compute, force=force, log=log,
                                       required_artifacts=required)
        all_results.append(res)
        f1 = res.get("closed_set", {}).get("flow_level", {}).get("macro_f1")
        log.info(f"[{exp_id}] seed={seed} flow_f1={f1}")
    del df
    gc.collect()
    return all_results


# ──────────────────────────────────────────────────────────
# E5 — CAOS-IDS open-set (LOFO / natively-unseen)
# ──────────────────────────────────────────────────────────

def run_caos_open_set(cfg: dict, exp_cfg: dict, exp_id: str, force: bool = False,
                       cfg_overrides: dict = None) -> dict:
    all_unit_keys = [f"family_{h}__seed_{s}"
                      for h in exp_cfg["held_out_families"] for s in cfg["seeds_multi"]]
    pred_paths = {k: ckpt.prediction_path(exp_id, k) for k in all_unit_keys}
    if not force and all(ckpt.load_unit(exp_id, k) is not None and pred_paths[k].exists()
                          for k in all_unit_keys):
        log.info(f"[{exp_id}]: all {len(all_unit_keys)} units already checkpointed, "
                 f"resuming without reload")
        results_by_family = {h: [] for h in exp_cfg["held_out_families"]}
        for h in exp_cfg["held_out_families"]:
            for s in cfg["seeds_multi"]:
                results_by_family[h].append(ckpt.load_unit(exp_id, f"family_{h}__seed_{s}"))
        return results_by_family

    train_cfg = {**_base_train_cfg(cfg), **(cfg_overrides or {})}
    schema = json.loads(Path(cfg["data"]["schema_path"]).read_text())
    df = load_fused(Path(cfg["data"]["fused_dir"]), exp_cfg["archs_needed"])
    split_kwargs = _resolve_split_kwargs(cfg, exp_cfg)

    results_by_family = {}
    for held_out in exp_cfg["held_out_families"]:
        known_classes = sorted(f for f in df["MalwareFamily"].unique().tolist() if f != held_out)
        family_results = []
        for seed in cfg["seeds_multi"]:
            unit_key = f"family_{held_out}__seed_{seed}"
            pred_path = pred_paths[unit_key]

            def _compute(held_out=held_out, seed=seed, known_classes=known_classes, pred_path=pred_path):
                split = build_split(df, exp_cfg["split_mode"], seed=seed,
                                     held_out_family=held_out, **split_kwargs)
                res, model = train_one_run(df, schema, split, known_classes, train_cfg, seed,
                                            pred_path=pred_path)
                del model
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                res["exp_id"] = exp_id
                res["held_out_family"] = held_out
                return res

            res = ckpt.run_or_resume_unit(exp_id, unit_key, _compute, force=force, log=log,
                                           required_artifacts=[str(pred_path)])
            family_results.append(res)
            os_ = res.get("open_set", {})
            log.info(f"[{exp_id}] held_out={held_out} seed={seed} "
                     f"UDR={os_.get('unknown_detection_rate')} "
                     f"AUROC={os_.get('known_unknown_auroc')} "
                     f"open_f1={os_.get('open_set_f1')}")
        results_by_family[held_out] = family_results
    del df
    gc.collect()
    return results_by_family


# ──────────────────────────────────────────────────────────
# E6 — ablation (each variant reuses run_caos_closed with cfg overrides)
# ──────────────────────────────────────────────────────────

def run_E6_ablation(cfg: dict, exp_cfg: dict, exp_id: str, force: bool = False) -> dict:
    # Delegates to run_caos_closed with a per-variant sub_exp_id, which
    # naturally gives each variant its own checkpoint namespace
    # (checkpoints/<exp_id>__<variant>/seed_<seed>.json) — no extra
    # bookkeeping needed here for resume to work variant-by-variant.
    results_by_variant = {}
    for variant_name, overrides in exp_cfg["variants"].items():
        sub_exp_id = f"{exp_id}__{variant_name}"
        log.info(f"=== {sub_exp_id} (overrides={overrides}) ===")
        results_by_variant[variant_name] = run_caos_closed(
            cfg, exp_cfg, sub_exp_id, cfg_overrides=overrides, force=force,
            dump_predictions=False)
    return results_by_variant


# ──────────────────────────────────────────────────────────
# E7 — efficiency (1 seed): latency, params, GPU memory, disk size
# ──────────────────────────────────────────────────────────

def run_E7_efficiency(cfg: dict, exp_cfg: dict, exp_id: str, force: bool = False) -> dict:
    if not force:
        cached = ckpt.load_unit(exp_id, "main")
        if cached is not None:
            log.info(f"[{exp_id}]: resuming from checkpoint")
            return cached

    train_cfg = _base_train_cfg(cfg)
    schema = json.loads(Path(cfg["data"]["schema_path"]).read_text())
    df = load_fused(Path(cfg["data"]["fused_dir"]), exp_cfg["archs_needed"])
    known_classes = sorted(df["MalwareFamily"].unique().tolist())
    split_kwargs = _resolve_split_kwargs(cfg, exp_cfg)
    seed = cfg["seeds_multi"][0]

    split = build_split(df, exp_cfg["split_mode"], seed=seed, **split_kwargs)
    _, model = train_one_run(df, schema, split, known_classes, train_cfg, seed)
    model.eval()

    n_params = sum(p.numel() for p in model.parameters())

    tmp_path = RESULTS_DIR / f"{exp_id}_tmp_model.pt"
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), tmp_path)
    model_size_bytes = tmp_path.stat().st_size
    tmp_path.unlink()

    # Latency: batched inference over a fixed-size sample, GPU-synced timing.
    n_pcap = len(schema["pcap_features"])
    n_sample = 2000
    x_pcap = torch.randn(n_sample, n_pcap, device=DEVICE)
    x_sar = torch.randn(n_sample, len(df.columns) - 3 - n_pcap, device=DEVICE)

    if DEVICE.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
    with torch.no_grad():
        for _ in range(3):  # warmup
            model(x_pcap[:64], x_sar[:64])
        if DEVICE.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        with torch.no_grad():
            model(x_pcap, x_sar)
        if DEVICE.type == "cuda":
            torch.cuda.synchronize()
        elapsed = time.perf_counter() - t0
    peak_mem_mb = torch.cuda.max_memory_allocated() / 1e6 if DEVICE.type == "cuda" else None

    result = {
        "exp_id": exp_id, "device": str(DEVICE),
        "n_parameters": int(n_params),
        "model_size_bytes": int(model_size_bytes),
        "model_size_mb": round(model_size_bytes / 1e6, 3),
        "inference_n_samples": n_sample,
        "inference_total_s": elapsed,
        "inference_latency_ms_per_sample": (elapsed / n_sample) * 1000,
        "peak_gpu_memory_mb": peak_mem_mb,
    }
    ckpt.save_unit(exp_id, "main", result)
    return result


# ──────────────────────────────────────────────────────────
# Dispatch
# ──────────────────────────────────────────────────────────

DISPATCH = {
    "classical": run_classical,
    "caos": run_caos_closed,
    "caos_open_set": run_caos_open_set,
    "caos_ablation": run_E6_ablation,
    "caos_efficiency": run_E7_efficiency,
}


def run_one_experiment(cfg: dict, exp_id: str, force: bool = False) -> None:
    # Experiment-level skip: if this experiment's final result is already
    # written, it's done — don't touch it. This is what makes `--all` safe
    # to rerun after a kill/pause: completed experiments (E1-E5a, say) are
    # skipped instantly and only the interrupted/remaining ones do any work.
    if not force and ckpt.experiment_is_complete(exp_id):
        log.info(f"[{exp_id}]: results/caos/{exp_id}.json already exists — "
                 f"skipping (pass --force to rerun from scratch)")
        return

    exp_cfg = cfg["experiments"][exp_id]
    log.info(f"\n{'=' * 60}\n{exp_id}: {exp_cfg['description']}\n{'=' * 60}")
    fn = DISPATCH[exp_cfg["type"]]
    t0 = time.perf_counter()
    results = fn(cfg, exp_cfg, exp_id, force=force)
    elapsed = time.perf_counter() - t0

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = RESULTS_DIR / f"{exp_id}.json"
    save_json(results, str(out_path))
    log.success(f"{exp_id} complete in {elapsed:.1f}s -> {out_path}")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default="config_caos.yaml")
    ap.add_argument("--exp", help="Single experiment id from config_caos.yaml's experiments: section")
    ap.add_argument("--all", action="store_true", help="Run every experiment in order")
    ap.add_argument("--force", action="store_true",
                     help="Ignore existing results/checkpoints and rerun from scratch "
                          "(default: resume — skip completed experiments entirely, and "
                          "within an incomplete experiment skip any seed/family/variant "
                          "whose checkpoint already exists)")
    ap.add_argument("--clean-checkpoints", metavar="EXP_ID",
                     help="Remove one experiment's unit checkpoints "
                          "(results/caos/checkpoints/<EXP_ID>/) and exit. "
                          "Use after intentionally invalidating a result "
                          "(e.g. a config change) so stale units aren't resumed from.")
    ap.add_argument("--baselines", metavar="EXP_ID",
                     help="Run RF/XGBoost/LightGBM + a plain fused MLP (CAOS-IDS with "
                          "SupCon/GRL disabled, per config_caos.yaml's baselines: section) "
                          "on an EXISTING experiment's exact protocol (split_mode, "
                          "split_kwargs, held_out_families, seeds), for head-to-head "
                          "comparison. Results go to results/caos/baselines/<EXP_ID>__<model>.json "
                          "— never overwrites the target experiment's own result file.")
    args = ap.parse_args()

    if args.clean_checkpoints:
        n = ckpt.clean_checkpoints(args.clean_checkpoints)
        print(f"Removed {n} checkpoint file(s) for {args.clean_checkpoints}")
        return

    cfg = yaml.safe_load(Path(args.config).read_text())

    if args.baselines:
        run_baselines_for_experiment(cfg, args.baselines, force=args.force)
    elif args.all:
        for exp_id in cfg["experiments"]:
            run_one_experiment(cfg, exp_id, force=args.force)
    elif args.exp:
        run_one_experiment(cfg, args.exp, force=args.force)
    else:
        print("Specify --exp <id> or --all. Available experiments:")
        for exp_id, exp_cfg in cfg["experiments"].items():
            done = ckpt.experiment_is_complete(exp_id)
            print(f"  {'[done] ' if done else '        '}{exp_id}: {exp_cfg['description']}")


if __name__ == "__main__":
    main()
