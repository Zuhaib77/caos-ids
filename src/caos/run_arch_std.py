"""
run_arch_std.py — CAOS-IDS with per-architecture standardisation
(cfg arch_standardise=True) on the cross-architecture protocols, 5 seeds.

Everything except the scaler is identical to the reported experiments
(config_caos.yaml, same splits and seeds). Outputs never overwrite the
reported results:
  results/caos/arch_std/<exp_id>/<unit_key>.json       per-unit metrics (resumable)
  results/caos/predictions/<exp_id>__archstd/<unit>.npz  per-sample scores

Usage (from ids-benchmark/):
    venv312/Scripts/python src/caos/run_arch_std.py [--exp E3_unseen_x86 ...]
"""
import argparse
import gc
import json
import sys
from pathlib import Path

import torch
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from utils import get_logger

from caos.atomic_io import atomic_write_json, npz_is_valid, read_json_or_none
from caos.run_experiments import _base_train_cfg, _resolve_split_kwargs
from caos.train_caos import build_split, load_fused, train_one_run

log = get_logger("arch_std")
OUT = Path("results/caos/arch_std")
PRED = Path("results/caos/predictions")

# (experiment id, held-out family or None). E5b: DarkNexus is the best-powered fold.
PLAN = [("E3_unseen_x86", None), ("E4_unseen_mips", None),
        ("E5b_unseen_arch_family", "DarkNexus")]


def run_unit(exp_id, held_out, seed, cfg, df=None):
    """Train + evaluate ONE unit (one seed of one experiment) with per-architecture
    standardisation and write its outputs atomically. Returns the result dict.
    `df` may be passed in to avoid re-reading the parquet files across units."""
    train_cfg = {**_base_train_cfg(cfg), "arch_standardise": True}
    schema = json.loads(Path(cfg["data"]["schema_path"]).read_text())
    exp_cfg = cfg["experiments"][exp_id]
    own_df = df is None
    if own_df:
        df = load_fused(Path(cfg["data"]["fused_dir"]), exp_cfg["archs_needed"])
    known = sorted(f for f in df["MalwareFamily"].unique() if f != held_out)
    kwargs = _resolve_split_kwargs(cfg, exp_cfg)
    if held_out:
        kwargs["held_out_family"] = held_out
    split = build_split(df, exp_cfg["split_mode"], seed=seed, **kwargs)
    unit = unit_name(held_out, seed)
    pred_path = PRED / f"{exp_id}__archstd" / f"{unit}.npz"
    res, model = train_one_run(df, schema, split, known, train_cfg, seed, pred_path=pred_path)
    del model
    res["exp_id"] = exp_id
    res["variant"] = "arch_standardise"
    atomic_write_json(OUT / exp_id / f"{unit}.json", res)  # written last: marks the unit done
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    if own_df:
        del df
    return res


def unit_name(held_out, seed):
    return f"family_{held_out}__seed_{seed}" if held_out else f"seed_{seed}"


def unit_done(exp_id, held_out, seed):
    unit = unit_name(held_out, seed)
    return (read_json_or_none(OUT / exp_id / f"{unit}.json") is not None
            and npz_is_valid(PRED / f"{exp_id}__archstd" / f"{unit}.npz"))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default="config_caos.yaml")
    ap.add_argument("--exp", nargs="*", default=[p[0] for p in PLAN])
    args = ap.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text())
    for exp_id, held_out in PLAN:
        if exp_id not in args.exp:
            continue
        exp_cfg = cfg["experiments"][exp_id]
        df = load_fused(Path(cfg["data"]["fused_dir"]), exp_cfg["archs_needed"])
        for seed in cfg["seeds_multi"]:
            if unit_done(exp_id, held_out, seed):
                log.info(f"[{exp_id}] {unit_name(held_out, seed)} already done, skipping")
                continue
            res = run_unit(exp_id, held_out, seed, cfg, df=df)
            h = res.get("closed_set", {}).get("hash_level", {}).get("macro_f1")
            log.info(f"[{exp_id}] {unit_name(held_out, seed)} hash macro-F1={h} "
                     f"open-set hash AUROC={res.get('open_set', {}).get('hash_level', {}).get('known_unknown_auroc')}")
        del df
        gc.collect()


if __name__ == "__main__":
    main()
