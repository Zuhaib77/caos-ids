"""
compute_unit.py — registry of resumable compute jobs and a one-unit runner.

A job is a list of independent units. A unit is DONE iff its output files exist
and parse (never a separate bookkeeping flag), so interrupted work can always be
re-derived from disk. Each unit runs in its own process (see compute_queue.py),
so memory is returned to the OS after every training run.

CLI (cwd = ids-benchmark/):
    python src/caos/compute_unit.py list
    python src/caos/compute_unit.py status
    python src/caos/compute_unit.py run <job> <unit>
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from caos.atomic_io import atomic_write_json, npz_is_valid, read_json_or_none  # noqa: E402

CONFIG = "config_caos.yaml"
SEEDS_ARCHSTD = (42, 43, 44, 45, 46)
DOSE_K = (0, 44, 60, 200)
DOSE_SEEDS = (42, 43, 44, 45, 46)
RAND_K = (44, 200)  # control: remove k RANDOM features instead of the k most architecture-identifying
DOSE_ROOT = Path("results/caos/dose_response_real")
DOSE_TAG = {"E3_unseen_x86": "E3", "E4_unseen_mips": "E4"}
DOSE_OUT = DOSE_ROOT / "E3_unseen_x86"  # kept for backward compatibility
PRED = Path("results/caos/predictions")
RAW_FUSED = Path("data/caos_raw/fused_raw")
RAW_SCHEMA = Path("data/caos_raw/schema_raw.json")
LEAK_CSV = Path("results/caos/arch_leakage_scores.csv")


def _archstd_units():
    return [f"family_DarkNexus__seed_{s}" for s in SEEDS_ARCHSTD]


def _dose_units():
    return ([f"k{k}__seed_{s}" for k in DOSE_K for s in DOSE_SEEDS]
            + [f"rand{k}__seed_{s}" for k in RAND_K for s in DOSE_SEEDS])


def parse_dose_unit(unit: str):
    """-> (kind, k, seed); kind 'k' = leakage-ranked removal, 'rand' = random-removal control."""
    head, s = unit.split("__")
    kind = "rand" if head.startswith("rand") else "k"
    return kind, int(head[len(kind):]), int(s.split("_")[1])


def _archstd_done(unit):
    from caos import run_arch_std as ra
    held, seed = unit.split("__seed_")
    return ra.unit_done("E5b_unseen_arch_family", held.replace("family_", ""), int(seed))


def _dose_paths(unit, exp_id="E3_unseen_x86"):
    kind, k, seed = parse_dose_unit(unit)
    tag = DOSE_TAG[exp_id]
    return DOSE_ROOT / exp_id / f"{unit}.json", PRED / f"dose_real_{tag}__{kind}{k}" / f"seed_{seed}.npz"


def _dose_done(unit, exp_id="E3_unseen_x86"):
    j, n = _dose_paths(unit, exp_id)
    return read_json_or_none(j) is not None and npz_is_valid(n)


def _run_archstd(unit):
    import yaml
    from caos import run_arch_std as ra
    cfg = yaml.safe_load(Path(CONFIG).read_text())
    held, seed = unit.split("__seed_")
    ra.run_unit("E5b_unseen_arch_family", held.replace("family_", ""), int(seed), cfg)


def _run_dose(unit, exp_id="E3_unseen_x86"):
    import numpy as np
    import pandas as pd
    import yaml
    from caos.run_experiments import _base_train_cfg, _resolve_split_kwargs
    from caos.schema import filter_schema_top_k
    from caos.train_caos import build_split, load_fused, train_one_run

    kind, k, seed = parse_dose_unit(unit)
    cfg = yaml.safe_load(Path(CONFIG).read_text())
    exp_cfg = cfg["experiments"][exp_id]
    leak = pd.read_csv(LEAK_CSV)
    if kind == "rand":  # random ranking, fixed per seed: the same random subset for every method/run
        leak["leakage_score"] = np.random.RandomState(7919 + seed).rand(len(leak))
    schema_k, removed = filter_schema_top_k(json.loads(RAW_SCHEMA.read_text()), leak, k)
    df = load_fused(RAW_FUSED, exp_cfg["archs_needed"])
    missing = [f for f in removed if f not in df.columns]
    assert not missing, f"leakage-ranked features absent from raw data: {missing[:5]}"
    df = df.drop(columns=removed)
    assert df.shape[1] - 3 == schema_k["n_fused_features_final"], "schema/column mismatch"
    known = sorted(df["MalwareFamily"].unique())
    split = build_split(df, exp_cfg["split_mode"], seed=seed, **_resolve_split_kwargs(cfg, exp_cfg))
    jpath, npath = _dose_paths(unit, exp_id)
    res, model = train_one_run(df, schema_k, split, known, _base_train_cfg(cfg), seed, pred_path=npath)
    del model
    res.update({"exp_id": exp_id, "kind": kind, "k_removed": k,
                "variant": f"top{k}_leaky_removed" if kind == "k" else f"random{k}_removed",
                "n_features": int(schema_k["n_fused_features_final"])})
    atomic_write_json(jpath, res)  # written last: marks the unit done


JOBS = {
    "archstd_E5b": {"units": _archstd_units, "done": _archstd_done, "run": _run_archstd},
    "dose_real_E3": {"units": _dose_units, "done": _dose_done, "run": _run_dose},
    "dose_real_E4": {"units": _dose_units,
                     "done": lambda u: _dose_done(u, "E4_unseen_mips"),
                     "run": lambda u: _run_dose(u, "E4_unseen_mips")},
}


def pending(job: str):
    j = JOBS[job]
    return [u for u in j["units"]() if not j["done"](u)]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("cmd", choices=["list", "status", "run"])
    ap.add_argument("job", nargs="?")
    ap.add_argument("unit", nargs="?")
    a = ap.parse_args()
    if a.cmd == "list":
        for name, j in JOBS.items():
            print(name, *j["units"]())
    elif a.cmd == "status":
        for name, j in JOBS.items():
            us = j["units"]()
            print(f"{name}: {sum(1 for u in us if j['done'](u))}/{len(us)} done")
    else:
        if a.job not in JOBS or a.unit not in JOBS[a.job]["units"]():
            sys.exit(f"unknown job/unit: {a.job} {a.unit}")
        if JOBS[a.job]["done"](a.unit):
            print("already done")
            return
        JOBS[a.job]["run"](a.unit)
        if not JOBS[a.job]["done"](a.unit):
            sys.exit("unit finished but outputs are incomplete")


if __name__ == "__main__":
    main()
