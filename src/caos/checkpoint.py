"""
checkpoint.py — Per-unit checkpointing for run_experiments.py, so killing a
long-running --all/--exp invocation (to free the machine, or an OOM kill —
see CLAUDE.md's memory-leak fix entry) only loses whatever SINGLE unit (one
seed / one held-out-family+seed / one ablation-variant+seed) was mid-flight
— not the whole experiment, and never anything already in a finished
experiment's results/caos/<exp_id>.json.

Two levels:
  - Experiment-level: if results/caos/<exp_id>.json already exists, the
    whole experiment is skipped (already done) unless --force.
  - Unit-level: each individual training/eval run's result is written to
    results/caos/checkpoints/<exp_id>/<unit_key>.json as soon as it
    completes. On relaunch, any unit whose checkpoint file already exists
    is loaded from disk instead of retrained. Once every unit for an
    experiment is present, run_experiments.py assembles the final
    experiment-level result from the checkpoints, exactly as if it had run
    straight through.

Granularity note: resume happens at unit boundaries (a full training run,
~4-8 min at this project's settings), not mid-epoch. A kill loses at most
one in-progress unit, never a completed one.
"""
import json
from pathlib import Path

from caos.atomic_io import atomic_write_json, npz_is_valid, read_json_or_none

CHECKPOINT_ROOT = Path("results/caos/checkpoints")
RESULTS_ROOT = Path("results/caos")
PREDICTIONS_ROOT = Path("results/caos/predictions")


def unit_checkpoint_path(exp_id: str, unit_key: str) -> Path:
    return CHECKPOINT_ROOT / exp_id / f"{unit_key}.json"


def prediction_path(exp_id: str, unit_key: str) -> Path:
    """Where a unit's per-sample prediction/score dump (.npz) lives — see
    train_caos.py's train_one_run(pred_path=...). Kept in its own tree
    (not alongside the JSON checkpoint) since it's a different artifact
    type and the two can be checked/cleaned independently."""
    return PREDICTIONS_ROOT / exp_id / f"{unit_key}.npz"


def load_unit(exp_id: str, unit_key: str):
    # Unparsable (e.g. half-written before a power cut) -> treated as absent.
    return read_json_or_none(unit_checkpoint_path(exp_id, unit_key))


def save_unit(exp_id: str, unit_key: str, data) -> None:
    atomic_write_json(unit_checkpoint_path(exp_id, unit_key), data)


def run_or_resume_unit(exp_id: str, unit_key: str, run_fn, force: bool = False, log=None,
                        required_artifacts: list = None):
    """
    run_fn: zero-arg callable that performs the actual training/eval and
    returns a JSON-serializable result dict. Called only if no checkpoint
    exists (or force=True); its return value is checkpointed immediately.

    required_artifacts: optional list of paths that must ALSO exist for a
    cached JSON checkpoint to count as complete (e.g. the .npz prediction
    dump from checkpoint.prediction_path — added after some checkpoints
    were already written without one). A checkpoint whose JSON exists but
    whose required artifact is missing is treated as incomplete and
    recomputed, so old-schema checkpoints from before a required artifact
    existed don't get silently resumed-from with that artifact missing.
    """
    if not force:
        cached = load_unit(exp_id, unit_key)
        if cached is not None:
            missing = [p for p in (required_artifacts or [])
                       if not (npz_is_valid(p) if str(p).endswith(".npz") else Path(p).exists())]
            if not missing:
                if log:
                    log.info(f"[{exp_id}] {unit_key}: resuming from checkpoint (skipping retrain)")
                return cached
            if log:
                log.info(f"[{exp_id}] {unit_key}: checkpoint found but missing required "
                         f"artifact(s) {missing} — recomputing")
    result = run_fn()
    save_unit(exp_id, unit_key, result)
    return result


def experiment_result_path(exp_id: str) -> Path:
    return RESULTS_ROOT / f"{exp_id}.json"


def experiment_is_complete(exp_id: str) -> bool:
    return experiment_result_path(exp_id).exists()


def clean_checkpoints(exp_id: str) -> int:
    """Remove an experiment's unit checkpoints (called after its final
    result is successfully assembled and written, or manually via CLI).
    Returns the number of files removed. Safe to call even if none exist."""
    d = CHECKPOINT_ROOT / exp_id
    if not d.exists():
        return 0
    n = 0
    for f in d.glob("*.json"):
        f.unlink()
        n += 1
    try:
        d.rmdir()
    except OSError:
        pass  # non-empty or already gone — harmless
    return n
