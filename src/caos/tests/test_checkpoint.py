"""
Unit tests for checkpoint.py — the property under test is the one the
pause/resume feature exists for: a unit computed once is never recomputed
on a later call, and force=True bypasses that.
"""
import shutil
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # src/
from caos import checkpoint as ckpt


@pytest.fixture(autouse=True)
def isolated_checkpoint_root(tmp_path, monkeypatch):
    """Redirect CHECKPOINT_ROOT/RESULTS_ROOT to a temp dir so tests never
    touch the real results/caos/ directory."""
    fake_root = tmp_path / "results" / "caos"
    monkeypatch.setattr(ckpt, "RESULTS_ROOT", fake_root)
    monkeypatch.setattr(ckpt, "CHECKPOINT_ROOT", fake_root / "checkpoints")
    yield
    shutil.rmtree(tmp_path, ignore_errors=True)


def test_load_unit_missing_returns_none():
    assert ckpt.load_unit("E_test", "seed_42") is None


def test_save_and_load_unit_roundtrip():
    data = {"seed": 42, "macro_f1": 0.55, "nested": {"a": [1, 2, 3]}}
    ckpt.save_unit("E_test", "seed_42", data)
    loaded = ckpt.load_unit("E_test", "seed_42")
    assert loaded == data


def test_run_or_resume_unit_calls_run_fn_once_then_caches():
    calls = []

    def run_fn():
        calls.append(1)
        return {"result": "computed"}

    r1 = ckpt.run_or_resume_unit("E_test", "seed_42", run_fn)
    r2 = ckpt.run_or_resume_unit("E_test", "seed_42", run_fn)
    assert r1 == r2 == {"result": "computed"}
    assert len(calls) == 1  # run_fn only actually executed once


def test_run_or_resume_unit_force_recomputes():
    calls = []

    def run_fn():
        calls.append(1)
        return {"call_number": len(calls)}

    r1 = ckpt.run_or_resume_unit("E_test", "seed_42", run_fn)
    r2 = ckpt.run_or_resume_unit("E_test", "seed_42", run_fn, force=True)
    assert r1["call_number"] == 1
    assert r2["call_number"] == 2
    assert len(calls) == 2


def test_different_units_are_independent():
    def run_fn_a():
        return {"who": "a"}

    def run_fn_b():
        return {"who": "b"}

    ra = ckpt.run_or_resume_unit("E_test", "seed_42", run_fn_a)
    rb = ckpt.run_or_resume_unit("E_test", "seed_43", run_fn_b)
    assert ra["who"] == "a"
    assert rb["who"] == "b"


def test_different_experiments_are_independent():
    def run_fn():
        return {"marker": "unique"}

    ckpt.run_or_resume_unit("E_one", "seed_42", run_fn)
    calls = []

    def run_fn_2():
        calls.append(1)
        return {"marker": "unique"}

    ckpt.run_or_resume_unit("E_two", "seed_42", run_fn_2)
    assert len(calls) == 1  # E_two's checkpoint didn't exist, so it DID run


def test_experiment_is_complete_false_when_missing():
    assert ckpt.experiment_is_complete("E_never_run") is False


def test_experiment_is_complete_true_after_writing_result():
    path = ckpt.experiment_result_path("E_done")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("[]")
    assert ckpt.experiment_is_complete("E_done") is True


def test_clean_checkpoints_removes_unit_files():
    ckpt.save_unit("E_test", "seed_42", {"a": 1})
    ckpt.save_unit("E_test", "seed_43", {"a": 2})
    n = ckpt.clean_checkpoints("E_test")
    assert n == 2
    assert ckpt.load_unit("E_test", "seed_42") is None
    assert ckpt.load_unit("E_test", "seed_43") is None


def test_clean_checkpoints_on_nonexistent_is_noop():
    assert ckpt.clean_checkpoints("E_never_had_checkpoints") == 0


def test_prediction_path_nests_under_predictions_root():
    p = ckpt.prediction_path("E_test", "seed_42")
    assert p == ckpt.PREDICTIONS_ROOT / "E_test" / "seed_42.npz"


def test_run_or_resume_unit_recomputes_when_required_artifact_missing(tmp_path):
    """A JSON checkpoint whose required artifact (e.g. a prediction .npz)
    doesn't exist must be treated as incomplete — this is what protects
    E1-E5b's schema change (added pred_path) from silently resuming from
    OLD-schema checkpoints that never wrote one."""
    calls = []

    def run_fn():
        calls.append(1)
        artifact = tmp_path / "some_artifact.npz"
        np.savez(artifact, x=np.zeros(1))  # a real, loadable npz (truncated files are rejected)
        return {"call_number": len(calls)}

    missing_artifact = tmp_path / "some_artifact.npz"
    r1 = ckpt.run_or_resume_unit("E_test", "seed_42", run_fn,
                                  required_artifacts=[str(missing_artifact)])
    assert r1["call_number"] == 1
    assert missing_artifact.exists()

    # Second call: checkpoint exists AND its artifact exists -> resumes, no recompute.
    r2 = ckpt.run_or_resume_unit("E_test", "seed_42", run_fn,
                                  required_artifacts=[str(missing_artifact)])
    assert r2["call_number"] == 1
    assert len(calls) == 1

    # Now delete the artifact behind the checkpoint's back and retry: must recompute.
    missing_artifact.unlink()
    r3 = ckpt.run_or_resume_unit("E_test", "seed_42", run_fn,
                                  required_artifacts=[str(missing_artifact)])
    assert r3["call_number"] == 2
    assert len(calls) == 2


def test_run_or_resume_unit_without_required_artifacts_ignores_missing_files():
    """Backward compatibility: omitting required_artifacts (the default)
    behaves exactly as before — checkpoint existence alone is sufficient."""
    calls = []

    def run_fn():
        calls.append(1)
        return {"result": "computed"}

    r1 = ckpt.run_or_resume_unit("E_test", "seed_42", run_fn)
    r2 = ckpt.run_or_resume_unit("E_test", "seed_42", run_fn)
    assert r1 == r2
    assert len(calls) == 1
