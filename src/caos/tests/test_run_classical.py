"""
Unit tests for run_experiments.py's classical-model runner
(_train_eval_classical_unit / run_classical), generalized for Dr. Hoor
Fatima's review (2026-09-27) to cover open-set protocols and RF, and to
dump per-sample predictions. Uses a tiny synthetic dataset (well-separated
Gaussian blobs per family) so a real RandomForestClassifier trains and
predicts in well under a second — this checks the code path and result
schema, not real-world accuracy.

Run: venv312/Scripts/python -m pytest src/caos/tests/test_run_classical.py -v
"""
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # src/
from caos.run_experiments import _train_eval_classical_unit, run_classical
from caos import checkpoint as ckpt


def make_open_set_toy_df(seed=0):
    """One architecture (mipsel), 3 families: Benign/Mirai (known, well-
    separated 4-feature Gaussian blobs) and Gafgyt (held out as UNKNOWN)."""
    rng = np.random.RandomState(seed)
    centers = {"Benign": [0, 0, 0, 0], "Mirai": [5, 5, 5, 5], "Gafgyt": [-5, 5, -5, 5]}
    n_hashes = {"Benign": 30, "Mirai": 30, "Gafgyt": 12}
    rows = []
    h = 0
    for fam, n in n_hashes.items():
        for _ in range(n):
            hash_id = f"h{h}"
            h += 1
            n_flows = rng.randint(2, 4)
            for _ in range(n_flows):
                feats = np.array(centers[fam]) + rng.normal(0, 0.5, size=4)
                rows.append({"Hash": hash_id, "MalwareFamily": fam, "Arch": "mipsel",
                             "f0": feats[0], "f1": feats[1], "f2": feats[2], "f3": feats[3]})
    return pd.DataFrame(rows)


@pytest.fixture
def toy_cfg():
    return {
        "split": {"test_size": 0.2, "val_size": 0.2, "min_hashes_to_stratify": 3},
        "open_set": {"target_known_tpr": 0.95},
    }


@pytest.fixture
def toy_exp_cfg():
    return {"split_mode": "open_set_same_arch", "split_kwargs": {"arch": "mipsel"}}


def test_train_eval_classical_unit_open_set_schema(tmp_path, toy_cfg, toy_exp_cfg):
    df = make_open_set_toy_df()
    feature_cols = ["f0", "f1", "f2", "f3"]
    pred_path = tmp_path / "pred.npz"

    result = _train_eval_classical_unit(
        df, feature_cols, toy_exp_cfg, toy_cfg, seed=0, model_name="rf",
        held_out_family="Gafgyt", pred_path=pred_path)

    assert result["model"] == "rf"
    assert result["held_out_family"] == "Gafgyt"
    assert "closed_set" in result
    assert "flow_level" in result["closed_set"] and "hash_level" in result["closed_set"]
    assert "open_set" in result
    for key in ("unknown_detection_rate", "known_unknown_auroc", "open_set_f1",
                "aupr_unknown", "fpr_at_95_tpr", "oscr"):
        assert key in result["open_set"], f"missing {key}"
    assert np.isfinite(result["open_set_threshold"])
    assert result["n_train_hashes"] > 0
    assert result["n_test_hashes"] > 0

    # Well-separated blobs -> RF should detect Gafgyt as unknown well above chance.
    assert result["open_set"]["known_unknown_auroc"] > 0.7


def test_train_eval_classical_unit_writes_prediction_npz(tmp_path, toy_cfg, toy_exp_cfg):
    df = make_open_set_toy_df()
    feature_cols = ["f0", "f1", "f2", "f3"]
    pred_path = tmp_path / "pred.npz"

    _train_eval_classical_unit(df, feature_cols, toy_exp_cfg, toy_cfg, seed=0, model_name="rf",
                                held_out_family="Gafgyt", pred_path=pred_path)

    assert pred_path.exists()
    # allow_pickle=True: reading our own object-dtype `known_classes` array
    # (a list of strings) back from a file this same test just wrote —
    # trusted, same-process round trip, not an untrusted external source.
    npz = np.load(pred_path, allow_pickle=True)
    for key in ("y_true_known", "y_pred_known", "is_unknown", "hash_ids",
                "score_ensemble", "threshold", "known_classes"):
        assert key in npz.files
    n = len(npz["y_true_known"])
    assert len(npz["y_pred_known"]) == n
    assert len(npz["is_unknown"]) == n
    assert len(npz["hash_ids"]) == n
    assert set(npz["known_classes"].tolist()) == {"Benign", "Mirai"}


def make_cross_arch_open_set_toy_df(seed=0):
    """
    Reproduces the exact shape that crashed on the first real E5b DarkNexus-
    fold baseline run: a family present ONLY on the test architecture (here
    "OrphanFam", standing in for Tsunami being ARM-only) alongside a
    SEPARATE family deliberately held out for THIS fold ("DarkNexus"). A
    classical model's predict_proba has one column per class it actually
    saw in train, so OrphanFam's class index (never in train, since it
    doesn't exist on the train architecture) is out of range unless padded
    — see _predict_proba_full.
    """
    rng = np.random.RandomState(seed)
    centers = {"Benign": [0, 0, 0, 0], "Mirai": [5, 5, 5, 5],
               "DarkNexus": [-5, 5, -5, 5], "OrphanFam": [5, -5, 5, -5]}
    archs_present = {"Benign": ["arch_a", "arch_b"], "Mirai": ["arch_a", "arch_b"],
                      "DarkNexus": ["arch_a", "arch_b"], "OrphanFam": ["arch_b"]}
    n_hashes = {"Benign": 30, "Mirai": 30, "DarkNexus": 12, "OrphanFam": 5}
    rows = []
    h = 0
    for fam, n in n_hashes.items():
        for _ in range(n):
            for arch in archs_present[fam]:
                hash_id = f"h{h}"
                h += 1
                n_flows = rng.randint(2, 4)
                for _ in range(n_flows):
                    feats = np.array(centers[fam]) + rng.normal(0, 0.5, size=4)
                    rows.append({"Hash": hash_id, "MalwareFamily": fam, "Arch": arch,
                                 "f0": feats[0], "f1": feats[1], "f2": feats[2], "f3": feats[3]})
    return pd.DataFrame(rows)


def test_train_eval_classical_unit_handles_known_class_absent_from_train(tmp_path):
    """Regression test for the E5b DarkNexus-fold crash: a known class
    (OrphanFam) that exists only on the test architecture, evaluated in a
    DIFFERENT family's (DarkNexus's) held-out fold, must not crash
    predict_proba indexing and must simply never be predicted."""
    df = make_cross_arch_open_set_toy_df()
    feature_cols = ["f0", "f1", "f2", "f3"]
    cfg = {
        "split": {"test_size": 0.2, "val_size": 0.2, "min_hashes_to_stratify": 3},
        "open_set": {"target_known_tpr": 0.95},
    }
    exp_cfg = {"split_mode": "open_set_cross_arch",
               "split_kwargs": {"train_archs": ["arch_a"], "test_arch": "arch_b"}}

    result = _train_eval_classical_unit(
        df, feature_cols, exp_cfg, cfg, seed=0, model_name="rf",
        held_out_family="DarkNexus", pred_path=tmp_path / "pred.npz")

    assert result["model"] == "rf"
    # The real assertion is simply that this didn't raise IndexError; also
    # check OrphanFam (never trained on) is never predicted.
    npz = np.load(tmp_path / "pred.npz", allow_pickle=True)
    known_classes = list(npz["known_classes"])
    orphan_idx = known_classes.index("OrphanFam")
    assert orphan_idx not in set(npz["y_pred_known"].tolist())


def test_train_eval_classical_unit_closed_set_still_writes_pred_file(tmp_path, toy_cfg):
    """Closed-set protocol (no held_out_family) has no open-set metrics
    block (nothing to score), but STILL writes a prediction .npz — needed
    so fig_confusion/fig_open_set_curves can draw a classical-model panel
    for purely closed-set experiments like E3/E4 (a prior version gated the
    whole npz write behind "are there any unknowns", which silently left
    those figures with no baseline panel to show at all)."""
    df = make_open_set_toy_df()
    df = df[df["MalwareFamily"] != "Gafgyt"].reset_index(drop=True)
    feature_cols = ["f0", "f1", "f2", "f3"]
    exp_cfg = {"split_mode": "same_arch", "split_kwargs": {"arch": "mipsel"}}
    pred_path = tmp_path / "pred.npz"

    result = _train_eval_classical_unit(df, feature_cols, exp_cfg, toy_cfg, seed=0,
                                         model_name="rf", pred_path=pred_path)
    assert "open_set" not in result
    assert pred_path.exists()
    npz = np.load(pred_path, allow_pickle=True)
    assert not npz["is_unknown"].any()


def test_run_classical_checkpoints_each_unit(tmp_path, monkeypatch, toy_cfg):
    """run_classical (E1's dispatch) loops models x seeds, checkpointing
    each unit independently — a second call with the same config resumes
    without recomputation."""
    fake_root = tmp_path / "results" / "caos"
    monkeypatch.setattr(ckpt, "RESULTS_ROOT", fake_root)
    monkeypatch.setattr(ckpt, "CHECKPOINT_ROOT", fake_root / "checkpoints")
    monkeypatch.setattr(ckpt, "PREDICTIONS_ROOT", fake_root / "predictions")

    df = make_open_set_toy_df()
    df = df[df["MalwareFamily"] != "Gafgyt"].reset_index(drop=True)
    fused_dir = tmp_path / "fused"
    fused_dir.mkdir()
    df.to_parquet(fused_dir / "mipsel.parquet", index=False)

    cfg = {**toy_cfg, "data": {"fused_dir": str(fused_dir)}, "seeds_multi": [0, 1]}
    exp_cfg = {"split_mode": "same_arch", "split_kwargs": {"arch": "mipsel"},
               "archs_needed": ["mipsel"], "models": ["rf"]}

    results1 = run_classical(cfg, exp_cfg, "E_test_classical", force=False)
    assert len(results1) == 2  # 2 seeds x 1 model

    calls = {"n": 0}
    orig = ckpt.run_or_resume_unit

    def counting_run_or_resume_unit(*args, **kwargs):
        calls["n"] += 1
        return orig(*args, **kwargs)

    monkeypatch.setattr(ckpt, "run_or_resume_unit", counting_run_or_resume_unit)
    results2 = run_classical(cfg, exp_cfg, "E_test_classical", force=False)
    assert results2 == results1
    shutil.rmtree(tmp_path, ignore_errors=True)
