"""Pause / stop / resume / crash-safety tests for the compute queue (fake units, no GPU)."""
import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from caos import atomic_io
from caos.compute_queue import Queue, pid_alive
from caos.schema import filter_schema_by_leakage, filter_schema_top_k, rank_features_by_leakage

FAKE = Path(__file__).with_name("fake_jobs.py")


@pytest.fixture
def env(tmp_path, monkeypatch):
    (tmp_path / "out").mkdir()
    monkeypatch.setenv("CAOS_FAKE_DIR", str(tmp_path))
    monkeypatch.setenv("CAOS_FAKE_SLEEP", "0.2")
    for k in ("CAOS_FAKE_PAUSE_AT", "CAOS_FAKE_FAIL"):
        monkeypatch.delenv(k, raising=False)
    return tmp_path


def make_queue(root, **kw):
    kw.setdefault("poll_s", 0.05)
    kw.setdefault("min_free_gb", 0.0)
    kw.setdefault("min_battery", 0)
    return Queue(root / "queue", ["fake"], FAKE, "caos.tests.fake_jobs", **kw)


def runs(root):
    p = root / "runs.log"
    return p.read_text().split() if p.exists() else []


# ── atomic IO ──────────────────────────────────────────────────────────────────
def test_atomic_write_survives_crash_before_replace(tmp_path, monkeypatch):
    target = tmp_path / "r.json"
    atomic_io.atomic_write_json(target, {"v": 1})

    def boom(*a, **k):
        raise OSError("power cut")

    monkeypatch.setattr(atomic_io.os, "replace", boom)
    with pytest.raises(OSError):
        atomic_io.atomic_write_json(target, {"v": 2})
    monkeypatch.undo()
    assert json.loads(target.read_text()) == {"v": 1}          # old file intact
    assert [p.name for p in tmp_path.iterdir()] == ["r.json"]   # no temp litter


def test_truncated_json_is_quarantined_and_treated_missing(tmp_path):
    p = tmp_path / "r.json"
    p.write_text('{"a": [1, 2')
    assert atomic_io.read_json_or_none(p) is None
    assert not p.exists() and (tmp_path / "r.json.corrupt").exists()


def test_npz_validation(tmp_path):
    good, bad = tmp_path / "g.npz", tmp_path / "b.npz"
    atomic_io.atomic_savez_compressed(good, x=np.arange(3), names=np.array(["a"], dtype=object))
    bad.write_bytes(b"PK\x03\x04truncated")
    assert atomic_io.npz_is_valid(good) and not atomic_io.npz_is_valid(bad)
    assert not atomic_io.npz_is_valid(tmp_path / "missing.npz")


# ── queue behaviour ────────────────────────────────────────────────────────────
def test_runs_all_units_once(env):
    assert make_queue(env).run() == "complete"
    assert runs(env) == ["u0", "u1", "u2", "u3", "u4"]
    assert not (env / "queue" / "lock.json").exists()


def test_pause_before_start_runs_nothing_then_resume_finishes(env):
    (env / "queue").mkdir()
    (env / "queue" / "PAUSE").write_text("x")
    assert make_queue(env).run() == "paused" and runs(env) == []
    (env / "queue" / "PAUSE").unlink()
    assert make_queue(env).run() == "complete" and runs(env) == [f"u{i}" for i in range(5)]


def test_pause_mid_run_finishes_current_unit_and_resume_does_not_repeat(env, monkeypatch):
    monkeypatch.setenv("CAOS_FAKE_PAUSE_AT", "u1")
    assert make_queue(env).run() == "paused"
    assert runs(env) == ["u0", "u1"]                                   # u1 completed, u2 not started
    assert json.loads((env / "out" / "u1.json").read_text()) == {"unit": "u1"}
    (env / "queue" / "PAUSE").unlink()
    monkeypatch.delenv("CAOS_FAKE_PAUSE_AT")
    assert make_queue(env).run() == "complete"
    assert runs(env) == ["u0", "u1", "u2", "u3", "u4"]                 # no unit ran twice


def test_stop_terminates_unit_and_only_it_is_lost(env, monkeypatch):
    monkeypatch.setenv("CAOS_FAKE_SLEEP", "30")
    q = make_queue(env)
    threading.Timer(1.5, lambda: (env / "queue" / "STOP").write_text("x")).start()
    t0 = time.time()
    assert q.run() == "stopped" and time.time() - t0 < 15
    assert not (env / "out" / "u0.json").exists()                      # no partial output
    (env / "queue" / "STOP").unlink()
    monkeypatch.setenv("CAOS_FAKE_SLEEP", "0.1")
    assert make_queue(env).run() == "complete"


def test_partial_output_is_not_counted_as_done(env):
    (env / "out" / "u0.json").write_text('{"unit": "u')               # simulated torn write
    (env / "out" / "u1.json").write_text('{"unit": "u1"}')            # genuinely finished
    assert make_queue(env).run() == "complete"
    assert runs(env) == ["u0", "u2", "u3", "u4"]


def test_failure_is_retried_then_queue_stops_with_reason(env, monkeypatch):
    monkeypatch.setenv("CAOS_FAKE_FAIL", "u2")
    q = make_queue(env, retries=1)
    assert q.run() == "failed"
    assert runs(env).count("u2") == 2 and "u3" not in runs(env)
    st = json.loads((env / "queue" / "state.json").read_text())
    assert st["status"] == "failed" and st["unit"] == "u2"


def test_lock_blocks_second_queue_and_stale_lock_is_taken_over(env):
    sleeper = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"])
    try:
        (env / "queue").mkdir()
        (env / "queue" / "lock.json").write_text(json.dumps({"pid": sleeper.pid}))
        assert pid_alive(sleeper.pid)
        assert make_queue(env).run() == "locked" and runs(env) == []
    finally:
        sleeper.kill()
        sleeper.wait()
    assert not pid_alive(sleeper.pid)
    assert make_queue(env).run() == "complete"                         # dead pid -> stale lock ignored


def test_low_battery_or_ram_guard_auto_pauses(env, monkeypatch):
    monkeypatch.setattr("caos.compute_queue.battery", lambda: (False, 10))
    q = make_queue(env, min_battery=30)
    assert q.run() == "paused" and runs(env) == []
    assert "battery" in (env / "queue" / "PAUSE").read_text()


# ── top-k leakage schema ───────────────────────────────────────────────────────
def _toy():
    schema = {"pcap_features": ["p1", "p2"], "sar_passthrough_features": ["s1", "s2"],
              "sar_indexed_bases": ["b"], "sar_indexed_expanded_features": ["b__sum", "b__mean", "b__max"]}
    leak = pd.DataFrame({"feature": ["p1", "p2", "s1", "s2", "b__sum", "b__mean", "b__max"],
                         "leakage_score": [0.1, 0.99, 0.5, 0.97, 0.9, 0.2, 0.3]})
    return schema, leak


def test_top_k_removes_exactly_k_in_rank_order():
    schema, leak = _toy()
    assert rank_features_by_leakage(leak)[:3] == ["p2", "s2", "b__sum"]
    new, removed = filter_schema_top_k(schema, leak, 3)
    assert removed == ["p2", "s2", "b__sum"]
    assert new["pcap_features"] == ["p1"] and new["sar_passthrough_features"] == ["s1"]
    assert new["n_fused_features_final"] == 7 - 3
    assert schema["pcap_features"] == ["p1", "p2"]                     # input not mutated
    assert filter_schema_top_k(schema, leak, 0)[0]["n_fused_features_final"] == 7


@pytest.mark.skipif(not Path("results/caos/arch_leakage_scores.csv").exists()
                    or not Path("data/caos_raw/schema_raw.json").exists(), reason="project data absent")
def test_top_44_equals_reported_threshold_schema():
    raw = json.loads(Path("data/caos_raw/schema_raw.json").read_text())
    leak = pd.read_csv("results/caos/arch_leakage_scores.csv")
    reported = json.loads(Path("data/caos/schema.json").read_text())
    new, removed = filter_schema_top_k(raw, leak, 44)
    assert len(removed) == 44 and new["n_fused_features_final"] == reported["n_fused_features_final"] == 377
    assert new["pcap_features"] == reported["pcap_features"]
    assert new["sar_passthrough_features"] == reported["sar_passthrough_features"]
    assert new["sar_indexed_expanded_features"] == reported["sar_indexed_expanded_features"]
    assert set(removed) == set(filter_schema_by_leakage(raw, leak, 0.85)["arch_leakage_filter"]["excluded_features"])


def test_dose_unit_names_parse_and_cover_control():
    from caos.compute_unit import _dose_units, parse_dose_unit
    assert parse_dose_unit("k44__seed_42") == ("k", 44, 42)
    assert parse_dose_unit("rand200__seed_46") == ("rand", 200, 46)
    units = _dose_units()
    assert len(units) == len(set(units)) == 30
    assert sum(u.startswith("rand") for u in units) == 10
