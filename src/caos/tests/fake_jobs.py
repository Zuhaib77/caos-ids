"""Fake job registry + child runner used by test_compute_queue.py (not a test itself).

Units u0..u4 of job "fake". A unit is done iff <CAOS_FAKE_DIR>/out/<unit>.json parses.
Env knobs: CAOS_FAKE_SLEEP (seconds per unit), CAOS_FAKE_PAUSE_AT (unit that creates the
PAUSE file while running), CAOS_FAKE_FAIL (unit that always exits 1).
"""
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from caos.atomic_io import atomic_write_json, read_json_or_none  # noqa: E402

UNITS = [f"u{i}" for i in range(5)]


def _dir():
    return Path(os.environ["CAOS_FAKE_DIR"])


def pending(job):
    return [u for u in UNITS if read_json_or_none(_dir() / "out" / f"{u}.json") is None]


def run(job, unit):
    d = _dir()
    with open(d / "runs.log", "a") as fh:
        fh.write(unit + "\n")
    if unit == os.environ.get("CAOS_FAKE_FAIL"):
        sys.exit(1)
    if unit == os.environ.get("CAOS_FAKE_PAUSE_AT"):
        (d / "queue" / "PAUSE").write_text("test\n")
    time.sleep(float(os.environ.get("CAOS_FAKE_SLEEP", "0.2")))
    atomic_write_json(d / "out" / f"{unit}.json", {"unit": unit})


if __name__ == "__main__":
    assert sys.argv[1] == "run"
    run(sys.argv[2], sys.argv[3])
