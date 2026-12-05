"""
compute_ctl.py — control and inspect the compute queue (cwd = ids-benchmark/).

    python src/caos/compute_ctl.py status   progress, current unit, ETA, RAM, power
    python src/caos/compute_ctl.py pause    finish the current unit, then stop
    python src/caos/compute_ctl.py stop     terminate the current unit now (it restarts later)
    python src/caos/compute_ctl.py resume   clear PAUSE/STOP and launch the queue detached
"""
import argparse
import statistics
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from caos import compute_queue as cq  # noqa: E402
from caos.atomic_io import read_json_or_none  # noqa: E402

QDIR = Path("results/caos/queue")


def status():
    import importlib
    m = importlib.import_module("caos.compute_unit")
    total = done = 0
    for name, j in m.JOBS.items():
        us = j["units"]()
        d = sum(1 for u in us if j["done"](u))
        total += len(us)
        done += d
        print(f"  {name}: {d}/{len(us)} done")
    st = read_json_or_none(QDIR / "state.json") or {}
    lock = read_json_or_none(QDIR / "lock.json", quarantine=False)
    alive = bool(lock and cq.pid_alive(int(lock["pid"])))
    flags = [f.name for f in (QDIR / "PAUSE", QDIR / "STOP") if f.exists()]
    reason = f" ({st['reason']})" if st.get("reason") else ""
    print(f"queue process: {'RUNNING pid ' + str(lock['pid']) if alive else 'not running'}"
          f" | last state: {st.get('status', 'never started')}{reason} | flags: {flags or 'none'}")
    if alive and st.get("unit"):
        print(f"current: {st.get('job')} {st['unit']} running {time.time() - st.get('unit_started', time.time()):.0f}s")
    times = st.get("unit_seconds") or []
    if times and done < total:
        med = statistics.median(times)
        print(f"median unit {med:.0f}s -> ETA ~{med * (total - done) / 60:.0f} min")
    ac, pct = cq.battery()
    print(f"free RAM {cq.free_ram_gb():.1f} GB | AC power {ac} | battery {pct}% | {done}/{total} units done overall")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("cmd", choices=["status", "pause", "stop", "resume"])
    a = ap.parse_args()
    QDIR.mkdir(parents=True, exist_ok=True)
    if a.cmd == "status":
        status()
    elif a.cmd == "pause":
        (QDIR / "PAUSE").write_text("manual pause\n")
        print("PAUSE set: the queue stops after the current unit.")
    elif a.cmd == "stop":
        (QDIR / "STOP").write_text("manual stop\n")
        print("STOP set: the current unit is terminated now.")
    else:
        for f in ("PAUSE", "STOP"):
            (QDIR / f).unlink(missing_ok=True)
        lock = read_json_or_none(QDIR / "lock.json", quarantine=False)
        if lock and cq.pid_alive(int(lock["pid"])):
            print(f"queue already running (pid {lock['pid']}); flags cleared.")
            return
        flags = (0x08000000 | 0x00000200) if sys.platform == "win32" else 0  # CREATE_NO_WINDOW | NEW_PROCESS_GROUP (hidden console inherited by units)
        log = open(QDIR / "queue_stdout.log", "a")
        subprocess.Popen([sys.executable, str(Path(__file__).with_name("compute_queue.py"))],
                         stdout=log, stderr=log, creationflags=flags, close_fds=True)
        print("queue launched in the background. Check progress with: compute_ctl status")


if __name__ == "__main__":
    main()
