"""
compute_queue.py — pausable, reboot-safe sequential runner for resumable compute units.

Guarantees
  * One unit at a time, each in a fresh child process (memory returns to the OS).
  * "Done" is derived from the unit's output files (atomic writes, see atomic_io.py),
    so nothing is lost or duplicated by a pause, kill, power cut or reboot:
    relaunching the same command continues with the first unfinished unit.
  * At most one queue runs at a time (PID lock).

Control files in <queue_dir> (default results/caos/queue/):
  PAUSE  finish the current unit, then stop (state "paused"); delete it to continue
  STOP   terminate the current unit now and exit (only the in-flight unit is lost)

Usage (cwd = ids-benchmark/):
    python src/caos/compute_queue.py [--jobs archstd_E5b dose_real_E3]
"""
import argparse
import ctypes
import os
import signal
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from caos.atomic_io import atomic_write_json, read_json_or_none  # noqa: E402

DEFAULT_JOBS = ["archstd_E5b", "dose_real_E3", "dose_real_E4"]
MAX_RETRIES = 2


# ── Windows/POSIX helpers (no third-party deps) ────────────────────────────────
class _MEM(ctypes.Structure):
    _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                ("sullAvailExtendedVirtual", ctypes.c_ulonglong)]


class _PWR(ctypes.Structure):
    _fields_ = [("ACLineStatus", ctypes.c_ubyte), ("BatteryFlag", ctypes.c_ubyte),
                ("BatteryLifePercent", ctypes.c_ubyte), ("SystemStatusFlag", ctypes.c_ubyte),
                ("BatteryLifeTime", ctypes.c_ulong), ("BatteryFullLifeTime", ctypes.c_ulong)]


def free_ram_gb() -> float:
    if os.name != "nt":
        return os.sysconf("SC_AVPHYS_PAGES") * os.sysconf("SC_PAGE_SIZE") / 2**30
    m = _MEM()
    m.dwLength = ctypes.sizeof(_MEM)
    ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))
    return m.ullAvailPhys / 2**30


def battery():
    """(on_ac, percent|None). Desktop / unknown -> (True, None)."""
    if os.name != "nt":
        return True, None
    p = _PWR()
    if not ctypes.windll.kernel32.GetSystemPowerStatus(ctypes.byref(p)):
        return True, None
    pct = None if p.BatteryLifePercent == 255 else int(p.BatteryLifePercent)
    return p.ACLineStatus != 0, pct


def pid_alive(pid: int) -> bool:
    if os.name == "nt":
        k32 = ctypes.windll.kernel32
        k32.OpenProcess.restype = ctypes.c_void_p
        h = k32.OpenProcess(0x1000, False, pid)  # PROCESS_QUERY_LIMITED_INFORMATION
        if not h:
            return False
        code = ctypes.c_ulong()
        k32.GetExitCodeProcess(ctypes.c_void_p(h), ctypes.byref(code))
        k32.CloseHandle(ctypes.c_void_p(h))
        return code.value == 259  # STILL_ACTIVE
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


def keep_awake(on: bool):
    if os.name == "nt":  # ES_CONTINUOUS | ES_SYSTEM_REQUIRED
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000001 if on else 0x80000000)


# ── queue ──────────────────────────────────────────────────────────────────────
class Queue:
    def __init__(self, queue_dir, jobs, child_script, units_module, min_free_gb=3.0,
                 min_battery=30, poll_s=1.0, retries=MAX_RETRIES, cwd=None):
        self.dir = Path(queue_dir)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.jobs, self.child_script, self.mod = jobs, str(child_script), units_module
        self.min_free_gb, self.min_battery, self.poll_s, self.retries = min_free_gb, min_battery, poll_s, retries
        self.cwd = cwd
        self.child = None
        self.interrupted = False
        self.times = []

    @property
    def pause_f(self):
        return self.dir / "PAUSE"

    @property
    def stop_f(self):
        return self.dir / "STOP"

    @property
    def lock_f(self):
        return self.dir / "lock.json"

    @property
    def state_f(self):
        return self.dir / "state.json"

    def log(self, msg):
        line = f"{datetime.now():%Y-%m-%d %H:%M:%S} | {msg}"
        print(line, flush=True)
        with open(self.dir / "queue.log", "a", encoding="utf-8") as fh:
            fh.write(line + "\n")

    def state(self, status, **kw):
        prev = read_json_or_none(self.state_f) or {}
        prev.update({"status": status, "updated": time.time(), "pid": os.getpid(),
                     "unit_seconds": self.times, **kw})
        if status in ("paused", "stopped", "complete"):
            prev.pop("unit", None)
        atomic_write_json(self.state_f, prev)

    # lock ---------------------------------------------------------------
    def acquire(self) -> bool:
        cur = read_json_or_none(self.lock_f, quarantine=False)
        if cur and cur.get("pid") != os.getpid() and pid_alive(int(cur["pid"])):
            return False
        atomic_write_json(self.lock_f, {"pid": os.getpid(), "started": time.time()})
        return True

    def release(self):
        cur = read_json_or_none(self.lock_f, quarantine=False)
        if cur and cur.get("pid") == os.getpid():
            try:
                self.lock_f.unlink()
            except OSError:
                pass

    # signals ------------------------------------------------------------
    def install_handlers(self):
        def _h(*_):
            self.interrupted = True
            self.kill_child()

        for name in ("SIGINT", "SIGTERM", "SIGBREAK"):
            if hasattr(signal, name):
                try:
                    signal.signal(getattr(signal, name), _h)
                except (ValueError, OSError):
                    pass
        if os.name == "nt":  # console close / logoff / shutdown
            handler_t = ctypes.WINFUNCTYPE(ctypes.c_int, ctypes.c_ulong)

            def _win(ev):
                if ev in (2, 5, 6):
                    _h()
                    time.sleep(2)
                    return 1
                return 0

            self._win_handler = handler_t(_win)  # keep a reference alive
            ctypes.windll.kernel32.SetConsoleCtrlHandler(self._win_handler, 1)

    def kill_child(self):
        c = self.child
        if c and c.poll() is None:
            try:
                c.terminate()
                c.wait(timeout=15)
            except Exception:
                c.kill()

    # core ---------------------------------------------------------------
    def _pending(self):
        import importlib
        m = importlib.import_module(self.mod)
        return {j: m.pending(j) for j in self.jobs}

    def _guards(self):
        """Reason string when the next unit must NOT start now, else None."""
        ac, pct = battery()
        if not ac and (pct is None or pct < self.min_battery):
            return f"on battery ({pct}%)"
        waited = 0.0
        while free_ram_gb() < self.min_free_gb:
            if waited >= 600 or self.interrupted or self.stop_f.exists():
                return f"free RAM {free_ram_gb():.1f} GB < {self.min_free_gb} GB"
            time.sleep(5)
            waited += 5
        return None

    def run_unit(self, job, unit) -> bool:
        for attempt in range(1, self.retries + 2):
            t0 = time.time()
            self.state("running", job=job, unit=unit, attempt=attempt, unit_started=t0)
            self.log(f"START {job} {unit} (attempt {attempt})")
            self.child = subprocess.Popen([sys.executable, self.child_script, "run", job, unit], cwd=self.cwd,
                                          creationflags=0x08000000 if os.name == "nt" else 0)  # no console window
            while self.child.poll() is None:
                if self.stop_f.exists() or self.interrupted:
                    self.kill_child()
                    self.log(f"ABORT {job} {unit} (stop/interrupt); only this unit is lost")
                    return False
                time.sleep(self.poll_s)
            rc = self.child.returncode
            if rc == 0:
                dt = time.time() - t0
                self.times.append(round(dt, 1))
                self.log(f"DONE  {job} {unit} in {dt:.0f}s")
                return True
            self.log(f"FAIL  {job} {unit} rc={rc}")
        self.state("failed", job=job, unit=unit, reason=f"unit failed {self.retries + 1}x")
        return False

    def run(self) -> str:
        if not self.acquire():
            self.log("another queue is already running; exiting")
            return "locked"
        keep_awake(True)
        self.install_handlers()
        try:
            self.log(f"queue start; jobs={self.jobs}")
            for job in self.jobs:
                for unit in self._pending()[job]:
                    if self.stop_f.exists() or self.interrupted:
                        self.state("stopped")
                        self.log("stopped")
                        return "stopped"
                    if self.pause_f.exists():
                        self.state("paused")
                        self.log("paused (PAUSE present)")
                        return "paused"
                    why = self._guards()
                    if why:
                        self.pause_f.write_text(f"auto-pause: {why}\n")
                        self.state("paused", reason=why)
                        self.log(f"auto-paused: {why}")
                        return "paused"
                    if not self.run_unit(job, unit):
                        if self.interrupted or self.stop_f.exists():
                            self.state("stopped")
                            return "stopped"
                        return "failed"
            self.state("complete")
            self.log("all units complete")
            return "complete"
        finally:
            keep_awake(False)
            self.release()


def main():
    here = Path(__file__).resolve()
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--jobs", nargs="*", default=DEFAULT_JOBS)
    ap.add_argument("--queue-dir", default="results/caos/queue")
    ap.add_argument("--min-free-gb", type=float, default=3.0)
    ap.add_argument("--min-battery", type=int, default=30)
    a = ap.parse_args()
    q = Queue(a.queue_dir, a.jobs, here.with_name("compute_unit.py"), "caos.compute_unit",
              a.min_free_gb, a.min_battery)
    sys.exit({"complete": 0, "paused": 0, "stopped": 0, "locked": 3, "failed": 2}[q.run()])


if __name__ == "__main__":
    main()
