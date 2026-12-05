"""
utils.py — Shared utilities for the IDS benchmark pipeline.

Provides:
  - set_seed(seed)         : reproducible seeding
  - load_config(path)      : YAML config loader
  - get_logger(name)       : loguru logger
  - Timer                  : context manager for timing
  - make_dirs(exp_name)    : create results + processed dirs
  - save_json / load_json  : lightweight dict persistence
"""

import os
import json
import time
import random
import numpy as np
import yaml
from pathlib import Path
from loguru import logger as _base_logger
from typing import Any, Optional

# ──────────────────────────────────────────────────────────
# Seeding
# ──────────────────────────────────────────────────────────

def set_seed(seed: int = 42) -> None:
    """Set seeds for Python, NumPy, and PyTorch (if available) for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import torch
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    except ImportError:
        pass


# ──────────────────────────────────────────────────────────
# Config
# ──────────────────────────────────────────────────────────

def load_config(path: str = "config.yaml") -> dict:
    """Load YAML config file and return as a nested dict."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Config not found: {path}")
    with open(path, "r") as f:
        cfg = yaml.safe_load(f)
    return cfg


# ──────────────────────────────────────────────────────────
# Logger
# ──────────────────────────────────────────────────────────

def get_logger(name: str, log_file: Optional[str] = None):
    """
    Return a loguru logger tagged with the module name.
    Optionally also write to a file.
    """
    _base_logger.remove()
    fmt = "<green>{time:YYYY-MM-DD HH:mm:ss}</green> | <level>{level:<8}</level> | <cyan>{extra[name]}</cyan> | {message}"
    _base_logger.add(lambda msg: print(msg, end=""), format=fmt, colorize=True, level="DEBUG")
    if log_file:
        _base_logger.add(log_file, format=fmt, level="DEBUG", rotation="10 MB")
    return _base_logger.bind(name=name)


# ──────────────────────────────────────────────────────────
# Timer
# ──────────────────────────────────────────────────────────

class Timer:
    """
    Context manager for measuring wall-clock time.

    Usage:
        with Timer() as t:
            ... code ...
        print(f"Elapsed: {t.elapsed:.2f}s")
    """
    def __enter__(self):
        self._start = time.perf_counter()
        self.elapsed = 0.0
        return self

    def __exit__(self, *args):
        self.elapsed = time.perf_counter() - self._start

    def __str__(self):
        return f"{self.elapsed:.3f}s"


# ──────────────────────────────────────────────────────────
# Directory helpers
# ──────────────────────────────────────────────────────────


def safe_n_jobs(fraction: float = 0.80) -> int:
    """
    Return number of CPU workers capped at `fraction` of total cores.
    Default: 80% → leaves headroom for the OS, GPU driver, and system tasks.
    Never returns less than 1.

    Example: 28-core machine → safe_n_jobs(0.80) = 22
    """
    import os
    total = os.cpu_count() or 1
    return max(1, int(total * fraction))


# ──────────────────────────────────────────────────────────

def make_dirs(experiment_name: str, base: str = ".") -> dict:
    """
    Create processed data + results directories for a given experiment.

    Returns a dict of all created paths.
    """
    base = Path(base)
    dirs = {
        "processed": base / "data" / "processed" / experiment_name,
        "metrics":   base / "results" / "metrics",
        "figures":   base / "results" / "figures",
    }
    for d in dirs.values():
        d.mkdir(parents=True, exist_ok=True)
    return {k: str(v) for k, v in dirs.items()}


# ──────────────────────────────────────────────────────────
# JSON helpers
# ──────────────────────────────────────────────────────────

def save_json(obj: Any, path: str) -> None:
    """Save a dict or list to a JSON file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(obj, f, indent=2, default=str)


def load_json(path: str) -> Any:
    """Load a JSON file and return its contents."""
    with open(path, "r") as f:
        return json.load(f)


# ──────────────────────────────────────────────────────────
# Smoke test
# ──────────────────────────────────────────────────────────

if __name__ == "__main__":
    set_seed(42)
    cfg = load_config("config.yaml")
    log = get_logger("utils")
    log.info(f"Config loaded — experiment: {cfg['experiment']}, seed: {cfg['seed']}")

    with Timer() as t:
        time.sleep(0.1)
    log.info(f"Timer works — elapsed: {t}")

    dirs = make_dirs("test_run")
    log.info(f"Dirs created: {dirs}")

    save_json({"hello": "world", "seed": 42}, "results/metrics/test.json")
    data = load_json("results/metrics/test.json")
    log.info(f"JSON round-trip OK: {data}")

    log.success("utils.py smoke test passed ✓")
