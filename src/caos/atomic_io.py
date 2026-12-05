"""
atomic_io.py — crash-safe file writes.

Every result the long-running experiments produce is written to a temporary
file in the destination directory, flushed to disk and then moved over the
target with os.replace (atomic on Windows and POSIX). A power cut, a kill or a
reboot therefore leaves either the complete old file or the complete new file,
never a truncated one that a later run would mistake for a finished result.
"""
import io
import json
import os
import tempfile
from pathlib import Path

import numpy as np


def _tmp_in(path: Path, suffix: str = ".tmp"):
    path.parent.mkdir(parents=True, exist_ok=True)
    return tempfile.mkstemp(dir=path.parent, prefix=path.name + ".", suffix=suffix)


def atomic_write_bytes(path, data: bytes) -> None:
    path = Path(path)
    fd, tmp = _tmp_in(path)
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(data)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, path)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


def atomic_write_text(path, text: str, encoding: str = "utf-8") -> None:
    atomic_write_bytes(path, text.encode(encoding))


def atomic_write_json(path, obj, **kw) -> None:
    kw.setdefault("indent", 2)
    kw.setdefault("default", str)
    atomic_write_text(path, json.dumps(obj, **kw))


def atomic_savez_compressed(path, **arrays) -> None:
    buf = io.BytesIO()
    np.savez_compressed(buf, **arrays)
    atomic_write_bytes(path, buf.getvalue())


def read_json_or_none(path, quarantine: bool = True):
    """Parsed JSON, or None when the file is absent or unparsable. An unparsable
    file is renamed to <name>.corrupt so it is recomputed, never trusted."""
    path = Path(path)
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (ValueError, OSError):
        if quarantine:
            try:
                os.replace(path, path.with_name(path.name + ".corrupt"))
            except OSError:
                pass
        return None


def npz_is_valid(path) -> bool:
    path = Path(path)
    if not path.exists():
        return False
    try:
        with np.load(path, allow_pickle=True) as z:
            _ = z.files
            return True
    except Exception:
        return False
