import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))


def test_dose_groups_by_protocol(tmp_path, monkeypatch):
    from caos import summarise_compute as sc
    monkeypatch.setattr(sc, "read_json_or_none", lambda f: json.loads(Path(f).read_text()))
    monkeypatch.setattr(sc, "load_prediction", lambda p: {
        "unk_h": __import__("numpy").array([False, False]),
        "yt_h": __import__("numpy").array([0, 1]), "yp_h": __import__("numpy").array([0, 1])})
    import numpy as np
    monkeypatch.setattr(sc.np, "load", lambda p, allow_pickle=False: {"known_classes": np.array(["A", "B"])})
    for proto, sub in sc.DOSE_DIRS:
        (tmp_path / "r" / sub).mkdir(parents=True)
        for seed in (1, 2):
            (tmp_path / "r" / sub / f"k0__seed_{seed}.json").write_text(json.dumps(
                {"k_removed": 0, "seed": seed, "n_features": 5, "closed_set": {"hash_level": {"macro_f1": 0.5}}}))
            npz = tmp_path / "p" / f"dose_real_{proto}__k0" / f"seed_{seed}.npz"
            npz.parent.mkdir(parents=True, exist_ok=True)
            npz.write_bytes(b"")
    df = sc.dose(tmp_path / "r", tmp_path / "p")
    assert set(df.protocol) == {"E3", "E4"} and len(df) == 4
    import pandas as pd
    by = pd.read_csv(tmp_path / "r" / "summary_by_k.csv")
    assert (by.n_seeds == 2).all() and len(by) == 2
