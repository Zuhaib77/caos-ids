"""
iot23_replication.py — Minimal replication of the pseudo-replication finding
on an independent dataset, IoT-23 (Stratosphere Lab, CTU; Zeek conn.log.labeled
per capture). One capture = one malware (or honeypot) execution = the cluster.

Two measurements, five seeds, XGBoost with the paper's settings:
1. Split inflation: out-of-fold flow-level AUROC / macro-F1 under a random
   flow-level 5-fold split versus a capture-grouped 5-fold split.
2. Design effect of the flow-level AUROC (capture-grouped out-of-fold scores):
   variance under a capture-cluster bootstrap / variance under an iid flow
   bootstrap, on 60,000 subsampled flows; ESS = n_flows / design effect.

Only network features are used (no IPs, ports, uid, timestamps).
Run from ids-benchmark/:
  venv312/Scripts/python src/caos/iot23_replication.py ../Dataset_IoT23
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from xgboost import XGBClassifier

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results" / "caos" / "iot23"
FIELDS = ["ts", "uid", "id.orig_h", "id.orig_p", "id.resp_h", "id.resp_p", "proto", "service",
          "duration", "orig_bytes", "resp_bytes", "conn_state", "local_orig", "local_resp",
          "missed_bytes", "history", "orig_pkts", "orig_ip_bytes", "resp_pkts", "resp_ip_bytes",
          "tunnel_parents", "label", "detailed_label"]
NUM = ["duration", "orig_bytes", "resp_bytes", "missed_bytes", "orig_pkts", "orig_ip_bytes",
       "resp_pkts", "resp_ip_bytes"]
MAX_FLOWS_PER_CAPTURE = 20000
SEEDS = range(42, 47)


def read_capture(path: Path) -> pd.DataFrame:
    # shortcut: files are the first 30 MB of each log (HTTP Range); the last,
    # possibly truncated, line is dropped. Upgrade by fetching the full logs.
    rows = []
    lines = path.read_text(encoding="utf-8", errors="replace").split("\n")[:-1]
    for ln in lines:
        if not ln or ln.startswith("#"):
            continue
        parts = ln.split("\t")
        if len(parts) < len(FIELDS):  # some IoT-23 logs space-separate the last three fields
            parts = parts[:-1] + parts[-1].split()
        if len(parts) == len(FIELDS):
            rows.append(parts)
    df = pd.DataFrame(rows, columns=FIELDS)
    df["capture"] = path.name.split(".")[0]
    return df


def load(data_dir: Path, rng) -> pd.DataFrame:
    frames = []
    for p in sorted(data_dir.glob("*.conn.log.labeled")):
        df = read_capture(p)
        if len(df) > MAX_FLOWS_PER_CAPTURE:
            df = df.iloc[np.sort(rng.choice(len(df), MAX_FLOWS_PER_CAPTURE, replace=False))]
        frames.append(df)
    df = pd.concat(frames, ignore_index=True)
    for c in NUM:
        df[c] = pd.to_numeric(df[c].replace("-", "0"), errors="coerce").fillna(0.0)
    df["y"] = (df["label"].str.lower() != "benign").astype(int)
    return df


def features(df: pd.DataFrame) -> np.ndarray:
    cat = pd.get_dummies(df[["proto", "conn_state"]].astype(str), dtype=float)
    return np.hstack([np.log1p(df[NUM].to_numpy(float)), cat.to_numpy()])


def oof_scores(X, y, folds, seed) -> np.ndarray:
    s = np.full(len(y), np.nan)
    for tr, te in folds:
        m = XGBClassifier(n_estimators=200, max_depth=6, learning_rate=0.1,
                          random_state=seed, n_jobs=4, verbosity=0)
        m.fit(X[tr], y[tr])
        s[te] = m.predict_proba(X[te])[:, 1]
    return s


def grouped_folds(groups, seed, k=5):
    caps = np.unique(groups)
    perm = np.random.RandomState(seed).permutation(caps)
    fold_of = {c: i % k for i, c in enumerate(perm)}
    f = np.array([fold_of[g] for g in groups])
    folds = [(np.flatnonzero(f != i), np.flatnonzero(f == i)) for i in range(k)]
    for tr, te in folds:  # self-check: capture-disjoint
        assert not set(groups[tr]) & set(groups[te])
    return folds


def design_effect(score, y, groups, seed, n_boot=1000, max_flows=60000):
    rng = np.random.RandomState(seed)
    if len(y) > max_flows:
        keep = rng.choice(len(y), max_flows, replace=False)
        score, y, groups = score[keep], y[keep], groups[keep]
    n = len(y)
    codes, uniq = pd.factorize(groups)
    members = [np.flatnonzero(codes == k) for k in range(len(uniq))]
    iid, clu = [], []
    while len(iid) < n_boot:
        i = rng.randint(0, n, n)
        if 0 < y[i].sum() < n:
            iid.append(roc_auc_score(y[i], score[i]))
    while len(clu) < n_boot:
        i = np.concatenate([members[k] for k in rng.randint(0, len(members), len(members))])
        if 0 < y[i].sum() < len(i):
            clu.append(roc_auc_score(y[i], score[i]))
    v_iid, v_clu = np.var(iid, ddof=1), np.var(clu, ddof=1)
    deff = v_clu / v_iid
    return {"flow_auroc": roc_auc_score(y, score), "se_iid": np.sqrt(v_iid),
            "se_cluster": np.sqrt(v_clu), "design_effect": deff, "n_flows": n,
            "n_captures": len(uniq), "ess": n / deff}


def main(data_dir):
    rows = []
    for seed in SEEDS:
        df = load(Path(data_dir), np.random.RandomState(seed))
        X, y, g = features(df), df["y"].to_numpy(), df["capture"].to_numpy()
        rand = list(StratifiedKFold(5, shuffle=True, random_state=seed).split(X, y))
        s_rand = oof_scores(X, y, rand, seed)
        s_grp = oof_scores(X, y, grouped_folds(g, seed), seed)
        de = design_effect(s_grp, y, g, seed)
        assert de["design_effect"] >= 1.0, de
        rows.append({"seed": seed, "n_flows_total": len(y), "malicious_frac": y.mean(),
                     "auroc_random": roc_auc_score(y, s_rand),
                     "auroc_grouped": roc_auc_score(y, s_grp),
                     "f1_random": f1_score(y, s_rand > 0.5, average="macro"),
                     "f1_grouped": f1_score(y, s_grp > 0.5, average="macro"), **de})
        print(rows[-1], flush=True)
    res = pd.DataFrame(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    res.to_csv(OUT / "iot23_replication.csv", index=False)
    print(res.describe().T[["mean", "std", "min", "max"]].to_string())
    caps = df.groupby("capture")["y"].agg(["size", "mean"])
    caps.to_csv(OUT / "iot23_captures.csv")
    print(caps.to_string())


if __name__ == "__main__":
    main(sys.argv[1])
