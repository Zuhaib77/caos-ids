"""
dose_response.py — Leakage dose-response study.

Question: how does cross-architecture transfer depend on how many of the
leakage-ranked features are removed, and is the choice of the 44-feature cut
(threshold 0.85) supported by the data?

Design (hash-aggregated, so a full sweep runs in minutes on CPU):
  * Every architecture's raw 421-feature fused table is aggregated to one row
    per Hash (mean over flows). SAR features are near-constant within a hash,
    so this loses little there; PCAP flow features are averaged.
  * Features are ranked by the between/within-architecture variance share
    (results/caos/arch_leakage_scores.csv, computed from unlabeled features
    of all architectures; no malware labels are involved).
  * For each removal count k, the top-k leaking features are removed
    ("ranked"), or k features are removed uniformly at random ("random",
    control, 5 draws per seed).
  * Gradient-boosted trees (XGBoost, 200 trees, depth 6) are trained on the
    training architectures and evaluated on the unseen architecture at hash
    level: macro-F1 over known classes present in the test architecture,
    Mirai-F1, Benign-F1.
  * An architecture-discriminability AUC (a classifier separating training
    from test architecture using only the retained features, 5-fold CV) is
    reported as an independent adversarial-validation leakage measure.
  * "Standardised" variants z-score every feature within each architecture
    (unlabeled statistics of the target architecture; transductive), as an
    alternative to deletion.

Usage (from ids-benchmark/):
    venv312/Scripts/python src/caos/dose_response.py
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from xgboost import XGBClassifier

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from utils import get_logger

log = get_logger("dose_response")

PROTOCOLS = {
    "E3 (MIPSEL+MIPS to x86)": (["mipsel", "mips"], "x86"),
    "E4 (MIPSEL+x86 to MIPS)": (["mipsel", "x86"], "mips"),
}
DOSES = [0, 5, 10, 20, 30, 44, 60, 100, 200]
SEEDS = [42, 43, 44, 45, 46]
META = ["Hash", "MalwareFamily", "Arch"]


def build_hash_level(raw_dir: Path, cache_dir: Path, archs=("mipsel", "mips", "x86", "arm")):
    cache_dir.mkdir(parents=True, exist_ok=True)
    frames = {}
    for arch in archs:
        cache = cache_dir / f"hash_level_{arch}.parquet"
        if cache.exists():
            frames[arch] = pd.read_parquet(cache)
            continue
        df = pd.read_parquet(raw_dir / f"{arch}.parquet")
        feats = [c for c in df.columns if c not in META]
        fam = df.groupby("Hash")["MalwareFamily"].first()
        agg = df.groupby("Hash")[feats].mean()
        agg["MalwareFamily"] = fam
        agg["Arch"] = arch
        agg = agg.reset_index()
        agg.to_parquet(cache, index=False)
        frames[arch] = agg
        log.info(f"[{arch}] {len(agg):,} hashes x {len(feats)} features cached")
        del df
    return frames


def _model(seed):
    return XGBClassifier(n_estimators=200, max_depth=6, learning_rate=0.1, subsample=0.8,
                         colsample_bytree=0.8, tree_method="hist", n_jobs=8,
                         random_state=seed, verbosity=0)


def _zscore_within_arch(df: pd.DataFrame, cols: list) -> pd.DataFrame:
    out = df.copy()
    for arch, idx in df.groupby("Arch").groups.items():
        block = df.loc[idx, cols]
        sd = block.std(ddof=0).replace(0, 1.0)
        out.loc[idx, cols] = ((block - block.mean()) / sd).clip(-20, 20)
    return out


def _fit_eval_xgb(train, test, cols, seed):
    classes = sorted(train["MalwareFamily"].unique())
    cidx = {c: i for i, c in enumerate(classes)}
    ytr = train["MalwareFamily"].map(cidx).to_numpy()
    m = _model(seed)
    m.fit(train[cols].to_numpy(np.float32), ytr)
    pred = m.predict(test[cols].to_numpy(np.float32))
    yte = test["MalwareFamily"].map(cidx).fillna(-1).astype(int).to_numpy()
    known = yte >= 0
    present = sorted(set(yte[known].tolist()))
    f1s = f1_score(yte[known], pred[known], labels=present, average=None, zero_division=0)
    per = {classes[c]: float(f) for c, f in zip(present, f1s)}
    return {"macro_f1": float(np.mean(f1s)), "mirai_f1": per.get("Mirai", np.nan),
            "benign_f1": per.get("Benign", np.nan)}


def _fit_eval_mlp(train, test, cols, seed, epochs: int = 60):
    """Hash-level MLP counterpart of _fit_eval. Mirrors the neural pipeline:
    z-scoring with training statistics, clipping at +/-20 sigma, class-weighted
    cross-entropy. Trees are rank-based and largely insensitive to the scale
    of a leaking feature; a neural network is not, so both are reported."""
    import torch
    import torch.nn as nn

    classes = sorted(train["MalwareFamily"].unique())
    cidx = {c: i for i, c in enumerate(classes)}
    Xtr = train[cols].to_numpy(np.float64)
    mu, sd = Xtr.mean(0), Xtr.std(0)
    sd[sd < 1e-8] = 1.0
    prep = lambda X: np.clip((X - mu) / sd, -20, 20).astype(np.float32)
    Xtr_t = torch.from_numpy(prep(Xtr))
    Xte_t = torch.from_numpy(prep(test[cols].to_numpy(np.float64)))
    ytr = torch.from_numpy(train["MalwareFamily"].map(cidx).to_numpy())
    torch.manual_seed(seed)
    net = nn.Sequential(nn.Linear(len(cols), 256), nn.BatchNorm1d(256), nn.ReLU(), nn.Dropout(0.1),
                        nn.Linear(256, 128), nn.BatchNorm1d(128), nn.ReLU(), nn.Dropout(0.1),
                        nn.Linear(128, len(classes)))
    counts = np.maximum(np.bincount(ytr.numpy(), minlength=len(classes)), 1)
    w = torch.tensor((counts.sum() / (len(classes) * counts)) ** 0.5, dtype=torch.float32)
    loss_fn = nn.CrossEntropyLoss(weight=w / w.mean())
    opt = torch.optim.Adam(net.parameters(), lr=1e-3, weight_decay=1e-5)
    g = torch.Generator().manual_seed(seed)
    n = len(Xtr_t)
    for _ in range(epochs):
        net.train()
        perm = torch.randperm(n, generator=g)
        for i in range(0, n, 256):
            b = perm[i:i + 256]
            if len(b) < 2:
                continue
            opt.zero_grad()
            loss_fn(net(Xtr_t[b]), ytr[b]).backward()
            opt.step()
    net.eval()
    with torch.no_grad():
        pred = net(Xte_t).argmax(1).numpy()
    yte = test["MalwareFamily"].map(cidx).fillna(-1).astype(int).to_numpy()
    known = yte >= 0
    present = sorted(set(yte[known].tolist()))
    f1s = f1_score(yte[known], pred[known], labels=present, average=None, zero_division=0)
    per = {classes[c]: float(f) for c, f in zip(present, f1s)}
    return {"macro_f1": float(np.mean(f1s)), "mirai_f1": per.get("Mirai", np.nan),
            "benign_f1": per.get("Benign", np.nan)}


def _arch_auc(train, test, cols, seed):
    X = np.vstack([train[cols].to_numpy(np.float32), test[cols].to_numpy(np.float32)])
    y = np.r_[np.zeros(len(train)), np.ones(len(test))]
    p = cross_val_predict(_model(seed).set_params(n_estimators=60, max_depth=4), X, y,
                          cv=StratifiedKFold(5, shuffle=True, random_state=seed),
                          method="predict_proba")[:, 1]
    return float(roc_auc_score(y, p))


def run(hash_frames: dict, leak: pd.DataFrame, out_dir: Path, doses=DOSES, seeds=SEEDS,
        model: str = "xgb"):
    out_dir.mkdir(parents=True, exist_ok=True)
    _fit_eval = _fit_eval_xgb if model == "xgb" else _fit_eval_mlp
    out_name = "dose_response.csv" if model == "xgb" else f"dose_response_{model}.csv"
    feats = [c for c in next(iter(hash_frames.values())).columns if c not in META]
    rank = [f for f in leak.sort_values("leakage_score", ascending=False).feature if f in feats]
    assert len(rank) == len(feats), "leakage ranking must cover every raw feature"
    rows = []
    for pname, (tr_archs, te_arch) in PROTOCOLS.items():
        train_raw = pd.concat([hash_frames[a] for a in tr_archs], ignore_index=True)
        test_raw = hash_frames[te_arch].copy()
        z_all = _zscore_within_arch(pd.concat([train_raw, test_raw], ignore_index=True), feats)
        z_train, z_test = z_all[z_all.Arch.isin(tr_archs)], z_all[z_all.Arch == te_arch]
        for k in doses:
            drop_rank = set(rank[:k])
            keep_rank = [f for f in feats if f not in drop_rank]
            for seed in seeds:
                res = _fit_eval(train_raw, test_raw, keep_rank, seed)
                rows.append({"protocol": pname, "variant": "ranked", "k": k, "seed": seed, **res})
                rng = np.random.RandomState(seed)
                drop_rand = set(rng.choice(feats, size=k, replace=False)) if k else set()
                keep_rand = [f for f in feats if f not in drop_rand]
                res = _fit_eval(train_raw, test_raw, keep_rand, seed)
                rows.append({"protocol": pname, "variant": "random", "k": k, "seed": seed, **res})
                res = _fit_eval(z_train, z_test, keep_rank, seed)
                rows.append({"protocol": pname, "variant": "ranked+arch-zscore", "k": k,
                             "seed": seed, **res})
            if model == "xgb":
                auc = _arch_auc(train_raw, test_raw, keep_rank, seeds[0])
                rows.append({"protocol": pname, "variant": "arch_auc_ranked", "k": k, "seed": -1,
                             "macro_f1": np.nan, "mirai_f1": np.nan, "benign_f1": np.nan,
                             "arch_auc": auc})
                log.info(f"{pname} k={k} done (arch AUC after ranked removal = {auc:.3f})")
            else:
                log.info(f"{pname} k={k} done")
            pd.DataFrame(rows).to_csv(out_dir / out_name, index=False)
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--raw-dir", default="data/caos_raw/fused_raw")
    ap.add_argument("--cache-dir", default="data/caos_raw/hash_level")
    ap.add_argument("--leak", default="results/caos/arch_leakage_scores.csv")
    ap.add_argument("--out-dir", default="results/caos/dose_response")
    ap.add_argument("--model", choices=["xgb", "mlp"], default="xgb")
    args = ap.parse_args()
    frames = build_hash_level(Path(args.raw_dir), Path(args.cache_dir))
    leak = pd.read_csv(args.leak)
    run(frames, leak, Path(args.out_dir), model=args.model)


if __name__ == "__main__":
    main()
