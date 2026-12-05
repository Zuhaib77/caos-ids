"""
preprocessing.py — 12-step preprocessing pipeline for CIC-YNU-IoTMal 2026.

Steps (exact order — do not rearrange):
  1.  load_parquet
  2.  drop_unknown
  3.  drop_non_features
  4.  remove_zero_variance
  5.  remove_correlated_features
  6.  impute_missing
  7.  encode_labels
  8.  hash_group_split
  9.  scale_features
  10. apply_smote
  11. (feature selection — called from features.py after this pipeline)
  12. save_splits

CLI:
  python src/preprocessing.py --arch mipsel --modality pcap --experiment baseline
"""

import argparse
import pickle
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.feature_selection import VarianceThreshold
from sklearn.preprocessing import LabelEncoder, StandardScaler, MinMaxScaler
from sklearn.model_selection import train_test_split
from imblearn.over_sampling import SMOTE

import sys
sys.path.insert(0, str(Path(__file__).parent))
from utils import get_logger, load_config, make_dirs, save_json, set_seed, Timer

log = get_logger("preprocessing")


# ──────────────────────────────────────────────────────────
# Step 1 — Load
# ──────────────────────────────────────────────────────────

def load_parquet(path: str) -> pd.DataFrame:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Data file not found: {path}")
    log.info(f"[Step 1] Loading: {path}")
    df = pd.read_parquet(path)
    log.info(f"  Shape: {df.shape} | Columns: {list(df.columns[:5])} ...")
    return df


# ──────────────────────────────────────────────────────────
# Step 2 — Drop Unknown
# ──────────────────────────────────────────────────────────

def drop_unknown(df: pd.DataFrame, label_col: str, drop_labels: list) -> pd.DataFrame:
    before = len(df)
    df = df[~df[label_col].isin(drop_labels)].copy()
    log.info(f"[Step 2] Dropped {before - len(df)} Unknown rows → {len(df)} remain")
    return df


# ──────────────────────────────────────────────────────────
# Step 3 — Drop Non-Feature Columns
# ──────────────────────────────────────────────────────────

def drop_non_features(df: pd.DataFrame, drop_cols: list, label_col: str) -> tuple:
    """Returns (X_df, y_series) after dropping non-feature columns."""
    to_drop = [c for c in drop_cols if c in df.columns]
    df = df.drop(columns=to_drop)
    log.info(f"[Step 3] Dropped columns: {to_drop}")
    y = df[label_col].copy()
    X = df.drop(columns=[label_col])
    # Keep only numeric features
    X = X.select_dtypes(include=[np.number])
    log.info(f"  X shape: {X.shape} | y shape: {y.shape}")
    return X, y


# ──────────────────────────────────────────────────────────
# Step 4 — Remove Zero-Variance Features
# ──────────────────────────────────────────────────────────

def remove_zero_variance(X: pd.DataFrame) -> tuple:
    """Returns (X_clean, removed_cols)."""
    before = X.shape[1]
    selector = VarianceThreshold(threshold=0.0)
    # Fill NaN temporarily with median to avoid NaN-induced false zero-variance
    # Replace inf with NaN first, then fill with median for variance check
    X_filled = X.replace([np.inf, -np.inf], np.nan)
    X_filled = X_filled.fillna(X_filled.median(numeric_only=True))
    # Guard against any remaining NaN (all-NaN columns) → fill with 0
    X_filled = X_filled.fillna(0.0)
    selector.fit(X_filled)
    mask = selector.get_support()
    removed = X.columns[~mask].tolist()
    X_clean = X.loc[:, mask].copy()
    log.info(f"[Step 4] Zero-variance removal: {before} → {X_clean.shape[1]} features "
             f"(removed {len(removed)})")
    return X_clean, removed


# ──────────────────────────────────────────────────────────
# Step 5 — Remove Correlated Features
# ──────────────────────────────────────────────────────────

def remove_correlated_features(X: pd.DataFrame, threshold: float = 0.95) -> tuple:
    """
    For each pair with |corr| > threshold, remove the feature with lower
    variance (simpler than MI at this stage — MI happens in HEFS).
    Returns (X_clean, removed_cols).
    """
    log.info(f"[Step 5] Computing correlation matrix ({X.shape[1]} features) ...")
    # Sample for speed on large datasets
    X_sample = X.sample(min(50_000, len(X)), random_state=42)
    X_sample = X_sample.fillna(X_sample.median())
    corr = X_sample.corr().abs()

    upper = corr.where(np.triu(np.ones(corr.shape), k=1).astype(bool))
    to_remove = set()
    for col in upper.columns:
        high_corr_partners = upper.index[upper[col] > threshold].tolist()
        for partner in high_corr_partners:
            if col in to_remove or partner in to_remove:
                continue
            # Keep the one with higher variance
            var_col = X[col].var()
            var_partner = X[partner].var()
            drop_col = col if var_col <= var_partner else partner
            to_remove.add(drop_col)

    to_remove = list(to_remove)
    X_clean = X.drop(columns=to_remove)
    log.info(f"[Step 5] Correlation filter (>{threshold}): {X.shape[1]} → {X_clean.shape[1]} "
             f"(removed {len(to_remove)})")
    return X_clean, to_remove


# ──────────────────────────────────────────────────────────
# Step 6 — Impute Missing Values
# ──────────────────────────────────────────────────────────

def impute_missing(X: pd.DataFrame) -> pd.DataFrame:
    """Replace inf with NaN, then median-impute all numeric columns."""
    # Replace infinity first
    X = X.replace([np.inf, -np.inf], np.nan)
    n_missing = X.isnull().sum().sum()
    if n_missing == 0:
        log.info("[Step 6] No missing values — skipping imputation")
        return X
    medians = X.median()
    X_imputed = X.fillna(medians)
    # Final guard — fill any remaining NaN (e.g. all-NaN columns) with 0
    X_imputed = X_imputed.fillna(0.0)
    log.info(f"[Step 6] Replaced inf and imputed {n_missing} missing values with column medians")
    return X_imputed


# ──────────────────────────────────────────────────────────
# Step 7 — Encode Labels
# ──────────────────────────────────────────────────────────

def encode_labels(y: pd.Series) -> tuple:
    """Returns (y_encoded array, fitted LabelEncoder, class_names list)."""
    le = LabelEncoder()
    y_enc = le.fit_transform(y)
    log.info(f"[Step 7] Label encoding: {dict(zip(le.classes_, le.transform(le.classes_)))}")
    return y_enc, le, le.classes_.tolist()


# ──────────────────────────────────────────────────────────
# Step 8 — Hash-Group Train/Val/Test Split (shared by baseline + fusion)
# ──────────────────────────────────────────────────────────
# Replaces the old row-level stratified_split: PCAP flows from one malware run
# (Hash) are not independent, so a row-level split leaks the same run into train and test.

def hash_group_split(hashes, y_enc, test_size: float = 0.20, val_size: float = 0.10,
                     seed: int = 42) -> dict:
    """
    Split ROWS by Hash: every hash lands in exactly one of train/val/test.
    Classes with <=2 hashes cannot be stratified -> forced into train.
    `seed` drives both stratified hash splits.
    Returns dict(h_train, h_val, h_test, h_singleton, singleton_classes, hash_to_class).
    """
    from collections import Counter
    hash_class = pd.Series(np.asarray(y_enc)).groupby(np.asarray(hashes)).first()
    # plain numpy: PyArrow-backed arrays from parquet break sklearn indexing
    unique_hashes = np.array(hash_class.index.tolist())
    hash_y = np.array(hash_class.values.tolist(), dtype=int)

    singleton_classes = {c for c, n in Counter(hash_y).items() if n <= 2}
    if singleton_classes:
        log.info(f"  Singleton-hash classes (-> train only): {singleton_classes}")
    sing_mask = np.array([c in singleton_classes for c in hash_y])
    h_singleton = unique_hashes[sing_mask]
    h_rest, hash_y_rest = unique_hashes[~sing_mask], hash_y[~sing_mask]

    h_tv, h_test = train_test_split(h_rest, test_size=test_size,
                                    stratify=hash_y_rest, random_state=seed)
    hash_to_class = dict(zip(unique_hashes, hash_y))
    hash_y_tv = np.array([hash_to_class[h] for h in h_tv], dtype=int)
    h_train_rest, h_val = train_test_split(h_tv, test_size=val_size / (1.0 - test_size),
                                           stratify=hash_y_tv, random_state=seed)
    h_train = np.concatenate([h_train_rest, h_singleton])
    assert_hash_disjoint(h_train, h_val, h_test)
    log.info(f"[Step 8] Hash-group split (seed={seed}) — hashes train: {len(h_train)} "
             f"(incl. {len(h_singleton)} singleton) | val: {len(h_val)} | test: {len(h_test)}")
    return dict(h_train=h_train, h_val=h_val, h_test=h_test, h_singleton=h_singleton,
                singleton_classes=singleton_classes, hash_to_class=hash_to_class)


def assert_hash_disjoint(h_train, h_val, h_test) -> None:
    s = [set(h_train), set(h_val), set(h_test)]
    assert not (s[0] & s[1]) and not (s[0] & s[2]) and not (s[1] & s[2]), \
        "hash leakage: a Hash appears in more than one of train/val/test"


def write_split_meta(out_dir: str, *, seed: int, smote: str, split: dict, class_names: list,
                     y_rows: dict, extra: dict = None) -> dict:
    """Write split_meta.json: seed, SMOTE mode, hash + row counts per split and per class.
    y_rows = {'train_pre_smote','val','test','train_post_smote': label arrays}."""
    h2c = split["hash_to_class"]
    names = lambda ids: {class_names[int(c)]: int(n) for c, n in zip(*np.unique(ids, return_counts=True))}
    hashes = {k: split[f"h_{k}"] for k in ("train", "val", "test")}
    meta = {
        "seed": seed, "smote": smote,
        "split_strategy": "hash_group_split",
        "disjoint_asserted": True,  # assert_hash_disjoint ran in hash_group_split and again below
        "singleton_classes": [class_names[int(c)] for c in sorted(split["singleton_classes"])],
        "hashes": {k: len(v) for k, v in hashes.items()},
        "hashes_per_class": {k: names([h2c[h] for h in v]) for k, v in hashes.items()},
        "rows": {k: int(len(v)) for k, v in y_rows.items()},
        "rows_per_class": {k: names(v) for k, v in y_rows.items()},
    }
    assert_hash_disjoint(hashes["train"], hashes["val"], hashes["test"])
    meta.update(extra or {})
    save_json(meta, str(Path(out_dir) / "split_meta.json"))
    return meta


def smote_exclusions(mode: str, singleton_classes: set):
    """none -> no SMOTE (None); full -> oversample every class; smart -> skip singleton-hash classes."""
    assert mode in ("none", "full", "smart"), mode
    return None if mode == "none" else (set(singleton_classes) if mode == "smart" else set())


# ──────────────────────────────────────────────────────────
# Step 9 — Scale Features
# ──────────────────────────────────────────────────────────

def scale_features(X_train: np.ndarray, X_val: np.ndarray, X_test: np.ndarray,
                   method: str = "standard") -> tuple:
    """
    Fit scaler on TRAIN ONLY, transform all splits.
    Returns (X_train_scaled, X_val_scaled, X_test_scaled, fitted_scaler).
    """
    if method == "standard":
        scaler = StandardScaler()
    elif method == "minmax":
        scaler = MinMaxScaler()
    elif method == "none":
        log.info("[Step 9] No scaling applied")
        return X_train, X_val, X_test, None
    else:
        raise ValueError(f"Unknown scaler method: {method}")

    X_train_s = scaler.fit_transform(X_train)
    X_val_s   = scaler.transform(X_val)
    X_test_s  = scaler.transform(X_test)
    log.info(f"[Step 9] Scaling ({method}) — fit on train only, transformed all splits")
    return X_train_s, X_val_s, X_test_s, scaler


# ──────────────────────────────────────────────────────────
# Step 10 — SMOTE
# ──────────────────────────────────────────────────────────

def apply_smote(X_train: np.ndarray, y_train: np.ndarray,
                k_neighbors: int = 5,
                k_neighbors_sparse: int = 3,
                seed: int = 42,
                exclude_classes: set = None) -> tuple:
    """
    Apply SMOTE on training set ONLY.
    Automatically uses k_neighbors_sparse for classes with fewer than
    k_neighbors * 2 samples.

    exclude_classes: set of integer class IDs to exclude from SMOTE.
        These classes keep their natural sample count and are re-attached
        after SMOTE runs on the remaining classes. Use this to prevent
        singleton-hash classes (e.g. Agent, Rudedevil) from being inflated
        to the majority class size when they have too few real samples.

    Returns (X_resampled, y_resampled).
    """
    if exclude_classes is None:
        exclude_classes = set()

    unique, counts = np.unique(y_train, return_counts=True)

    if exclude_classes:
        log.info(f"[Step 10] SMOTE — excluding classes from oversampling: {exclude_classes}")

        # Separate excluded rows
        excl_mask = np.isin(y_train, list(exclude_classes))
        X_keep, y_keep = X_train[~excl_mask], y_train[~excl_mask]
        X_excl, y_excl = X_train[excl_mask],  y_train[excl_mask]

        log.info(f"  Rows for SMOTE: {len(X_keep):,} | Excluded (kept as-is): {len(X_excl):,}")

        # SMOTE on non-excluded classes
        u_keep, c_keep = np.unique(y_keep, return_counts=True)
        min_count = c_keep.min()
        k = k_neighbors_sparse if min_count <= k_neighbors * 2 else k_neighbors
        log.info(f"  Min class in SMOTE subset: {min_count} → k_neighbors={k}")

        before = dict(zip(u_keep.tolist(), c_keep.tolist()))
        log.info(f"  Before SMOTE: {before}")

        smote = SMOTE(random_state=seed, k_neighbors=k)
        X_res, y_res = smote.fit_resample(X_keep, y_keep)

        u_after, c_after = np.unique(y_res, return_counts=True)
        log.info(f"  After SMOTE:  {dict(zip(u_after.tolist(), c_after.tolist()))}")

        # Re-attach excluded rows (no oversampling)
        X_final = np.vstack([X_res, X_excl])
        y_final = np.concatenate([y_res, y_excl])

        # Shuffle to avoid ordering bias
        rng = np.random.RandomState(seed)
        perm = rng.permutation(len(X_final))
        X_final, y_final = X_final[perm], y_final[perm]

        u_fin, c_fin = np.unique(y_final, return_counts=True)
        log.info(f"  Final distribution: {dict(zip(u_fin.tolist(), c_fin.tolist()))}")
        log.info(f"  Train size: {len(X_train):,} → {len(X_final):,}")
        return X_final, y_final

    # ── Original path (no exclusions) ─────────────────────
    min_count = counts.min()

    # Choose k_neighbors safely
    k = k_neighbors_sparse if min_count <= k_neighbors * 2 else k_neighbors
    log.info(f"[Step 10] SMOTE — min class size: {min_count} → using k_neighbors={k}")

    before = dict(zip(unique.tolist(), counts.tolist()))
    log.info(f"  Before SMOTE: {before}")

    smote = SMOTE(random_state=seed, k_neighbors=k)
    X_res, y_res = smote.fit_resample(X_train, y_train)

    unique_after, counts_after = np.unique(y_res, return_counts=True)
    after = dict(zip(unique_after.tolist(), counts_after.tolist()))
    log.info(f"  After SMOTE:  {after}")
    log.info(f"  Train size: {len(X_train):,} → {len(X_res):,}")
    return X_res, y_res


# ──────────────────────────────────────────────────────────
# Step 12 — Save Splits
# ──────────────────────────────────────────────────────────

def save_splits(output_dir: str,
                X_train, X_val, X_test,
                y_train, y_val, y_test,
                scaler, label_encoder,
                feature_names: list,
                removed_zv: list,
                removed_corr: list,
                class_names: list) -> None:
    """Save all arrays, encoders, and metadata to output_dir."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    np.save(out / "X_train.npy", X_train)
    np.save(out / "X_val.npy",   X_val)
    np.save(out / "X_test.npy",  X_test)
    np.save(out / "y_train.npy", y_train)
    np.save(out / "y_val.npy",   y_val)
    np.save(out / "y_test.npy",  y_test)

    if scaler is not None:
        with open(out / "scaler.pkl", "wb") as f:
            pickle.dump(scaler, f)

    with open(out / "label_encoder.pkl", "wb") as f:
        pickle.dump(label_encoder, f)

    save_json({
        "feature_names": feature_names,
        "n_features": len(feature_names),
        "class_names": class_names,
        "n_classes": len(class_names),
        "removed_zero_variance": removed_zv,
        "removed_correlated": removed_corr,
        "shapes": {
            "X_train": list(X_train.shape),
            "X_val":   list(X_val.shape),
            "X_test":  list(X_test.shape),
        }
    }, str(out / "metadata.json"))

    log.info(f"[Step 12] Saved splits to: {out}")
    log.info(f"  X_train: {X_train.shape} | X_val: {X_val.shape} | X_test: {X_test.shape}")


# ──────────────────────────────────────────────────────────
# Full Pipeline
# ──────────────────────────────────────────────────────────

def run_pipeline(cfg: dict, arch: str, modality: str, experiment: str,
                 seed: int = None, smote: str = None, out_dir: str = None) -> str:
    """
    Run all 12 preprocessing steps for one (arch, modality) combination.
    seed drives the hash split + SMOTE; smote in {none, full, smart} (default: smart if
    cfg smote else none). Returns the output directory path.
    """
    seed = cfg["seed"] if seed is None else seed
    smote = smote or ("smart" if cfg["preprocessing"]["smote"] else "none")
    set_seed(seed)

    # Config key scheme:
    #   MIPSEL PCAP -> "pcap_path"     MIPSEL SAR  -> "sar_path"
    #   MIPS   PCAP -> "mips_pcap_path" MIPS SAR   -> "mips_sar_path"
    #   X86    PCAP -> "x86_pcap_path"  X86 SAR    -> "x86_sar_path"
    if arch == "mipsel":
        data_key = f"{modality}_path"
    else:
        data_key = f"{arch}_{modality}_path"

    data_path = cfg["data"].get(data_key)
    if data_path is None:
        raise ValueError(f"No data path in config for key: {data_key}")

    output_dir = out_dir or f"data/processed/{experiment}"

    with Timer() as t:
        # Steps 1–3
        df = load_parquet(data_path)
        df = drop_unknown(df, cfg["data"]["label_col"], cfg["data"]["drop_labels"])
        hashes = df["Hash"].values  # needed for the group split; dropped as a feature below
        X, y = drop_non_features(df, cfg["data"]["drop_cols"], cfg["data"]["label_col"])

        # Steps 4–5
        X, removed_zv   = remove_zero_variance(X)
        X, removed_corr = remove_correlated_features(X, cfg["preprocessing"]["correlation_threshold"])

        # Step 6
        X = impute_missing(X)
        feature_names = X.columns.tolist()

        # Step 7
        y_enc, le, class_names = encode_labels(y)

        # Step 8: hash-group split (same logic as preprocess_fusion)
        X_arr = X.values
        split = hash_group_split(hashes, y_enc, cfg["data"]["test_size"],
                                 cfg["data"]["val_size"], seed)
        masks = {k: pd.Series(hashes).isin(set(split[f"h_{k}"])).values
                 for k in ("train", "val", "test")}
        X_train, X_val, X_test = (X_arr[masks[k]] for k in ("train", "val", "test"))
        y_train, y_val, y_test = (y_enc[masks[k]] for k in ("train", "val", "test"))
        y_train_pre = y_train

        # Step 9
        X_train, X_val, X_test, scaler = scale_features(
            X_train, X_val, X_test, method=cfg["preprocessing"]["scaler"]
        )

        # Step 10
        excl = smote_exclusions(smote, split["singleton_classes"])
        if excl is not None:
            X_train, y_train = apply_smote(
                X_train, y_train,
                k_neighbors=cfg["preprocessing"]["smote_k_neighbors"],
                k_neighbors_sparse=cfg["preprocessing"]["smote_k_neighbors_sparse"],
                seed=seed, exclude_classes=excl,
            )

        # Step 12
        save_splits(output_dir, X_train, X_val, X_test, y_train, y_val, y_test,
                    scaler, le, feature_names, removed_zv, removed_corr, class_names)
        write_split_meta(output_dir, seed=seed, smote=smote, split=split, class_names=class_names,
                         y_rows={"train_pre_smote": y_train_pre, "val": y_val, "test": y_test,
                                 "train_post_smote": y_train},
                         extra={"pipeline": "baseline", "arch": arch, "modality": modality})

    log.success(f"Pipeline complete in {t} → {output_dir}")
    return output_dir


# ──────────────────────────────────────────────────────────
# CLI
# ──────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run preprocessing pipeline")
    parser.add_argument("--arch",       default="mipsel", choices=["mipsel", "mips", "x86"])
    parser.add_argument("--modality",   default="pcap",   choices=["pcap", "sar"])
    parser.add_argument("--experiment", default="baseline")
    parser.add_argument("--config",     default="config.yaml")
    parser.add_argument("--seed",       type=int, default=None, help="default: config seed")
    parser.add_argument("--smote",      choices=["none", "full", "smart"], default=None)
    parser.add_argument("--out-dir",    default=None)
    args = parser.parse_args()

    cfg = load_config(args.config)
    out = run_pipeline(cfg, args.arch, args.modality, args.experiment,
                       seed=args.seed, smote=args.smote, out_dir=args.out_dir)
    log.info(f"Output: {out}")
