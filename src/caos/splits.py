"""
splits.py — Hash-grouped splitters for CAOS-IDS. Hash is ALWAYS the group key:
every row belongs to exactly one experiment hash, and a hash is never allowed
to span train/val/test. This generalises the proven logic already used in
src/preprocess_fusion.py (hash-level group split, singleton-hash classes
forced into train — see preprocess_fusion.py:223-267) into three reusable
modes:

  same_arch  : classic train/val/test split within one architecture.
  cross_arch : train on one or more architectures, test entirely on a
               held-out architecture; val is carved out of the train pool.
  open_set   : wraps same_arch or cross_arch. A chosen family's hashes are
               excluded from train/val and injected into test, relabelled
               UNKNOWN. Family absent from the training architectures
               entirely (e.g. Tsunami, ARM-only) needs no filtering — it is
               naturally unseen.

Every split function returns hash SETS (not row masks) — the caller expands
these to row masks against whatever DataFrame it holds. Every split is
checked for pairwise train/val/test hash disjointness before it is returned.
"""
from collections import Counter

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split as skl_split

UNKNOWN_LABEL = "UNKNOWN"


def assert_disjoint_splits(split: dict) -> None:
    """Raise AssertionError if train/val/test hash sets overlap."""
    tr, va, te = split["train_hashes"], split["val_hashes"], split["test_hashes"]
    assert tr.isdisjoint(va), f"train/val overlap: {len(tr & va)} shared hashes"
    assert tr.isdisjoint(te), f"train/test overlap: {len(tr & te)} shared hashes"
    assert va.isdisjoint(te), f"val/test overlap: {len(va & te)} shared hashes"


def _hash_class_table(df: pd.DataFrame, hash_col: str, label_col: str) -> tuple:
    """One row per unique hash -> its family label (first occurrence)."""
    hc = df.groupby(hash_col)[label_col].first()
    hashes = np.array(hc.index.tolist())
    labels = np.array(hc.values.tolist())
    return hashes, labels


def hash_group_split_3way(df: pd.DataFrame, hash_col: str, label_col: str,
                           test_size: float, val_size: float, seed: int,
                           min_hashes_to_stratify: int = 3) -> dict:
    """
    Stratified 3-way split at the hash level within a single pool of rows.
    Classes with < min_hashes_to_stratify hashes cannot be safely split
    (sklearn's stratify needs >=2 members per split); they are forced
    entirely into train, matching preprocess_fusion.py's documented fallback.
    """
    hashes, labels = _hash_class_table(df, hash_col, label_col)
    counts = Counter(labels)
    forced_train_mask = np.array([counts[y] < min_hashes_to_stratify for y in labels])

    h_forced = hashes[forced_train_mask]
    h_rest, y_rest = hashes[~forced_train_mask], labels[~forced_train_mask]

    h_tv, h_test = skl_split(h_rest, test_size=test_size, stratify=y_rest, random_state=seed)
    y_tv = np.array([dict(zip(hashes, labels))[h] for h in h_tv])
    val_ratio = val_size / (1.0 - test_size)
    h_train_rest, h_val = skl_split(h_tv, test_size=val_ratio, stratify=y_tv, random_state=seed)

    h_train = np.concatenate([h_train_rest, h_forced])

    split = {
        "mode": "same_arch",
        "train_hashes": set(h_train.tolist()),
        "val_hashes": set(h_val.tolist()),
        "test_hashes": set(h_test.tolist()),
        "forced_train_hashes": set(h_forced.tolist()),
    }
    assert_disjoint_splits(split)
    return split


def same_arch_split(df: pd.DataFrame, arch: str, hash_col: str = "Hash",
                     label_col: str = "MalwareFamily", arch_col: str = "Arch",
                     test_size: float = 0.20, val_size: float = 0.10,
                     seed: int = 42, min_hashes_to_stratify: int = 3) -> dict:
    """Grouped train/val/test split within one architecture's data."""
    sub = df[df[arch_col] == arch]
    split = hash_group_split_3way(sub, hash_col, label_col, test_size, val_size, seed,
                                   min_hashes_to_stratify=min_hashes_to_stratify)
    split["test_arch_scope"] = [arch]
    split["train_archs"] = [arch]
    split["test_arch"] = arch
    return split


def cross_arch_split(df: pd.DataFrame, train_archs: list, test_arch: str,
                      hash_col: str = "Hash", label_col: str = "MalwareFamily",
                      arch_col: str = "Arch", val_size: float = 0.10,
                      seed: int = 42, min_hashes_to_stratify: int = 3) -> dict:
    """
    Train on `train_archs`, test entirely on `test_arch` (never seen during
    training). `val` is a hash-grouped stratified slice carved out of the
    train-archs pool only — the test architecture contributes zero rows to
    train or val.
    """
    train_pool = df[df[arch_col].isin(train_archs)]
    test_pool = df[df[arch_col] == test_arch]

    hashes, labels = _hash_class_table(train_pool, hash_col, label_col)
    counts = Counter(labels)
    forced_train_mask = np.array([counts[y] < min_hashes_to_stratify for y in labels])

    h_forced = hashes[forced_train_mask]
    h_rest, y_rest = hashes[~forced_train_mask], labels[~forced_train_mask]

    h_train_rest, h_val = skl_split(h_rest, test_size=val_size, stratify=y_rest, random_state=seed)
    h_train = np.concatenate([h_train_rest, h_forced])

    test_hashes = set(test_pool[hash_col].unique().tolist())

    split = {
        "mode": "cross_arch",
        "train_hashes": set(h_train.tolist()),
        "val_hashes": set(h_val.tolist()),
        "test_hashes": test_hashes,
        "forced_train_hashes": set(h_forced.tolist()),
        "test_arch_scope": [test_arch],
        "train_archs": list(train_archs),
        "test_arch": test_arch,
    }
    assert_disjoint_splits(split)
    return split


def open_set_split(df: pd.DataFrame, held_out_family: str, base_split_fn,
                    hash_col: str = "Hash", label_col: str = "MalwareFamily",
                    arch_col: str = "Arch", **base_kwargs) -> dict:
    """
    Wrap same_arch_split / cross_arch_split: `held_out_family` is excluded
    from the pool `base_split_fn` sees, so it can never enter train/val by
    construction. All of `held_out_family`'s hashes that fall within the
    resulting split's test scope (same arch, or the held-out test arch) are
    then added to test and returned separately in `unknown_hashes` so the
    caller can relabel them UNKNOWN. A family entirely absent from the
    training architectures (e.g. Tsunami, ARM-only) needs no filtering —
    it simply never appears in `known_df` and is naturally unseen.
    """
    known_df = df[df[label_col] != held_out_family]
    split = base_split_fn(known_df, hash_col=hash_col, label_col=label_col,
                           arch_col=arch_col, **base_kwargs)

    held_mask = (df[label_col] == held_out_family) & (df[arch_col].isin(split["test_arch_scope"]))
    unknown_hashes = set(df.loc[held_mask, hash_col].unique().tolist())

    # Held-out hashes must not already sit in train/val (filtered out via known_df,
    # but assert explicitly since this is the property the whole experiment relies on).
    assert unknown_hashes.isdisjoint(split["train_hashes"]), \
        f"{held_out_family} hashes leaked into train"
    assert unknown_hashes.isdisjoint(split["val_hashes"]), \
        f"{held_out_family} hashes leaked into val"

    split = dict(split)  # shallow copy, don't mutate base_split_fn's dict in place
    split["mode"] = f"open_set+{split['mode']}"
    split["held_out_family"] = held_out_family
    split["unknown_hashes"] = unknown_hashes
    split["test_hashes"] = split["test_hashes"] | unknown_hashes
    assert_disjoint_splits(split)
    return split


def relabel_unknown(y: pd.Series, hash_series: pd.Series, unknown_hashes: set) -> pd.Series:
    """Apply the UNKNOWN relabelling for rows whose Hash is in unknown_hashes."""
    y = y.copy()
    y[hash_series.isin(unknown_hashes)] = UNKNOWN_LABEL
    return y


def expand_hashes_to_mask(df: pd.DataFrame, hash_col: str, hash_set: set) -> pd.Series:
    return df[hash_col].isin(hash_set)
