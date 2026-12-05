"""
schema.py — Canonical, device-index-invariant feature schema across architectures.

Why this exists
----------------
PCAP headers are byte-identical across MIPSEL/MIPS/x86/ARM (verified: md5
311cbc1e... on all four pcap.csv files) — 39 numeric flow features, used as-is.

SAR headers are NOT identical: 394/394/411/463 raw columns respectively, with
only 361 in common across MIPSEL/MIPS/x86, and 163 of THOSE 361 are still
device-indexed (`network.net-dev[1].txpck`, `interrupts[11].all`,
`disk[0].avgqu-sz`, ...). Slot `net-dev[1]` is not the same NIC on MIPSEL as
on x86 — comparing these columns directly compares features whose meaning
shifts between architectures. This is the confound behind the existing
src/exp_cross_arch.py, which zero-fills missing columns and clips to ±50σ
(see exp_cross_arch.py:161-179) rather than fixing the underlying mismatch.

Fix: for every indexed metric family `<prefix>[<idx>]<suffix>`, collapse all
present indices into three device-count-invariant aggregates:
    <prefix><suffix>__sum, <prefix><suffix>__mean, <prefix><suffix>__max
computed row-wise (one raw SAR sample = one row) BEFORE per-hash averaging.
A feature only enters the final schema if every one of the four
architectures has it — no zero-filling anywhere. Degenerate aggregates
(e.g. summing a constant "core id" column) are harmless: the existing
zero-variance filter (preprocessing.remove_zero_variance) removes them
downstream in build_dataset.py, same as the original pipeline.

Usage:
    python src/caos/schema.py --data-root ../Dataset --out data/caos/schema.json
"""
import argparse
import json
import re
from pathlib import Path

import pandas as pd

ARCHS = ["mipsel", "mips", "x86", "arm"]

SAR_METADATA_COLS = ["timestamp", "interval", "Hash", "MalwareFamily", "Arch"]
PCAP_METADATA_COLS = ["Hash", "MalwareFamily", "Arch"]

# Matches "<prefix>[<digits>]<suffix>", e.g.
#   "cpu-load[0].usr"          -> prefix="cpu-load",        idx="0",  suffix=".usr"
#   "network.net-dev[1].txpck" -> prefix="network.net-dev",  idx="1",  suffix=".txpck"
#   "interrupts[11].all"       -> prefix="interrupts",       idx="11", suffix=".all"
INDEX_RE = re.compile(r"^(?P<prefix>.+)\[(?P<idx>\d+)\](?P<suffix>.*)$")


def arch_dir(data_root: Path, arch: str) -> Path:
    nested = data_root / arch / arch
    return nested if nested.exists() else data_root / arch


def find_data_file(arch_directory: Path, name: str) -> Path:
    """Prefer Parquet (cheap header read via pyarrow schema); fall back to CSV nrows=0."""
    for sub in ("Parquet_Format", "Parquet Format"):
        p = arch_directory / sub / f"{name}.parquet"
        if p.exists():
            return p
    p = arch_directory / "CSVs" / f"{name}.csv"
    if p.exists():
        return p
    raise FileNotFoundError(f"Could not find {name}.(parquet|csv) under {arch_directory}")


def read_columns(path: Path) -> list:
    if path.suffix == ".parquet":
        import pyarrow.parquet as pq
        return pq.ParquetFile(path).schema.names
    return pd.read_csv(path, nrows=0).columns.tolist()


def parse_indexed_column(col: str):
    """Return (canonical_base, is_indexed). Non-indexed columns pass through unchanged."""
    m = INDEX_RE.match(col)
    if not m:
        return col, False
    base = m.group("prefix") + m.group("suffix")
    return base, True


def canonicalize_columns(columns: list) -> dict:
    """
    Map every raw SAR column (minus metadata) to its canonical base name.
    Returns {base_name: {"indexed": bool, "raw_cols": [...]}}
    """
    out = {}
    for col in columns:
        if col in SAR_METADATA_COLS:
            continue
        base, indexed = parse_indexed_column(col)
        entry = out.setdefault(base, {"indexed": indexed, "raw_cols": []})
        entry["raw_cols"].append(col)
        # A base is "indexed" if ANY raw column mapping to it carried an index —
        # keeps behaviour correct even if oddly only some indices exist.
        entry["indexed"] = entry["indexed"] or indexed
    return out


def sar_canonical_features_for_arch(data_root: Path, arch: str) -> dict:
    d = arch_dir(data_root, arch)
    cols = read_columns(find_data_file(d, "sar"))
    return canonicalize_columns(cols)


def pcap_features_for_arch(data_root: Path, arch: str) -> list:
    d = arch_dir(data_root, arch)
    cols = read_columns(find_data_file(d, "pcap"))
    return [c for c in cols if c not in PCAP_METADATA_COLS]


def build_schema(data_root: Path, archs: list = ARCHS) -> dict:
    # PCAP: assert identical across archs, then use as-is.
    pcap_sets = {a: pcap_features_for_arch(data_root, a) for a in archs}
    first_arch = archs[0]
    for a in archs[1:]:
        if pcap_sets[a] != pcap_sets[first_arch]:
            raise ValueError(
                f"PCAP schema mismatch: {a} differs from {first_arch}. "
                f"Expected byte-identical headers (verified previously via md5)."
            )
    pcap_features = pcap_sets[first_arch]

    # SAR: canonicalize per arch, then intersect base names across all archs.
    per_arch_canonical = {a: sar_canonical_features_for_arch(data_root, a) for a in archs}
    per_arch_raw_counts = {a: len(read_columns(find_data_file(arch_dir(data_root, a), "sar")))
                            for a in archs}

    base_sets = [set(per_arch_canonical[a].keys()) for a in archs]
    common_bases = set.intersection(*base_sets)

    sar_passthrough = sorted(b for b in common_bases if not per_arch_canonical[first_arch][b]["indexed"])
    sar_indexed_bases = sorted(b for b in common_bases if per_arch_canonical[first_arch][b]["indexed"])

    # Expand indexed bases into the 3 aggregate column names used downstream.
    sar_indexed_expanded = [f"{b}__{agg}" for b in sar_indexed_bases for agg in ("sum", "mean", "max")]

    schema = {
        "archs": archs,
        "pcap_features": pcap_features,
        "n_pcap_features": len(pcap_features),
        "sar_passthrough_features": sar_passthrough,
        "sar_indexed_bases": sar_indexed_bases,
        "sar_indexed_expanded_features": sar_indexed_expanded,
        "n_sar_features_final": len(sar_passthrough) + len(sar_indexed_expanded),
        "n_fused_features_final": len(pcap_features) + len(sar_passthrough) + len(sar_indexed_expanded),
        "per_arch_raw_sar_column_counts": per_arch_raw_counts,
        "per_arch_canonical_base_counts": {a: len(per_arch_canonical[a]) for a in archs},
        "n_common_canonical_bases": len(common_bases),
        "sar_metadata_cols_dropped": SAR_METADATA_COLS,
    }
    return schema


def apply_sar_schema(df_raw: pd.DataFrame, schema: dict) -> pd.DataFrame:
    """
    Collapse one architecture's raw SAR rows (one row = one sample) onto the
    canonical schema. Call this BEFORE per-hash averaging (aggregate_sar_by_hash
    -style step) — the sum/mean/max aggregation happens across the DEVICE axis
    here; averaging across the SAMPLE/TIME axis happens afterwards, in
    build_dataset.py, exactly as in the original preprocess_fusion.py pipeline.

    No zero-filling: raises if a schema column cannot be constructed from df_raw.
    """
    out = pd.DataFrame(index=df_raw.index)

    # Passthrough columns
    for col in schema["sar_passthrough_features"]:
        if col not in df_raw.columns:
            raise KeyError(f"Passthrough column '{col}' missing from this arch's raw SAR data")
        out[col] = pd.to_numeric(df_raw[col], errors="coerce")

    # Indexed bases -> __sum / __mean / __max across whatever indices this arch has
    canon = canonicalize_columns(df_raw.columns.tolist())
    for base in schema["sar_indexed_bases"]:
        raw_cols = canon.get(base, {}).get("raw_cols", [])
        if not raw_cols:
            raise KeyError(f"Indexed base '{base}' has no raw columns in this arch's SAR data")
        block = df_raw[raw_cols].apply(pd.to_numeric, errors="coerce")
        out[f"{base}__sum"] = block.sum(axis=1, skipna=True)
        out[f"{base}__mean"] = block.mean(axis=1, skipna=True)
        out[f"{base}__max"] = block.max(axis=1, skipna=True)

    return out


def compute_arch_leakage_scores(fused_dir: Path, archs: list, feature_cols: list) -> pd.DataFrame:
    """
    For each canonical feature, an eta-squared-style score in [0, 1]: the
    fraction of total variance explained by ARCHITECTURE IDENTITY alone,
    vs by variance within an architecture (which is where genuine malware-
    behaviour signal lives). Aggregates to one row per Hash first — the
    natural statistical unit — so within-arch variance isn't swamped by
    thousands of near-duplicate flow-rows sharing one hash's (near-constant)
    SAR values.

    Why this exists: verified directly on E3 (train MIPSEL+MIPS, test x86)
    that 15/421 canonical features are >20 sigma from the train distribution
    for ~100% of x86 rows — not scattered outliers but a deterministic
    per-architecture shift, e.g. power-management.cpu-frequency (the actual
    CPU clock speed of the emulated target), memory.vmused (VM memory size),
    filesystems.%Iused/Ifree/Iused (disk image / filesystem setup),
    interrupts.intr (hardware/hypervisor interrupt volume). These are
    properties of the HOST/VM CONFIGURATION for that architecture, not of
    the malware's behaviour — canonicalising their column NAMES (schema.py's
    original job) does nothing to fix this, because the leak isn't a naming
    mismatch, it's the feature itself. A high leakage_score flags exactly
    this: variance dominated by "which architecture produced this row" is
    the opposite of what CAOS-IDS's architecture-invariance objective (GRL)
    is trying to achieve, and at the magnitudes observed here it swamps any
    genuine behavioural signal once scaled — no amount of adversarial
    training on the ENCODER can compensate for the RAW FEATURE itself being
    this informative about architecture identity.
    """
    hash_level_frames = []
    for arch in archs:
        df = pd.read_parquet(fused_dir / f"{arch}.parquet")
        agg = df.groupby("Hash")[feature_cols].mean()
        agg["Arch"] = arch
        hash_level_frames.append(agg)
    hl = pd.concat(hash_level_frames, ignore_index=True)

    grand_mean = hl[feature_cols].mean()
    arch_means = hl.groupby("Arch")[feature_cols].mean()
    arch_counts = hl.groupby("Arch").size()
    n_total = arch_counts.sum()

    between = ((arch_means.sub(grand_mean, axis=1) ** 2)
               .multiply(arch_counts, axis=0)).sum() / n_total
    within_per_arch = hl.groupby("Arch")[feature_cols].var(ddof=0).fillna(0.0)
    within = (within_per_arch.multiply(arch_counts, axis=0)).sum() / n_total

    leakage = between / (between + within + 1e-12)
    return pd.DataFrame({
        "feature": feature_cols, "leakage_score": leakage.values,
        "between_arch_var": between.values, "within_arch_var": within.values,
    }).sort_values("leakage_score", ascending=False).reset_index(drop=True)


def filter_schema_by_leakage(schema: dict, leakage_df: pd.DataFrame, threshold: float = 0.8) -> dict:
    """Remove features (or, for indexed SAR bases, the whole base) whose
    leakage_score exceeds `threshold` from the schema. Returns a new dict;
    does not mutate the input."""
    high_leak = set(leakage_df.loc[leakage_df["leakage_score"] > threshold, "feature"])
    excluded_bases = set()
    for base in schema["sar_indexed_bases"]:
        if any(f"{base}__{agg}" in high_leak for agg in ("sum", "mean", "max")):
            excluded_bases.add(base)

    new_schema = dict(schema)
    new_schema["pcap_features"] = [f for f in schema["pcap_features"] if f not in high_leak]
    new_schema["sar_passthrough_features"] = [f for f in schema["sar_passthrough_features"] if f not in high_leak]
    new_schema["sar_indexed_bases"] = [b for b in schema["sar_indexed_bases"] if b not in excluded_bases]
    new_schema["sar_indexed_expanded_features"] = [
        f"{b}__{agg}" for b in new_schema["sar_indexed_bases"] for agg in ("sum", "mean", "max")
    ]
    new_schema["n_pcap_features"] = len(new_schema["pcap_features"])
    new_schema["n_sar_features_final"] = (len(new_schema["sar_passthrough_features"])
                                           + len(new_schema["sar_indexed_expanded_features"]))
    new_schema["n_fused_features_final"] = new_schema["n_pcap_features"] + new_schema["n_sar_features_final"]
    new_schema["arch_leakage_filter"] = {
        "threshold": threshold,
        "n_excluded_raw_features": len(high_leak),
        "n_excluded_indexed_bases": len(excluded_bases),
        "excluded_features": sorted(high_leak),
        "excluded_indexed_bases": sorted(excluded_bases),
    }
    return new_schema


def rank_features_by_leakage(leakage_df: pd.DataFrame) -> list:
    """Raw feature names, most architecture-identifying first (stable for ties)."""
    return leakage_df.sort_values("leakage_score", ascending=False, kind="mergesort")["feature"].tolist()


def filter_schema_top_k(schema: dict, leakage_df: pd.DataFrame, k: int):
    """Remove the k most architecture-identifying raw features (column level).

    Unlike filter_schema_by_leakage (threshold, whole indexed-base removal), this
    works on individual fused columns so a dose-response over k is possible.
    Returns (new_schema, removed_feature_names); the input is not mutated. Only
    the lists the model reads are updated (pcap_features decides the PCAP/SAR
    split; the SAR lists keep the dataset's own column bookkeeping)."""
    if k < 0:
        raise ValueError("k must be >= 0")
    removed = rank_features_by_leakage(leakage_df)[:k]
    drop = set(removed)
    new_schema = dict(schema)
    new_schema["pcap_features"] = [f for f in schema["pcap_features"] if f not in drop]
    new_schema["sar_passthrough_features"] = [f for f in schema["sar_passthrough_features"] if f not in drop]
    new_schema["sar_indexed_expanded_features"] = [f for f in schema["sar_indexed_expanded_features"] if f not in drop]
    new_schema["n_pcap_features"] = len(new_schema["pcap_features"])
    new_schema["n_sar_features_final"] = (len(new_schema["sar_passthrough_features"])
                                           + len(new_schema["sar_indexed_expanded_features"]))
    new_schema["n_fused_features_final"] = new_schema["n_pcap_features"] + new_schema["n_sar_features_final"]
    new_schema["leakage_top_k_removed"] = {"k": k, "features": removed}
    return new_schema, removed


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data-root", default="../Dataset")
    ap.add_argument("--out", default="data/caos/schema.json")
    args = ap.parse_args()

    data_root = Path(args.data_root).resolve()
    schema = build_schema(data_root)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(schema, indent=2))

    print(f"Schema written to {out_path}")
    print(f"  PCAP features:               {schema['n_pcap_features']}")
    print(f"  SAR passthrough features:    {len(schema['sar_passthrough_features'])}")
    print(f"  SAR indexed bases:           {len(schema['sar_indexed_bases'])} "
          f"-> {len(schema['sar_indexed_expanded_features'])} expanded columns")
    print(f"  Total fused feature space:   {schema['n_fused_features_final']}")
    print(f"  Raw SAR columns per arch:    {schema['per_arch_raw_sar_column_counts']}")
    print(f"  Canonical bases per arch:    {schema['per_arch_canonical_base_counts']}")
    print(f"  Common canonical bases:      {schema['n_common_canonical_bases']}")


if __name__ == "__main__":
    main()
