"""
census.py — Experiment-hash census across all four architectures (Student's First Task).

For every (Architecture, MalwareFamily) pair, counts:
  - pcap_hashes   : unique experiment hashes present in pcap.csv/parquet
  - sar_hashes    : unique experiment hashes present in sar.csv/parquet
  - fusible_hashes: unique hashes present in BOTH (Hash is the join key used
                    by preprocess_fusion.py and src/caos/build_dataset.py)

`fusible_hashes` is the number that matters: it is the true unit of
evidence for every downstream experiment, because the fusion pipeline
inner-joins PCAP flows to SAR-by-hash aggregates on Hash. A hash with only
PCAP or only SAR rows contributes zero fused samples.

Usage:
    python src/caos/census.py --data-root ../Dataset --out results/caos/census.csv

Reads directly from the CSVs (not Parquet) because the last three columns
(..., Hash, MalwareFamily, Arch) are guaranteed present as plain strings;
Parquet dtypes are already validated identical in schema.py.
"""
import argparse
import sys
from pathlib import Path

import pandas as pd

ARCHS = ["mipsel", "mips", "x86", "arm"]

# Families the brief instructs to exclude from evaluation (too few
# independent experiment hashes to split or leave out). Kept in the
# census for transparency but flagged.
SINGLETON_FAMILIES = {"Agent", "Rudedevil"}
UNVERIFIED_LABELS = {"Unknown"}  # absent from dataset authors' own combined.csv summary


def _arch_dir(data_root: Path, arch: str) -> Path:
    """CIC-YNU-IoTMal2026 tree: Dataset/<arch>/<arch>/CSVs/{pcap,sar}.csv"""
    nested = data_root / arch / arch / "CSVs"
    if nested.exists():
        return nested
    flat = data_root / arch / "CSVs"
    if flat.exists():
        return flat
    raise FileNotFoundError(f"No CSVs/ folder found for arch={arch} under {data_root}")


def _hash_set(csv_path: Path, family_col="MalwareFamily", hash_col="Hash") -> pd.DataFrame:
    """Return unique (MalwareFamily, Hash) pairs from a pcap.csv or sar.csv."""
    df = pd.read_csv(csv_path, usecols=[hash_col, family_col])
    return df.drop_duplicates()


def census_one_arch(data_root: Path, arch: str) -> pd.DataFrame:
    d = _arch_dir(data_root, arch)
    pcap_pairs = _hash_set(d / "pcap.csv")
    sar_pairs = _hash_set(d / "sar.csv")

    pcap_hashes = set(zip(pcap_pairs["MalwareFamily"], pcap_pairs["Hash"]))
    sar_hashes = set(zip(sar_pairs["MalwareFamily"], sar_pairs["Hash"]))
    fusible = pcap_hashes & sar_hashes

    families = sorted(set(f for f, _ in pcap_hashes) | set(f for f, _ in sar_hashes))
    rows = []
    for fam in families:
        n_pcap = sum(1 for f, _ in pcap_hashes if f == fam)
        n_sar = sum(1 for f, _ in sar_hashes if f == fam)
        n_fus = sum(1 for f, _ in fusible if f == fam)
        rows.append({
            "arch": arch,
            "family": fam,
            "pcap_hashes": n_pcap,
            "sar_hashes": n_sar,
            "fusible_hashes": n_fus,
            "excluded_singleton": fam in SINGLETON_FAMILIES,
            "unverified_label": fam in UNVERIFIED_LABELS,
        })
    return pd.DataFrame(rows)


def build_census(data_root: Path) -> pd.DataFrame:
    frames = [census_one_arch(data_root, a) for a in ARCHS]
    census = pd.concat(frames, ignore_index=True)
    return census.sort_values(["family", "arch"]).reset_index(drop=True)


def summarise(census: pd.DataFrame) -> pd.DataFrame:
    """Total fusible hashes per family across all 4 archs (the LOFO feasibility table)."""
    usable = census[~census["excluded_singleton"] & ~census["unverified_label"]]
    total = (usable.groupby("family")["fusible_hashes"]
             .sum().sort_values(ascending=False).reset_index())
    total.columns = ["family", "total_fusible_hashes_all_archs"]
    return total


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data-root", default="../Dataset",
                     help="Path to the Dataset/ folder (contains mipsel/, mips/, x86/, arm/)")
    ap.add_argument("--out", default="results/caos/census.csv")
    args = ap.parse_args()

    data_root = Path(args.data_root).resolve()
    census = build_census(data_root)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    census.to_csv(out_path, index=False)

    summary = summarise(census)
    summary_path = out_path.with_name(out_path.stem + "_summary.csv")
    summary.to_csv(summary_path, index=False)

    print(f"Census written to {out_path}")
    print(f"Summary written to {summary_path}\n")
    print("=== Table 1: fusible hashes per (arch, family) ===")
    print(census.to_string(index=False))
    print("\n=== Total fusible hashes per family (all 4 archs, excl. singletons/Unknown) ===")
    print(summary.to_string(index=False))

    # Sanity flags for the supervisor checkpoint
    thin = summary[summary["total_fusible_hashes_all_archs"] < 50]
    if not thin.empty:
        print("\n[WARNING] Families with <50 total fusible hashes across all archs "
              "(leave-one-family-out results on these will carry wide CIs):")
        print(thin.to_string(index=False))


if __name__ == "__main__":
    main()
