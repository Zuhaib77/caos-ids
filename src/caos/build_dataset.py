"""
build_dataset.py — Per-architecture PCAP+SAR fusion on the canonical schema.

Generalises src/preprocess_fusion.py (which fuses MIPSEL only, on its own raw
per-arch SAR columns) to all four architectures, emitting a fused Parquet per
arch that shares EXACTLY the same feature columns everywhere — the
precondition every cross_arch/open_set experiment in splits.py depends on.

Deliberately does NOT apply per-arch zero-variance / correlation filtering
here: doing so before the canonical schema is fixed would let each arch drop
different columns and reintroduce the exact device-index misalignment
schema.py exists to remove. Any such filtering belongs later, fit on the
TRAIN split only inside train_caos.py, and applied identically to every arch.

Output: data/caos/fused/{arch}.parquet, one row per PCAP flow, columns:
    Hash, MalwareFamily, Arch, <pcap_features...>, <sar_features...>

Usage:
    python src/caos/build_dataset.py --data-root ../Dataset \
        --schema data/caos/schema.json --out-dir data/caos/fused
"""
import argparse
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # src/
from utils import get_logger, Timer
from preprocessing import impute_missing

from caos.schema import ARCHS, arch_dir, find_data_file, apply_sar_schema

log = get_logger("build_dataset")

# Unknown: unattributed residue — absent from the dataset authors' own
# combined.csv summary (Dataset/Supplementary_Information/combined.csv lists
# Mirai/Benign/DarkNexus/Gafgyt/Generic/Tsunami/Agent/Rudedevil only). Not
# usable as ground truth for anything, including open-set "unseen" eval.
# Agent, Rudedevil: singleton hashes — brief explicitly excludes these.
DROP_LABELS = {"Unknown", "Agent", "Rudedevil"}


def _read_table(path: Path) -> pd.DataFrame:
    return pd.read_parquet(path) if path.suffix == ".parquet" else pd.read_csv(path)


def load_sar_fused_by_hash(data_root: Path, arch: str, schema: dict) -> pd.DataFrame:
    """Canonicalise SAR columns (device axis), then average by Hash (sample axis)."""
    d = arch_dir(data_root, arch)
    sar = _read_table(find_data_file(d, "sar"))

    before = len(sar)
    sar = sar[~sar["MalwareFamily"].isin(DROP_LABELS)].reset_index(drop=True)
    log.info(f"[{arch}] SAR: {before:,} -> {len(sar):,} rows after dropping {sorted(DROP_LABELS)}")

    hash_col = sar["Hash"]
    canon = apply_sar_schema(sar, schema)
    canon["Hash"] = hash_col.values

    feature_cols = [c for c in canon.columns if c != "Hash"]
    agg = canon.groupby("Hash")[feature_cols].mean().reset_index()
    log.info(f"[{arch}] SAR aggregated by Hash: {len(agg):,} unique hashes x {len(feature_cols)} features")
    return agg


def load_pcap(data_root: Path, arch: str, schema: dict) -> pd.DataFrame:
    d = arch_dir(data_root, arch)
    pcap = _read_table(find_data_file(d, "pcap"))

    before = len(pcap)
    pcap = pcap[~pcap["MalwareFamily"].isin(DROP_LABELS)].reset_index(drop=True)
    log.info(f"[{arch}] PCAP: {before:,} -> {len(pcap):,} rows after dropping {sorted(DROP_LABELS)}")

    keep = ["Hash", "MalwareFamily"] + schema["pcap_features"]
    return pcap[keep].copy()


def build_arch(data_root: Path, arch: str, schema: dict) -> pd.DataFrame:
    with Timer() as t:
        sar_agg = load_sar_fused_by_hash(data_root, arch, schema)
        pcap = load_pcap(data_root, arch, schema)

        fused = pcap.merge(sar_agg, on="Hash", how="inner")
        dropped = len(pcap) - len(fused)
        log.info(f"[{arch}] Fusion join: {len(pcap):,} PCAP rows -> {len(fused):,} fused "
                 f"(dropped {dropped:,} with no SAR-hash match)")

        sar_feature_cols = schema["sar_passthrough_features"] + schema["sar_indexed_expanded_features"]
        feature_cols = schema["pcap_features"] + sar_feature_cols
        fused[feature_cols] = impute_missing(fused[feature_cols])

        fused["Arch"] = arch
        fused = fused[["Hash", "MalwareFamily", "Arch"] + feature_cols]

    log.success(f"[{arch}] Built in {t}: {fused.shape[0]:,} rows x {fused.shape[1] - 3} features, "
                f"{fused['Hash'].nunique():,} unique hashes")
    return fused


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data-root", default="../Dataset")
    ap.add_argument("--schema", default="data/caos/schema.json")
    ap.add_argument("--out-dir", default="data/caos/fused")
    ap.add_argument("--archs", nargs="+", default=ARCHS)
    args = ap.parse_args()

    data_root = Path(args.data_root).resolve()
    schema = json.loads(Path(args.schema).read_text())
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    manifest = {}
    for arch in args.archs:
        fused = build_arch(data_root, arch, schema)
        out_path = out_dir / f"{arch}.parquet"
        fused.to_parquet(out_path, index=False)
        manifest[arch] = {
            "rows": int(len(fused)),
            "unique_hashes": int(fused["Hash"].nunique()),
            "families": {k: int(v) for k, v in fused["MalwareFamily"].value_counts().to_dict().items()},
            "n_features": len(fused.columns) - 3,
            "path": str(out_path),
        }
        log.info(f"[{arch}] Saved -> {out_path}")

    manifest_path = out_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2))
    log.success(f"All architectures built. Manifest -> {manifest_path}")

    # Cross-arch sanity: every arch must expose the exact same feature columns.
    all_feature_sets = set()
    for arch in args.archs:
        cols = tuple(pd.read_parquet(out_dir / f"{arch}.parquet", columns=None).columns)
        all_feature_sets.add(cols)
    assert len(all_feature_sets) == 1, \
        "BUG: fused parquets do not share identical columns across archs"
    log.success("Verified: all architectures share identical fused feature columns.")


if __name__ == "__main__":
    main()
