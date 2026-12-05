"""
leakage.py — Reproducible CLI for the architecture-leakage filtering step
that CLAUDE.md documents as a real finding (44/421 canonical features encode
host/VM hardware configuration, not malware behaviour — see schema.py's
compute_arch_leakage_scores docstring) but that, before this file existed,
was never callable from any main() (verified: schema.py's own main() only
calls build_schema, never compute_arch_leakage_scores / filter_schema_by_
leakage). Reproducing CLAUDE.md's documented pipeline step-by-step
(schema.py -> build_dataset.py) would silently regenerate a 421-feature,
UNFILTERED schema — a real reproducibility gap, fixed here.

Four-step regeneration order (this script is step 3):
  1. schema.py        --out data/caos/schema_raw.json      (421 features, unfiltered)
  2. build_dataset.py --schema data/caos/schema_raw.json --out-dir data/caos/fused_raw
  3. leakage.py       (this file) -> arch_leakage_scores.csv + FINAL filtered schema.json
  4. build_dataset.py --schema data/caos/schema.json --out-dir data/caos/fused
                                                       (377 features — what everything else reads)

Usage:
    python src/caos/leakage.py --data-root ../Dataset \
        --raw-schema data/caos/schema_raw.json --raw-fused-dir data/caos/fused_raw \
        --out-schema data/caos/schema.json --out-scores results/caos/arch_leakage_scores.csv
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # src/
from utils import get_logger

from caos.schema import ARCHS, build_schema, compute_arch_leakage_scores, filter_schema_by_leakage
from caos.build_dataset import build_arch

log = get_logger("leakage")


def regenerate(data_root: Path, raw_schema_path: Path, raw_fused_dir: Path,
               out_schema_path: Path, out_scores_path: Path,
               archs: list = ARCHS, threshold: float = 0.85) -> dict:
    """Runs steps 1-3 of the module docstring's four-step order in one call
    (step 4, rebuilding data/caos/fused/ on the FINAL schema, is a separate
    build_dataset.py invocation — left to the caller since it's identical to
    that script's existing normal usage)."""
    log.info(f"Building RAW (unfiltered) {len(archs)}-arch schema from {data_root} ...")
    raw_schema = build_schema(data_root, archs=archs)
    raw_schema_path.parent.mkdir(parents=True, exist_ok=True)
    raw_schema_path.write_text(json.dumps(raw_schema, indent=2))
    log.info(f"  {raw_schema['n_fused_features_final']} candidate features -> {raw_schema_path}")

    log.info(f"Fusing raw (unfiltered) data for leakage scoring -> {raw_fused_dir} ...")
    raw_fused_dir.mkdir(parents=True, exist_ok=True)
    for arch in archs:
        fused = build_arch(data_root, arch, raw_schema)
        fused.to_parquet(raw_fused_dir / f"{arch}.parquet", index=False)

    feature_cols = (raw_schema["pcap_features"] + raw_schema["sar_passthrough_features"]
                     + raw_schema["sar_indexed_expanded_features"])
    log.info(f"Computing architecture-leakage scores over {len(feature_cols)} features ...")
    leakage_df = compute_arch_leakage_scores(raw_fused_dir, archs, feature_cols)
    out_scores_path.parent.mkdir(parents=True, exist_ok=True)
    leakage_df.to_csv(out_scores_path, index=False)

    final_schema = filter_schema_by_leakage(raw_schema, leakage_df, threshold=threshold)
    out_schema_path.parent.mkdir(parents=True, exist_ok=True)
    out_schema_path.write_text(json.dumps(final_schema, indent=2))

    n_excluded = final_schema["arch_leakage_filter"]["n_excluded_raw_features"]
    log.success(
        f"{n_excluded} features excluded (leakage_score > {threshold}) -> "
        f"{final_schema['n_fused_features_final']} final features. "
        f"Scores -> {out_scores_path}. Schema -> {out_schema_path}. "
        f"Now rerun build_dataset.py with --schema {out_schema_path} to refresh "
        f"the fused data every experiment actually reads."
    )
    return final_schema


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data-root", default="../Dataset")
    ap.add_argument("--raw-schema", default="data/caos/schema_raw.json")
    ap.add_argument("--raw-fused-dir", default="data/caos/fused_raw")
    ap.add_argument("--out-schema", default="data/caos/schema.json")
    ap.add_argument("--out-scores", default="results/caos/arch_leakage_scores.csv")
    ap.add_argument("--archs", nargs="+", default=ARCHS)
    ap.add_argument("--threshold", type=float, default=0.85)
    args = ap.parse_args()

    regenerate(
        data_root=Path(args.data_root).resolve(),
        raw_schema_path=Path(args.raw_schema),
        raw_fused_dir=Path(args.raw_fused_dir),
        out_schema_path=Path(args.out_schema),
        out_scores_path=Path(args.out_scores),
        archs=args.archs,
        threshold=args.threshold,
    )


if __name__ == "__main__":
    main()
