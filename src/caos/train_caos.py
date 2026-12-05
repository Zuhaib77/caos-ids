"""
train_caos.py — CAOS-IDS training loop: dual-encoder model, family-level
SupCon, GRL architecture-adversarial loss, EMA prototypes, open-set threshold
calibration. Callable as a library function (run_experiments.py drives E1-E7)
or standalone for a single run / smoke test.

Pipeline for one call to `run_caos_experiment`:
  1. Load fused parquet(s) for the archs involved.
  2. Build the split (same_arch / cross_arch / open_set) via splits.py.
  3. Fit StandardScaler on TRAIN rows only; transform val/test with it.
  4. Wrap train rows in a PKHashSampler (sampler.py) — arch-balanced,
     family-balanced batches, the mechanism that makes cross-architecture
     same-family contrastive pairs likely rather than accidental.
  5. Train CAOSIDS (model.py) with L = CE + lambda_sc*SupCon + lambda_adv*L_arch(GRL).
  6. Calibrate the open-set threshold on KNOWN-ONLY val data at 95% known-TPR
     (metrics.calibrate_threshold_at_known_tpr) — never on data containing
     unknowns.
  7. Evaluate on test: closed-set metrics (metrics.closed_set_metrics_both_levels)
     restricted to known classes, plus open-set metrics if this split has any
     UNKNOWN-relabelled test hashes.
"""
import gc
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, TensorDataset

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # src/
from utils import get_logger, set_seed
from preprocessing import scale_features

from caos.splits import (
    same_arch_split, cross_arch_split, open_set_split,
    expand_hashes_to_mask, relabel_unknown, UNKNOWN_LABEL,
)
from caos.atomic_io import atomic_savez_compressed
from caos.sampler import PKHashSampler
from caos.model import CAOSIDS
from caos.losses import SupConLoss, arch_adversarial_loss, grl_lambda_schedule
from caos.metrics import (
    closed_set_metrics_both_levels, unknown_detection_rate, open_set_f1,
    known_unknown_auroc, calibrate_threshold_at_known_tpr, apply_open_set_threshold,
    to_hash_level, open_set_metrics,
)

log = get_logger("train_caos")

FEATURE_START_COL = 3  # Hash, MalwareFamily, Arch, <features...>
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ──────────────────────────────────────────────────────────
# Data assembly
# ──────────────────────────────────────────────────────────

def load_fused(fused_dir: Path, archs: list) -> pd.DataFrame:
    frames = [pd.read_parquet(fused_dir / f"{a}.parquet") for a in archs]
    return pd.concat(frames, ignore_index=True)


def build_split(df: pd.DataFrame, mode: str, seed: int, **kwargs) -> dict:
    """mode: 'same_arch' | 'cross_arch' | 'open_set_same_arch' | 'open_set_cross_arch'"""
    if mode == "same_arch":
        return same_arch_split(df, seed=seed, **kwargs)
    if mode == "cross_arch":
        return cross_arch_split(df, seed=seed, **kwargs)
    if mode == "open_set_same_arch":
        return open_set_split(df, base_split_fn=same_arch_split, seed=seed, **kwargs)
    if mode == "open_set_cross_arch":
        return open_set_split(df, base_split_fn=cross_arch_split, seed=seed, **kwargs)
    raise ValueError(f"Unknown split mode: {mode}")


class CAOSTensors:
    """Holds the numpy/tensor views for one split slice (train/val/test)."""
    def __init__(self, X_pcap, X_sar, y_known, y_family_str, hash_ids, arch_str, is_unknown):
        self.X_pcap = X_pcap
        self.X_sar = X_sar
        self.y_known = y_known          # known-class index, -1 for UNKNOWN rows
        self.y_family_str = y_family_str  # raw family string, for SupCon labels / sampler
        self.hash_ids = hash_ids
        self.arch_str = arch_str
        self.is_unknown = is_unknown


def prepare_tensors(df_slice: pd.DataFrame, mask: pd.Series, unknown_hashes: set,
                     schema: dict, known_classes: list, scaler, clip_sigma: float = 20.0) -> CAOSTensors:
    sub = df_slice.loc[mask].reset_index(drop=True)
    n_pcap = len(schema["pcap_features"])
    feature_cols = df_slice.columns[FEATURE_START_COL:].tolist()

    X = sub[feature_cols].to_numpy(dtype=np.float64)
    if scaler is not None:
        if hasattr(scaler, "transform_with_arch"):  # per-architecture standardisation
            X = scaler.transform_with_arch(X, sub["Arch"].to_numpy())
        else:
            X = scaler.transform(X)
        # Cross-architecture distribution shift can be extreme even for
        # features that legitimately mean the same thing on both archs: a
        # feature with tiny variance in the TRAIN architectures (e.g. a
        # counter that barely moves on mips/mipsel) gets a tiny StandardScaler
        # std, so the SAME feature's genuinely different value on a held-out
        # arch (e.g. x86) can land tens of thousands of sigmas away — not a
        # data bug, just what "the train std was near-zero" does to z-scoring
        # an out-of-distribution value. Verified directly: x86 test features
        # (trained on mips+mipsel) reached 80,317 sigma on network.net-
        # ip.fwddgm, which saturated the encoder's BatchNorm/Linear stack and
        # collapsed EVERY x86 test prediction to a single class (Benign),
        # identically across all 3 seeds — a neural net has no tree-based
        # model's natural robustness to one wild outlier feature. The
        # original pipeline's src/exp_cross_arch.py already clips to ±50σ
        # for this exact reason (its column-alignment zero-filling was the
        # part that needed fixing — see schema.py's docstring — but its
        # clipping was a genuinely necessary safeguard, not part of that
        # confound). Clipped tighter here (±20σ) since a deep net is more
        # sensitive to extreme inputs than the tree ensembles that script
        # evaluated. Applied uniformly to train/val/test (not just
        # cross-arch test) for consistent behaviour.
        X = np.clip(X, -clip_sigma, clip_sigma)
    X_pcap, X_sar = X[:, :n_pcap].astype(np.float32), X[:, n_pcap:].astype(np.float32)

    is_unknown = sub["Hash"].isin(unknown_hashes).to_numpy()
    known_to_idx = {c: i for i, c in enumerate(known_classes)}
    y_known = np.array([known_to_idx.get(f, -1) for f in sub["MalwareFamily"]], dtype=np.int64)
    # UNKNOWN rows must map to -1 (never trained on / classified as a known idx)
    y_known[is_unknown] = -1

    return CAOSTensors(
        X_pcap=X_pcap, X_sar=X_sar, y_known=y_known,
        y_family_str=sub["MalwareFamily"].to_numpy(),
        hash_ids=sub["Hash"].to_numpy(), arch_str=sub["Arch"].to_numpy(),
        is_unknown=is_unknown,
    )


# ──────────────────────────────────────────────────────────
# Training
# ──────────────────────────────────────────────────────────

def train_one_run(df: pd.DataFrame, schema: dict, split: dict, known_classes: list,
                   cfg: dict, seed: int, pred_path: str = None) -> dict:
    set_seed(seed)
    torch.manual_seed(seed)

    unknown_hashes = split.get("unknown_hashes", set())
    train_mask = expand_hashes_to_mask(df, "Hash", split["train_hashes"])
    val_mask = expand_hashes_to_mask(df, "Hash", split["val_hashes"])
    test_mask = expand_hashes_to_mask(df, "Hash", split["test_hashes"])

    feature_cols = df.columns[FEATURE_START_COL:].tolist()
    # Only the fitted scaler is needed here (prepare_tensors below reads
    # straight from `df` and transforms each split itself) — scale_features
    # returns transformed train/val/test arrays too, which were previously
    # computed and immediately discarded (`_, _, _, scaler = ...`). For a
    # multi-hundred-thousand-row split at float64 that's several redundant
    # full-size array copies alive at once. Passing tiny val/test stand-ins
    # avoids materializing X_val_raw/X_test_raw at all — a real contributor
    # to a background OOM kill observed running E1-E7 back to back in one
    # process (verified: ~20 sequential training runs before the kill).
    if cfg.get("arch_standardise", False):
        # Optional: z-score every architecture with its own statistics (see
        # arch_scaler.py). Off by default, so all reported experiments are unchanged.
        from caos.arch_scaler import fit_arch_standardiser
        scaler = fit_arch_standardiser(df, feature_cols, train_mask, test_mask)
    else:
        X_train_raw = df.loc[train_mask, feature_cols].to_numpy(dtype=np.float64)
        _, _, _, scaler = scale_features(X_train_raw, X_train_raw[:1], X_train_raw[:1],
                                          method=cfg.get("scaler", "standard"))
        del X_train_raw

    clip_sigma = cfg.get("feature_clip_sigma", 20.0)
    train_t = prepare_tensors(df, train_mask, unknown_hashes, schema, known_classes, scaler, clip_sigma)
    val_t = prepare_tensors(df, val_mask, unknown_hashes, schema, known_classes, scaler, clip_sigma)
    test_t = prepare_tensors(df, test_mask, unknown_hashes, schema, known_classes, scaler, clip_sigma)

    # E6 modality ablation: zero the other modality's input rather than
    # changing the architecture, so the ablation isolates "does this
    # modality carry signal" from "is the encoder capacity different".
    ablate = cfg.get("ablate_modality")
    if ablate == "pcap":       # PCAP-only: zero SAR
        for t in (train_t, val_t, test_t):
            t.X_sar = np.zeros_like(t.X_sar)
    elif ablate == "sar":      # SAR-only: zero PCAP
        for t in (train_t, val_t, test_t):
            t.X_pcap = np.zeros_like(t.X_pcap)

    train_archs = sorted(set(train_t.arch_str.tolist()))
    arch_to_idx = {a: i for i, a in enumerate(train_archs)}

    n_pcap = len(schema["pcap_features"])
    n_sar = len(feature_cols) - n_pcap
    n_known = len(known_classes)
    n_archs = len(train_archs)

    model = CAOSIDS(n_pcap=n_pcap, n_sar=n_sar, n_known_classes=n_known, n_archs=n_archs,
                     embed_dim=cfg.get("embed_dim", 128), pcap_hidden=cfg.get("pcap_hidden", 128),
                     sar_hidden=cfg.get("sar_hidden", 256), fusion_hidden=cfg.get("fusion_hidden", 128),
                     dropout=cfg.get("dropout", 0.1)).to(DEVICE)

    use_supcon = cfg.get("lambda_sc", 1.0) > 0
    use_grl = cfg.get("lambda_adv", 1.0) > 0
    supcon_loss_fn = SupConLoss(temperature=cfg.get("temperature", 0.1))
    class_weight = None
    if cfg.get("class_weighted_ce", True):
        # Damped inverse-frequency weighting: raw inverse-frequency is too
        # aggressive at this dataset's imbalance ratio (Mirai:Generic ~
        # 309:1 on mipsel train) — it overcorrects so hard the majority
        # classes collapse to F1=0 (observed in the pipeline smoke test).
        # sqrt-damping (a standard mitigation) keeps rare classes upweighted
        # without destroying majority-class performance.
        counts = np.bincount(train_t.y_known[train_t.y_known >= 0], minlength=n_known).astype(np.float64)
        counts = np.maximum(counts, 1.0)
        w = (counts.sum() / (n_known * counts)) ** cfg.get("class_weight_damping", 0.5)
        w = w / w.mean()  # renormalize so mean weight stays ~1
        class_weight = torch.tensor(w, dtype=torch.float32, device=DEVICE)
    ce_loss_fn = torch.nn.CrossEntropyLoss(weight=class_weight)

    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.get("lr", 1e-3),
                                  weight_decay=cfg.get("weight_decay", 1e-5))

    # Family labels for SupCon must exclude UNKNOWN rows (none should be in train anyway)
    known_train_mask = train_t.y_known >= 0
    family_to_idx = {f: i for i, f in enumerate(sorted(set(train_t.y_family_str[known_train_mask].tolist())))}
    family_ids = np.array([family_to_idx[f] for f in train_t.y_family_str])

    sampler = PKHashSampler(
        hash_col=train_t.hash_ids, family_col=train_t.y_family_str, arch_col=train_t.arch_str,
        P=cfg.get("sampler_P", 4), K=cfg.get("sampler_K", 4), R=cfg.get("sampler_R", 4),
        steps_per_epoch=cfg.get("steps_per_epoch", 100), seed=seed,
    )

    X_pcap_t = torch.from_numpy(train_t.X_pcap)
    X_sar_t = torch.from_numpy(train_t.X_sar)
    y_known_t = torch.from_numpy(train_t.y_known)
    fam_t = torch.from_numpy(family_ids)
    arch_idx_t = torch.tensor([arch_to_idx[a] for a in train_t.arch_str], dtype=torch.long)

    # ── Checkpoint-selection stability fix ──────────────────────────────
    # Raw per-epoch val macro-F1 is unusable as a selection signal here: on
    # mipsel, val hash counts for DarkNexus/Gafgyt/Generic are single-digit
    # (observed: 8/4/1), so one or two lucky/unlucky predictions swing macro-F1
    # by 0.1-0.3 between adjacent epochs (verified: E2 seed=42 hit val_f1=0.82
    # at epoch 24 on pure noise, then test_f1 came back at 0.50 — a 0.32 gap).
    # Two independent mitigations:
    #   1. Restrict the SELECTION metric to classes with enough val hashes to
    #      be estimated reliably (min_val_hashes_for_selection) — still every
    #      class is reported in full on the test set afterwards.
    #   2. Smooth that metric with a trailing moving average before comparing
    #      "is this epoch better" or counting early-stopping patience, so a
    #      one-epoch fluke can't get checkpointed or reset the patience clock.
    val_known_df = pd.DataFrame({"hash": val_t.hash_ids, "y": val_t.y_known})
    val_known_df = val_known_df[val_known_df["y"] >= 0]
    val_hash_counts_per_class = (val_known_df.drop_duplicates("hash")
                                  .groupby("y").size().to_dict())
    min_val_hashes = cfg.get("min_val_hashes_for_selection", 5)
    stable_classes = sorted(c for c in range(n_known)
                             if val_hash_counts_per_class.get(c, 0) >= min_val_hashes)
    if not stable_classes:
        stable_classes = list(range(n_known))
        log.warning(f"No known class has >= {min_val_hashes} val hashes — falling back to "
                     f"ALL classes for checkpoint selection (results here are speculative; "
                     f"val hash counts: {val_hash_counts_per_class})")
    smooth_window = cfg.get("selection_smooth_window", 3)

    n_epochs = cfg.get("epochs", 30)
    total_steps = n_epochs * len(sampler)
    step = 0
    best_smoothed_val_f1 = -1.0
    best_epoch = 0
    best_state = None
    patience = cfg.get("early_stopping_patience", 6)
    epochs_no_improve = 0
    history = []
    val_f1_stable_window = []

    lambda_sc_base = cfg.get("lambda_sc", 1.0)
    anneal_start = cfg.get("lambda_sc_anneal_start_frac", 0.5)
    anneal_floor = cfg.get("lambda_sc_anneal_floor", 0.3)

    from sklearn.metrics import f1_score

    for epoch in range(n_epochs):
        model.train()
        epoch_losses = {"ce": 0.0, "sc": 0.0, "adv": 0.0, "total": 0.0}
        n_batches = 0
        for batch_idx in sampler:
            idx = torch.as_tensor(batch_idx, dtype=torch.long)
            xp = X_pcap_t[idx].to(DEVICE)
            xs = X_sar_t[idx].to(DEVICE)
            yk = y_known_t[idx].to(DEVICE)
            fam = fam_t[idx].to(DEVICE)
            ar = arch_idx_t[idx].to(DEVICE)

            progress = step / max(1, total_steps)
            if use_grl:
                model.set_grl_lambda(grl_lambda_schedule(progress) * cfg.get("grl_max_lambda", 1.0))

            # Anneal SupCon's weight down in the back half of training. CE
            # typically converges to near-zero within a handful of epochs on
            # this data (SAR features are highly class-discriminative — the
            # original pipeline's finding); after that, SupCon (which never
            # reaches zero and stays ~2-3x CE's initial scale) is effectively
            # the only thing still moving the embedding, dragging a CE head
            # that gets no corrective signal along with it. This is the
            # standard interference between joint contrastive+classification
            # training (the SupCon paper itself avoids it via a two-stage
            # pretrain-then-linear-probe protocol); annealing lambda_sc down
            # once training is underway is a lighter-weight mitigation that
            # keeps this a single training run.
            if progress > anneal_start:
                decay = (progress - anneal_start) / max(1e-8, 1 - anneal_start)
                lambda_sc_current = lambda_sc_base * (1 - decay * (1 - anneal_floor))
            else:
                lambda_sc_current = lambda_sc_base

            z, logits, arch_logits = model(xp, xs)

            loss_ce = ce_loss_fn(logits, yk)
            loss_sc = supcon_loss_fn(z, fam) if use_supcon else torch.zeros((), device=DEVICE)
            loss_adv = arch_adversarial_loss(arch_logits, ar) if use_grl else torch.zeros((), device=DEVICE)
            loss = loss_ce + lambda_sc_current * loss_sc + cfg.get("lambda_adv", 1.0) * loss_adv

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            model.update_prototypes(z, yk)

            epoch_losses["ce"] += float(loss_ce.item())
            epoch_losses["sc"] += float(loss_sc.item()) if use_supcon else 0.0
            epoch_losses["adv"] += float(loss_adv.item()) if use_grl else 0.0
            epoch_losses["total"] += float(loss.item())
            n_batches += 1
            step += 1

        for k in epoch_losses:
            epoch_losses[k] /= max(1, n_batches)

        model.eval()
        with torch.no_grad():
            xp_v = torch.from_numpy(val_t.X_pcap).to(DEVICE)
            xs_v = torch.from_numpy(val_t.X_sar).to(DEVICE)
            z_v, logits_v, _ = model(xp_v, xs_v)
            known_val_mask = val_t.y_known >= 0
            y_pred_v = logits_v.argmax(dim=1).cpu().numpy()

            if known_val_mask.sum() > 0:
                labels_all = sorted(set(val_t.y_known[known_val_mask].tolist()))
                val_f1_all = f1_score(val_t.y_known[known_val_mask], y_pred_v[known_val_mask],
                                       average="macro", zero_division=0, labels=labels_all)
            else:
                val_f1_all = 0.0

            stable_mask = known_val_mask & np.isin(val_t.y_known, stable_classes)
            if stable_mask.sum() > 0:
                labels_stable = sorted(set(val_t.y_known[stable_mask].tolist()) & set(stable_classes))
                val_f1_stable = f1_score(val_t.y_known[stable_mask], y_pred_v[stable_mask],
                                          average="macro", zero_division=0, labels=labels_stable)
            else:
                val_f1_stable = 0.0

            # Diagnostic only — a subsampled TRAIN macro-F1, to see the
            # train/val gap directly rather than inferring it from val
            # instability alone. Does not affect checkpoint selection.
            # EXPECTED to run high (>0.9) within a handful of epochs: a
            # PCAP-only vs SAR-only ablation on the classical E1 baseline
            # (see run_experiments.py's E1_REGULARIZATION comment) isolated
            # this to the SAR branch specifically — SAR is aggregated
            # per-hash and near-constant within a hash, so any encoder that
            # uses it can fit TRAIN hashes almost trivially. This is not
            # dangerous here the way it would be without a hash-group split:
            # val/test hashes are always disjoint from train (assert in
            # splits.py), so memorizing a train hash's SAR "fingerprint"
            # cannot transfer to an unseen val/test hash. val_f1_stable
            # (computed on disjoint val hashes, well-supported classes only)
            # is the metric that actually reflects generalization.
            diag_n = min(cfg.get("train_diag_subsample", 5000), len(train_t.y_known))
            diag_rng = np.random.RandomState(1_000_000 + epoch)
            diag_idx = diag_rng.choice(len(train_t.y_known), size=diag_n, replace=False)
            xp_tr = torch.from_numpy(train_t.X_pcap[diag_idx]).to(DEVICE)
            xs_tr = torch.from_numpy(train_t.X_sar[diag_idx]).to(DEVICE)
            _, logits_tr, _ = model(xp_tr, xs_tr)
            y_tr_sub = train_t.y_known[diag_idx]
            known_tr_mask = y_tr_sub >= 0
            if known_tr_mask.sum() > 0:
                y_pred_tr = logits_tr.argmax(dim=1).cpu().numpy()
                train_f1_diag = f1_score(y_tr_sub[known_tr_mask], y_pred_tr[known_tr_mask],
                                          average="macro", zero_division=0)
            else:
                train_f1_diag = 0.0

        val_f1_stable_window.append(val_f1_stable)
        smoothed_val_f1 = float(np.mean(val_f1_stable_window[-smooth_window:]))

        history.append({
            "epoch": epoch + 1,
            "train_loss_total": epoch_losses["total"], "train_loss_ce": epoch_losses["ce"],
            "train_loss_sc": epoch_losses["sc"], "train_loss_adv": epoch_losses["adv"],
            "lambda_sc_current": float(lambda_sc_current),
            "train_f1_subsample": float(train_f1_diag),
            "val_f1_all_classes": float(val_f1_all),
            "val_f1_stable_classes": float(val_f1_stable),
            "val_f1_stable_smoothed": smoothed_val_f1,
        })

        log.info(f"Epoch {epoch+1}/{n_epochs} | loss={epoch_losses['total']:.4f} "
                 f"(ce={epoch_losses['ce']:.4f} sc={epoch_losses['sc']:.4f} adv={epoch_losses['adv']:.4f} "
                 f"lambda_sc={lambda_sc_current:.3f}) | train_f1={train_f1_diag:.4f} "
                 f"val_f1_all={val_f1_all:.4f} val_f1_stable={val_f1_stable:.4f} "
                 f"val_f1_smoothed={smoothed_val_f1:.4f}")

        if smoothed_val_f1 > best_smoothed_val_f1:
            best_smoothed_val_f1 = smoothed_val_f1
            best_epoch = epoch + 1
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            epochs_no_improve = 0
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= patience:
                log.info(f"Early stopping at epoch {epoch+1} "
                         f"(best smoothed val_f1_stable={best_smoothed_val_f1:.4f} @ epoch {best_epoch})")
                break

    ran_full_budget = (epoch + 1 == n_epochs) and (epochs_no_improve < patience)
    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()

    # ── Open-set threshold calibration: KNOWN-ONLY val data, 95% known-TPR ──
    # Ensembles 3 signals rather than using prototype distance alone — no
    # single one wins consistently (checked directly across 3 held-out
    # families on mipsel: min_dist AUROC 0.576/0.472/0.706 for DarkNexus/
    # Gafgyt/Generic — WORSE than random for Gafgyt specifically, where
    # energy and max-softmax-confidence did much better, 0.69/0.73). Each
    # signal is z-normalized using KNOWN-val statistics only (never test,
    # never true unknowns) before averaging, so scales are comparable.
    with torch.no_grad():
        xp_v = torch.from_numpy(val_t.X_pcap).to(DEVICE)
        xs_v = torch.from_numpy(val_t.X_sar).to(DEVICE)
        z_v, logits_v, _ = model(xp_v, xs_v)
        known_val_mask = val_t.y_known >= 0
        min_dist_v, energy_v, msp_v = model.open_set_scores(z_v, logits_v)
        min_dist_v, energy_v, msp_v = min_dist_v.cpu().numpy(), energy_v.cpu().numpy(), msp_v.cpu().numpy()

    def _fit_norm(x):
        m, s = float(np.mean(x)), float(np.std(x))
        return m, (s if s > 1e-8 else 1.0)

    if known_val_mask.sum() > 0:
        dist_mu, dist_sig = _fit_norm(min_dist_v[known_val_mask])
        energy_mu, energy_sig = _fit_norm(energy_v[known_val_mask])
        msp_mu, msp_sig = _fit_norm(msp_v[known_val_mask])
        combined_v = (((min_dist_v - dist_mu) / dist_sig)
                      + ((energy_v - energy_mu) / energy_sig)
                      + ((msp_v - msp_mu) / msp_sig)) / 3.0
        threshold = calibrate_threshold_at_known_tpr(
            combined_v[known_val_mask], target_known_tpr=cfg.get("open_set_target_tpr", 0.95))
    else:
        dist_mu = dist_sig = energy_mu = energy_sig = msp_mu = msp_sig = None
        threshold = float("inf")

    # ── Test evaluation ──
    with torch.no_grad():
        xp_te = torch.from_numpy(test_t.X_pcap).to(DEVICE)
        xs_te = torch.from_numpy(test_t.X_sar).to(DEVICE)
        z_te, logits_te, _ = model(xp_te, xs_te)
        min_dist_te, energy_te, msp_te = model.open_set_scores(z_te, logits_te)
        min_dist_te, energy_te, msp_te = min_dist_te.cpu().numpy(), energy_te.cpu().numpy(), msp_te.cpu().numpy()
        y_known_pred = logits_te.argmax(dim=1).cpu().numpy()

    if dist_mu is not None:
        combined_te = (((min_dist_te - dist_mu) / dist_sig)
                       + ((energy_te - energy_mu) / energy_sig)
                       + ((msp_te - msp_mu) / msp_sig)) / 3.0
    else:
        combined_te = min_dist_te  # degenerate fallback if val had no known rows at all

    pred_is_unknown = apply_open_set_threshold(combined_te, threshold)
    y_true_known_only = test_t.y_known.copy()
    known_mask_te = y_true_known_only >= 0

    val_f1_stable_series = [h["val_f1_stable_classes"] for h in history]
    diagnostics = {
        "stable_val_classes": [known_classes[c] for c in stable_classes],
        "min_val_hashes_for_selection": min_val_hashes,
        "val_hash_counts_per_class": {known_classes[c]: int(n) for c, n in val_hash_counts_per_class.items()},
        "best_epoch": best_epoch,
        "best_smoothed_val_f1_stable": float(best_smoothed_val_f1),
        "val_f1_stable_raw_std_all_epochs": float(np.std(val_f1_stable_series)) if val_f1_stable_series else None,
        "ran_full_epoch_budget": bool(ran_full_budget),
        "history": history,
    }

    results = {
        "seed": seed, "n_epochs_trained": epoch + 1,
        "best_val_f1": float(best_smoothed_val_f1),  # kept for backward-compat with earlier callers
        "train_archs": train_archs, "known_classes": known_classes,
        "open_set_threshold": float(threshold),
        "n_train_rows": int(len(train_t.y_known)), "n_val_rows": int(len(val_t.y_known)),
        "n_test_rows": int(len(test_t.y_known)),
        "n_train_hashes": int(pd.Series(train_t.hash_ids).nunique()),
        "n_val_hashes": int(pd.Series(val_t.hash_ids).nunique()),
        "n_test_hashes": int(pd.Series(test_t.hash_ids).nunique()),
        "diagnostics": diagnostics,
    }

    if known_mask_te.sum() > 0:
        labels_present = sorted(set(y_true_known_only[known_mask_te].tolist()))
        closed = closed_set_metrics_both_levels(
            y_true_known_only[known_mask_te], y_known_pred[known_mask_te],
            test_t.hash_ids[known_mask_te], known_classes, labels=labels_present,
        )

        # Two gap diagnostics, each comparing the SAME class set on both
        # sides (comparing a stable-class val score against an all-class
        # test score — as an earlier version of this function did — mixes
        # two different metrics and produces a meaningless number: Benign/
        # Mirai alone converge to ~0.98 by epoch ~13, so "stable-class val"
        # vs "all-class test" always looks like a huge gap regardless of
        # whether the model actually generalizes).
        #
        # gap_stable: val_f1_stable (the SELECTION metric) vs test macro-F1
        # restricted to the SAME stable_classes — the direct "did selection
        # generalize" check.
        stable_present_te = sorted(set(stable_classes) & set(labels_present))
        if stable_present_te:
            yth, yph, _ = to_hash_level(y_true_known_only[known_mask_te], y_known_pred[known_mask_te],
                                         test_t.hash_ids[known_mask_te])
            test_f1_stable = float(f1_score(yth, yph, labels=stable_present_te,
                                              average="macro", zero_division=0))
        else:
            test_f1_stable = None

        # gap_all: val macro-F1 over ALL classes AT the selected checkpoint's
        # epoch (not the noisy per-epoch value used for selection, just
        # recorded from history for comparison) vs test macro-F1 over all
        # classes. This is the number that answers "how much does the
        # headline all-class macro-F1 drop from val to test" — expect some
        # gap here given DarkNexus/Gafgyt/Generic have single-digit val/test
        # hash counts (see val_hash_counts_per_class); a bootstrap CI
        # (metrics.bootstrap_hash_macro_f1_ci) is more informative than this
        # point estimate for those classes specifically.
        val_f1_all_at_best = history[best_epoch - 1]["val_f1_all_classes"] if best_epoch >= 1 else None

        diagnostics["test_f1_stable_classes"] = test_f1_stable
        diagnostics["val_f1_all_at_best_epoch"] = val_f1_all_at_best
        if test_f1_stable is not None:
            gap_stable = diagnostics["best_smoothed_val_f1_stable"] - test_f1_stable
            diagnostics["val_test_gap_stable_classes"] = float(gap_stable)
            diagnostics["overfitting_flag"] = bool(abs(gap_stable) > cfg.get("overfitting_gap_threshold", 0.15))
        if val_f1_all_at_best is not None:
            diagnostics["val_test_gap_all_classes"] = float(val_f1_all_at_best - closed["hash_level"]["macro_f1"])

        results["closed_set"] = closed

    if test_t.is_unknown.sum() > 0:
        os_metrics = open_set_metrics(
            combined_te, test_t.is_unknown, y_true_known_only, y_known_pred,
            test_t.hash_ids, threshold, known_classes)
        results["open_set"] = {
            **os_metrics["flow_level"],
            "n_unknown_hashes": int(pd.Series(test_t.hash_ids[test_t.is_unknown]).nunique()),
            "n_unknown_rows": int(test_t.is_unknown.sum()),
            "held_out_family": split.get("held_out_family"),
            "hash_level": os_metrics["hash_level"],
            # Per-signal AUROC breakdown, for transparency — the ensemble
            # (above) is the reported number, but no single signal wins
            # consistently across families (see model.py's open_set_scores
            # docstring), so keeping these visible lets a reader see which
            # signal(s) actually drove a given result rather than treating
            # the ensemble as a black box.
            "auroc_by_signal": {
                "min_dist": known_unknown_auroc(min_dist_te, test_t.is_unknown),
                "energy": known_unknown_auroc(energy_te, test_t.is_unknown),
                "max_softmax_uncertainty": known_unknown_auroc(msp_te, test_t.is_unknown),
                "ensemble": os_metrics["flow_level"]["known_unknown_auroc"],
            },
        }

    if pred_path is not None:
        pred_path = Path(pred_path)
        pred_path.parent.mkdir(parents=True, exist_ok=True)
        atomic_savez_compressed(
            pred_path,
            y_true_known=y_true_known_only.astype(np.int32),
            y_pred_known=y_known_pred.astype(np.int32),
            is_unknown=test_t.is_unknown.astype(bool),
            hash_ids=test_t.hash_ids.astype(str),
            score_ensemble=combined_te.astype(np.float32),
            min_dist=min_dist_te.astype(np.float32),
            energy=energy_te.astype(np.float32),
            msp=msp_te.astype(np.float32),
            threshold=np.array([threshold], dtype=np.float32),
            known_classes=np.array(known_classes, dtype=object),
        )

    # Explicit cleanup: this function runs many times back-to-back within
    # one long-lived process (run_experiments.py --all does ~20+ full runs
    # across E1-E7 without ever restarting Python) — an OOM kill was
    # observed mid-suite. train_t/val_t/test_t each hold a full split's
    # worth of float32 feature arrays; don't wait on refcounting/cyclic GC
    # to reclaim them once this function's local scope ends.
    del train_t, val_t, test_t, z_v, logits_v, z_te, logits_te
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return results, model


def run_caos_experiment(fused_dir: str, schema_path: str, split_mode: str, split_kwargs: dict,
                         held_out_family: str = None, cfg: dict = None, seeds: list = None,
                         archs_needed: list = None) -> list:
    cfg = cfg or {}
    seeds = seeds or [42]
    schema = json.loads(Path(schema_path).read_text())

    if archs_needed is None:
        archs_needed = schema["archs"]
    df = load_fused(Path(fused_dir), archs_needed)

    all_families = sorted(df["MalwareFamily"].unique().tolist())
    known_classes = [f for f in all_families if f != held_out_family]

    all_results = []
    for seed in seeds:
        kwargs = dict(split_kwargs)
        if held_out_family is not None:
            kwargs["held_out_family"] = held_out_family
        split = build_split(df, split_mode, seed=seed, **kwargs)
        res, _ = train_one_run(df, schema, split, known_classes, cfg, seed)
        res["split_mode"] = split_mode
        all_results.append(res)
        log.info(f"[seed={seed}] done. closed_set.flow_level.macro_f1="
                 f"{res.get('closed_set', {}).get('flow_level', {}).get('macro_f1')}")
    return all_results


if __name__ == "__main__":
    # Smoke test: same-arch MIPSEL, 1 seed, short training — sanity check the
    # full pipeline runs end-to-end before run_experiments.py drives E1-E7.
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--fused-dir", default="data/caos/fused")
    ap.add_argument("--schema", default="data/caos/schema.json")
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--steps-per-epoch", type=int, default=30)
    args = ap.parse_args()

    cfg = {"epochs": args.epochs, "steps_per_epoch": args.steps_per_epoch, "early_stopping_patience": 3}
    results = run_caos_experiment(
        fused_dir=args.fused_dir, schema_path=args.schema, split_mode="same_arch",
        split_kwargs={"arch": "mipsel", "test_size": 0.20, "val_size": 0.10},
        cfg=cfg, seeds=[42], archs_needed=["mipsel"],
    )
    print(json.dumps(results, indent=2, default=str))
