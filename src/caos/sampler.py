"""
sampler.py — Architecture-balanced, family-balanced P x K batch sampler.

This is the single most important implementation detail in CAOS-IDS. Verified
fact: 0 of 14,674 experiment hashes appear on more than one architecture, so
SupCon's family-level positive pairs (see losses.py) only become
architecture-informative when a batch actually contains the SAME family from
DIFFERENT architectures. Left to i.i.d. random sampling, a batch drawn from a
multi-arch pool is disproportionately architecture-homogeneous whenever one
architecture dominates the pool (Benign/Mirai alone are 73% of all fusible
hashes — see results/caos/census_summary.csv), and the entire architecture-
invariance mechanism would silently degenerate to a plain classifier without
this sampler.

Each batch draws P families x K hashes-per-family x R flow-rows-per-hash.
The K hashes for a family are chosen round-robin ACROSS every architecture
that has that family in the current training pool, so cross-architecture
same-family pairs are made likely by construction rather than left to chance.
"""
import numpy as np
from torch.utils.data import Sampler


class PKHashSampler(Sampler):
    """
    Yields lists of row-indices into a flow-level dataset, batch size up to
    P * K * R (fewer if a family/hash pool is smaller than requested).

    Parameters
    ----------
    hash_col, family_col, arch_col : array-like, one entry per ROW of the
        underlying flow-level dataset (same length and row order as the
        tensors the DataLoader will index).
    P : families per batch (capped at the number of distinct families present).
    K : hashes per family per batch (capped by how many hashes that family has).
    R : flow-rows sampled per selected hash (sampled with replacement if the
        hash has fewer than R rows).
    steps_per_epoch : number of batches __iter__ yields per epoch.
    """

    def __init__(self, hash_col, family_col, arch_col, P: int = 4, K: int = 4,
                 R: int = 2, steps_per_epoch: int = 200, seed: int = 42):
        self.hash_col = np.asarray(hash_col)
        self.family_col = np.asarray(family_col)
        self.arch_col = np.asarray(arch_col)
        assert len(self.hash_col) == len(self.family_col) == len(self.arch_col)

        self.P, self.K, self.R = P, K, R
        self.steps_per_epoch = steps_per_epoch
        self.rng = np.random.RandomState(seed)

        # hash -> row indices (a hash may span multiple flow-rows)
        self.hash_to_rows = {}
        for i, h in enumerate(self.hash_col):
            self.hash_to_rows.setdefault(h, []).append(i)

        # family -> {arch -> [unique hashes]}
        hash_family_arch = {}
        for i, h in enumerate(self.hash_col):
            hash_family_arch[h] = (self.family_col[i], self.arch_col[i])

        self.family_arch_hashes = {}
        for h, (fam, arch) in hash_family_arch.items():
            self.family_arch_hashes.setdefault(fam, {}).setdefault(arch, []).append(h)

        self.families = list(self.family_arch_hashes.keys())
        if not self.families:
            raise ValueError("PKHashSampler: no families found in hash_col/family_col")

    def _sample_hashes_for_family(self, fam: str) -> list:
        """Round-robin across every architecture that has this family, so the
        K hashes spread over as many architectures as the pool allows."""
        arch_map = self.family_arch_hashes[fam]
        archs = list(arch_map.keys())
        self.rng.shuffle(archs)
        arch_pools = {a: self.rng.permutation(arch_map[a]).tolist() for a in archs}
        pointers = {a: 0 for a in archs}

        chosen, i, stalled = [], 0, 0
        max_available = sum(len(p) for p in arch_pools.values())
        while len(chosen) < min(self.K, max_available):
            a = archs[i % len(archs)]
            p = pointers[a]
            if p < len(arch_pools[a]):
                chosen.append(arch_pools[a][p])
                pointers[a] += 1
                stalled = 0
            else:
                stalled += 1
                if stalled >= len(archs):
                    break
            i += 1
        return chosen

    def __iter__(self):
        for _ in range(self.steps_per_epoch):
            n_fams = min(self.P, len(self.families))
            fams = self.rng.choice(self.families, size=n_fams, replace=False)
            batch = []
            for fam in fams:
                for h in self._sample_hashes_for_family(fam):
                    rows = self.hash_to_rows[h]
                    replace = len(rows) < self.R
                    chosen_rows = self.rng.choice(rows, size=min(self.R, len(rows)) if not replace else self.R,
                                                   replace=replace)
                    batch.extend(np.atleast_1d(chosen_rows).tolist())
            self.rng.shuffle(batch)
            yield batch

    def __len__(self) -> int:
        return self.steps_per_epoch

    def batch_arch_diversity_report(self, n_batches: int = 50) -> dict:
        """
        Diagnostic used by tests/train_caos.py sanity checks: over n_batches
        sampled batches, for how many did AT LEAST ONE family in that batch
        span >=2 architectures among its sampled hashes?
        """
        n_with_cross_arch_family = 0
        for batch in list(self)[:n_batches]:
            fams_in_batch = {}
            for idx in batch:
                fam, arch = self.family_col[idx], self.arch_col[idx]
                fams_in_batch.setdefault(fam, set()).add(arch)
            if any(len(archs) >= 2 for archs in fams_in_batch.values()):
                n_with_cross_arch_family += 1
        return {"n_batches_checked": min(n_batches, self.steps_per_epoch),
                "n_with_cross_arch_family": n_with_cross_arch_family}
