"""
arch_scaler.py — Per-architecture standardisation.

A single StandardScaler fitted on the training architectures leaves every
architecture-specific shift in the data (the unseen architecture's feature
means and spreads differ from the training ones). Per-architecture
standardisation z-scores each architecture with its OWN mean and standard
deviation. For an architecture seen in training the statistics come from its
training rows; for the unseen test architecture they come from its unlabeled
rows (transductive but label-free: no malware label and no family information
is used). Features that are constant within an architecture are mapped to 0.

The class mirrors the scikit-learn interface used by train_caos.prepare_tensors
through transform_with_arch(), which needs the per-row architecture labels.
"""
import numpy as np


class ArchStandardScaler:
    def __init__(self, min_std: float = 1e-8):
        self.min_std = min_std
        self.params = {}

    def fit_arch(self, arch: str, X: np.ndarray) -> "ArchStandardScaler":
        mean = X.mean(axis=0)
        std = X.std(axis=0)
        std = np.where(std < self.min_std, 1.0, std)
        self.params[arch] = (mean, std)
        return self

    def transform_with_arch(self, X: np.ndarray, archs: np.ndarray) -> np.ndarray:
        out = np.empty_like(X, dtype=np.float64)
        for a in np.unique(archs):
            if a not in self.params:
                raise KeyError(f"No standardisation statistics fitted for architecture {a!r}")
            m = archs == a
            mean, std = self.params[a]
            out[m] = (X[m] - mean) / std
        return out

    def transform(self, X):  # pragma: no cover - guard against accidental use
        raise RuntimeError("ArchStandardScaler needs per-row architectures: use transform_with_arch")


def fit_arch_standardiser(df, feature_cols, train_mask, test_mask) -> ArchStandardScaler:
    """Fit one scaler per architecture present in the train or test rows.

    Training architectures use their training rows; any other architecture
    (the unseen test architecture) uses its test rows.
    """
    sc = ArchStandardScaler()
    train_archs = sorted(df.loc[train_mask, "Arch"].unique())
    for a in train_archs:
        rows = train_mask & (df["Arch"] == a)
        sc.fit_arch(a, df.loc[rows, feature_cols].to_numpy(dtype=np.float64))
    for a in sorted(df.loc[test_mask, "Arch"].unique()):
        if a not in sc.params:
            rows = test_mask & (df["Arch"] == a)
            sc.fit_arch(a, df.loc[rows, feature_cols].to_numpy(dtype=np.float64))
    return sc
