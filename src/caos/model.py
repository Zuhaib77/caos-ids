"""
model.py — CAOS-IDS: dual PCAP/SAR encoders -> fused embedding, with three heads.

    PCAP (39) --> PCAPEncoder  MLP 39->128->128  --+
                                                    +--> concat(256) -> Fusion MLP -> z (L2-norm, 128-d)
    SAR  (K)  --> SAREncoder   MLP K->256->128   --+                                  |
                                                                                       +-> CE head        -> known families
                                                                                       +-> GRL -> arch head -> n_archs-way
                                                                                       +-> prototypes (EMA) -> open-set distance

Design rationale (brief: "learn architecture-invariant features", "add an
open-set head"):

  - Family-level SupCon (losses.SupConLoss) alone has no explicit term that
    penalises architecture information sitting in z — it only pulls same-
    family points together. The GRL + architecture discriminator supplies
    that missing term directly: minimising L_arch from the discriminator's
    side, with gradients reversed before reaching the encoder, is exactly
    "make z uninformative about which architecture produced it" — and,
    because it's a separate loss term, it is independently ablatable (E6:
    -GRL), which the brief's "show each contribution separately" requires.

  - Prototypes are EMA running means of L2-normalized z per known class,
    NOT free gradient-trained parameters: with 21-91 hashes for the rarer
    families (see results/caos/census_summary.csv), a learned-prototype loss
    term adds instability the evidence base can't support. EMA prototypes
    are the standard, more robust choice (Prototypical Networks) and need no
    extra loss term to tune — the open-set score is pure post-hoc geometry
    in a space SupCon has already shaped.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


def _mlp_block(in_dim: int, out_dim: int, dropout: float) -> nn.Sequential:
    return nn.Sequential(
        nn.Linear(in_dim, out_dim),
        nn.BatchNorm1d(out_dim),
        nn.ReLU(inplace=True),
        nn.Dropout(dropout),
    )


class GradReverse(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, lambd):
        ctx.lambd = lambd
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad_output):
        return -ctx.lambd * grad_output, None


class GradientReversalLayer(nn.Module):
    """Identity forward, sign-flipped-and-scaled gradient backward."""
    def __init__(self, lambd: float = 1.0):
        super().__init__()
        self.lambd = lambd

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return GradReverse.apply(x, self.lambd)


class CAOSEncoder(nn.Module):
    """PCAP + SAR dual-branch encoder -> fused, L2-normalized embedding z."""

    def __init__(self, n_pcap: int, n_sar: int, pcap_hidden: int = 128,
                 sar_hidden: int = 256, fusion_hidden: int = 128,
                 embed_dim: int = 128, dropout: float = 0.1):
        super().__init__()
        self.pcap_encoder = nn.Sequential(
            _mlp_block(n_pcap, pcap_hidden, dropout),
            _mlp_block(pcap_hidden, pcap_hidden, dropout),
        )
        self.sar_encoder = nn.Sequential(
            _mlp_block(n_sar, sar_hidden, dropout),
            _mlp_block(sar_hidden, pcap_hidden, dropout),
        )
        self.fusion = _mlp_block(pcap_hidden * 2, fusion_hidden, dropout)
        self.embed = nn.Linear(fusion_hidden, embed_dim)

    def forward(self, x_pcap: torch.Tensor, x_sar: torch.Tensor) -> torch.Tensor:
        h_pcap = self.pcap_encoder(x_pcap)
        h_sar = self.sar_encoder(x_sar)
        h = torch.cat([h_pcap, h_sar], dim=1)
        h = self.fusion(h)
        z = self.embed(h)
        return F.normalize(z, dim=1)


class CAOSIDS(nn.Module):
    def __init__(self, n_pcap: int, n_sar: int, n_known_classes: int, n_archs: int,
                 embed_dim: int = 128, pcap_hidden: int = 128, sar_hidden: int = 256,
                 fusion_hidden: int = 128, dropout: float = 0.1, grl_lambda: float = 1.0,
                 proto_momentum: float = 0.9):
        super().__init__()
        self.encoder = CAOSEncoder(n_pcap, n_sar, pcap_hidden, sar_hidden,
                                    fusion_hidden, embed_dim, dropout)
        self.ce_head = nn.Linear(embed_dim, n_known_classes)

        self.grl = GradientReversalLayer(grl_lambda)
        self.arch_head = nn.Sequential(
            nn.Linear(embed_dim, embed_dim // 2),
            nn.ReLU(inplace=True),
            nn.Linear(embed_dim // 2, n_archs),
        )

        self.n_known_classes = n_known_classes
        self.embed_dim = embed_dim
        self.proto_momentum = proto_momentum
        self.register_buffer("prototypes", torch.zeros(n_known_classes, embed_dim))
        self.register_buffer("proto_initialized", torch.zeros(n_known_classes, dtype=torch.bool))

    def set_grl_lambda(self, lambd: float) -> None:
        self.grl.lambd = lambd

    def forward(self, x_pcap: torch.Tensor, x_sar: torch.Tensor):
        z = self.encoder(x_pcap, x_sar)
        logits = self.ce_head(z)
        arch_logits = self.arch_head(self.grl(z))
        return z, logits, arch_logits

    @torch.no_grad()
    def update_prototypes(self, z: torch.Tensor, y: torch.Tensor) -> None:
        """EMA-update class prototypes from a training batch's embeddings.
        Call AFTER the optimizer step (z here should be detached / no grad)."""
        z = z.detach()
        for c in torch.unique(y).tolist():
            mask = (y == c)
            if mask.sum() == 0:
                continue
            batch_mean = F.normalize(z[mask].mean(dim=0, keepdim=True), dim=1).squeeze(0)
            if not bool(self.proto_initialized[c]):
                self.prototypes[c] = batch_mean
                self.proto_initialized[c] = True
            else:
                updated = self.proto_momentum * self.prototypes[c] + \
                    (1 - self.proto_momentum) * batch_mean
                self.prototypes[c] = F.normalize(updated, dim=0)

    def prototype_distances(self, z: torch.Tensor) -> torch.Tensor:
        """Cosine distance (1 - cos_sim) from each embedding to each class prototype."""
        proto = F.normalize(self.prototypes, dim=1)
        sim = z @ proto.T
        return 1.0 - sim

    def open_set_scores(self, z: torch.Tensor, logits: torch.Tensor):
        """
        Three open-set signals, ensembled downstream (train_caos.py) against
        a threshold fit on KNOWN-ONLY validation data at 95% known-TPR —
        never on data containing unknowns.

        No single signal dominates in practice — checked directly across 3
        held-out families (mipsel, leakage-filtered schema): min_dist alone
        gave AUROC 0.576/0.472/0.706 for DarkNexus/Gafgyt/Generic
        respectively, i.e. WORSE than random for Gafgyt specifically, while
        energy and max-softmax-confidence did notably better there (0.69,
        0.73) but worse for DarkNexus. Ensembling (train_caos.py combines
        all three, z-normalized on known-val stats) is the standard
        mitigation for exactly this "no single OOD score wins everywhere"
        pattern, and is also more robust than chasing per-family tuning when
        held-out hash counts are this small (4-39) and any one family's
        AUROC estimate is itself noisy.

        Returns (min_prototype_distance, energy, max_softmax_uncertainty) —
        all HIGHER for more likely-unknown samples.
        """
        dist = self.prototype_distances(z)
        min_dist, _ = dist.min(dim=1)
        energy = -torch.logsumexp(logits, dim=1)
        msp_uncertainty = 1.0 - F.softmax(logits, dim=1).max(dim=1).values
        return min_dist, energy, msp_uncertainty
