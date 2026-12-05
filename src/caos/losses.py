"""
losses.py — SupCon (family-level) and adversarial architecture losses.

Total training loss (see model.py / train_caos.py):
    L = L_CE + lambda_sc * L_SupCon + lambda_adv * L_arch(GRL)
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class SupConLoss(nn.Module):
    """
    Supervised Contrastive Loss (Khosla et al., 2020), applied to family
    labels. Positives for anchor i = all j != i sharing i's family label,
    regardless of architecture.

    Why family-level, not sample-level: verified 0/14,674 experiment hashes
    are shared across MIPSEL/MIPS/x86 (each malware sample is compiled once
    per target architecture, producing a different binary/hash). Sample-level
    positive pairs ("this exact binary on two architectures") are therefore
    impossible — positives can only be "another hash of the same family",
    which is why sampler.py's P x K batching exists: it is what makes
    same-family-different-architecture pairs actually likely to co-occur in
    a batch, rather than leaving it to chance.
    """
    def __init__(self, temperature: float = 0.1):
        super().__init__()
        self.temperature = temperature

    def forward(self, z: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        """z: (B, D) L2-normalized embeddings. labels: (B,) integer family ids."""
        device = z.device
        B = z.shape[0]
        labels = labels.contiguous().view(-1, 1)
        mask_pos = torch.eq(labels, labels.T).float().to(device)
        self_mask = torch.eye(B, device=device)
        mask_pos = mask_pos * (1 - self_mask)  # exclude self as its own positive

        sim = torch.matmul(z, z.T) / self.temperature
        sim = sim - sim.max(dim=1, keepdim=True)[0].detach()  # numerical stability only
        exp_sim = torch.exp(sim) * (1 - self_mask)
        log_prob = sim - torch.log(exp_sim.sum(dim=1, keepdim=True) + 1e-12)

        n_pos = mask_pos.sum(dim=1)
        has_pos = n_pos > 0
        if has_pos.sum() == 0:
            return z.sum() * 0.0  # differentiable zero, keeps autograd graph valid

        mean_log_prob_pos = (mask_pos * log_prob).sum(dim=1)[has_pos] / n_pos[has_pos]
        return -mean_log_prob_pos.mean()


def arch_adversarial_loss(arch_logits: torch.Tensor, arch_labels: torch.Tensor,
                           class_weights: torch.Tensor = None) -> torch.Tensor:
    """
    Cross-entropy for the GRL-fed architecture discriminator. The GRL
    (model.GradientReversalLayer) flips the sign of this loss's gradient
    before it reaches the shared encoder, so minimizing this loss from the
    discriminator's point of view pushes the ENCODER toward architecture-
    invariant embeddings — the explicit mechanism the brief's "learn
    architecture-invariant features" requirement needs (family-level SupCon
    alone has no term that penalises architecture information; see
    losses.py's SupConLoss docstring and model.py's module docstring).
    """
    return F.cross_entropy(arch_logits, arch_labels, weight=class_weights)


def grl_lambda_schedule(progress: float, gamma: float = 10.0) -> float:
    """
    Standard DANN (Ganin & Lempitsky, 2015) GRL ramp: 0 -> 1 over training,
    so the adversarial signal doesn't destabilise the encoder in early
    epochs before the classification head has learned anything useful.
    progress in [0, 1] = current_step / total_steps.
    """
    import math
    return 2.0 / (1.0 + math.exp(-gamma * progress)) - 1.0
