"""Sketch Isotropic Gaussian regularization for LeWM-style training."""

from __future__ import annotations

import torch
from torch import nn


def variance_hinge(
    embeddings: torch.Tensor, target_std: float = 1.0, eps: float = 1e-4
) -> torch.Tensor:
    """VICReg-style variance hinge: penalise per-dim std below ``target_std``.

    For each latent dim ``d``, compute ``std(emb[:, d])`` over the batch and
    penalise ``max(0, target_std - std)``. The mean of those hinges is the loss.

    This directly counteracts the failure mode SIGReg alone can fall into,
    where the prediction loss rewards the encoder for shrinking its outputs to
    near-zero (because then ``pred == target == 0`` trivially) while SIGReg's
    distributional pull is too gentle to win the gradient race. The hinge is
    flat-zero once every dim hits ``target_std``, so it doesn't fight the
    encoder once collapse is resolved.
    """

    if embeddings.ndim < 2:
        raise ValueError("embeddings must have at least two dimensions")
    flat = embeddings.reshape(-1, embeddings.size(-1)).float()
    if flat.size(0) < 2:
        return flat.new_zeros(())
    std = (flat.var(dim=0, unbiased=False) + eps).sqrt()
    return torch.relu(target_std - std).mean()


class SIGReg(nn.Module):
    """Encourage latent embeddings to match an isotropic Gaussian distribution."""

    def __init__(self, knots: int = 17, num_proj: int = 1024, max_t: float = 3.0) -> None:
        super().__init__()
        if knots < 2:
            raise ValueError("knots must be at least 2")
        self.num_proj = num_proj
        t = torch.linspace(0.0, max_t, knots, dtype=torch.float32)
        dt = max_t / (knots - 1)
        weights = torch.full((knots,), 2.0 * dt, dtype=torch.float32)
        weights[[0, -1]] = dt
        window = torch.exp(-t.square() / 2.0)
        self.register_buffer("t", t)
        self.register_buffer("phi", window)
        self.register_buffer("weights", weights * window)

    def forward(self, embeddings: torch.Tensor) -> torch.Tensor:
        """Compute the regularizer over any tensor whose final dimension is latent dim."""

        if embeddings.ndim < 2:
            raise ValueError("embeddings must have at least two dimensions")
        x = embeddings.reshape(-1, embeddings.size(-1)).float()
        if x.size(0) < 2:
            return x.new_zeros(())
        projections = torch.randn(x.size(-1), self.num_proj, device=x.device, dtype=x.dtype)
        projections = projections / projections.norm(p=2, dim=0, keepdim=True).clamp_min(1e-12)
        samples = (x @ projections).unsqueeze(-1) * self.t.to(dtype=x.dtype)
        real_error = samples.cos().mean(dim=0) - self.phi.to(dtype=x.dtype)
        imag_error = samples.sin().mean(dim=0)
        statistic = (real_error.square() + imag_error.square()) @ self.weights.to(dtype=x.dtype)
        return statistic.mean() * x.size(0)
