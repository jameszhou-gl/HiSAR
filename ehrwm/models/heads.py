"""Projection heads for LeWM-style JEPA training.

The official LeWM (github.com/lucas-maes/le-wm, jepa.py + module.py) applies the
SIGReg regularizer and the next-embedding prediction loss in a *projected*
embedding space, not directly on the encoder output:

    emb  = projector(encoder(obs))      # SIGReg + prediction target live here
    pred = pred_proj(predictor(emb,a))  # prediction lives here

Both ``projector`` and ``pred_proj`` are MLPs with a ``BatchNorm1d`` on the
hidden activations (``module.py:MLP`` is ``Linear -> norm -> act -> Linear`` and
the checkpoints instantiate it with ``norm_fn=BatchNorm1d``). The BatchNorm is
LeWM's *structural* anti-collapse mechanism (cf. SimSiam/BYOL projector heads):
it standardises hidden activations per batch so the network cannot trivially
shrink the representation to a constant, which is what lets LeWM avoid EMA,
stop-grad, and the variance-hinge band-aid we had been using.
"""

from __future__ import annotations

import torch
from torch import nn


class ProjectionHead(nn.Module):
    """LeWM-style projector/predictor head: Linear -> BatchNorm1d -> GELU -> Linear.

    Operates on the last dimension; any leading dims (batch, time) are flattened
    for ``BatchNorm1d`` and restored afterwards. In ``eval()`` mode BatchNorm
    uses its running statistics, matching LeWM inference.
    """

    def __init__(self, in_dim: int, hidden_dim: int, out_dim: int) -> None:
        super().__init__()
        self.fc1 = nn.Linear(in_dim, hidden_dim)
        self.bn = nn.BatchNorm1d(hidden_dim)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(hidden_dim, out_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        lead = x.shape[:-1]
        h = self.fc1(x)
        h = h.reshape(-1, h.shape[-1])
        h = self.act(self.bn(h))
        h = h.reshape(*lead, h.shape[-1])
        return self.fc2(h)
