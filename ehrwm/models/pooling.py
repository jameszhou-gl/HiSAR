"""Pooling helpers for causal language model hidden states."""

from __future__ import annotations

import torch


def last_non_pad_pool(hidden_states: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
    """Pool the last non-padding token from a batch of hidden states."""

    if hidden_states.ndim != 3:
        raise ValueError(f"hidden_states must have shape (B, L, D), got {hidden_states.shape}")
    if attention_mask.ndim != 2:
        raise ValueError(f"attention_mask must have shape (B, L), got {attention_mask.shape}")
    lengths = attention_mask.long().sum(dim=1).clamp_min(1) - 1
    batch = torch.arange(hidden_states.size(0), device=hidden_states.device)
    return hidden_states[batch, lengths]
