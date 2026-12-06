"""Action perturbations for transition-dynamics ablations."""

from __future__ import annotations

import argparse
from typing import Literal

import torch

ActionAblationMode = Literal[
    "correct",
    "mean_action",
    "zero",
    "shuffle",
    "temporal_shift",
    "temporal_shift_6h",
]

ACTION_ABLATION_MODES: tuple[ActionAblationMode, ...] = (
    "correct",
    "mean_action",
    "zero",
    "shuffle",
    "temporal_shift",
    "temporal_shift_6h",
)


def add_action_ablation_args(parser: argparse.ArgumentParser) -> None:
    """Add common CLI arguments for action-alignment ablations."""

    parser.add_argument(
        "--action-ablation",
        choices=ACTION_ABLATION_MODES,
        default="correct",
        help=(
            "Perturb encoded actions before the predictor: 'correct' keeps the "
            "observed actions, 'mean_action' replaces each action with an "
            "evaluation-set mean action embedding, 'zero' removes action "
            "information, 'shuffle' permutes actions across batch elements, "
            "and 'temporal_shift' / 'temporal_shift_6h' use within-patient "
            "actions shifted in time."
        ),
    )
    parser.add_argument(
        "--action-shift-steps",
        type=int,
        default=1,
        help="Number of hours to shift actions for --action-ablation temporal_shift.",
    )


def perturb_action_embeddings(
    action_emb: torch.Tensor,
    *,
    mode: str = "correct",
    seed: int = 17,
    batch_index: int = 0,
    shift_steps: int = 1,
    mean_action_emb: torch.Tensor | None = None,
) -> torch.Tensor:
    """Return an action tensor for action-alignment ablations.

    Parameters
    ----------
    action_emb:
        Encoded action latents with shape ``(batch, time, dim)``.
    mode:
        ``correct`` leaves actions unchanged. ``zero`` removes actions.
        ``mean_action`` replaces every action with a mean action embedding.
        ``shuffle`` permutes whole action trajectories across patients within
        the batch. ``temporal_shift`` keeps each patient's action sequence but
        shifts it in time, breaking action/state alignment.
    seed, batch_index:
        Used to make per-batch shuffling deterministic.
    shift_steps:
        Positive values use earlier actions at later time slots; negative
        values use later actions at earlier time slots. Boundary slots are
        filled by repeating the nearest available action to avoid circular
        wrap-around artifacts.
    mean_action_emb:
        Optional evaluation-set mean action embedding with shape ``(dim,)``.
        If absent, ``mean_action`` falls back to the current batch/time mean.
    """

    mode = str(mode).lower()
    if mode == "correct":
        return action_emb
    if mode == "mean_action":
        if mean_action_emb is None:
            mean_action_emb = action_emb.mean(dim=(0, 1))
        mean_action_emb = mean_action_emb.to(device=action_emb.device, dtype=action_emb.dtype)
        return mean_action_emb.view(1, 1, -1).expand_as(action_emb)
    if mode == "zero":
        return torch.zeros_like(action_emb)
    if mode == "shuffle":
        batch = action_emb.size(0)
        if batch <= 1:
            return action_emb
        generator = torch.Generator(device=action_emb.device)
        generator.manual_seed(int(seed) + int(batch_index))
        perm = torch.randperm(batch, device=action_emb.device, generator=generator)
        return action_emb.index_select(0, perm)
    if mode in {"temporal_shift", "temporal_shift_6h"}:
        steps = 6 if mode == "temporal_shift_6h" else int(shift_steps)
        if steps == 0 or action_emb.size(1) <= 1:
            return action_emb
        time = action_emb.size(1)
        steps = max(min(steps, time - 1), -(time - 1))
        shifted = torch.empty_like(action_emb)
        if steps > 0:
            shifted[:, steps:] = action_emb[:, :-steps]
            shifted[:, :steps] = action_emb[:, :1]
        else:
            steps = abs(steps)
            shifted[:, :-steps] = action_emb[:, steps:]
            shifted[:, -steps:] = action_emb[:, -1:]
        return shifted
    raise ValueError(f"unknown action ablation mode: {mode!r}")


def effective_action_shift_steps(mode: str, shift_steps: int) -> int:
    """Return the shift used by a named action-ablation mode."""

    return 6 if str(mode).lower() == "temporal_shift_6h" else int(shift_steps)
