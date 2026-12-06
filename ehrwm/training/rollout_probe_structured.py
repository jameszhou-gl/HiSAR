"""Autoregressive rollout-drift probe for structured EHR LeWM checkpoints.

This is the structured-model analogue of ``ehrwm.training.rollout_probe``. It
uses the same Clin-JEPA-style stability metric:

    L1(predicted z_{C+h}, true encoder z_{C+h}) / L1(h=1)

The structured model is LeWM-style by default, so rollout uses a fixed rolling
context window from the config's ``data.history_size`` unless ``--growing-prefix``
is passed.

Example:

    python -m ehrwm.training.rollout_probe_structured \\
        --config configs/structured_ehr/structured_lewm_v1_n12.yaml \\
        --checkpoint output/runs/structured_lewm_v1_n12/best.pt \\
        --split test \\
        --context-hours 12 \\
        --horizon-hours 48 \\
        --max-windows 1024 \\
        --sample-windows \\
        --batch-size 16 \\
        --num-workers 4
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import random
import time
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import DataLoader

from ehrwm.data.structured_dataset import (
    StructuredTrajectoryDataset,
    collate_structured,
    resolve_paths,
)
from ehrwm.training.action_ablation import (
    add_action_ablation_args,
    effective_action_shift_steps,
    perturb_action_embeddings,
)
from ehrwm.training.rollout_probe import (
    autoregressive_rollout,
    encoder_collapse_stats,
    plot_single_curve,
    rollout_curve_stats,
    write_curve_csv,
)
from ehrwm.training.train_structured_lewm import (
    build_model,
    configure_logging,
    load_config,
    move_batch,
)

LOG = logging.getLogger("ehrwm.training.rollout_probe_structured")


def ensure_matplotlib_cache() -> None:
    """Use a writable matplotlib cache on managed cluster nodes."""

    if "MPLCONFIGDIR" not in os.environ:
        cache_dir = Path("/tmp/ehrwm_matplotlib")
        cache_dir.mkdir(parents=True, exist_ok=True)
        os.environ["MPLCONFIGDIR"] = str(cache_dir)


def default_output_base(
    checkpoint: Path,
    split: str,
    context: int,
    horizon: int,
    context_window: int | None,
) -> Path:
    suffix = "" if context_window is None else f"_w{context_window}"
    return checkpoint.parent / f"rollout_{split}_c{context}_h{horizon}{suffix}"


def build_rollout_dataset(
    cfg: dict[str, Any],
    args: argparse.Namespace,
    *,
    sequence_hours: int,
) -> StructuredTrajectoryDataset:
    data_cfg = cfg.get("data", {})
    paths = resolve_paths(
        Path(data_cfg.get("processed_root", "output/mimiciv_2_2_clinjepa_w_units")),
        Path(data_cfg["structured_dir"]) if data_cfg.get("structured_dir") else None,
    )
    # StructuredTrajectoryDataset returns ``history_size + 1`` hourly states and
    # actions. For rollout we need C+H states, so request C+H-1 transitions.
    dataset = StructuredTrajectoryDataset(
        paths,
        split=args.split,
        history_size=sequence_hours - 1,
        max_windows=None if args.sample_windows else args.max_windows,
        seed=args.seed,
    )
    if args.sample_windows:
        rng = random.Random(args.seed)
        rng.shuffle(dataset.rows)
        if args.max_windows is not None:
            dataset.rows = dataset.rows[: args.max_windows]
    return dataset


@torch.no_grad()
def encode_state_action(
    model: torch.nn.Module,
    batch: dict[str, torch.Tensor],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Encode structured demographics, states, and actions for rollout."""

    demo_emb = model.demo_encoder(batch["demo_numeric"], batch["demo_categorical"])
    state_emb, _state_aux = model.encode_state(batch)
    action_emb, _action_aux = model.encode_action(batch)
    if hasattr(model, "condition_action_embeddings"):
        action_emb = model.condition_action_embeddings(action_emb)
    state_space = model.projector(state_emb) if model.projector is not None else state_emb
    return demo_emb, state_space, action_emb


@torch.no_grad()
def compute_mean_action_embedding(
    model: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
    max_batches: int | None,
) -> torch.Tensor:
    """Compute the mean encoded action over the evaluated rollout batches."""

    model.eval()
    total: torch.Tensor | None = None
    count = 0
    for batch_index, batch in enumerate(loader):
        if max_batches is not None and batch_index >= max_batches:
            break
        batch = move_batch(batch, device)
        action_emb, _action_aux = model.encode_action(batch)
        if hasattr(model, "condition_action_embeddings"):
            action_emb = model.condition_action_embeddings(action_emb)
        summed = action_emb.detach().float().sum(dim=(0, 1))
        total = summed if total is None else total + summed
        count += int(action_emb.size(0) * action_emb.size(1))
    if total is None or count == 0:
        raise RuntimeError("cannot compute mean action embedding from an empty rollout loader")
    return total / float(count)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--split", choices=["train", "val", "test"], default="test")
    parser.add_argument("--context-hours", type=int, default=12)
    parser.add_argument("--horizon-hours", type=int, default=48)
    parser.add_argument(
        "--context-window",
        type=int,
        default=None,
        help=(
            "Fixed rolling context window. Defaults to data.history_size from "
            "the config. Ignored when --growing-prefix is passed."
        ),
    )
    parser.add_argument(
        "--growing-prefix",
        action="store_true",
        help="Use Clin-JEPA-style growing-prefix rollout instead of fixed window.",
    )
    parser.add_argument("--max-windows", type=int, default=None)
    parser.add_argument("--sample-windows", action="store_true")
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--num-batches", type=int, default=None)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--output-json", type=Path, default=None)
    parser.add_argument("--output-csv", type=Path, default=None)
    parser.add_argument("--output-figure", type=Path, default=None)
    add_action_ablation_args(parser)
    return parser.parse_args()


def main() -> int:
    configure_logging()
    args = parse_args()
    t0 = time.time()
    if args.context_hours < 1 or args.horizon_hours < 1:
        raise ValueError("--context-hours and --horizon-hours must both be positive")

    cfg = load_config(args.config)
    data_cfg = cfg.get("data", {})
    sequence_hours = args.context_hours + args.horizon_hours
    if args.growing_prefix:
        context_window = None
    elif args.context_window is not None:
        context_window = args.context_window
    else:
        context_window = int(data_cfg.get("history_size", args.context_hours))
    if context_window is not None and context_window < 1:
        raise ValueError(f"context_window must be >= 1, got {context_window}")

    dataset = build_rollout_dataset(cfg, args, sequence_hours=sequence_hours)
    if len(dataset) == 0:
        raise RuntimeError(
            f"no {args.split} windows have num_hours >= {sequence_hours}; "
            "reduce C/H or rebuild longer windows"
        )
    LOG.info(
        "structured rollout dataset split=%s rows=%d context=%d horizon=%d "
        "sequence_hours=%d window=%s sample=%s",
        args.split,
        len(dataset),
        args.context_hours,
        args.horizon_hours,
        sequence_hours,
        "growing-prefix" if context_window is None else str(context_window),
        args.sample_windows,
    )

    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        collate_fn=collate_structured,
        num_workers=args.num_workers,
        persistent_workers=args.num_workers > 0,
        pin_memory=torch.cuda.is_available() and str(args.device).startswith("cuda"),
    )

    device = torch.device(args.device)
    model = build_model(cfg, dataset, device)
    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    state = ckpt["model"] if "model" in ckpt else ckpt
    missing, unexpected = model.load_state_dict(state, strict=False)
    LOG.info(
        "checkpoint load: missing=%d unexpected=%d step=%s",
        len(missing),
        len(unexpected),
        ckpt.get("step", "<unknown>") if isinstance(ckpt, dict) else "<unknown>",
    )
    if missing:
        LOG.warning("missing keys (first 5): %s", list(missing)[:5])
    if unexpected:
        LOG.warning("unexpected keys (first 5): %s", list(unexpected)[:5])
    model.eval()

    mean_action_emb = None
    if args.action_ablation == "mean_action":
        LOG.info("computing mean action embedding over evaluated rollout batches ...")
        mean_action_emb = compute_mean_action_embedding(
            model,
            loader,
            device,
            args.num_batches,
        )

    l1_chunks: list[torch.Tensor] = []
    persistence_l1_chunks: list[torch.Tensor] = []
    target_chunks: list[torch.Tensor] = []
    batches_seen = 0
    windows_seen = 0
    for batch_index, batch in enumerate(loader):
        if args.num_batches is not None and batch_index >= args.num_batches:
            break
        batch = move_batch(batch, device)
        demo_emb, state_space, action_emb = encode_state_action(model, batch)
        action_emb = perturb_action_embeddings(
            action_emb,
            mode=args.action_ablation,
            seed=args.seed,
            batch_index=batch_index,
            shift_steps=args.action_shift_steps,
            mean_action_emb=mean_action_emb,
        )
        pred, target = autoregressive_rollout(
            model,
            demo_emb=demo_emb,
            state_space=state_space,
            action_emb=action_emb,
            context_hours=args.context_hours,
            horizon_hours=args.horizon_hours,
            context_window=context_window,
        )
        l1 = (pred - target).abs().mean(dim=-1).detach().float().cpu()
        last_context_state = state_space[:, args.context_hours - 1 : args.context_hours]
        persistence_pred = last_context_state.expand(-1, args.horizon_hours, -1)
        persistence_l1 = (persistence_pred - target).abs().mean(dim=-1).detach().float().cpu()
        l1_chunks.append(l1)
        persistence_l1_chunks.append(persistence_l1)
        target_chunks.append(target.detach().float().cpu())
        batches_seen += 1
        windows_seen += int(l1.shape[0])
        if batches_seen == 1 or batches_seen % 10 == 0:
            LOG.info("processed batches=%d windows=%d", batches_seen, windows_seen)

    if not l1_chunks:
        raise RuntimeError("rollout loader produced no batches")

    l1_all = torch.cat(l1_chunks, dim=0)
    persistence_l1_all = torch.cat(persistence_l1_chunks, dim=0)
    target_all = torch.cat(target_chunks, dim=0)
    rollout = rollout_curve_stats(l1_all)
    persistence_rollout = rollout_curve_stats(persistence_l1_all)
    encoder = encoder_collapse_stats(target_all)

    output_base = default_output_base(
        args.checkpoint,
        args.split,
        args.context_hours,
        args.horizon_hours,
        context_window,
    )
    output_json = args.output_json or output_base.with_suffix(".json")
    output_csv = args.output_csv or output_base.with_suffix(".csv")
    output_figure = args.output_figure or output_base.with_suffix(".png")

    paths = resolve_paths(
        Path(data_cfg.get("processed_root", "output/mimiciv_2_2_clinjepa_w_units")),
        Path(data_cfg["structured_dir"]) if data_cfg.get("structured_dir") else None,
    )
    summary = {
        "checkpoint": str(args.checkpoint),
        "checkpoint_step": ckpt.get("step") if isinstance(ckpt, dict) else None,
        "config": str(args.config),
        "processed_root": str(paths.processed_root),
        "structured_dir": str(paths.structured_dir),
        "split": args.split,
        "context_hours": args.context_hours,
        "horizon_hours": args.horizon_hours,
        "sequence_hours": sequence_hours,
        "context_window": context_window,
        "rollout_mode": "growing_prefix" if context_window is None else "fixed_window",
        "eligible_dataset_rows": len(dataset),
        "evaluated_windows": int(l1_all.shape[0]),
        "batches": batches_seen,
        "batch_size": args.batch_size,
        "max_windows": args.max_windows,
        "num_batches": args.num_batches,
        "sample_windows": args.sample_windows,
        "seed": args.seed,
        "action_ablation": args.action_ablation,
        "action_shift_steps": effective_action_shift_steps(args.action_ablation, args.action_shift_steps),
        "persistence_baseline": "repeat_last_observed_context_state",
        "elapsed_seconds": time.time() - t0,
    }
    payload = {
        "summary": summary,
        "encoder": encoder,
        "rollout": rollout,
        "persistence_rollout": persistence_rollout,
    }

    output_json.parent.mkdir(parents=True, exist_ok=True)
    with output_json.open("w") as f:
        json.dump(payload, f, indent=2)
    write_curve_csv(output_csv, rollout)

    final_change = rollout["final_mean_change_pct"]
    direction = "CONVERGES" if final_change < 0 else "GROWS"
    title = f"{args.checkpoint.parent.name} ({direction} {final_change:+.1f}%)"
    ensure_matplotlib_cache()
    plot_single_curve(output_figure, rollout, title=title)

    LOG.info(
        "rollout final mean change=%+.2f%% median=%+.2f%%",
        final_change,
        rollout["final_median_change_pct"],
    )
    LOG.info(
        "encoder z_std_mean_per_dim=%.4f eff_rank=%.1f",
        encoder["z_std_mean_per_dim"],
        encoder["effective_rank"],
    )
    LOG.info("wrote JSON=%s", output_json)
    LOG.info("wrote CSV=%s", output_csv)
    LOG.info("wrote figure=%s", output_figure)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
