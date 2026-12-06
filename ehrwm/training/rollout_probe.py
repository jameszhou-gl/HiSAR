"""Clin-JEPA-style autoregressive rollout-drift probe.

This probe evaluates a trained EHRLeWM checkpoint using the stability signal
from Clin-JEPA Section 5.2: after a context of C observed hourly states, roll
the predictor forward autoregressively for H hours and compare each predicted
latent to the encoder's true forward latent. The per-window L1 trajectory is
normalized by its h=1 value before aggregating mean/median/IQR curves.

Example:

    python -m ehrwm.training.rollout_probe \\
        --config configs/clinjepa_lewm/qwen3_0_6b_lewm_v5.yaml \\
        --checkpoint output/runs/qwen3_0_6b_lewm_v5/best.pt \\
        --split test \\
        --context-hours 24 \\
        --horizon-hours 48 \\
        --max-windows 1024 \\
        --sample-windows \\
        --batch-size 1 \\
        --preload-token-buckets
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import random
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pyarrow.compute as pc
import pyarrow.dataset as ds
import torch
from torch.utils.data import DataLoader, Dataset

from ehrwm.data.trajectory_dataset import (
    TrajectoryDatasetPaths,
    TrajectoryTokenCollator,
    build_stay_hour_lookup,
    resolve_paths,
    text_id,
)
from ehrwm.training.train_lewm import (
    build_model,
    configure_logging,
    load_config,
    load_trainable_state,
    move_batch,
    trainable_checkpoint_payload,
)

LOG = logging.getLogger("ehrwm.training.rollout_probe")


@dataclass(frozen=True)
class RolloutRow:
    window_id: str
    subject_id: int
    hadm_id: int
    stay_id: int
    split: str
    start_hour: int
    end_hour: int
    num_hours: int
    demographics_text: str


def load_rollout_rows(
    trajectory_index: Path,
    *,
    split: str,
    sequence_hours: int,
    max_windows: int | None,
    sample_windows: bool,
    seed: int,
) -> list[RolloutRow]:
    """Load windows long enough for a C+H rollout sequence."""

    dataset = ds.dataset(trajectory_index, format="parquet")
    table = dataset.to_table(
        columns=[
            "window_id",
            "subject_id",
            "hadm_id",
            "stay_id",
            "split",
            "start_hour",
            "end_hour",
            "num_hours",
            "demographics_text",
        ],
        filter=(pc.field("split") == split) & (pc.field("num_hours") >= int(sequence_hours)),
    )
    records = table.to_pylist()
    if sample_windows:
        rng = random.Random(seed)
        rng.shuffle(records)
    else:
        records = sorted(records, key=lambda row: (row["split"], row["window_id"]))
    if max_windows is not None:
        records = records[:max_windows]
    return [
        RolloutRow(
            window_id=str(row["window_id"]),
            subject_id=int(row["subject_id"]),
            hadm_id=int(row["hadm_id"]),
            stay_id=int(row["stay_id"]),
            split=str(row["split"]),
            start_hour=int(row["start_hour"]),
            end_hour=int(row["end_hour"]),
            num_hours=int(row["num_hours"]),
            demographics_text=str(row["demographics_text"]),
        )
        for row in records
    ]


class RolloutTrajectoryDataset(Dataset[dict[str, Any]]):
    """Fixed-length C+H state/action sequences for rollout evaluation."""

    def __init__(
        self,
        paths: TrajectoryDatasetPaths,
        *,
        split: str,
        context_hours: int,
        horizon_hours: int,
        max_windows: int | None,
        sample_windows: bool,
        seed: int,
    ) -> None:
        self.paths = paths
        self.split = split
        self.context_hours = context_hours
        self.horizon_hours = horizon_hours
        self.sequence_hours = context_hours + horizon_hours
        self.seed = seed
        self.rows = load_rollout_rows(
            paths.trajectory_index,
            split=split,
            sequence_hours=self.sequence_hours,
            max_windows=max_windows,
            sample_windows=sample_windows,
            seed=seed,
        )
        stay_ids = {row.stay_id for row in self.rows}
        self.stay_hour_lookup = build_stay_hour_lookup(
            paths.stay_hour_text,
            stay_ids=stay_ids,
            sequences_path=paths.stay_hour_sequences,
        )

    def __len__(self) -> int:
        return len(self.rows)

    def _sample_start(self, row: RolloutRow, index: int) -> int:
        """Choose a valid contiguous C+H-hour segment inside the window."""

        max_start = row.end_hour - self.sequence_hours
        if max_start <= row.start_hour:
            return row.start_hour
        rng = random.Random(self.seed + index)
        return rng.randint(row.start_hour, max_start)

    def __getitem__(self, index: int) -> dict[str, Any]:
        row = self.rows[index]
        start = self._sample_start(row, index)
        hours = list(range(start, start + self.sequence_hours))
        state_tokens: list[str] = []
        action_tokens: list[str] = []
        for hour in hours:
            events = self.stay_hour_lookup.get((row.stay_id, hour), {"state": "", "action": ""})
            state_tokens.append(text_id("state", events["state"]))
            action_tokens.append(text_id("action", events["action"]))
        return {
            "window_id": row.window_id,
            "subject_id": row.subject_id,
            "hadm_id": row.hadm_id,
            "stay_id": row.stay_id,
            "split": row.split,
            "sample_start_hour": start,
            "hours": hours,
            "demo_text_id": text_id("demographics", row.demographics_text),
            "state_text_ids": state_tokens,
            "action_text_ids": action_tokens,
        }


@torch.no_grad()
def encode_state_action(
    model: torch.nn.Module,
    batch: dict[str, torch.Tensor],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Encode demographics, states, and actions in the spaces used by training."""

    demo_emb = model.encode_text_batch(batch["demo_input_ids"], batch["demo_attention_mask"])
    state_emb = model.encode_text_batch(batch["state_input_ids"], batch["state_attention_mask"])
    action_emb = model.encode_text_batch(batch["action_input_ids"], batch["action_attention_mask"])
    if model.projector is not None:
        state_space = model.projector(state_emb)
    else:
        state_space = state_emb
    return demo_emb, state_space, action_emb


@torch.no_grad()
def autoregressive_rollout(
    model: torch.nn.Module,
    *,
    demo_emb: torch.Tensor,
    state_space: torch.Tensor,
    action_emb: torch.Tensor,
    context_hours: int,
    horizon_hours: int,
    context_window: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return predicted and true future latents with shape (B, H, D).

    ``context_window`` selects the context strategy:

    * ``None`` (default) -> Clin-JEPA **growing prefix**: each step feeds all
      states observed/generated so far (length grows from C to C+H-1). The
      static demographics token ``z_d`` stays at position 0.
    * ``W`` (int) -> LeWM-style **fixed rolling window**: each step feeds only
      the latest ``W`` (state, action) pairs plus ``z_d``, re-based to the
      window-relative positional slots the model was trained on. Generated
      states slide out after ``W`` hours; ``z_d`` never slides out.
    """

    if state_space.size(1) < context_hours + horizon_hours:
        raise ValueError(
            "state sequence is too short for requested rollout: "
            f"states={state_space.size(1)} context={context_hours} horizon={horizon_hours}"
        )
    if action_emb.size(1) < context_hours + horizon_hours - 1:
        raise ValueError(
            "action sequence is too short for requested rollout: "
            f"actions={action_emb.size(1)} context={context_hours} horizon={horizon_hours}"
        )
    if context_window is not None and context_window < 1:
        raise ValueError(f"context_window must be >= 1, got {context_window}")

    states_full = state_space[:, :context_hours]
    preds: list[torch.Tensor] = []
    for _ in range(horizon_hours):
        cur_len = states_full.size(1)
        w = cur_len if context_window is None else min(context_window, cur_len)
        win_states = states_full[:, cur_len - w : cur_len]
        win_actions = action_emb[:, cur_len - w : cur_len]
        pred_raw = model.predictor(win_states, win_actions, demo_emb)
        next_pred = pred_raw[:, -1]
        if model.pred_proj is not None:
            next_pred = model.pred_proj(next_pred)
        preds.append(next_pred)
        states_full = torch.cat([states_full, next_pred.unsqueeze(1)], dim=1)

    pred = torch.stack(preds, dim=1)
    target = state_space[:, context_hours : context_hours + horizon_hours]
    return pred, target


def encoder_collapse_stats(latents: torch.Tensor) -> dict[str, float]:
    """Collapse diagnostics for true encoder/projector latents."""

    flat = latents.reshape(-1, latents.shape[-1]).float()
    centered = flat - flat.mean(dim=0)
    per_dim_var = centered.var(dim=0, unbiased=False)
    per_dim_std = per_dim_var.clamp_min(0.0).sqrt()
    cov = centered.T @ centered / max(flat.shape[0] - 1, 1)
    eig = torch.linalg.eigvalsh(cov).clamp_min(0.0)
    total = eig.sum().item()
    if total > 0:
        p = (eig / total).clamp_min(1e-12)
        effective_rank = float(torch.exp(-(p * p.log()).sum()).item())
    else:
        effective_rank = 0.0
    return {
        "num_samples": float(flat.shape[0]),
        "latent_dim": float(flat.shape[1]),
        "z_std_mean_per_dim": float(per_dim_std.mean().item()),
        "z_std_sqrt_mean_var": float(math.sqrt(float(per_dim_var.mean().item()))),
        "per_dim_var_mean": float(per_dim_var.mean().item()),
        "per_dim_var_min": float(per_dim_var.min().item()),
        "per_dim_var_max": float(per_dim_var.max().item()),
        "dead_dim_count": float((per_dim_var < 1e-5).sum().item()),
        "effective_rank": effective_rank,
        "latent_norm_mean": float(flat.norm(dim=-1).mean().item()),
        "latent_norm_std": float(flat.norm(dim=-1).std().item()),
    }


def rollout_curve_stats(l1: torch.Tensor, eps: float = 1e-8) -> dict[str, Any]:
    """Aggregate per-window L1 errors after normalizing by h=1."""

    denom = l1[:, :1].clamp_min(eps)
    normalized = l1 / denom
    return {
        "horizon_hours": list(range(1, normalized.shape[1] + 1)),
        "mean_normalized_l1": normalized.mean(dim=0).tolist(),
        "median_normalized_l1": normalized.median(dim=0).values.tolist(),
        "p25_normalized_l1": normalized.quantile(0.25, dim=0).tolist(),
        "p75_normalized_l1": normalized.quantile(0.75, dim=0).tolist(),
        "raw_l1_mean": l1.mean(dim=0).tolist(),
        "raw_l1_median": l1.median(dim=0).values.tolist(),
        "final_mean_change_pct": float((normalized.mean(dim=0)[-1].item() - 1.0) * 100.0),
        "final_median_change_pct": float((normalized.median(dim=0).values[-1].item() - 1.0) * 100.0),
    }


def write_curve_csv(path: Path, rollout: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    columns = [
        "horizon_hour",
        "mean_normalized_l1",
        "median_normalized_l1",
        "p25_normalized_l1",
        "p75_normalized_l1",
        "raw_l1_mean",
        "raw_l1_median",
    ]
    with path.open("w") as f:
        f.write(",".join(columns) + "\n")
        for idx, horizon in enumerate(rollout["horizon_hours"]):
            f.write(
                ",".join(
                    [
                        str(horizon),
                        f"{rollout['mean_normalized_l1'][idx]:.8g}",
                        f"{rollout['median_normalized_l1'][idx]:.8g}",
                        f"{rollout['p25_normalized_l1'][idx]:.8g}",
                        f"{rollout['p75_normalized_l1'][idx]:.8g}",
                        f"{rollout['raw_l1_mean'][idx]:.8g}",
                        f"{rollout['raw_l1_median'][idx]:.8g}",
                    ]
                )
                + "\n"
            )


def plot_single_curve(path: Path, rollout: dict[str, Any], *, title: str) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    x = rollout["horizon_hours"]
    mean = rollout["mean_normalized_l1"]
    median = rollout["median_normalized_l1"]
    p25 = rollout["p25_normalized_l1"]
    p75 = rollout["p75_normalized_l1"]

    path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(5.2, 3.6), dpi=180)
    ax.fill_between(x, p25, p75, alpha=0.18, label="IQR (p25-p75)")
    ax.plot(x, mean, marker="o", markersize=2.2, linewidth=1.6, label="mean")
    ax.plot(x, median, linestyle="--", linewidth=1.2, label="median")
    ax.axhline(1.0, color="black", linewidth=0.7, linestyle=":", alpha=0.6)
    ax.set_xlabel("Horizon h (hours)")
    ax.set_ylabel("L1(h) / L1(h=1)")
    ax.set_title(title)
    ax.grid(True, linewidth=0.4, alpha=0.25)
    ax.legend(frameon=True, fontsize=8)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def default_output_base(
    checkpoint: Path,
    split: str,
    context: int,
    horizon: int,
    context_window: int | None = None,
) -> Path:
    suffix = "" if context_window is None else f"_w{context_window}"
    return checkpoint.parent / f"rollout_{split}_c{context}_h{horizon}{suffix}"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--token-cache-dir", type=Path, default=None)
    parser.add_argument("--split", choices=["train", "val", "test"], default="test")
    parser.add_argument("--context-hours", type=int, default=24)
    parser.add_argument("--horizon-hours", type=int, default=48)
    parser.add_argument(
        "--context-window",
        type=int,
        default=None,
        help=(
            "LeWM fixed rolling window: feed only the latest N (state, action) "
            "pairs each step. Omit for the Clin-JEPA growing-prefix rollout. "
            "For a fixed-window (v8) model set this to its training history_size."
        ),
    )
    parser.add_argument("--max-windows", type=int, default=None)
    parser.add_argument("--sample-windows", action="store_true")
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--num-batches", type=int, default=None)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--preload-token-buckets", action="store_true")
    parser.add_argument("--output-json", type=Path, default=None)
    parser.add_argument("--output-csv", type=Path, default=None)
    parser.add_argument("--output-figure", type=Path, default=None)
    return parser.parse_args()


def main() -> int:
    configure_logging()
    args = parse_args()
    t0 = time.time()

    if args.context_hours < 1 or args.horizon_hours < 1:
        raise ValueError("--context-hours and --horizon-hours must both be positive")

    cfg = load_config(args.config)
    data_cfg = cfg.get("data", {})
    processed_root = Path(data_cfg.get("processed_root", "output/mimiciv_2_2_clinjepa"))
    max_length = int(cfg.get("text_encoder", {}).get("max_length", 1024))
    token_num_buckets = int(data_cfg.get("token_num_buckets", 256))
    paths = resolve_paths(processed_root, args.token_cache_dir, max_length)

    sequence_hours = args.context_hours + args.horizon_hours
    dataset = RolloutTrajectoryDataset(
        paths,
        split=args.split,
        context_hours=args.context_hours,
        horizon_hours=args.horizon_hours,
        max_windows=args.max_windows,
        sample_windows=args.sample_windows,
        seed=args.seed,
    )
    if len(dataset) == 0:
        raise RuntimeError(
            f"no {args.split} windows have num_hours >= {sequence_hours}; "
            "reduce C/H or rebuild longer windows"
        )
    LOG.info(
        "rollout dataset split=%s rows=%d context=%d horizon=%d sequence_hours=%d window=%s sample=%s",
        args.split,
        len(dataset),
        args.context_hours,
        args.horizon_hours,
        sequence_hours,
        "growing-prefix" if args.context_window is None else str(args.context_window),
        args.sample_windows,
    )

    collator = TrajectoryTokenCollator(
        paths.token_cache_dir,
        token_num_buckets=token_num_buckets,
        preload_buckets=args.preload_token_buckets,
    )
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        collate_fn=collator,
        num_workers=args.num_workers,
        persistent_workers=args.num_workers > 0,
        pin_memory=True,
    )

    device = torch.device(args.device)
    model = build_model(cfg, device)
    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    loaded, skipped, missing = load_trainable_state(
        model,
        trainable_checkpoint_payload(model, ckpt),
    )
    LOG.info(
        "checkpoint load: loaded=%d skipped=%d missing=%d step=%s",
        loaded,
        skipped,
        missing,
        ckpt.get("step", "<unknown>"),
    )
    model.eval()

    l1_chunks: list[torch.Tensor] = []
    target_chunks: list[torch.Tensor] = []
    batches_seen = 0
    windows_seen = 0
    for batch_index, batch in enumerate(loader):
        if args.num_batches is not None and batch_index >= args.num_batches:
            break
        batch = move_batch(batch, device)
        demo_emb, state_space, action_emb = encode_state_action(model, batch)
        pred, target = autoregressive_rollout(
            model,
            demo_emb=demo_emb,
            state_space=state_space,
            action_emb=action_emb,
            context_hours=args.context_hours,
            horizon_hours=args.horizon_hours,
            context_window=args.context_window,
        )
        l1 = (pred - target).abs().mean(dim=-1).detach().float().cpu()
        l1_chunks.append(l1)
        target_chunks.append(target.detach().float().cpu())
        batches_seen += 1
        windows_seen += l1.shape[0]
        if batches_seen == 1 or batches_seen % 10 == 0:
            LOG.info("processed batches=%d windows=%d", batches_seen, windows_seen)

    if not l1_chunks:
        raise RuntimeError("rollout loader produced no batches")

    l1_all = torch.cat(l1_chunks, dim=0)
    target_all = torch.cat(target_chunks, dim=0)
    rollout = rollout_curve_stats(l1_all)
    encoder = encoder_collapse_stats(target_all)

    output_base = default_output_base(
        args.checkpoint,
        args.split,
        args.context_hours,
        args.horizon_hours,
        args.context_window,
    )
    output_json = args.output_json or output_base.with_suffix(".json")
    output_csv = args.output_csv or output_base.with_suffix(".csv")
    output_figure = args.output_figure or output_base.with_suffix(".png")

    summary = {
        "checkpoint": str(args.checkpoint),
        "checkpoint_step": ckpt.get("step"),
        "config": str(args.config),
        "processed_root": str(paths.processed_root),
        "split": args.split,
        "context_hours": args.context_hours,
        "horizon_hours": args.horizon_hours,
        "sequence_hours": sequence_hours,
        "context_window": args.context_window,
        "rollout_mode": "growing_prefix" if args.context_window is None else "fixed_window",
        "eligible_dataset_rows": len(dataset),
        "evaluated_windows": int(l1_all.shape[0]),
        "batches": batches_seen,
        "batch_size": args.batch_size,
        "max_windows": args.max_windows,
        "num_batches": args.num_batches,
        "sample_windows": args.sample_windows,
        "seed": args.seed,
        "elapsed_seconds": time.time() - t0,
    }
    payload = {
        "summary": summary,
        "encoder": encoder,
        "rollout": rollout,
    }

    output_json.parent.mkdir(parents=True, exist_ok=True)
    with output_json.open("w") as f:
        json.dump(payload, f, indent=2)
    write_curve_csv(output_csv, rollout)

    final_change = rollout["final_mean_change_pct"]
    direction = "CONVERGES" if final_change < 0 else "GROWS"
    title = f"{args.checkpoint.parent.name} ({direction} {final_change:+.1f}%)"
    plot_single_curve(output_figure, rollout, title=title)

    LOG.info("rollout final mean change=%+.2f%% median=%+.2f%%", final_change, rollout["final_median_change_pct"])
    LOG.info("encoder z_std_mean_per_dim=%.4f eff_rank=%.1f", encoder["z_std_mean_per_dim"], encoder["effective_rank"])
    LOG.info("wrote JSON=%s", output_json)
    LOG.info("wrote CSV=%s", output_csv)
    LOG.info("wrote figure=%s", output_figure)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
