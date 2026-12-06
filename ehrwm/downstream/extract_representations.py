"""Extract stay-level latent representations for downstream probes.

It uses the first C+H hours from ICU admission, computes a history
representation, then rolls the predictor forward for H hours using observed
retrospective actions.  Both structured EHR checkpoints and text-Qwen
checkpoints are supported; they write the same NPZ representation interface.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.dataset as ds
import pyarrow.parquet as pq
import torch
from torch.utils.data import Dataset
from torch.utils.data import DataLoader

from ehrwm.data.token_cache import ParquetBucketTokenResolver
from ehrwm.data.trajectory_dataset import (
    TrajectoryDatasetPaths,
    build_stay_hour_lookup,
    pad_sequences,
    resolve_paths as resolve_text_paths,
    text_id,
)

# Qwen3 pad token id (matches TrajectoryTokenCollator default).
_PAD_TOKEN_ID = 151643
from ehrwm.data.structured_dataset import (
    StructuredTrajectoryDataset,
    collate_structured,
    resolve_paths as resolve_structured_paths,
)
from ehrwm.training.rollout_probe import autoregressive_rollout
from ehrwm.training.rollout_probe_structured import encode_state_action as encode_structured_state_action
from ehrwm.training.train_lewm import (
    build_model as build_text_model,
    load_trainable_state,
    trainable_checkpoint_payload,
)
from ehrwm.training.train_structured_lewm import build_model as build_structured_model
from ehrwm.training.train_structured_lewm import load_config, move_batch

LOG = logging.getLogger("ehrwm.downstream.extract_representations")


def configure_logging() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(name)-36s %(levelname)-8s %(message)s",
        stream=sys.stdout,
    )


def output_stem(
    run_name: str,
    context_length: int,
    rollout_horizon: int,
    future_action_mode: str,
    representation_mode: str,
) -> str:
    mode = "observed_actions" if future_action_mode == "observed" else future_action_mode
    suffix = "" if representation_mode == "state_only" else f"_{representation_mode}"
    return f"representations_{run_name}_C{context_length}_H{rollout_horizon}_{mode}{suffix}"


def build_history_representation(
    *,
    state_space: torch.Tensor,
    action_emb: torch.Tensor,
    demo_emb: torch.Tensor,
    context_length: int,
    representation_mode: str,
) -> torch.Tensor:
    """Build the downstream history vector from observed context only.

    ``state_only`` preserves the original Block D extraction behavior. The
    Clin-JEPA-aligned ``context_all`` mode concatenates mean context state,
    mean context action, and static/demographic embeddings.
    """

    z_state = state_space[:, :context_length].mean(dim=1)
    if representation_mode == "state_only":
        return z_state
    if representation_mode == "context_all":
        z_action = action_emb[:, :context_length].mean(dim=1)
        return torch.cat([z_state, z_action, demo_emb], dim=1)
    raise ValueError(f"unknown representation_mode={representation_mode!r}")


class TextAnchoredTrajectoryDataset(Dataset[dict[str, Any]]):
    """ICU-admission anchored C+H text trajectories for downstream extraction."""

    def __init__(
        self,
        paths: TrajectoryDatasetPaths,
        *,
        split: str,
        sequence_hours: int,
        max_stays: int | None,
    ) -> None:
        self.paths = paths
        self.split = split
        self.sequence_hours = sequence_hours
        dataset = ds.dataset(paths.trajectory_index, format="parquet")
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
            filter=(
                (pc.field("split") == split)
                & (pc.field("start_hour") == 0)
                & (pc.field("num_hours") >= int(sequence_hours))
            ),
        )
        rows = sorted(table.to_pylist(), key=lambda row: int(row["stay_id"]))
        if max_stays is not None:
            rows = rows[:max_stays]
        self.rows = rows
        stay_ids = {int(row["stay_id"]) for row in rows}
        self.stay_hour_lookup = build_stay_hour_lookup(
            paths.stay_hour_text,
            stay_ids=stay_ids,
            sequences_path=paths.stay_hour_sequences,
        )

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> dict[str, Any]:
        row = self.rows[index]
        stay_id = int(row["stay_id"])
        start = int(row["start_hour"])
        hours = list(range(start, start + self.sequence_hours))
        state_tokens: list[str] = []
        action_tokens: list[str] = []
        for hour in hours:
            events = self.stay_hour_lookup.get((stay_id, hour), {"state": "", "action": ""})
            state_tokens.append(text_id("state", events["state"]))
            action_tokens.append(text_id("action", events["action"]))
        return {
            "window_id": str(row["window_id"]),
            "subject_id": int(row["subject_id"]),
            "hadm_id": int(row["hadm_id"]),
            "stay_id": stay_id,
            "split": str(row["split"]),
            "sample_start_hour": start,
            "hours": hours,
            "demo_text_id": text_id("demographics", str(row["demographics_text"])),
            "state_text_ids": state_tokens,
            "action_text_ids": action_tokens,
        }


def infer_context_window(cfg: dict[str, Any], requested: int | None, context_length: int) -> int | None:
    """Default to fixed-window only when the trained history fits the context."""

    if requested is not None:
        return requested
    history_size = int(cfg.get("data", {}).get("history_size", context_length))
    return history_size if history_size <= context_length else None


def make_structured_dataset(
    cfg: dict[str, Any],
    *,
    processed_root: Path | None,
    split: str,
    sequence_hours: int,
    max_stays: int | None,
    seed: int,
) -> StructuredTrajectoryDataset:
    data_cfg = cfg.get("data", {})
    root = processed_root or Path(data_cfg.get("processed_root", "output/mimiciv_2_2_clinjepa_w_units"))
    paths = resolve_structured_paths(
        root,
        Path(data_cfg["structured_dir"]) if data_cfg.get("structured_dir") and processed_root is None else None,
    )
    dataset = StructuredTrajectoryDataset(
        paths,
        split=split,
        history_size=sequence_hours - 1,
        rollout_steps=1,
        max_windows=None,
        seed=seed,
        sample_strategy="start",
    )
    before = len(dataset.rows)
    dataset.rows = sorted(
        (row for row in dataset.rows if int(row["start_hour"]) == 0),
        key=lambda row: (str(row["split"]), int(row["stay_id"])),
    )
    if max_stays is not None:
        dataset.rows = dataset.rows[:max_stays]
    LOG.info(
        "dataset split=%s anchored_start_rows=%d/%d retained=%d sequence_hours=%d",
        split,
        len(dataset.rows),
        before,
        len(dataset.rows),
        sequence_hours,
    )
    return dataset


def make_text_dataset(
    cfg: dict[str, Any],
    *,
    processed_root: Path | None,
    token_cache_dir: Path | None,
    split: str,
    sequence_hours: int,
    max_stays: int | None,
) -> TextAnchoredTrajectoryDataset:
    data_cfg = cfg.get("data", {})
    root = processed_root or Path(data_cfg.get("processed_root", "output/mimiciv_2_2_clinjepa_w_units"))
    max_length = int(cfg.get("text_encoder", {}).get("max_length", 1024))
    paths = resolve_text_paths(root, token_cache_dir or (Path(data_cfg["token_cache_dir"]) if data_cfg.get("token_cache_dir") and processed_root is None else None), max_length)
    dataset = TextAnchoredTrajectoryDataset(
        paths,
        split=split,
        sequence_hours=sequence_hours,
        max_stays=max_stays,
    )
    LOG.info(
        "text dataset split=%s anchored_start_rows=%d sequence_hours=%d token_cache=%s",
        split,
        len(dataset),
        sequence_hours,
        paths.token_cache_dir,
    )
    return dataset


def load_structured_checkpoint(model: torch.nn.Module, checkpoint: Path) -> dict[str, Any]:
    ckpt = torch.load(checkpoint, map_location="cpu", weights_only=False)
    state = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt
    missing, unexpected = model.load_state_dict(state, strict=False)
    LOG.info(
        "checkpoint load: missing=%d unexpected=%d step=%s",
        len(missing),
        len(unexpected),
        ckpt.get("step", "<unknown>") if isinstance(ckpt, dict) else "<unknown>",
    )
    if missing:
        LOG.warning("missing checkpoint keys (first 8): %s", list(missing)[:8])
    if unexpected:
        LOG.warning("unexpected checkpoint keys (first 8): %s", list(unexpected)[:8])
    return ckpt if isinstance(ckpt, dict) else {}


def load_text_checkpoint(model: torch.nn.Module, checkpoint: Path) -> dict[str, Any]:
    ckpt = torch.load(checkpoint, map_location="cpu", weights_only=False)
    loaded, skipped, missing = load_trainable_state(
        model,
        trainable_checkpoint_payload(model, ckpt),
    )
    LOG.info(
        "text checkpoint load: loaded=%d skipped=%d missing=%d step=%s",
        loaded,
        skipped,
        missing,
        ckpt.get("step", "<unknown>") if isinstance(ckpt, dict) else "<unknown>",
    )
    return ckpt if isinstance(ckpt, dict) else {}


@torch.no_grad()
def extract_structured_for_dataset(
    *,
    model: torch.nn.Module,
    dataset: StructuredTrajectoryDataset,
    device: torch.device,
    batch_size: int,
    num_workers: int,
    context_length: int,
    rollout_horizon: int,
    context_window: int | None,
    representation_mode: str,
) -> tuple[np.ndarray, np.ndarray, list[dict[str, Any]]]:
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        collate_fn=collate_structured,
        num_workers=num_workers,
        persistent_workers=num_workers > 0,
        pin_memory=torch.cuda.is_available() and device.type == "cuda",
    )
    hist_chunks: list[np.ndarray] = []
    fut_chunks: list[np.ndarray] = []
    metadata: list[dict[str, Any]] = []
    seen = 0
    for batch_index, batch in enumerate(loader):
        batch = move_batch(batch, device)
        demo_emb, state_space, action_emb = encode_structured_state_action(model, batch)
        pred, _target = autoregressive_rollout(
            model,
            demo_emb=demo_emb,
            state_space=state_space,
            action_emb=action_emb,
            context_hours=context_length,
            horizon_hours=rollout_horizon,
            context_window=context_window,
        )
        z_hist = build_history_representation(
            state_space=state_space,
            action_emb=action_emb,
            demo_emb=demo_emb,
            context_length=context_length,
            representation_mode=representation_mode,
        )
        z_fut = pred.mean(dim=1)
        hist_chunks.append(z_hist.detach().float().cpu().numpy())
        fut_chunks.append(z_fut.detach().float().cpu().numpy())
        batch_size_actual = int(z_hist.shape[0])
        for i in range(batch_size_actual):
            metadata.append(
                {
                    "subject_id": int(batch["subject_id"][i].detach().cpu().item()),
                    "hadm_id": int(batch["hadm_id"][i].detach().cpu().item()),
                    "stay_id": int(batch["stay_id"][i].detach().cpu().item()),
                    "split": str(batch["split"][i]),
                    "sample_start_hour": int(batch["sample_start_hour"][i].detach().cpu().item()),
                }
            )
        seen += batch_size_actual
        if batch_index == 0 or (batch_index + 1) % 20 == 0:
            LOG.info("processed split=%s batches=%d stays=%d", dataset.split, batch_index + 1, seen)
    if not hist_chunks:
        latent_dim = int(getattr(model, "projector", None).out[-1].out_features) if getattr(model, "projector", None) else 0
        return np.empty((0, latent_dim), dtype=np.float32), np.empty((0, latent_dim), dtype=np.float32), []
    return np.concatenate(hist_chunks, axis=0), np.concatenate(fut_chunks, axis=0), metadata


@torch.no_grad()
def _encode_unique_texts(
    *,
    model: torch.nn.Module,
    resolver: ParquetBucketTokenResolver,
    text_ids: set[str],
    apply_projector: bool,
    device: torch.device,
    token_budget: int,
    resolve_chunk_size: int = 8192,
) -> dict[str, torch.Tensor]:
    """Encode each distinct text exactly once.

    Returns ``{text_id: z}`` with z on CPU (float32). Text ids are resolved in
    bounded chunks so full-split extraction does not materialize hundreds of
    thousands of Python token lists at once. Within each chunk, sequences are
    sorted by length and packed under a token budget so padding stays modest.
    Because the text encoder has no cross-sequence attention, the per-text
    output is identical regardless of how texts are batched -- so this is
    numerically equivalent to the per-(stay, hour) path, just without the
    duplicates.
    """

    if not text_ids:
        return {}
    out: dict[str, torch.Tensor] = {}
    ordered_text_ids = sorted(text_ids)
    total = len(ordered_text_ids)
    for chunk_start in range(0, total, resolve_chunk_size):
        chunk_ids = ordered_text_ids[chunk_start : chunk_start + resolve_chunk_size]
        records = resolver.resolve(chunk_ids)
        ordered = sorted(records.keys(), key=lambda tid: int(records[tid]["num_tokens"]))
        index = 0
        while index < len(ordered):
            batch_ids: list[str] = []
            cur_max = 0
            while index < len(ordered):
                n_tok = int(records[ordered[index]]["num_tokens"])
                new_max = max(cur_max, n_tok)
                if batch_ids and new_max * (len(batch_ids) + 1) > token_budget:
                    break
                batch_ids.append(ordered[index])
                cur_max = new_max
                index += 1
            seqs = [list(records[tid]["input_ids"]) for tid in batch_ids]
            masks = [list(records[tid]["attention_mask"]) for tid in batch_ids]
            input_ids = pad_sequences(seqs, _PAD_TOKEN_ID, torch.long).to(device)
            attn = pad_sequences(masks, 0, torch.long).to(device)
            z = model.encode_text_batch(input_ids, attn)
            if apply_projector and getattr(model, "projector", None) is not None:
                z = model.projector(z)
            z = z.detach().float().cpu()
            for row, tid in enumerate(batch_ids):
                out[tid] = z[row]
    return out


@torch.no_grad()
def extract_text_for_dataset(
    *,
    model: torch.nn.Module,
    dataset: TextAnchoredTrajectoryDataset,
    token_cache_dir: Path,
    token_num_buckets: int,
    preload_token_buckets: bool,
    device: torch.device,
    batch_size: int,
    num_workers: int,
    context_length: int,
    rollout_horizon: int,
    context_window: int | None,
    representation_mode: str,
) -> tuple[np.ndarray, np.ndarray, list[dict[str, Any]]]:
    n_actions_needed = context_length + rollout_horizon - 1

    # Pass 1: collect the texts the rollout actually consumes -- the first
    # ``context_length`` state hours, the first ``C+H-1`` action hours, and the
    # demographics text. Future state hours (context..C+H) only feed the
    # discarded rollout target, so they are never encoded.
    stays: list[dict[str, Any]] = []
    state_needed: set[str] = set()
    action_needed: set[str] = set()
    demo_needed: set[str] = set()
    for i in range(len(dataset)):
        ex = dataset[i]
        s_ids = list(ex["state_text_ids"][:context_length])
        a_ids = list(ex["action_text_ids"][:n_actions_needed])
        d_id = str(ex["demo_text_id"])
        stays.append(
            {
                "state_ids": s_ids,
                "action_ids": a_ids,
                "demo_id": d_id,
                "subject_id": int(ex["subject_id"]),
                "hadm_id": int(ex["hadm_id"]),
                "stay_id": int(ex["stay_id"]),
                "split": str(ex["split"]),
                "sample_start_hour": int(ex["sample_start_hour"]),
            }
        )
        state_needed.update(s_ids)
        action_needed.update(a_ids)
        demo_needed.add(d_id)

    if not stays:
        latent_dim = int(getattr(model, "latent_dim", 0))
        return np.empty((0, latent_dim), dtype=np.float32), np.empty((0, latent_dim), dtype=np.float32), []

    LOG.info(
        "text split=%s stays=%d unique encodes: state=%d action=%d demo=%d "
        "(naive would be %d)",
        dataset.split, len(stays), len(state_needed), len(action_needed), len(demo_needed),
        len(stays) * (context_length + n_actions_needed + 1),
    )

    # Pass 2: encode each distinct text once.
    resolver = ParquetBucketTokenResolver(
        token_cache_dir,
        num_buckets=token_num_buckets,
        preload=preload_token_buckets,
    )
    # ~64k-token budget per encode batch keeps memory bounded across A100/H200.
    token_budget = 64 * 1024
    z_state = _encode_unique_texts(
        model=model, resolver=resolver, text_ids=state_needed,
        apply_projector=True, device=device, token_budget=token_budget,
    )
    z_action = _encode_unique_texts(
        model=model, resolver=resolver, text_ids=action_needed,
        apply_projector=False, device=device, token_budget=token_budget,
    )
    z_demo = _encode_unique_texts(
        model=model, resolver=resolver, text_ids=demo_needed,
        apply_projector=False, device=device, token_budget=token_budget,
    )
    latent_dim = next(iter(z_state.values())).shape[-1]
    zero_state = torch.zeros(latent_dim)

    # Pass 3: assemble per-stay latents from the cache and roll out (no Qwen).
    hist_chunks: list[np.ndarray] = []
    fut_chunks: list[np.ndarray] = []
    metadata: list[dict[str, Any]] = []
    seq_hours = context_length + rollout_horizon
    assemble_chunk = max(batch_size, 64)
    seen = 0
    for start in range(0, len(stays), assemble_chunk):
        chunk = stays[start : start + assemble_chunk]
        state_rows: list[torch.Tensor] = []
        action_rows: list[torch.Tensor] = []
        demo_rows: list[torch.Tensor] = []
        for s in chunk:
            ctx = torch.stack([z_state[t] for t in s["state_ids"]], dim=0)
            pad = zero_state.expand(seq_hours - context_length, latent_dim)
            state_rows.append(torch.cat([ctx, pad], dim=0))
            action_rows.append(torch.stack([z_action[t] for t in s["action_ids"]], dim=0))
            demo_rows.append(z_demo[s["demo_id"]])
        state_space = torch.stack(state_rows, dim=0).to(device)
        action_emb = torch.stack(action_rows, dim=0).to(device)
        demo_emb = torch.stack(demo_rows, dim=0).to(device)
        pred, _target = autoregressive_rollout(
            model,
            demo_emb=demo_emb,
            state_space=state_space,
            action_emb=action_emb,
            context_hours=context_length,
            horizon_hours=rollout_horizon,
            context_window=context_window,
        )
        z_hist = build_history_representation(
            state_space=state_space,
            action_emb=action_emb,
            demo_emb=demo_emb,
            context_length=context_length,
            representation_mode=representation_mode,
        )
        z_fut = pred.mean(dim=1)
        hist_chunks.append(z_hist.detach().float().cpu().numpy())
        fut_chunks.append(z_fut.detach().float().cpu().numpy())
        for s in chunk:
            metadata.append(
                {
                    "subject_id": s["subject_id"],
                    "hadm_id": s["hadm_id"],
                    "stay_id": s["stay_id"],
                    "split": s["split"],
                    "sample_start_hour": s["sample_start_hour"],
                }
            )
        seen += len(chunk)
        if start == 0 or seen % (assemble_chunk * 20) == 0:
            LOG.info("assembled text split=%s stays=%d/%d", dataset.split, seen, len(stays))
    return np.concatenate(hist_chunks, axis=0), np.concatenate(fut_chunks, axis=0), metadata


def extract_representations(args: argparse.Namespace) -> dict[str, Path]:
    if args.future_action_mode != "observed":
        raise NotImplementedError("only --future-action-mode observed is implemented in Block D v1")
    cfg = load_config(args.config)
    model_family = "structured" if "structured_encoder" in cfg else "text"
    sequence_hours = int(args.context_length + args.rollout_horizon)
    if sequence_hours < 2:
        raise ValueError("context_length + rollout_horizon must be >= 2")

    split_names = ["train", "val", "test"] if args.split == "all" else [args.split]
    device = torch.device(args.device)
    context_window = infer_context_window(cfg, args.context_window, args.context_length)
    if context_window is not None and context_window < 1:
        raise ValueError("--context-window must be >= 1")

    z_hist_chunks: list[np.ndarray] = []
    z_fut_chunks: list[np.ndarray] = []
    metadata_rows: list[dict[str, Any]] = []
    if model_family == "structured":
        datasets = [
            make_structured_dataset(
                cfg,
                processed_root=args.processed_root,
                split=split,
                sequence_hours=sequence_hours,
                max_stays=args.max_stays,
                seed=args.seed,
            )
            for split in split_names
        ]
        nonempty = [dataset for dataset in datasets if len(dataset) > 0]
        if not nonempty:
            raise RuntimeError(f"no anchored stays have at least {sequence_hours} hours for split={args.split}")
        model = build_structured_model(cfg, nonempty[0], device)
        ckpt = load_structured_checkpoint(model, args.checkpoint)
        model.eval()
        for dataset in datasets:
            if len(dataset) == 0:
                continue
            z_hist, z_fut, rows = extract_structured_for_dataset(
                model=model,
                dataset=dataset,
                device=device,
                batch_size=args.batch_size,
                num_workers=args.num_workers,
                context_length=args.context_length,
                rollout_horizon=args.rollout_horizon,
                context_window=context_window,
                representation_mode=args.representation_mode,
            )
            z_hist_chunks.append(z_hist)
            z_fut_chunks.append(z_fut)
            metadata_rows.extend(rows)
    else:
        data_cfg = cfg.get("data", {})
        token_num_buckets = int(data_cfg.get("token_num_buckets", 256))
        datasets = [
            make_text_dataset(
                cfg,
                processed_root=args.processed_root,
                token_cache_dir=args.token_cache_dir,
                split=split,
                sequence_hours=sequence_hours,
                max_stays=args.max_stays,
            )
            for split in split_names
        ]
        nonempty_text = [dataset for dataset in datasets if len(dataset) > 0]
        if not nonempty_text:
            raise RuntimeError(f"no anchored text stays have at least {sequence_hours} hours for split={args.split}")
        model = build_text_model(cfg, device)
        ckpt = load_text_checkpoint(model, args.checkpoint)
        model.eval()
        for dataset in datasets:
            if len(dataset) == 0:
                continue
            z_hist, z_fut, rows = extract_text_for_dataset(
                model=model,
                dataset=dataset,
                token_cache_dir=dataset.paths.token_cache_dir,
                token_num_buckets=token_num_buckets,
                preload_token_buckets=args.preload_token_buckets,
                device=device,
                batch_size=args.batch_size,
                num_workers=args.num_workers,
                context_length=args.context_length,
                rollout_horizon=args.rollout_horizon,
                context_window=context_window,
                representation_mode=args.representation_mode,
            )
            z_hist_chunks.append(z_hist)
            z_fut_chunks.append(z_fut)
            metadata_rows.extend(rows)

    z_hist_all = np.concatenate(z_hist_chunks, axis=0).astype(np.float32, copy=False)
    z_fut_all = np.concatenate(z_fut_chunks, axis=0).astype(np.float32, copy=False)
    z_full = np.concatenate([z_hist_all, z_fut_all], axis=1).astype(np.float32, copy=False)
    for row_id, row in enumerate(metadata_rows):
        row["row_id"] = row_id
        row["context_length"] = int(args.context_length)
        row["rollout_horizon"] = int(args.rollout_horizon)
        row["run_name"] = args.run_name
        row["future_action_mode"] = "retrospective_observed_actions"

    args.output_dir.mkdir(parents=True, exist_ok=True)
    stem = output_stem(
        args.run_name,
        args.context_length,
        args.rollout_horizon,
        args.future_action_mode,
        args.representation_mode,
    )
    npz_path = args.output_dir / f"{stem}.npz"
    parquet_path = args.output_dir / f"{stem}.parquet"
    manifest_path = args.output_dir / f"{stem}_manifest.json"
    np.savez(
        npz_path,
        z_hist=z_hist_all,
        z_fut_observed_actions=z_fut_all,
        z_full_observed_actions=z_full,
    )
    pq.write_table(pa.Table.from_pylist(metadata_rows), parquet_path, compression="zstd")

    counts_by_split: dict[str, int] = {}
    for row in metadata_rows:
        counts_by_split[row["split"]] = counts_by_split.get(row["split"], 0) + 1
    manifest = {
        "run_name": args.run_name,
        "config": str(args.config),
        "checkpoint": str(args.checkpoint),
        "checkpoint_step": ckpt.get("step"),
        "model_family": model_family,
        "processed_root": str(args.processed_root or cfg.get("data", {}).get("processed_root")),
        "context_length": int(args.context_length),
        "rollout_horizon": int(args.rollout_horizon),
        "context_window": None if context_window is None else int(context_window),
        "rollout_context_mode": "growing_prefix" if context_window is None else "fixed_window",
        "future_action_mode": "retrospective_observed_actions",
        "representation_mode": args.representation_mode,
        "n_stays": int(z_hist_all.shape[0]),
        "counts_by_split": counts_by_split,
        "latent_dim": int(z_hist_all.shape[1]),
        "arrays": {
            "z_hist": list(z_hist_all.shape),
            "z_fut_observed_actions": list(z_fut_all.shape),
            "z_full_observed_actions": list(z_full.shape),
        },
        "outputs": {
            "npz": str(npz_path),
            "metadata_parquet": str(parquet_path),
            "manifest": str(manifest_path),
        },
        "interpretation_notes": [
            "z_hist uses only the observed first context_length ICU hours and is leakage-safe.",
            (
                "representation_mode=state_only uses mean context state latents only; "
                "representation_mode=context_all concatenates mean context state, mean context action, "
                "and demographic/static embeddings."
            ),
            "z_full_observed_actions concatenates z_hist with a predictor rollout conditioned on recorded future actions.",
            "The observed-action rollout is retrospective and is not a deployable prospective risk setting.",
            "Any improvement from full_observed_actions may reflect learned transition dynamics and severity information in future care actions.",
        ],
    }
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True, default=str) + "\n")
    LOG.info("wrote npz=%s", npz_path)
    LOG.info("wrote metadata=%s", parquet_path)
    LOG.info("wrote manifest=%s", manifest_path)
    return {"npz": npz_path, "metadata": parquet_path, "manifest": manifest_path}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--processed-root", type=Path, default=None)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--token-cache-dir", type=Path, default=None)
    parser.add_argument("--run-name", required=True)
    parser.add_argument("--context-length", type=int, default=12)
    parser.add_argument("--rollout-horizon", type=int, default=24)
    parser.add_argument("--future-action-mode", choices=["observed"], default="observed")
    parser.add_argument(
        "--representation-mode",
        choices=["state_only", "context_all"],
        default="state_only",
        help=(
            "Downstream history vector. state_only preserves the original Block D "
            "state-latent mean; context_all concatenates mean context state, "
            "mean context action, and demographic/static embeddings."
        ),
    )
    parser.add_argument("--split", choices=["train", "val", "test", "all"], default="all")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--max-stays", type=int, default=None, help="Optional per-split cap for smoke tests.")
    parser.add_argument("--context-window", type=int, default=None)
    parser.add_argument("--preload-token-buckets", action="store_true")
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("output/mimiciv_2_2_clinjepa_w_units/downstream/representations"),
    )
    return parser.parse_args()


def main() -> int:
    configure_logging()
    args = parse_args()
    extract_representations(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
