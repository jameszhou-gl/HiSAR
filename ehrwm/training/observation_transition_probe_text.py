"""Observation-space, decode-anchored transition probe for the text-Qwen model.

This is the text-serialization counterpart to
:mod:`ehrwm.training.observation_transition_probe`. It scores the text world
model on the *same* shared observation target as the structured family -- the
    robustly normalized clinical values ``x`` (124 state-value channels) from the structured
dense store -- so text and structured encoders are compared on identical
ground with identical baselines (persistence, climatology) and an identical
equal-capacity decoder protocol.

The text pipeline never ingests ``x``; it reads serialized hourly text. We
therefore align each text window's per-hour latents to the shared targets by
the ``(stay_id, hour)`` key: the text dataset carries ``stay_id`` and
``sample_start_hour`` per window, and hour ``t`` of the window is
``sample_start_hour + t``. We look those targets up in the structured dense
store, then reuse the exact same readout / persistence / climatology /
horizon-accumulator code as the structured probe.

Example (H200), using the paper's v7 growing-prefix Clin-JEPA* baseline:

    python -m ehrwm.training.observation_transition_probe_text \
        --config output/runs/qwen3_0_6b_lewm_v7_epochs10/config.resolved.yaml \
        --checkpoint output/runs/qwen3_0_6b_lewm_v7_epochs10/best.pt \
        --eval-split test --context-hours 12 --horizon-hours 24 \
        --readout mlp --train-windows 4000 --eval-max-windows 2048 --sample-windows \
        --batch-size 8 --num-workers 4 --device cuda --preload-token-buckets \
        --output-json experiments/training_stability/results/qwen3_0_6b_lewm_v7_epochs10/obs_transition_test_mlp_canonical_v3.json \
        --output-csv  experiments/training_stability/results/qwen3_0_6b_lewm_v7_epochs10/obs_transition_test_mlp_canonical_v3.csv
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader

from ehrwm.data.structured_dataset import (
    StructuredTrajectoryDataset,
    resolve_paths as resolve_structured_paths,
)
from ehrwm.data.trajectory_dataset import (
    TrajectoryTokenCollator,
    resolve_paths as resolve_text_paths,
)
from ehrwm.training.observation_transition_probe import (
    HorizonAccumulator,
    LinearReadout,
    MLPDecoder,
    MLPReadout,
    PROTOCOL_VERSION,
    compute_climatology,
    fit_mlp_readout,
    fit_ridge_readout,
    persistence_prediction,
    state_feature_categories,
    write_csv,
)
from ehrwm.training.rollout_probe import (
    RolloutTrajectoryDataset,
    autoregressive_rollout,
    encode_state_action,
)
from ehrwm.training.train_lewm import (
    build_model,
    configure_logging,
    load_config,
    load_trainable_state,
    move_batch,
    trainable_checkpoint_payload,
)

LOG = logging.getLogger("ehrwm.training.observation_transition_probe_text")


def build_shared_targets(
    batch: dict[str, torch.Tensor],
    *,
    seq_len: int,
    struct_dataset: StructuredTrajectoryDataset,
    num_state_features: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Look up shared observation targets ``x`` and mask ``m`` for a text batch.

    Returns ``(x_full, m_full)`` with shape ``[B, seq_len, D]`` on CPU, joined by
    ``(stay_id, sample_start_hour + t)`` against the structured dense store.
    """

    stay_ids = batch["stay_id"].tolist()
    starts = batch["sample_start_hour"].tolist()
    b = len(stay_ids)
    x_full = np.zeros((b, seq_len, num_state_features), dtype=np.float32)
    m_full = np.zeros((b, seq_len, num_state_features), dtype=np.float32)
    for i, (stay_id, start) in enumerate(zip(stay_ids, starts)):
        hours = np.arange(int(start), int(start) + seq_len, dtype=np.int64)
        value, observed = struct_dataset.state_targets_for(int(stay_id), hours)
        x_full[i] = value
        m_full[i] = observed
    return torch.from_numpy(x_full), torch.from_numpy(m_full)


@torch.no_grad()
def collect_readout_pairs_text(
    model: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
    *,
    seq_len: int,
    struct_dataset: StructuredTrajectoryDataset,
    num_state_features: int,
    max_batches: int | None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return (Z, X, M, G) pooling all (window, hour) pairs for the text model."""

    z_chunks: list[torch.Tensor] = []
    x_chunks: list[torch.Tensor] = []
    m_chunks: list[torch.Tensor] = []
    g_chunks: list[torch.Tensor] = []
    for batch_index, batch in enumerate(loader):
        if max_batches is not None and batch_index >= max_batches:
            break
        x_full, m_full = build_shared_targets(
            batch, seq_len=seq_len, struct_dataset=struct_dataset, num_state_features=num_state_features
        )
        moved = move_batch(batch, device)
        _demo, state_space, _action = encode_state_action(model, moved)
        # state_space is [B, T, d]; T should equal seq_len.
        t = state_space.size(1)
        t = min(t, x_full.size(1))
        b, _, d = state_space.shape
        z_chunks.append(state_space[:, :t].reshape(b * t, d).detach().float().cpu())
        x_chunks.append(x_full[:, :t].reshape(b * t, -1).float())
        m_chunks.append(m_full[:, :t].reshape(b * t, -1).float())
        g_chunks.append(batch["subject_id"].repeat_interleave(t).long())
        if batch_index == 0 or (batch_index + 1) % 20 == 0:
            LOG.info("readout collect batches=%d", batch_index + 1)
    if not z_chunks:
        raise RuntimeError("no readout pairs collected; check the train split / caps")
    return torch.cat(z_chunks), torch.cat(x_chunks), torch.cat(m_chunks), torch.cat(g_chunks)


def text_window_fingerprint(dataset: RolloutTrajectoryDataset) -> str:
    """Hash the exact (window, stay, sampled-start) cohort used by a text dataset."""

    digest = hashlib.sha256()
    for index, row in enumerate(dataset.rows):
        start = dataset._sample_start(row, index)
        digest.update(f"{row.window_id}\t{row.stay_id}\t{start}\n".encode("utf-8"))
    return digest.hexdigest()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--token-cache-dir", type=Path, default=None)
    parser.add_argument("--train-split", default="train", choices=["train", "val", "test"])
    parser.add_argument("--eval-split", default="test", choices=["train", "val", "test"])
    parser.add_argument("--context-hours", type=int, default=12)
    parser.add_argument("--horizon-hours", type=int, default=24)
    parser.add_argument("--context-window", type=int, default=None,
                        help="Fixed rolling window for the rollout; for a fixed-window (v8) "
                             "text model set this to its training history_size. Omit for "
                             "the Clin-JEPA growing-prefix rollout.")
    parser.add_argument("--readout-context-hours", type=int, default=12,
                        help="Per-window length used when collecting readout pairs.")
    parser.add_argument("--train-windows", type=int, default=6000)
    parser.add_argument("--eval-max-windows", type=int, default=4096)
    parser.add_argument("--sample-windows", action="store_true")
    parser.add_argument("--readout", choices=["ridge", "mlp"], default="mlp")
    parser.add_argument("--ridge-alpha", type=float, default=1.0)
    parser.add_argument("--mlp-hidden", type=int, default=1024)
    parser.add_argument("--mlp-depth", type=int, default=2)
    parser.add_argument("--mlp-dropout", type=float, default=0.1)
    parser.add_argument("--mlp-lr", type=float, default=1.0e-3)
    parser.add_argument("--mlp-weight-decay", type=float, default=1.0e-4)
    parser.add_argument("--mlp-epochs", type=int, default=40)
    parser.add_argument("--mlp-batch-size", type=int, default=4096)
    parser.add_argument("--mlp-val-frac", type=float, default=0.1)
    parser.add_argument("--min-feature-observations", type=int, default=32,
                        help="Minimum evaluated observations for a variable to enter macro scores.")
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--num-batches", type=int, default=None)
    parser.add_argument("--preload-token-buckets", action="store_true")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--structured-processed-root", type=Path, default=None,
                        help="Processed root for the shared structured targets. Defaults to the "
                             "text config's data.processed_root.")
    parser.add_argument("--structured-dir", type=Path, default=None)
    parser.add_argument("--cache-dir", type=Path, default=None,
                        help="Optional directory for reusable encoded readout pairs and fitted decoders.")
    parser.add_argument("--refresh-cache", action="store_true",
                        help="Ignore and overwrite any reusable readout cache.")
    parser.add_argument("--output-json", type=Path, default=None)
    parser.add_argument("--output-csv", type=Path, default=None)
    return parser.parse_args()


def main() -> int:
    configure_logging()
    args = parse_args()
    t0 = time.time()
    if args.context_hours < 1 or args.horizon_hours < 1:
        raise ValueError("--context-hours and --horizon-hours must both be positive")

    cfg = load_config(args.config)
    data_cfg = cfg.get("data", {})
    device = torch.device(args.device)
    max_length = int(cfg.get("text_encoder", {}).get("max_length", 1024))
    token_num_buckets = int(data_cfg.get("token_num_buckets", 256))
    processed_root = Path(data_cfg.get("processed_root", "output/mimiciv_2_2_clinjepa_w_units"))
    token_cache_dir = args.token_cache_dir or (
        Path(data_cfg["token_cache_dir"]) if data_cfg.get("token_cache_dir") else None
    )
    text_paths = resolve_text_paths(processed_root, token_cache_dir, max_length)

    # Shared observation targets come from the structured dense store.
    struct_root = args.structured_processed_root or processed_root
    struct_paths = resolve_structured_paths(struct_root, args.structured_dir)
    struct_dataset = StructuredTrajectoryDataset(
        struct_paths, split=args.train_split, history_size=1, rollout_steps=1, max_windows=1, seed=args.seed
    )
    num_state_features = struct_dataset.n_state_features
    groups = state_feature_categories(struct_dataset)

    # --- Build the text model ------------------------------------------------ #
    model = build_model(cfg, device)
    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    loaded, skipped, missing = load_trainable_state(model, trainable_checkpoint_payload(model, ckpt))
    LOG.info("checkpoint load: loaded=%d skipped=%d missing=%d step=%s", loaded, skipped, missing, ckpt.get("step"))
    model.eval()

    collator = TrajectoryTokenCollator(
        text_paths.token_cache_dir,
        token_num_buckets=token_num_buckets,
        preload_buckets=args.preload_token_buckets,
    )

    # --- Fit the frozen readout on the train split --------------------------- #
    fit_seq = args.readout_context_hours
    fit_dataset = RolloutTrajectoryDataset(
        text_paths,
        split=args.train_split,
        context_hours=fit_seq,
        horizon_hours=1,
        max_windows=args.train_windows,
        sample_windows=True,
        seed=args.seed,
    )
    fit_loader = DataLoader(
        fit_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        collate_fn=collator,
        num_workers=args.num_workers,
        persistent_workers=args.num_workers > 0,
        pin_memory=device.type == "cuda",
    )
    train_window_fingerprint = text_window_fingerprint(fit_dataset)
    cache_dir = args.cache_dir
    pairs_cache = cache_dir / "readout_pairs.pt" if cache_dir is not None else None
    expected_cache_meta = {
        "protocol_version": PROTOCOL_VERSION,
        "checkpoint": str(args.checkpoint),
        "checkpoint_step": ckpt.get("step"),
        "train_window_fingerprint": train_window_fingerprint,
        "readout_context_hours": fit_seq,
        "train_windows": len(fit_dataset),
        "seed": args.seed,
    }
    cached_pairs = None
    if pairs_cache is not None and pairs_cache.exists() and not args.refresh_cache:
        candidate = torch.load(pairs_cache, map_location="cpu", weights_only=False)
        if candidate.get("meta") == expected_cache_meta:
            cached_pairs = candidate
            LOG.info("reusing encoded readout pairs from %s", pairs_cache)
        else:
            LOG.warning("ignoring incompatible readout-pair cache: %s", pairs_cache)
    if cached_pairs is None:
        LOG.info("collecting readout pairs from split=%s windows=%d ...", args.train_split, len(fit_dataset))
        Z, X, M, G = collect_readout_pairs_text(
            model,
            fit_loader,
            device,
            seq_len=fit_seq + 1,
            struct_dataset=struct_dataset,
            num_state_features=num_state_features,
            max_batches=args.num_batches,
        )
        if pairs_cache is not None:
            cache_dir.mkdir(parents=True, exist_ok=True)
            torch.save({"meta": expected_cache_meta, "Z": Z, "X": X, "M": M, "G": G}, pairs_cache)
            LOG.info("cached encoded readout pairs -> %s", pairs_cache)
    else:
        Z, X, M, G = (cached_pairs[key] for key in ("Z", "X", "M", "G"))
    LOG.info("readout pairs: Z=%s X=%s", tuple(Z.shape), tuple(X.shape))
    clim = compute_climatology(X, M, device)
    if args.readout == "mlp":
        decoder_cache = cache_dir / "decoder_mlp.pt" if cache_dir is not None else None
        decoder_meta = {
            **expected_cache_meta,
            "readout": "mlp",
            "hidden": args.mlp_hidden,
            "depth": args.mlp_depth,
            "dropout": args.mlp_dropout,
            "lr": args.mlp_lr,
            "weight_decay": args.mlp_weight_decay,
            "epochs": args.mlp_epochs,
            "batch_size": args.mlp_batch_size,
            "val_frac": args.mlp_val_frac,
        }
        cached_decoder = None
        if decoder_cache is not None and decoder_cache.exists() and not args.refresh_cache:
            candidate = torch.load(decoder_cache, map_location="cpu", weights_only=False)
            if candidate.get("meta") == decoder_meta:
                cached_decoder = candidate
                LOG.info("reusing fitted MLP decoder from %s", decoder_cache)
        if cached_decoder is not None:
            net = MLPDecoder(Z.size(1), X.size(1), args.mlp_hidden, args.mlp_depth, args.mlp_dropout).to(device)
            net.load_state_dict(cached_decoder["state_dict"])
            net.eval()
        else:
            net = fit_mlp_readout(
                Z, X, M, G,
                hidden=args.mlp_hidden,
                depth=args.mlp_depth,
                dropout=args.mlp_dropout,
                lr=args.mlp_lr,
                weight_decay=args.mlp_weight_decay,
                epochs=args.mlp_epochs,
                batch_size=args.mlp_batch_size,
                val_frac=args.mlp_val_frac,
                seed=args.seed,
                device=device,
            )
            if decoder_cache is not None:
                cache_dir.mkdir(parents=True, exist_ok=True)
                state = {key: value.detach().cpu() for key, value in net.state_dict().items()}
                torch.save({"meta": decoder_meta, "state_dict": state}, decoder_cache)
                LOG.info("cached fitted MLP decoder -> %s", decoder_cache)
        readout: LinearReadout | MLPReadout = MLPReadout(net)
    else:
        decoder_cache = cache_dir / "decoder_ridge.pt" if cache_dir is not None else None
        decoder_meta = {**expected_cache_meta, "readout": "ridge", "ridge_alpha": args.ridge_alpha}
        cached_decoder = None
        if decoder_cache is not None and decoder_cache.exists() and not args.refresh_cache:
            candidate = torch.load(decoder_cache, map_location="cpu", weights_only=False)
            if candidate.get("meta") == decoder_meta:
                cached_decoder = candidate
                LOG.info("reusing fitted ridge decoder from %s", decoder_cache)
        if cached_decoder is not None:
            W = cached_decoder["W"].to(device)
        else:
            W, _ = fit_ridge_readout(Z, X, M, alpha=args.ridge_alpha, device=device)
            if decoder_cache is not None:
                cache_dir.mkdir(parents=True, exist_ok=True)
                torch.save({"meta": decoder_meta, "W": W.detach().cpu()}, decoder_cache)
                LOG.info("cached fitted ridge decoder -> %s", decoder_cache)
        readout = LinearReadout(W)

    # --- Evaluate decode-anchored transition quality ------------------------- #
    seq_len = args.context_hours + args.horizon_hours
    eval_dataset = RolloutTrajectoryDataset(
        text_paths,
        split=args.eval_split,
        context_hours=args.context_hours,
        horizon_hours=args.horizon_hours,
        max_windows=args.eval_max_windows,
        sample_windows=args.sample_windows,
        seed=args.seed,
    )
    if len(eval_dataset) == 0:
        raise RuntimeError(f"no {args.eval_split} windows with num_hours >= {seq_len}")
    eval_window_fingerprint = text_window_fingerprint(eval_dataset)
    eval_loader = DataLoader(
        eval_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        collate_fn=collator,
        num_workers=args.num_workers,
        persistent_workers=args.num_workers > 0,
        pin_memory=device.type == "cuda",
    )

    acc = HorizonAccumulator(
        args.horizon_hours,
        num_state_features,
        groups,
        device,
        min_feature_observations=args.min_feature_observations,
    )
    windows_seen = 0
    for batch_index, batch in enumerate(eval_loader):
        if args.num_batches is not None and batch_index >= args.num_batches:
            break
        x_full, m_full = build_shared_targets(
            batch, seq_len=seq_len, struct_dataset=struct_dataset, num_state_features=num_state_features
        )
        x_full = x_full.to(device)
        m_full = m_full.to(device)
        moved = move_batch(batch, device)
        demo_emb, state_space, action_emb = encode_state_action(model, moved)
        pred, target = autoregressive_rollout(
            model,
            demo_emb=demo_emb,
            state_space=state_space,
            action_emb=action_emb,
            context_hours=args.context_hours,
            horizon_hours=args.horizon_hours,
            context_window=args.context_window,
        )
        x_model = readout.decode(pred)
        x_ceiling = readout.decode(target)
        x_true = x_full[:, args.context_hours : args.context_hours + args.horizon_hours]
        mask = m_full[:, args.context_hours : args.context_hours + args.horizon_hours]
        x_persist = persistence_prediction(
            x_full, m_full, context_hours=args.context_hours, climatology=clim
        )
        acc.update(
            x_true=x_true,
            mask=mask,
            x_model=x_model,
            x_persist=x_persist,
            x_clim=clim,
            x_ceiling=x_ceiling,
        )
        windows_seen += int(x_full.size(0))
        if batch_index == 0 or (batch_index + 1) % 20 == 0:
            LOG.info("eval batches=%d windows=%d", batch_index + 1, windows_seen)

    result = acc.result()
    summary = {
        "protocol_version": PROTOCOL_VERSION,
        "target_space": "robustly_normalized_state_value_masked_by_observed",
        "primary_aggregation": "macro_equal_weight_per_feature",
        "checkpoint": str(args.checkpoint),
        "checkpoint_step": ckpt.get("step"),
        "config": str(args.config),
        "family": "text",
        "train_split": args.train_split,
        "eval_split": args.eval_split,
        "context_hours": args.context_hours,
        "horizon_hours": args.horizon_hours,
        "context_window": args.context_window,
        "rollout_mode": "growing_prefix" if args.context_window is None else "fixed_window",
        "readout": args.readout,
        "ridge_alpha": args.ridge_alpha,
        "mlp_hidden": args.mlp_hidden,
        "mlp_depth": args.mlp_depth,
        "mlp_dropout": args.mlp_dropout,
        "mlp_epochs": args.mlp_epochs,
        "mlp_val_frac": args.mlp_val_frac,
        "min_feature_observations": args.min_feature_observations,
        "train_windows": len(fit_dataset),
        "eval_windows": windows_seen,
        "train_window_fingerprint": train_window_fingerprint,
        "eval_window_fingerprint": eval_window_fingerprint,
        "n_state_features": num_state_features,
        "elapsed_seconds": time.time() - t0,
    }
    payload = {"summary": summary, "observation_transition": result}

    output_json = args.output_json or args.checkpoint.parent / f"obs_transition_{args.eval_split}_{args.readout}.json"
    output_csv = args.output_csv or args.checkpoint.parent / f"obs_transition_{args.eval_split}_{args.readout}.csv"
    output_json.parent.mkdir(parents=True, exist_ok=True)
    with output_json.open("w") as f:
        json.dump(payload, f, indent=2)
    write_csv(output_csv, result)

    LOG.info(
        "text obs-space transition: one-step macro R2(climatology)=%.4f  "
        "one-step macro retention=%.4f  aggregate macro R2(climatology)=%.4f",
        result["onestep_macro_obs_r2_climatology"],
        result["onestep_macro_transition_retention_climatology"],
        result["aggregate_macro_obs_r2_climatology"],
    )
    LOG.info("wrote JSON=%s", output_json)
    LOG.info("wrote CSV=%s", output_csv)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
