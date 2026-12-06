"""YAML-driven trainer for the Clin-JEPA-style EHRLeWM model.

Reads a config such as ``configs/clinjepa_lewm/qwen3_0_6b_debug.yaml`` and
runs gradient accumulation training with:

  * Optional periodic validation (``--eval-steps``) + ``best.pt`` checkpoint
  * Rolling ``last.pt`` checkpoint every ``--save-steps``
  * Linear-warmup-then-cosine LR schedule
  * Per-optimizer-step stdout logging (loss, pred, sigreg, grad_norm, lr, sec)
  * SIGTERM / SIGINT handler that flushes ``last.pt`` before exiting

Example (small debug run before committing to the 10k-step debug config):

    python -m ehrwm.training.train_lewm \\
        --config configs/clinjepa_lewm/qwen3_0_6b_debug.yaml \\
        --output-dir output/runs/qwen3_0_6b_smoke \\
        --max-steps 200 \\
        --max-windows 1024 \\
        --batch-size 2 \\
        --grad-accum-steps 4 \\
        --eval-steps 50 \\
        --save-steps 100 \\
        --val-windows 256 \\
        --preload-token-buckets

Example (full debug config, unmodified):

    python -m ehrwm.training.train_lewm \\
        --config configs/clinjepa_lewm/qwen3_0_6b_debug.yaml \\
        --output-dir output/runs/qwen3_0_6b_v0 \\
        --preload-token-buckets
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import signal
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import yaml
from torch.utils.data import DataLoader

from ehrwm.data.trajectory_dataset import (
    CompactTrajectoryDataset,
    TrajectoryTokenCollator,
    resolve_paths,
)
from ehrwm.models.heads import ProjectionHead
from ehrwm.models.lewm_ehr import EHRLeWM, EHRLeWMLossConfig
from ehrwm.models.predictor import (
    ActionConditionedCausalPredictor,
    AdaLNActionConditionedPredictor,
    AdaLNPredictorConfig,
    BlockCausalInterleavedPredictor,
    InterleavedPredictorConfig,
    PredictorConfig,
)
from ehrwm.models.qwen_encoder import QwenEncoderConfig, QwenTextEncoder
from ehrwm.models.sigreg import SIGReg

LOG = logging.getLogger("ehrwm.training.train_lewm")


# --------------------------------------------------------------------------- #
# Config plumbing
# --------------------------------------------------------------------------- #


def configure_logging() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(name)-28s %(levelname)-8s %(message)s",
        stream=sys.stdout,
    )


def load_config(path: Path) -> dict[str, Any]:
    with path.open("r") as f:
        return yaml.safe_load(f) or {}


def merge_cli_overrides(cfg: dict[str, Any], args: argparse.Namespace) -> dict[str, Any]:
    """Mutate ``cfg`` in place with any CLI overrides the user provided."""
    train = cfg.setdefault("train", {})
    data = cfg.setdefault("data", {})

    if args.epochs is not None:
        train["epochs"] = args.epochs
        if args.max_steps is None:
            train.pop("max_steps", None)
    if args.max_steps is not None:
        train["max_steps"] = args.max_steps
    if args.batch_size is not None:
        train["batch_size"] = args.batch_size
    if args.grad_accum_steps is not None:
        train["grad_accum_steps"] = args.grad_accum_steps
    if args.learning_rate is not None:
        train["learning_rate"] = args.learning_rate
    if args.encoder_lr is not None:
        train["encoder_learning_rate"] = args.encoder_lr
    if args.predictor_lr is not None:
        train["predictor_learning_rate"] = args.predictor_lr
    if args.weight_decay is not None:
        train["weight_decay"] = args.weight_decay
    if args.warmup_steps is not None:
        train["warmup_steps"] = args.warmup_steps
    if args.gradient_clip_norm is not None:
        train["gradient_clip_norm"] = args.gradient_clip_norm
    if args.history_size is not None:
        data["history_size"] = args.history_size
    if args.max_windows is not None:
        data["max_windows"] = args.max_windows
    if args.val_windows is not None:
        data["val_windows"] = args.val_windows
    return cfg


# --------------------------------------------------------------------------- #
# Model build
# --------------------------------------------------------------------------- #


def build_model(cfg: dict[str, Any], device: torch.device) -> EHRLeWM:
    enc_cfg = cfg.get("text_encoder", {})
    encoder_config = QwenEncoderConfig(
        model_name=enc_cfg.get("model_name", "Qwen/Qwen3-0.6B"),
        torch_dtype=enc_cfg.get("torch_dtype", "bfloat16"),
        freeze_base=bool(enc_cfg.get("freeze_base", True)),
        gradient_checkpointing=bool(enc_cfg.get("gradient_checkpointing", True)),
        lora_enabled=bool(enc_cfg.get("lora_enabled", True)),
        lora_r=int(enc_cfg.get("lora_r", 16)),
        lora_alpha=int(enc_cfg.get("lora_alpha", 32)),
        lora_dropout=float(enc_cfg.get("lora_dropout", 0.05)),
        lora_target_modules=list(
            enc_cfg.get("lora_target_modules", ["q_proj", "k_proj", "v_proj", "o_proj"])
        ),
    )
    latent_dim = int(cfg.get("model", {}).get("latent_dim", 512))
    encoder = QwenTextEncoder(encoder_config, latent_dim=latent_dim)

    pred_cfg = cfg.get("predictor", {})
    pred_type = str(pred_cfg.get("type", "additive")).lower()
    if pred_type in {"adaln", "adaln_zero", "lewm"}:
        predictor = AdaLNActionConditionedPredictor(
            AdaLNPredictorConfig(
                latent_dim=latent_dim,
                hidden_dim=int(pred_cfg.get("hidden_dim", latent_dim)),
                depth=int(pred_cfg.get("depth", 4)),
                num_heads=int(pred_cfg.get("num_heads", 8)),
                dropout=float(pred_cfg.get("dropout", 0.1)),
                max_seq_len=int(pred_cfg.get("max_seq_len", 73)),
                mlp_ratio=int(pred_cfg.get("mlp_ratio", 4)),
            )
        )
        LOG.info(
            "predictor: AdaLN-zero action-conditioned (LeWM-style), max_seq_len=%d",
            predictor.config.max_seq_len,
        )
    elif pred_type in {"interleaved", "block_causal", "clinjepa"}:
        # Clin-JEPA Eq. 3 / Sec. 3.2: state and action are distinct interleaved
        # tokens (sequence length 2N+1) with block-causal attention. Default
        # max_seq_len 149 matches the paper (Tab. 4) for 72-hour windows.
        predictor = BlockCausalInterleavedPredictor(
            InterleavedPredictorConfig(
                latent_dim=latent_dim,
                hidden_dim=int(pred_cfg.get("hidden_dim", latent_dim)),
                depth=int(pred_cfg.get("depth", 4)),
                num_heads=int(pred_cfg.get("num_heads", 8)),
                dropout=float(pred_cfg.get("dropout", 0.1)),
                max_seq_len=int(pred_cfg.get("max_seq_len", 149)),
            )
        )
        LOG.info("predictor: block-causal interleaved (Clin-JEPA), max_seq_len=%d",
                 predictor.config.max_seq_len)
    elif pred_type == "additive":
        predictor = ActionConditionedCausalPredictor(
            PredictorConfig(
                latent_dim=latent_dim,
                hidden_dim=int(pred_cfg.get("hidden_dim", latent_dim)),
                depth=int(pred_cfg.get("depth", 4)),
                num_heads=int(pred_cfg.get("num_heads", 8)),
                dropout=float(pred_cfg.get("dropout", 0.1)),
                max_seq_len=int(pred_cfg.get("max_seq_len", 73)),
            )
        )
        LOG.info("predictor: additive state+action sum, max_seq_len=%d",
                 predictor.config.max_seq_len)
    else:
        raise ValueError(
            f"unknown predictor.type={pred_type!r}; expected 'additive', 'interleaved', or 'adaln'"
        )

    loss_cfg = cfg.get("loss", {})
    sigreg = SIGReg(
        knots=int(loss_cfg.get("sigreg_knots", 17)),
        num_proj=int(loss_cfg.get("sigreg_num_proj", 1024)),
    )
    ehr_loss_cfg = EHRLeWMLossConfig(
        prediction_loss=str(loss_cfg.get("prediction_loss", "mse")),
        sigreg_weight=float(loss_cfg.get("sigreg_weight", 0.09)),
        var_weight=float(loss_cfg.get("var_weight", 0.0)),
        var_target_std=float(loss_cfg.get("var_target_std", 1.0)),
    )

    # LeWM-style BatchNorm projection heads (off by default for backward compat).
    proj_cfg = cfg.get("projector", {})
    projector = None
    pred_proj = None
    if bool(proj_cfg.get("enabled", False)):
        proj_hidden = int(proj_cfg.get("hidden_dim", 2 * latent_dim))
        pred_hidden = int(proj_cfg.get("pred_hidden_dim", proj_hidden))
        projector = ProjectionHead(latent_dim, proj_hidden, latent_dim)
        pred_proj = ProjectionHead(latent_dim, pred_hidden, latent_dim)
        LOG.info(
            "LeWM projection heads enabled: projector(%d->%d->%d) pred_proj(%d->%d->%d)",
            latent_dim, proj_hidden, latent_dim, latent_dim, pred_hidden, latent_dim,
        )

    model = EHRLeWM(
        text_encoder=encoder,
        predictor=predictor,
        sigreg=sigreg,
        loss_config=ehr_loss_cfg,
        projector=projector,
        pred_proj=pred_proj,
    )
    return model.to(device)


# --------------------------------------------------------------------------- #
# Datasets / dataloaders
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class LoaderBundle:
    train_loader: DataLoader
    val_loader: DataLoader | None
    train_dataset: CompactTrajectoryDataset
    val_dataset: CompactTrajectoryDataset | None
    collator: TrajectoryTokenCollator


def build_loaders(cfg: dict[str, Any], args: argparse.Namespace) -> LoaderBundle:
    data_cfg = cfg.get("data", {})
    processed_root = Path(data_cfg.get("processed_root", "output/mimiciv_2_2_clinjepa"))
    history_size = int(data_cfg.get("history_size", 12))
    max_windows = data_cfg.get("max_windows", None)
    val_windows = data_cfg.get("val_windows", None)
    max_length = int(cfg.get("text_encoder", {}).get("max_length", 1024))

    paths = resolve_paths(processed_root, args.token_cache_dir, max_length)
    LOG.info("processed_root=%s token_cache=%s", paths.processed_root, paths.token_cache_dir)

    train_dataset = CompactTrajectoryDataset(
        paths,
        split="train",
        history_size=history_size,
        max_windows=int(max_windows) if max_windows is not None else None,
        seed=args.seed,
    )
    LOG.info("train dataset rows=%d", len(train_dataset))

    val_dataset: CompactTrajectoryDataset | None = None
    if not args.no_val:
        val_dataset = CompactTrajectoryDataset(
            paths,
            split="val",
            history_size=history_size,
            max_windows=int(val_windows) if val_windows is not None else None,
            seed=args.seed,
        )
        LOG.info("val dataset rows=%d", len(val_dataset))

    token_num_buckets = int(data_cfg.get("token_num_buckets", 256))
    collator = TrajectoryTokenCollator(
        paths.token_cache_dir,
        token_num_buckets=token_num_buckets,
        preload_buckets=args.preload_token_buckets,
    )

    batch_size = int(cfg["train"].get("batch_size", 2))
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        collate_fn=collator,
        num_workers=args.num_workers,
        persistent_workers=args.num_workers > 0,
        pin_memory=True,
    )
    val_loader: DataLoader | None = None
    if val_dataset is not None:
        val_loader = DataLoader(
            val_dataset,
            batch_size=batch_size,
            shuffle=False,
            collate_fn=collator,
            num_workers=args.num_workers,
            persistent_workers=args.num_workers > 0,
            pin_memory=True,
        )

    return LoaderBundle(
        train_loader=train_loader,
        val_loader=val_loader,
        train_dataset=train_dataset,
        val_dataset=val_dataset,
        collator=collator,
    )


def resolve_training_budget(
    train_cfg: dict[str, Any],
    args: argparse.Namespace,
    train_loader: DataLoader,
    grad_accum: int,
) -> int:
    """Resolve optimizer steps from a step or epoch budget."""
    if grad_accum <= 0:
        raise ValueError(f"grad_accum_steps must be positive; got {grad_accum}")
    batches_per_epoch = len(train_loader)
    if batches_per_epoch <= 0:
        raise ValueError("train loader is empty; cannot resolve training budget")

    source: str
    if args.max_steps is not None:
        max_steps = int(args.max_steps)
        source = "cli.max_steps"
    elif args.epochs is not None:
        epochs = float(args.epochs)
        max_steps = math.ceil((batches_per_epoch * epochs) / grad_accum)
        source = "cli.epochs"
    elif train_cfg.get("epochs") is not None:
        epochs = float(train_cfg["epochs"])
        max_steps = math.ceil((batches_per_epoch * epochs) / grad_accum)
        source = "config.epochs"
    elif train_cfg.get("max_steps") is not None:
        max_steps = int(train_cfg["max_steps"])
        source = "config.max_steps"
    else:
        epochs = 10.0
        train_cfg["epochs"] = epochs
        max_steps = math.ceil((batches_per_epoch * epochs) / grad_accum)
        source = "default.epochs"

    if max_steps <= 0:
        raise ValueError(f"resolved max_steps must be positive; got {max_steps}")

    resolved_epochs = (max_steps * grad_accum) / batches_per_epoch
    train_cfg["resolved_max_steps"] = int(max_steps)
    train_cfg["resolved_epochs"] = float(resolved_epochs)
    train_cfg["train_batches_per_epoch"] = int(batches_per_epoch)
    train_cfg["budget_source"] = source
    return int(max_steps)


def resolve_warmup_steps(train_cfg: dict[str, Any], max_steps: int) -> int:
    if train_cfg.get("warmup_steps") is not None:
        warmup_steps = int(train_cfg["warmup_steps"])
        source = "warmup_steps"
    elif train_cfg.get("warmup_ratio") is not None:
        ratio = float(train_cfg["warmup_ratio"])
        warmup_steps = max(1, int(ratio * max_steps)) if ratio > 0.0 else 0
        source = "warmup_ratio"
    else:
        warmup_steps = 0
        source = "default"
    if warmup_steps < 0:
        raise ValueError(f"warmup_steps must be non-negative; got {warmup_steps}")
    train_cfg["resolved_warmup_steps"] = int(warmup_steps)
    train_cfg["warmup_source"] = source
    return int(warmup_steps)


# --------------------------------------------------------------------------- #
# Optimizer / scheduler
# --------------------------------------------------------------------------- #


def build_optimizer(
    model: EHRLeWM,
    lr: float,
    weight_decay: float,
    encoder_lr: float | None = None,
    predictor_lr: float | None = None,
) -> torch.optim.Optimizer:
    """AdamW with optional differential LR for the encoder vs the predictor.

    LeWM/LeJEPA is a single end-to-end optimizer (no EMA, no separate warmup
    phase). We keep that, but allow a slower encoder LR than predictor LR. This
    approximates Clin-JEPA's predictor-warmup effect *inside* one end-to-end run
    (encoder LR 5e-5 / predictor LR 5e-4 there): the predictor learns the
    dynamics fast so that the (non-stop-grad) prediction gradient flowing into
    the encoder pulls it toward predictable representations instead of letting
    it drift to a collapsed/noise equilibrium.

    ``encoder_lr`` / ``predictor_lr`` default to ``lr`` when None, so existing
    configs behave identically. Params are split by name: anything under the
    text encoder (LoRA adapters) is "encoder"; everything else trainable
    (predictor, and any future projector heads) is "predictor".
    """

    no_decay_keywords = ("bias", "layernorm", "layer_norm", "norm.weight")
    enc_lr = encoder_lr if encoder_lr is not None else lr
    pred_lr = predictor_lr if predictor_lr is not None else lr
    lr_for = {"encoder": enc_lr, "predictor": pred_lr}

    buckets: dict[tuple[str, bool], list[torch.nn.Parameter]] = {
        ("encoder", True): [],
        ("encoder", False): [],
        ("predictor", True): [],
        ("predictor", False): [],
    }
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        which = "encoder" if name.startswith("text_encoder") else "predictor"
        decay = not any(keyword in name.lower() for keyword in no_decay_keywords)
        buckets[(which, decay)].append(param)

    param_groups: list[dict[str, Any]] = []
    for (which, decay), group_params in buckets.items():
        if not group_params:
            continue
        param_groups.append(
            {
                "params": group_params,
                "name": which,
                "weight_decay": weight_decay if decay else 0.0,
                "lr": lr_for[which],
            }
        )
    return torch.optim.AdamW(
        param_groups,
        lr=lr,
        betas=(0.9, 0.95),
        eps=1e-8,
    )


def current_lrs(optimizer: torch.optim.Optimizer) -> dict[str, float]:
    """Map group name ('encoder'/'predictor') -> current LR for logging."""
    lrs: dict[str, float] = {}
    for group in optimizer.param_groups:
        lrs[group.get("name", "all")] = float(group["lr"])
    return lrs


def build_scheduler(
    optimizer: torch.optim.Optimizer,
    warmup_steps: int,
    max_steps: int,
    min_lr_ratio: float = 0.1,
) -> torch.optim.lr_scheduler.LambdaLR:
    """Linear warmup followed by cosine decay to ``min_lr_ratio * base_lr``."""

    def lr_lambda(step: int) -> float:
        if warmup_steps > 0 and step < warmup_steps:
            return float(step + 1) / float(max(1, warmup_steps))
        if max_steps <= warmup_steps:
            return 1.0
        progress = (step - warmup_steps) / max(1, max_steps - warmup_steps)
        progress = min(1.0, max(0.0, progress))
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return min_lr_ratio + (1.0 - min_lr_ratio) * cosine

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda)


# --------------------------------------------------------------------------- #
# Training helpers
# --------------------------------------------------------------------------- #


def move_batch(batch: dict[str, Any], device: torch.device) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in batch.items():
        out[k] = v.to(device, non_blocking=True) if isinstance(v, torch.Tensor) else v
    return out


def trainable_params(model: EHRLeWM) -> list[torch.nn.Parameter]:
    return [p for p in model.parameters() if p.requires_grad]


def trainable_state_dict(model: EHRLeWM) -> dict[str, torch.Tensor]:
    """Snapshot of every parameter that has ``requires_grad=True``.

    For our setup that's LoRA adapters, the encoder projection head, and the
    full predictor. The frozen Qwen base weights are omitted; reload them from
    the Hugging Face cache at restore time.

    We also persist non-encoder buffers (e.g. the BatchNorm running stats inside
    the LeWM projection heads). These are not ``Parameter``s but are required for
    correct eval-mode inference; encoder buffers are skipped because the frozen
    Qwen base is rebuilt from the HF cache at restore time.
    """
    snapshot = {
        name: param.detach().cpu().clone()
        for name, param in model.named_parameters()
        if param.requires_grad
    }
    for name, buf in model.named_buffers():
        if name.startswith("text_encoder."):
            continue
        snapshot[name] = buf.detach().cpu().clone()
    return snapshot


def save_checkpoint(
    path: Path,
    *,
    model: EHRLeWM,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LambdaLR,
    step: int,
    micro_step: int,
    cfg: dict[str, Any],
    extra: dict[str, Any] | None = None,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    state = {
        "step": step,
        "micro_step": micro_step,
        "model_trainable": trainable_state_dict(model),
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict(),
        "config": cfg,
        "extra": extra or {},
        "format_version": 1,
    }
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    torch.save(state, tmp_path)
    tmp_path.replace(path)
    size_mb = path.stat().st_size / (1024 * 1024)
    LOG.info(
        "checkpoint saved -> %s (step=%d, %.1f MB, %.1fs)",
        path, step, size_mb, time.time() - t0,
    )


def trainable_checkpoint_payload(model: EHRLeWM, ckpt: dict[str, Any]) -> dict[str, torch.Tensor]:
    """Return trainable checkpoint tensors from slim or legacy full checkpoints."""
    if "model_trainable" in ckpt:
        return ckpt["model_trainable"]
    if "model" not in ckpt:
        raise KeyError("checkpoint has neither 'model_trainable' nor legacy 'model' weights")

    trainable_names = {name for name, param in model.named_parameters() if param.requires_grad}
    LOG.warning(
        "checkpoint uses legacy full-model format; loading only %d trainable tensors",
        len(trainable_names),
    )
    return {name: tensor for name, tensor in ckpt["model"].items() if name in trainable_names}


def load_trainable_state(model: EHRLeWM, state: dict[str, torch.Tensor]) -> tuple[int, int, int]:
    """Load trainable tensors into ``model``. Returns (loaded, skipped, missing)."""
    own = dict(model.named_parameters())
    own.update(dict(model.named_buffers()))
    loaded = 0
    skipped = 0
    for name, tensor in state.items():
        if name not in own:
            LOG.warning("checkpoint param not present in model: %s", name)
            skipped += 1
            continue
        target = own[name]
        with torch.no_grad():
            target.copy_(tensor.to(device=target.device, dtype=target.dtype))
        loaded += 1
    missing_names = [
        name
        for name, param in own.items()
        if param.requires_grad and name not in state
    ]
    if missing_names:
        LOG.warning(
            "checkpoint is missing %d current trainable params; examples=%s",
            len(missing_names),
            missing_names[:10],
        )
    return loaded, skipped, len(missing_names)


@torch.no_grad()
def run_validation(model: EHRLeWM, loader: DataLoader, device: torch.device, max_batches: int | None) -> dict[str, float]:
    model.eval()
    total = 0
    sum_loss = 0.0
    sum_pred = 0.0
    sum_sigreg = 0.0
    sum_var = 0.0
    for index, batch in enumerate(loader):
        if max_batches is not None and index >= max_batches:
            break
        batch = move_batch(batch, device)
        out = model(batch)
        loss = out["loss"].item()
        if not math.isfinite(loss):
            LOG.warning("non-finite val loss at batch %d; skipping", index)
            continue
        sum_loss += loss
        sum_pred += out["pred_loss"].item()
        sum_sigreg += out["sigreg_loss"].item()
        if "var_loss" in out:
            sum_var += out["var_loss"].item()
        total += 1
    model.train()
    if total == 0:
        return {
            "val_loss": float("nan"), "val_pred": float("nan"),
            "val_sigreg": float("nan"), "val_var": float("nan"), "val_batches": 0,
        }
    return {
        "val_loss": sum_loss / total,
        "val_pred": sum_pred / total,
        "val_sigreg": sum_sigreg / total,
        "val_var": sum_var / total,
        "val_batches": float(total),
    }


# --------------------------------------------------------------------------- #
# Weights & Biases
# --------------------------------------------------------------------------- #


class _WandbNoop:
    """Fallback that swallows logging calls when wandb is disabled or missing."""

    enabled: bool = False

    def log(self, *_args: Any, **_kwargs: Any) -> None:
        return None

    def finish(self) -> None:
        return None


def init_wandb(args: argparse.Namespace, cfg: dict[str, Any]) -> Any:
    """Initialise wandb if requested; otherwise return a no-op shim."""
    if not args.wandb_log:
        return _WandbNoop()
    try:
        import wandb
    except ImportError as exc:
        raise ImportError(
            "--wandb-log was set but `wandb` is not installed. "
            "`pip install wandb` (and `wandb login`) to enable, or drop the flag."
        ) from exc

    project = (
        args.wandb_project
        or cfg.get("wandb", {}).get("project")
        or "ehrwm"
    )
    tags = None
    if args.wandb_tags:
        tags = [tag.strip() for tag in args.wandb_tags.split(",") if tag.strip()]

    cli_config = {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()}
    wandb_config = {"cfg": cfg, "args": cli_config}

    run = wandb.init(
        project=project,
        name=args.wandb_name,
        config=wandb_config,
        tags=tags,
        dir=str(args.output_dir),
    )
    LOG.info(
        "wandb run started: project=%s name=%s id=%s url=%s",
        run.project, run.name, run.id, getattr(run, "url", "<n/a>"),
    )
    wandb.enabled = True  # type: ignore[attr-defined]
    return wandb


def cuda_memory_stats(device: torch.device) -> dict[str, float]:
    if device.type != "cuda":
        return {}
    return {
        "cuda/alloc_GB": torch.cuda.memory_allocated(device) / (1024 ** 3),
        "cuda/reserved_GB": torch.cuda.memory_reserved(device) / (1024 ** 3),
        "cuda/max_allocated_GB": torch.cuda.max_memory_allocated(device) / (1024 ** 3),
        "cuda/max_reserved_GB": torch.cuda.max_memory_reserved(device) / (1024 ** 3),
    }


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--token-cache-dir", type=Path, default=None)
    parser.add_argument("--preload-token-buckets", action="store_true",
                         help="Strongly recommended for any non-trivial run.")
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--no-val", action="store_true")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--seed", type=int, default=17)

    # Overrides for the most-tweaked knobs:
    parser.add_argument("--epochs", type=float, default=None,
                        help="Train for this many data-loader passes. Ignored when --max-steps is set.")
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument("--stop-step", type=int, default=None,
                        help="End training at this optimizer step; the LR schedule still follows "
                             "--epochs / --max-steps.")
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--grad-accum-steps", type=int, default=None)
    parser.add_argument("--learning-rate", type=float, default=None)
    parser.add_argument("--encoder-lr", type=float, default=None,
                        help="Differential LR for the encoder (LoRA) param group. "
                             "Defaults to --learning-rate when unset.")
    parser.add_argument("--predictor-lr", type=float, default=None,
                        help="Differential LR for the predictor param group. "
                             "Defaults to --learning-rate when unset.")
    parser.add_argument("--weight-decay", type=float, default=None)
    parser.add_argument("--warmup-steps", type=int, default=None)
    parser.add_argument("--gradient-clip-norm", type=float, default=None)
    parser.add_argument("--history-size", type=int, default=None)
    parser.add_argument("--max-windows", type=int, default=None,
                         help="Override training-dataset max_windows; useful for small dry runs.")
    parser.add_argument("--val-windows", type=int, default=None,
                         help="Cap on the val dataset size.")

    # Loop cadence:
    parser.add_argument("--log-steps", type=int, default=10)
    parser.add_argument("--eval-steps", type=int, default=500)
    parser.add_argument("--save-steps", type=int, default=1000)
    parser.add_argument("--val-max-batches", type=int, default=50,
                         help="Cap the number of batches per validation pass.")

    parser.add_argument("--dry-run", action="store_true",
                         help="Build dataset + model + optimizer, then exit (no training).")
    parser.add_argument("--resume", type=Path, default=None,
                         help="Resume from a checkpoint (e.g. .../last.pt). Loads trainable weights, optimizer, and scheduler state.")

    # Weights & Biases (optional):
    parser.add_argument("--wandb-log", action="store_true",
                         help="Stream train/val metrics to Weights & Biases. Requires `pip install wandb`.")
    parser.add_argument("--wandb-project", default=None,
                         help="Override the wandb project (default: cfg['wandb']['project'] or 'ehrwm').")
    parser.add_argument("--wandb-name", default=None,
                         help="Optional explicit wandb run name (default: wandb auto-generated).")
    parser.add_argument("--wandb-tags", default=None,
                         help="Comma-separated wandb tags (e.g. 'debug,t12,first-run').")
    return parser.parse_args()


# --------------------------------------------------------------------------- #
# Main loop
# --------------------------------------------------------------------------- #


def main() -> int:
    configure_logging()
    args = parse_args()

    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    LOG.info("device=%s torch=%s cuda=%s", device, torch.__version__, torch.cuda.is_available())

    cfg = load_config(args.config)
    cfg = merge_cli_overrides(cfg, args)
    LOG.info("effective train cfg=%s", json.dumps(cfg.get("train", {}), sort_keys=True))

    loaders = build_loaders(cfg, args)
    model = build_model(cfg, device)
    with torch.random.fork_rng(devices=range(torch.cuda.device_count())):
        torch.manual_seed(17)
        model.load_state_dict(build_model(cfg, device).state_dict())
    params = trainable_params(model)
    LOG.info(
        "model trainable: %d tensors / %s elems / dtypes=%s",
        len(params),
        f"{sum(p.numel() for p in params):,}",
        sorted({str(p.dtype) for p in params}),
    )

    train_cfg = cfg["train"]
    grad_accum = int(train_cfg.get("grad_accum_steps", 1))
    max_steps = resolve_training_budget(train_cfg, args, loaders.train_loader, grad_accum)
    warmup = resolve_warmup_steps(train_cfg, max_steps)
    min_lr_ratio = float(train_cfg.get("min_lr_ratio", 0.1))
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "config.resolved.yaml").write_text(yaml.safe_dump(cfg, sort_keys=True))
    lr = float(train_cfg.get("learning_rate", 2e-4))
    weight_decay = float(train_cfg.get("weight_decay", 1e-3))
    grad_clip = float(train_cfg.get("gradient_clip_norm", 1.0))
    # Optional differential LR (LeWM-faithful single optimizer, slow encoder +
    # fast predictor). Fall back to the shared lr when unset.
    encoder_lr = train_cfg.get("encoder_learning_rate")
    predictor_lr = train_cfg.get("predictor_learning_rate")
    encoder_lr = float(encoder_lr) if encoder_lr is not None else None
    predictor_lr = float(predictor_lr) if predictor_lr is not None else None

    optimizer = build_optimizer(
        model,
        lr=lr,
        weight_decay=weight_decay,
        encoder_lr=encoder_lr,
        predictor_lr=predictor_lr,
    )
    scheduler = build_scheduler(
        optimizer,
        warmup_steps=warmup,
        max_steps=max_steps,
        min_lr_ratio=min_lr_ratio,
    )
    LOG.info(
        "optimizer=AdamW lr=%s wd=%.2e | scheduler=warmup(%d)+cosine(min_ratio=%.3g) | max_steps=%d epochs=%.3f source=%s grad_accum=%d clip=%.2f",
        {k: f"{v:.2e}" for k, v in current_lrs(optimizer).items()},
        weight_decay,
        warmup,
        min_lr_ratio,
        max_steps,
        float(train_cfg["resolved_epochs"]),
        train_cfg["budget_source"],
        grad_accum,
        grad_clip,
    )

    # Best/last bookkeeping
    best_val_loss = math.inf
    resume_step = 0
    resume_micro = 0
    last_path = args.output_dir / "last.pt"
    best_path = args.output_dir / "best.pt"

    if args.resume is not None:
        LOG.info("resuming from %s", args.resume)
        ckpt = torch.load(args.resume, map_location="cpu", weights_only=False)
        loaded, skipped, missing = load_trainable_state(model, trainable_checkpoint_payload(model, ckpt))
        optimizer.load_state_dict(ckpt["optimizer"])
        scheduler.load_state_dict(ckpt["scheduler"])
        resume_step = int(ckpt.get("step", 0))
        resume_micro = int(ckpt.get("micro_step", 0))
        extra = ckpt.get("extra", {})
        best_val_loss = float(extra.get("best_val_loss", extra.get("val_loss", math.inf)))
        LOG.info(
            "resume OK: step=%d micro_step=%d best_val=%.4f loaded=%d skipped=%d missing=%d",
            resume_step, resume_micro,
            best_val_loss if math.isfinite(best_val_loss) else float("nan"),
            loaded, skipped, missing,
        )

    if args.dry_run:
        LOG.info("dry-run requested; exiting before training")
        return 0

    wandb_run = init_wandb(args, cfg)
    if getattr(wandb_run, "enabled", False):
        wandb_run.log(
            {
                "model/trainable_tensors": len(params),
                "model/trainable_elems": sum(p.numel() for p in params),
                "data/train_rows": len(loaders.train_dataset),
                "data/val_rows": (
                    len(loaders.val_dataset) if loaders.val_dataset is not None else 0
                ),
                **cuda_memory_stats(device),
            },
            step=resume_step,
        )

    # Signal handler -- flush last.pt on SIGTERM/SIGINT
    interrupted = {"flag": False}

    def _on_signal(signum: int, _frame: Any) -> None:
        LOG.warning("received signal %d; will flush last.pt and exit after current micro-step", signum)
        interrupted["flag"] = True

    signal.signal(signal.SIGTERM, _on_signal)
    signal.signal(signal.SIGINT, _on_signal)

    model.train()
    optimizer.zero_grad(set_to_none=True)
    micro_step = resume_micro
    step = resume_step
    last_save_step = step - 1  # avoid an immediate redundant save right after resume
    accum_loss = 0.0
    accum_pred = 0.0
    accum_sigreg = 0.0
    accum_var = 0.0
    last_step_t = time.time()

    stop_step = max_steps if args.stop_step is None else min(max_steps, args.stop_step)

    LOG.info("=" * 70)
    LOG.info("training begins (stop at step %d of %d)", stop_step, max_steps)
    LOG.info("=" * 70)
    while step < stop_step and not interrupted["flag"]:
        for batch in loaders.train_loader:
            if step >= stop_step or interrupted["flag"]:
                break
            batch = move_batch(batch, device)
            out = model(batch)
            loss = out["loss"] / grad_accum
            if not torch.isfinite(loss):
                LOG.error("non-finite loss at micro_step=%d step=%d; aborting", micro_step, step)
                save_checkpoint(
                    last_path, model=model, optimizer=optimizer, scheduler=scheduler,
                    step=step, micro_step=micro_step, cfg=cfg,
                    extra={"reason": "non_finite_loss"},
                )
                return 10
            loss.backward()
            accum_loss += loss.item() * grad_accum
            accum_pred += out["pred_loss"].item()
            accum_sigreg += out["sigreg_loss"].item()
            if "var_loss" in out:
                accum_var += out["var_loss"].item()
            micro_step += 1

            if micro_step % grad_accum != 0:
                continue

            grad_norm = torch.nn.utils.clip_grad_norm_(params, max_norm=grad_clip).item()
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad(set_to_none=True)
            step += 1

            if step % args.log_steps == 0:
                now = time.time()
                step_time = (now - last_step_t) / args.log_steps
                last_step_t = now
                avg_loss = accum_loss / grad_accum
                avg_pred = accum_pred / grad_accum
                avg_sigreg = accum_sigreg / grad_accum
                avg_var = accum_var / grad_accum
                lrs = current_lrs(optimizer)
                lr_enc = lrs.get("encoder", lrs.get("all", 0.0))
                lr_pred = lrs.get("predictor", lr_enc)
                LOG.info(
                    "step %5d/%d loss=%.4f pred=%.4f sigreg=%.4f var=%.4f grad_norm=%.3f "
                    "lr_enc=%.2e lr_pred=%.2e step_time=%.2fs",
                    step, max_steps, avg_loss, avg_pred, avg_sigreg, avg_var, grad_norm,
                    lr_enc, lr_pred, step_time,
                )
                if getattr(wandb_run, "enabled", False):
                    wandb_run.log(
                        {
                            "train/loss": avg_loss,
                            "train/pred_loss": avg_pred,
                            "train/sigreg_loss": avg_sigreg,
                            "train/var_loss": avg_var,
                            "train/grad_norm": grad_norm,
                            "train/lr": lr_pred,
                            "train/lr_encoder": lr_enc,
                            "train/lr_predictor": lr_pred,
                            "train/step_time_s": step_time,
                            "train/micro_step": micro_step,
                        },
                        step=step,
                    )
            accum_loss = 0.0
            accum_pred = 0.0
            accum_sigreg = 0.0
            accum_var = 0.0

            if (
                loaders.val_loader is not None
                and args.eval_steps > 0
                and step % args.eval_steps == 0
            ):
                LOG.info("running validation (max_batches=%d) ...", args.val_max_batches)
                val_t0 = time.time()
                val = run_validation(model, loaders.val_loader, device, args.val_max_batches)
                val_dt = time.time() - val_t0
                LOG.info(
                    "step %5d  VAL  loss=%.4f pred=%.4f sigreg=%.4f var=%.4f n_batches=%d (%.1fs)",
                    step,
                    val["val_loss"], val["val_pred"], val["val_sigreg"], val["val_var"],
                    int(val["val_batches"]), val_dt,
                )
                if math.isfinite(val["val_loss"]) and val["val_loss"] < best_val_loss:
                    best_val_loss = val["val_loss"]
                    save_checkpoint(
                        best_path, model=model, optimizer=optimizer, scheduler=scheduler,
                        step=step, micro_step=micro_step, cfg=cfg,
                        extra={"val_loss": best_val_loss, "best_val_loss": best_val_loss},
                    )
                if getattr(wandb_run, "enabled", False):
                    wandb_run.log(
                        {
                            "val/loss": val["val_loss"],
                            "val/pred_loss": val["val_pred"],
                            "val/sigreg_loss": val["val_sigreg"],
                            "val/var_loss": val["val_var"],
                            "val/batches": int(val["val_batches"]),
                            "val/best_loss": best_val_loss,
                            "val/eval_time_s": val_dt,
                            **cuda_memory_stats(device),
                        },
                        step=step,
                    )

            if step % args.save_steps == 0:
                save_checkpoint(
                    last_path, model=model, optimizer=optimizer, scheduler=scheduler,
                    step=step, micro_step=micro_step, cfg=cfg,
                    extra={"best_val_loss": best_val_loss},
                )
                last_save_step = step

    if (
        loaders.val_loader is not None
        and args.eval_steps > 0
        and step > 0
        and step % args.eval_steps != 0
        and not interrupted["flag"]
    ):
        LOG.info("running final validation (max_batches=%d) ...", args.val_max_batches)
        val_t0 = time.time()
        val = run_validation(model, loaders.val_loader, device, args.val_max_batches)
        val_dt = time.time() - val_t0
        LOG.info(
            "step %5d  FINAL VAL  loss=%.4f pred=%.4f sigreg=%.4f var=%.4f n_batches=%d (%.1fs)",
            step,
            val["val_loss"], val["val_pred"], val["val_sigreg"], val["val_var"],
            int(val["val_batches"]), val_dt,
        )
        if math.isfinite(val["val_loss"]) and val["val_loss"] < best_val_loss:
            best_val_loss = val["val_loss"]
            save_checkpoint(
                best_path, model=model, optimizer=optimizer, scheduler=scheduler,
                step=step, micro_step=micro_step, cfg=cfg,
                extra={"val_loss": best_val_loss, "best_val_loss": best_val_loss},
            )
        if getattr(wandb_run, "enabled", False):
            wandb_run.log(
                {
                    "val/loss": val["val_loss"],
                    "val/pred_loss": val["val_pred"],
                    "val/sigreg_loss": val["val_sigreg"],
                    "val/var_loss": val["val_var"],
                    "val/batches": int(val["val_batches"]),
                    "val/best_loss": best_val_loss,
                    "val/eval_time_s": val_dt,
                    **cuda_memory_stats(device),
                },
                step=step,
            )

    LOG.info("=" * 70)
    LOG.info("training finished at step=%d (interrupted=%s)", step, interrupted["flag"])
    if step != last_save_step:
        save_checkpoint(
            last_path, model=model, optimizer=optimizer, scheduler=scheduler,
            step=step, micro_step=micro_step, cfg=cfg,
            extra={"best_val_loss": best_val_loss, "interrupted": interrupted["flag"]},
        )
    else:
        LOG.info("last.pt already current at step=%d; skipping redundant save", step)
    LOG.info("best val_loss seen: %.4f", best_val_loss if math.isfinite(best_val_loss) else float("nan"))

    if getattr(wandb_run, "enabled", False):
        wandb_run.log(
            {
                "train/final_step": step,
                "train/interrupted": int(interrupted["flag"]),
                "val/best_loss": best_val_loss,
                **cuda_memory_stats(device),
            },
            step=step,
        )
        wandb_run.finish()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
