"""Train the structured-EHR MVP world model.

This is an additive trainer for the ``structured/`` data layer.  It does not
touch the text-Qwen v7/v9 training path.
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import math
import signal
import sys
import time
from pathlib import Path
from typing import Any

import torch
import yaml
from torch.utils.data import DataLoader

from ehrwm.data.structured_dataset import (
    StructuredTrajectoryDataset,
    collate_structured,
    resolve_paths,
)
from ehrwm.models.heads import ProjectionHead
from ehrwm.models.predictor import (
    ActionConditionedCausalPredictor,
    AdaLNActionConditionedPredictor,
    AdaLNPredictorConfig,
    PredictorConfig,
)
from ehrwm.models.sigreg import SIGReg
from ehrwm.models.structured_ehr import (
    FlatStructuredMLPEncoder,
    STraTSEncoder,
    StructuredDemographicsEncoder,
    StructuredEHRLeWM,
    StructuredEncoderConfig,
    StructuredFeatureEncoder,
    StructuredLeWMLossConfig,
)

LOG = logging.getLogger("ehrwm.training.train_structured_lewm")


def configure_logging() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(name)-32s %(levelname)-8s %(message)s",
        stream=sys.stdout,
    )


def load_config(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        return yaml.safe_load(handle) or {}


def merge_cli_overrides(cfg: dict[str, Any], args: argparse.Namespace) -> dict[str, Any]:
    train = cfg.setdefault("train", {})
    data = cfg.setdefault("data", {})
    if args.epochs is not None:
        train["epochs"] = args.epochs
        if args.max_steps is None:
            train.pop("max_steps", None)
    for attr, key in [
        ("max_steps", "max_steps"),
        ("batch_size", "batch_size"),
        ("grad_accum_steps", "grad_accum_steps"),
        ("learning_rate", "learning_rate"),
        ("encoder_lr", "encoder_learning_rate"),
        ("predictor_lr", "predictor_learning_rate"),
        ("weight_decay", "weight_decay"),
        ("warmup_steps", "warmup_steps"),
        ("gradient_clip_norm", "gradient_clip_norm"),
    ]:
        value = getattr(args, attr)
        if value is not None:
            train[key] = value
    if args.history_size is not None:
        data["history_size"] = args.history_size
    if args.rollout_steps is not None:
        data["rollout_steps"] = args.rollout_steps
        cfg.setdefault("loss", {})["rollout_steps"] = args.rollout_steps
    if args.max_windows is not None:
        data["max_windows"] = args.max_windows
    if args.val_windows is not None:
        data["val_windows"] = args.val_windows
    if args.processed_root is not None:
        data["processed_root"] = str(args.processed_root)
        if args.structured_dir is None:
            data.pop("structured_dir", None)
    if args.structured_dir is not None:
        data["structured_dir"] = str(args.structured_dir)
    return cfg


def move_batch(batch: dict[str, Any], device: torch.device) -> dict[str, Any]:
    return {
        key: value.to(device, non_blocking=True) if isinstance(value, torch.Tensor) else value
        for key, value in batch.items()
    }


def build_loaders(cfg: dict[str, Any], args: argparse.Namespace) -> tuple[DataLoader, DataLoader | None, StructuredTrajectoryDataset, StructuredTrajectoryDataset | None]:
    data_cfg = cfg.get("data", {})
    paths = resolve_paths(
        Path(data_cfg.get("processed_root", "output/mimiciv_2_2_clinjepa_w_units")),
        Path(data_cfg["structured_dir"]) if data_cfg.get("structured_dir") else None,
    )
    history_size = int(data_cfg.get("history_size", 12))
    loss_rollout_steps = int(cfg.get("loss", {}).get("rollout_steps", 0))
    rollout_steps = int(data_cfg.get("rollout_steps", max(1, loss_rollout_steps)))
    if loss_rollout_steps > 0 and loss_rollout_steps != rollout_steps:
        raise ValueError(
            "data.rollout_steps must match loss.rollout_steps when rollout loss is enabled; got "
            f"data.rollout_steps={rollout_steps} loss.rollout_steps={loss_rollout_steps}"
        )
    max_windows = data_cfg.get("max_windows")
    val_windows = data_cfg.get("val_windows")
    train_dataset = StructuredTrajectoryDataset(
        paths,
        split="train",
        history_size=history_size,
        rollout_steps=rollout_steps,
        max_windows=int(max_windows) if max_windows is not None else None,
        seed=args.seed,
    )
    LOG.info(
        "train rows=%d state_features=%d action_features=%d history_size=%d rollout_steps=%d",
        len(train_dataset),
        train_dataset.n_state_features,
        train_dataset.n_action_features,
        history_size,
        rollout_steps,
    )
    val_dataset = None
    if not args.no_val:
        val_dataset = StructuredTrajectoryDataset(
            paths,
            split="val",
            history_size=history_size,
            rollout_steps=rollout_steps,
            max_windows=int(val_windows) if val_windows is not None else None,
            seed=args.seed,
        )
        LOG.info("val rows=%d", len(val_dataset))

    batch_size = int(cfg.get("train", {}).get("batch_size", 16))
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        collate_fn=collate_structured,
        num_workers=args.num_workers,
        persistent_workers=args.num_workers > 0,
        pin_memory=torch.cuda.is_available(),
    )
    val_loader = None
    if val_dataset is not None:
        val_loader = DataLoader(
            val_dataset,
            batch_size=batch_size,
            shuffle=False,
            collate_fn=collate_structured,
            num_workers=args.num_workers,
            persistent_workers=args.num_workers > 0,
            pin_memory=torch.cuda.is_available(),
        )
    return train_loader, val_loader, train_dataset, val_dataset


def resolve_training_budget(
    train_cfg: dict[str, Any],
    args: argparse.Namespace,
    train_loader: DataLoader,
    grad_accum: int,
) -> int:
    """Resolve the optimizer-step budget from max_steps or epochs.

    CLI ``--max-steps`` is the strongest override. Otherwise CLI/config
    ``epochs`` is preferred, then legacy config ``max_steps``. If neither is
    present, the trainer defaults to 10 epochs.
    """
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


def metadata_count(dataset: StructuredTrajectoryDataset, field: str) -> int:
    return max(int(row[field]) for row in dataset.feature_metadata) + 1


def make_feature_encoder(
    dataset: StructuredTrajectoryDataset,
    event_kind: str,
    cfg: dict[str, Any],
) -> torch.nn.Module:
    meta = dataset.state_meta if event_kind == "state" else dataset.action_meta
    enc_section = cfg.get("structured_encoder", {})
    enc_cfg = StructuredEncoderConfig(
        latent_dim=int(cfg.get("model", {}).get("latent_dim", 512)),
        metadata_dim=int(enc_section.get("metadata_dim", 512)),
        max_category_value_id=int(enc_section.get("max_category_value_id", 2048)),
        delta_cap_hours=float(enc_section.get("delta_cap_hours", 72.0)),
        count_cap=float(enc_section.get("count_cap", 32.0)),
        dropout=float(enc_section.get("dropout", 0.1)),
        global_pooling=str(enc_section.get("global_pooling", "hierarchy")).lower(),
        concept_pooling=str(enc_section.get("concept_pooling", "mean")).lower(),
        category_pooling=str(enc_section.get("category_pooling", "mean")).lower(),
        include_feature_embedding=bool(enc_section.get("include_feature_embedding", True)),
        include_concept_embedding=bool(enc_section.get("include_concept_embedding", True)),
        include_category_embedding=bool(enc_section.get("include_category_embedding", True)),
        include_type_embedding=bool(enc_section.get("include_type_embedding", True)),
        include_role_embedding=bool(enc_section.get("include_role_embedding", True)),
        include_unit_embedding=bool(enc_section.get("include_unit_embedding", True)),
        include_observed_embedding=bool(enc_section.get("include_observed_embedding", True)),
        include_category_value_embedding=bool(enc_section.get("include_category_value_embedding", True)),
        include_delta_feature=bool(enc_section.get("include_delta_feature", True)),
        include_count_feature=bool(enc_section.get("include_count_feature", True)),
        flat_category_value_dim=int(enc_section.get("flat_category_value_dim", 8)),
        flat_hidden_dim=int(enc_section.get("flat_hidden_dim", 2048)),
        flat_depth=int(enc_section.get("flat_depth", 2)),
        flat_layer_norm=bool(enc_section.get("flat_layer_norm", True)),
        strats_depth=int(enc_section.get("strats_depth", 2)),
        strats_num_heads=int(enc_section.get("strats_num_heads", 8)),
        strats_mlp_ratio=int(enc_section.get("strats_mlp_ratio", 4)),
    )
    encoder_type = str(enc_section.get("type", "hierarchical")).lower()
    if encoder_type in {"flat_mlp", "mlp", "tabular_mlp"}:
        return FlatStructuredMLPEncoder(
            num_features=dataset.n_state_features if event_kind == "state" else dataset.n_action_features,
            config=enc_cfg,
        )
    if encoder_type in {"strats", "strats_transformer", "set_transformer"}:
        return STraTSEncoder(
            feature_ids=meta["feature_id"],
            num_total_features=dataset.n_features,
            config=enc_cfg,
        )
    if encoder_type not in {"hierarchical", "hisar", "token_hierarchy"}:
        raise ValueError(
            f"unknown structured_encoder.type={encoder_type!r}; "
            "expected hierarchical, flat_mlp, or strats"
        )
    return StructuredFeatureEncoder(
        feature_ids=meta["feature_id"],
        concept_ids=meta["concept_id"],
        category_ids=meta["category_id"],
        type_ids=meta["type_id"],
        role_ids=meta["role_id"],
        unit_ids=meta["unit_id"],
        num_total_features=dataset.n_features,
        num_concepts=metadata_count(dataset, "concept_id"),
        num_categories=metadata_count(dataset, "category_id"),
        num_types=metadata_count(dataset, "type_id"),
        num_roles=metadata_count(dataset, "role_id"),
        num_units=metadata_count(dataset, "unit_id"),
        config=enc_cfg,
    )


def build_model(cfg: dict[str, Any], dataset: StructuredTrajectoryDataset, device: torch.device) -> StructuredEHRLeWM:
    latent_dim = int(cfg.get("model", {}).get("latent_dim", 512))
    state_encoder = make_feature_encoder(dataset, "state", cfg)
    action_encoder = make_feature_encoder(dataset, "action", cfg)
    demo_encoder = StructuredDemographicsEncoder(
        latent_dim=latent_dim,
        hidden_dim=int(cfg.get("structured_encoder", {}).get("demo_hidden_dim", 256)),
    )

    pred_cfg = cfg.get("predictor", {})
    pred_type = str(pred_cfg.get("type", "adaln")).lower()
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
        LOG.info("predictor=adaln max_seq_len=%d", predictor.config.max_seq_len)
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
        LOG.info("predictor=additive max_seq_len=%d", predictor.config.max_seq_len)
    else:
        raise ValueError(f"unknown predictor.type={pred_type!r}; expected 'adaln' or 'additive'")

    loss_cfg = cfg.get("loss", {})
    projector = None
    pred_proj = None
    proj_cfg = cfg.get("projector", {})
    if bool(proj_cfg.get("enabled", True)):
        proj_hidden = int(proj_cfg.get("hidden_dim", 2 * latent_dim))
        pred_hidden = int(proj_cfg.get("pred_hidden_dim", proj_hidden))
        projector = ProjectionHead(latent_dim, proj_hidden, latent_dim)
        pred_proj = ProjectionHead(latent_dim, pred_hidden, latent_dim)

    model = StructuredEHRLeWM(
        state_encoder=state_encoder,
        action_encoder=action_encoder,
        demo_encoder=demo_encoder,
        predictor=predictor,
        sigreg=SIGReg(
            knots=int(loss_cfg.get("sigreg_knots", 17)),
            num_proj=int(loss_cfg.get("sigreg_num_proj", 1024)),
        ),
        loss_config=StructuredLeWMLossConfig(
            prediction_loss=str(loss_cfg.get("prediction_loss", "mse")),
            sigreg_weight=float(loss_cfg.get("sigreg_weight", 0.09)),
            var_weight=float(loss_cfg.get("var_weight", 0.0)),
            var_target_std=float(loss_cfg.get("var_target_std", 1.0)),
            rollout_steps=int(loss_cfg.get("rollout_steps", 0)),
            rollout_weight=float(loss_cfg.get("rollout_weight", 0.0)),
            rollout_rho=float(loss_cfg.get("rollout_rho", 0.5)),
            rollout_target_detach=bool(loss_cfg.get("rollout_target_detach", True)),
        ),
        projector=projector,
        pred_proj=pred_proj,
        action_conditioning=str(pred_cfg.get("action_conditioning", "observed")),
    )
    return model.to(device)


def build_optimizer(
    model: StructuredEHRLeWM,
    *,
    lr: float,
    weight_decay: float,
    encoder_lr: float | None,
    predictor_lr: float | None,
) -> torch.optim.Optimizer:
    no_decay_keywords = ("bias", "layernorm", "layer_norm", "norm.weight")
    enc_lr = encoder_lr if encoder_lr is not None else lr
    pred_lr = predictor_lr if predictor_lr is not None else lr
    groups: dict[tuple[str, bool], list[torch.nn.Parameter]] = {
        ("encoder", True): [],
        ("encoder", False): [],
        ("predictor", True): [],
        ("predictor", False): [],
    }
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        which = "encoder" if name.startswith(("state_encoder", "action_encoder", "demo_encoder", "projector")) else "predictor"
        decay = not any(keyword in name.lower() for keyword in no_decay_keywords)
        groups[(which, decay)].append(param)
    param_groups = []
    for (which, decay), params in groups.items():
        if not params:
            continue
        param_groups.append(
            {
                "params": params,
                "name": which,
                "lr": enc_lr if which == "encoder" else pred_lr,
                "weight_decay": weight_decay if decay else 0.0,
            }
        )
    return torch.optim.AdamW(param_groups, lr=lr, betas=(0.9, 0.95), eps=1e-8)


def current_lrs(optimizer: torch.optim.Optimizer) -> dict[str, float]:
    return {group.get("name", "all"): float(group["lr"]) for group in optimizer.param_groups}


METRIC_FIELDS = [
    "event",
    "step",
    "micro_step",
    "epoch",
    "loss",
    "pred_loss",
    "rollout_loss",
    "sigreg_loss",
    "var_loss",
    "grad_norm",
    "lr_encoder",
    "lr_predictor",
    "step_time_s",
    "val_loss",
    "val_pred_loss",
    "val_rollout_loss",
    "val_sigreg_loss",
    "val_var_loss",
    "val_batches",
    "val_z_std",
    "val_effective_rank",
    "val_dead_dim_count",
    "val_r2_vs_batch_mean",
    "val_mse_model",
    "val_mse_batch_mean",
    "val_mse_identity",
    "val_norm_ratio_pred_over_target",
]


class CsvMetricLogger:
    def __init__(self, path: Path) -> None:
        self.path = path
        path.parent.mkdir(parents=True, exist_ok=True)
        self._handle = path.open("w", newline="", encoding="utf-8")
        self._writer = csv.DictWriter(self._handle, fieldnames=METRIC_FIELDS, extrasaction="ignore")
        self._writer.writeheader()

    def log(self, row: dict[str, Any]) -> None:
        clean = {}
        for key in METRIC_FIELDS:
            value = row.get(key, "")
            if isinstance(value, float) and (math.isnan(value) or math.isinf(value)):
                value = ""
            clean[key] = value
        self._writer.writerow(clean)
        self._handle.flush()

    def close(self) -> None:
        self._handle.close()


def init_wandb(args: argparse.Namespace, cfg: dict[str, Any]) -> Any | None:
    if not args.wandb_log:
        return None
    try:
        import wandb  # type: ignore
    except ImportError as exc:
        raise RuntimeError(
            "wandb is not installed, but --wandb-log was requested. "
            "Install wandb or rerun without --wandb-log."
        ) from exc
    raw_tags = args.wandb_tags or []
    if isinstance(raw_tags, str):
        raw_tags = [raw_tags]
    tags = [
        tag
        for item in raw_tags
        for tag in str(item).replace(",", " ").split()
        if tag
    ]
    run = wandb.init(
        project=args.wandb_project,
        name=args.wandb_name,
        tags=tags,
        config=cfg,
    )
    wandb.define_metric("step")
    wandb.define_metric("train/*", step_metric="step")
    wandb.define_metric("val/*", step_metric="step")
    return run


def wandb_log(run: Any | None, payload: dict[str, Any], step: int) -> None:
    if run is None:
        return
    run.log({"step": step, **payload}, step=step)


def build_scheduler(
    optimizer: torch.optim.Optimizer,
    warmup_steps: int,
    max_steps: int,
    min_lr_ratio: float = 0.1,
) -> torch.optim.lr_scheduler.LambdaLR:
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


def save_checkpoint(
    path: Path,
    *,
    model: StructuredEHRLeWM,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LambdaLR,
    step: int,
    micro_step: int,
    cfg: dict[str, Any],
    extra: dict[str, Any] | None = None,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(
        {
            "step": step,
            "micro_step": micro_step,
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "config": cfg,
            "extra": extra or {},
            "format_version": 1,
        },
        tmp,
    )
    tmp.replace(path)
    LOG.info("checkpoint saved -> %s (step=%d, %.1f MB)", path, step, path.stat().st_size / (1024 * 1024))


def _nan_validation_metrics() -> dict[str, float]:
    return {
        "val_z_std": float("nan"),
        "val_effective_rank": float("nan"),
        "val_dead_dim_count": float("nan"),
        "val_r2_vs_batch_mean": float("nan"),
        "val_mse_model": float("nan"),
        "val_mse_batch_mean": float("nan"),
        "val_mse_identity": float("nan"),
        "val_norm_ratio_pred_over_target": float("nan"),
    }


class LatentValidationAccumulator:
    """Accumulate lightweight latent-dynamics diagnostics during validation."""

    def __init__(self, device: torch.device) -> None:
        self.device = device
        self.count = 0
        self.elem_count = 0
        self.identity_elem_count = 0
        self.target_sum: torch.Tensor | None = None
        self.target_outer: torch.Tensor | None = None
        self.sse_model = torch.tensor(0.0, device=device, dtype=torch.float64)
        self.sse_identity = torch.tensor(0.0, device=device, dtype=torch.float64)
        self.pred_norm_sum = torch.tensor(0.0, device=device, dtype=torch.float64)
        self.target_norm_sum = torch.tensor(0.0, device=device, dtype=torch.float64)

    def update(self, out: dict[str, torch.Tensor]) -> None:
        pred = out.get("pred_emb")
        target = out.get("target_emb")
        current = out.get("state_emb")
        if pred is None or target is None:
            return
        pred_flat = pred.detach().float().reshape(-1, pred.shape[-1]).to(torch.float64)
        target_flat = target.detach().float().reshape(-1, target.shape[-1]).to(torch.float64)
        if pred_flat.numel() == 0:
            return
        if current is not None:
            current_flat = current.detach().float().reshape(-1, current.shape[-1]).to(torch.float64)
            if current_flat.shape != target_flat.shape:
                current_flat = None
        else:
            current_flat = None

        if self.target_sum is None:
            dim = target_flat.shape[-1]
            self.target_sum = torch.zeros(dim, device=self.device, dtype=torch.float64)
            self.target_outer = torch.zeros(dim, dim, device=self.device, dtype=torch.float64)

        self.count += int(target_flat.shape[0])
        self.elem_count += int(target_flat.numel())
        self.target_sum += target_flat.sum(dim=0)
        self.target_outer += target_flat.T @ target_flat
        self.sse_model += torch.sum((pred_flat - target_flat) ** 2)
        if current_flat is not None:
            self.sse_identity += torch.sum((current_flat - target_flat) ** 2)
            self.identity_elem_count += int(target_flat.numel())
        self.pred_norm_sum += pred_flat.norm(dim=-1).sum()
        self.target_norm_sum += target_flat.norm(dim=-1).sum()

    def compute(self) -> dict[str, float]:
        if self.count <= 1 or self.elem_count <= 0 or self.target_sum is None or self.target_outer is None:
            return _nan_validation_metrics()

        mean = self.target_sum / float(self.count)
        centered_ss = torch.trace(self.target_outer) - float(self.count) * torch.sum(mean ** 2)
        mse_batch_mean = centered_ss.clamp_min(0.0) / float(self.elem_count)
        mse_model = self.sse_model / float(self.elem_count)
        mse_identity = (
            self.sse_identity / float(self.identity_elem_count)
            if self.identity_elem_count > 0
            else torch.tensor(float("nan"), device=self.device, dtype=torch.float64)
        )
        if float(mse_batch_mean.item()) > 0.0:
            r2 = 1.0 - float((mse_model / mse_batch_mean).item())
        else:
            r2 = float("nan")

        cov = self.target_outer - float(self.count) * torch.outer(mean, mean)
        cov = cov / float(max(1, self.count - 1))
        diag = torch.diagonal(cov).clamp_min(0.0)
        z_std = torch.sqrt(diag.mean()).item()
        dead_dim_count = float(torch.sum(diag < 1e-6).item())

        eigvals = torch.linalg.eigvalsh(cov).clamp_min(0.0)
        eig_sum = eigvals.sum()
        if float(eig_sum.item()) > 0.0:
            probs = eigvals / eig_sum
            entropy = -(probs[probs > 0] * torch.log(probs[probs > 0])).sum()
            effective_rank = float(torch.exp(entropy).item())
        else:
            effective_rank = 0.0

        target_norm = float(self.target_norm_sum.item())
        norm_ratio = float(self.pred_norm_sum.item()) / target_norm if target_norm > 0.0 else float("nan")
        return {
            "val_z_std": float(z_std),
            "val_effective_rank": effective_rank,
            "val_dead_dim_count": dead_dim_count,
            "val_r2_vs_batch_mean": r2,
            "val_mse_model": float(mse_model.item()),
            "val_mse_batch_mean": float(mse_batch_mean.item()),
            "val_mse_identity": float(mse_identity.item()),
            "val_norm_ratio_pred_over_target": norm_ratio,
        }


@torch.no_grad()
def run_validation(
    model: StructuredEHRLeWM,
    loader: DataLoader,
    device: torch.device,
    max_batches: int | None,
    autocast_enabled: bool,
) -> dict[str, float]:
    model.eval()
    totals = {"loss": 0.0, "pred": 0.0, "rollout": 0.0, "sigreg": 0.0, "var": 0.0}
    latent_metrics = LatentValidationAccumulator(device)
    n = 0
    for index, batch in enumerate(loader):
        if max_batches is not None and index >= max_batches:
            break
        batch = move_batch(batch, device)
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=autocast_enabled):
            out = model(batch)
        loss = out["loss"].item()
        if not math.isfinite(loss):
            continue
        totals["loss"] += loss
        totals["pred"] += out["pred_loss"].item()
        totals["rollout"] += out["rollout_loss"].item()
        totals["sigreg"] += out["sigreg_loss"].item()
        totals["var"] += out["var_loss"].item()
        latent_metrics.update(out)
        n += 1
    model.train()
    if n == 0:
        return {
            "val_loss": float("nan"),
            "val_pred": float("nan"),
            "val_rollout": float("nan"),
            "val_sigreg": float("nan"),
            "val_var": float("nan"),
            "val_batches": 0.0,
            **_nan_validation_metrics(),
        }
    return {
        "val_loss": totals["loss"] / n,
        "val_pred": totals["pred"] / n,
        "val_rollout": totals["rollout"] / n,
        "val_sigreg": totals["sigreg"] / n,
        "val_var": totals["var"] / n,
        "val_batches": float(n),
        **latent_metrics.compute(),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--no-val", action="store_true")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--epochs", type=float, default=None,
                        help="Train for this many data-loader passes. Ignored when --max-steps is set.")
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--grad-accum-steps", type=int, default=None)
    parser.add_argument("--learning-rate", type=float, default=None)
    parser.add_argument("--encoder-lr", type=float, default=None)
    parser.add_argument("--predictor-lr", type=float, default=None)
    parser.add_argument("--weight-decay", type=float, default=None)
    parser.add_argument("--warmup-steps", type=int, default=None)
    parser.add_argument("--gradient-clip-norm", type=float, default=None)
    parser.add_argument("--history-size", type=int, default=None)
    parser.add_argument("--rollout-steps", type=int, default=None)
    parser.add_argument("--processed-root", type=Path, default=None)
    parser.add_argument("--structured-dir", type=Path, default=None)
    parser.add_argument("--max-windows", type=int, default=None)
    parser.add_argument("--val-windows", type=int, default=None)
    parser.add_argument("--log-steps", type=int, default=10)
    parser.add_argument("--eval-steps", type=int, default=500)
    parser.add_argument("--save-steps", type=int, default=200)
    parser.add_argument("--val-max-batches", type=int, default=32)
    parser.add_argument("--metrics-csv", type=Path, default=None,
                        help="Write train/validation metrics to this CSV path. Defaults to output-dir/metrics.csv.")
    parser.add_argument("--wandb-log", action="store_true", help="Log train/validation metrics to Weights & Biases.")
    parser.add_argument("--wandb-project", default="ehrwm")
    parser.add_argument("--wandb-name", default=None)
    parser.add_argument("--wandb-tags", nargs="*", default=[])
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def main() -> int:
    configure_logging()
    args = parse_args()
    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    cfg = merge_cli_overrides(load_config(args.config), args)
    LOG.info("device=%s torch=%s", device, torch.__version__)
    LOG.info("effective train cfg=%s", json.dumps(cfg.get("train", {}), sort_keys=True))

    args.output_dir.mkdir(parents=True, exist_ok=True)
    train_loader, val_loader, train_dataset, _val_dataset = build_loaders(cfg, args)
    model = build_model(cfg, train_dataset, device)
    with torch.random.fork_rng(devices=range(torch.cuda.device_count())):
        torch.manual_seed(17)
        model.load_state_dict(build_model(cfg, train_dataset, device).state_dict())
    params = [param for param in model.parameters() if param.requires_grad]
    LOG.info("model trainable: %d tensors / %s elems", len(params), f"{sum(p.numel() for p in params):,}")

    train_cfg = cfg["train"]
    grad_accum = int(train_cfg.get("grad_accum_steps", 1))
    max_steps = resolve_training_budget(train_cfg, args, train_loader, grad_accum)
    warmup_steps = resolve_warmup_steps(train_cfg, max_steps)
    min_lr_ratio = float(train_cfg.get("min_lr_ratio", 0.1))
    (args.output_dir / "config.resolved.yaml").write_text(yaml.safe_dump(cfg, sort_keys=True))
    lr = float(train_cfg.get("learning_rate", 1e-4))
    encoder_lr = train_cfg.get("encoder_learning_rate")
    predictor_lr = train_cfg.get("predictor_learning_rate")
    optimizer = build_optimizer(
        model,
        lr=lr,
        weight_decay=float(train_cfg.get("weight_decay", 1e-3)),
        encoder_lr=float(encoder_lr) if encoder_lr is not None else None,
        predictor_lr=float(predictor_lr) if predictor_lr is not None else None,
    )
    scheduler = build_scheduler(
        optimizer,
        warmup_steps=warmup_steps,
        max_steps=max_steps,
        min_lr_ratio=min_lr_ratio,
    )
    grad_clip = float(train_cfg.get("gradient_clip_norm", 1.0))
    autocast_enabled = device.type == "cuda" and str(train_cfg.get("precision", "bf16")).lower() == "bf16"
    LOG.info(
        "optimizer=AdamW lr=%s max_steps=%d epochs=%.3f source=%s warmup=%d min_lr_ratio=%.3g grad_accum=%d autocast_bf16=%s",
        {key: f"{value:.2e}" for key, value in current_lrs(optimizer).items()},
        max_steps,
        float(train_cfg["resolved_epochs"]),
        train_cfg["budget_source"],
        warmup_steps,
        min_lr_ratio,
        grad_accum,
        autocast_enabled,
    )
    if args.dry_run:
        LOG.info("dry-run requested; exiting before training")
        return 0

    metrics_csv = args.metrics_csv if args.metrics_csv is not None else args.output_dir / "metrics.csv"
    csv_logger = CsvMetricLogger(metrics_csv)
    LOG.info("metrics csv -> %s", metrics_csv)
    wb_run = init_wandb(args, cfg)

    def _close_metric_loggers() -> None:
        csv_logger.close()
        if wb_run is not None:
            wb_run.finish()

    interrupted = {"flag": False}

    def _on_signal(signum: int, _frame: Any) -> None:
        LOG.warning("received signal %d; will save last.pt after current micro-step", signum)
        interrupted["flag"] = True

    signal.signal(signal.SIGTERM, _on_signal)
    signal.signal(signal.SIGINT, _on_signal)

    model.train()
    optimizer.zero_grad(set_to_none=True)
    best_val = math.inf
    step = 0
    micro_step = 0
    accum = {"loss": 0.0, "pred": 0.0, "rollout": 0.0, "sigreg": 0.0, "var": 0.0}
    last_t = time.time()
    LOG.info("=" * 70)
    LOG.info("structured training begins")
    LOG.info("=" * 70)
    while step < max_steps and not interrupted["flag"]:
        for batch in train_loader:
            if step >= max_steps or interrupted["flag"]:
                break
            batch = move_batch(batch, device)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=autocast_enabled):
                out = model(batch)
                loss = out["loss"] / grad_accum
            if not torch.isfinite(loss):
                LOG.error("non-finite loss at step=%d micro_step=%d", step, micro_step)
                _close_metric_loggers()
                return 10
            loss.backward()
            accum["loss"] += loss.item() * grad_accum
            accum["pred"] += out["pred_loss"].item()
            accum["rollout"] += out["rollout_loss"].item()
            accum["sigreg"] += out["sigreg_loss"].item()
            accum["var"] += out["var_loss"].item()
            micro_step += 1
            if micro_step % grad_accum != 0:
                continue

            grad_norm = torch.nn.utils.clip_grad_norm_(params, grad_clip).item()
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad(set_to_none=True)
            step += 1

            if step % args.log_steps == 0:
                now = time.time()
                denom = max(1, args.log_steps)
                lrs = current_lrs(optimizer)
                train_loss = accum["loss"] / grad_accum
                train_pred = accum["pred"] / grad_accum
                train_rollout = accum["rollout"] / grad_accum
                train_sigreg = accum["sigreg"] / grad_accum
                train_var = accum["var"] / grad_accum
                step_time_s = (now - last_t) / denom
                LOG.info(
                    "step %5d/%d loss=%.4f pred=%.4f rollout=%.4f sigreg=%.4f var=%.4f grad_norm=%.3f "
                    "lr_enc=%.2e lr_pred=%.2e step_time=%.2fs",
                    step,
                    max_steps,
                    train_loss,
                    train_pred,
                    train_rollout,
                    train_sigreg,
                    train_var,
                    grad_norm,
                    lrs.get("encoder", 0.0),
                    lrs.get("predictor", lrs.get("encoder", 0.0)),
                    step_time_s,
                )
                train_row = {
                    "event": "train",
                    "step": step,
                    "micro_step": micro_step,
                    "epoch": micro_step / max(1, len(train_loader)),
                    "loss": train_loss,
                    "pred_loss": train_pred,
                    "rollout_loss": train_rollout,
                    "sigreg_loss": train_sigreg,
                    "var_loss": train_var,
                    "grad_norm": grad_norm,
                    "lr_encoder": lrs.get("encoder", 0.0),
                    "lr_predictor": lrs.get("predictor", lrs.get("encoder", 0.0)),
                    "step_time_s": step_time_s,
                }
                csv_logger.log(train_row)
                wandb_log(
                    wb_run,
                    {
                        "train/loss": train_loss,
                        "train/pred_loss": train_pred,
                        "train/rollout_loss": train_rollout,
                        "train/sigreg_loss": train_sigreg,
                        "train/var_loss": train_var,
                        "train/grad_norm": grad_norm,
                        "train/lr_encoder": lrs.get("encoder", 0.0),
                        "train/lr_predictor": lrs.get("predictor", lrs.get("encoder", 0.0)),
                        "train/step_time_s": step_time_s,
                        "train/epoch": micro_step / max(1, len(train_loader)),
                    },
                    step,
                )
                last_t = now
            accum = {"loss": 0.0, "pred": 0.0, "rollout": 0.0, "sigreg": 0.0, "var": 0.0}

            if val_loader is not None and args.eval_steps > 0 and step % args.eval_steps == 0:
                LOG.info("running validation (max_batches=%d) ...", args.val_max_batches)
                val = run_validation(model, val_loader, device, args.val_max_batches, autocast_enabled)
                LOG.info(
                    "step %5d  VAL  loss=%.4f pred=%.4f rollout=%.4f sigreg=%.4f var=%.4f "
                    "rank=%.1f r2=%.4f zstd=%.3f n_batches=%d",
                    step,
                    val["val_loss"],
                    val["val_pred"],
                    val["val_rollout"],
                    val["val_sigreg"],
                    val["val_var"],
                    val["val_effective_rank"],
                    val["val_r2_vs_batch_mean"],
                    val["val_z_std"],
                    int(val["val_batches"]),
                )
                val_row = {
                    "event": "val",
                    "step": step,
                    "micro_step": micro_step,
                    "epoch": micro_step / max(1, len(train_loader)),
                    "val_loss": val["val_loss"],
                    "val_pred_loss": val["val_pred"],
                    "val_rollout_loss": val["val_rollout"],
                    "val_sigreg_loss": val["val_sigreg"],
                    "val_var_loss": val["val_var"],
                    "val_batches": val["val_batches"],
                    "val_z_std": val["val_z_std"],
                    "val_effective_rank": val["val_effective_rank"],
                    "val_dead_dim_count": val["val_dead_dim_count"],
                    "val_r2_vs_batch_mean": val["val_r2_vs_batch_mean"],
                    "val_mse_model": val["val_mse_model"],
                    "val_mse_batch_mean": val["val_mse_batch_mean"],
                    "val_mse_identity": val["val_mse_identity"],
                    "val_norm_ratio_pred_over_target": val["val_norm_ratio_pred_over_target"],
                }
                csv_logger.log(val_row)
                wandb_log(
                    wb_run,
                    {
                        "val/loss": val["val_loss"],
                        "val/pred_loss": val["val_pred"],
                        "val/rollout_loss": val["val_rollout"],
                        "val/sigreg_loss": val["val_sigreg"],
                        "val/var_loss": val["val_var"],
                        "val/z_std": val["val_z_std"],
                        "val/effective_rank": val["val_effective_rank"],
                        "val/dead_dim_count": val["val_dead_dim_count"],
                        "val/r2_vs_batch_mean": val["val_r2_vs_batch_mean"],
                        "val/mse_model": val["val_mse_model"],
                        "val/mse_batch_mean": val["val_mse_batch_mean"],
                        "val/mse_identity": val["val_mse_identity"],
                        "val/norm_ratio_pred_over_target": val["val_norm_ratio_pred_over_target"],
                        "val/epoch": micro_step / max(1, len(train_loader)),
                    },
                    step,
                )
                if math.isfinite(val["val_loss"]) and val["val_loss"] < best_val:
                    best_val = val["val_loss"]
                    save_checkpoint(
                        args.output_dir / "best.pt",
                        model=model,
                        optimizer=optimizer,
                        scheduler=scheduler,
                        step=step,
                        micro_step=micro_step,
                        cfg=cfg,
                        extra={"best_val_loss": best_val},
                    )

            if step % args.save_steps == 0:
                save_checkpoint(
                    args.output_dir / "last.pt",
                    model=model,
                    optimizer=optimizer,
                    scheduler=scheduler,
                    step=step,
                    micro_step=micro_step,
                    cfg=cfg,
                    extra={"best_val_loss": best_val},
                )

    if (
        val_loader is not None
        and args.eval_steps > 0
        and step > 0
        and step % args.eval_steps != 0
        and not interrupted["flag"]
    ):
        LOG.info("running final validation (max_batches=%d) ...", args.val_max_batches)
        val = run_validation(model, val_loader, device, args.val_max_batches, autocast_enabled)
        LOG.info(
            "step %5d  FINAL VAL  loss=%.4f pred=%.4f rollout=%.4f sigreg=%.4f var=%.4f "
            "rank=%.1f r2=%.4f zstd=%.3f n_batches=%d",
            step,
            val["val_loss"],
            val["val_pred"],
            val["val_rollout"],
            val["val_sigreg"],
            val["val_var"],
            val["val_effective_rank"],
            val["val_r2_vs_batch_mean"],
            val["val_z_std"],
            int(val["val_batches"]),
        )
        val_row = {
            "event": "final_val",
            "step": step,
            "micro_step": micro_step,
            "epoch": micro_step / max(1, len(train_loader)),
            "val_loss": val["val_loss"],
            "val_pred_loss": val["val_pred"],
            "val_rollout_loss": val["val_rollout"],
            "val_sigreg_loss": val["val_sigreg"],
            "val_var_loss": val["val_var"],
            "val_batches": val["val_batches"],
            "val_z_std": val["val_z_std"],
            "val_effective_rank": val["val_effective_rank"],
            "val_dead_dim_count": val["val_dead_dim_count"],
            "val_r2_vs_batch_mean": val["val_r2_vs_batch_mean"],
            "val_mse_model": val["val_mse_model"],
            "val_mse_batch_mean": val["val_mse_batch_mean"],
            "val_mse_identity": val["val_mse_identity"],
            "val_norm_ratio_pred_over_target": val["val_norm_ratio_pred_over_target"],
        }
        csv_logger.log(val_row)
        wandb_log(
            wb_run,
            {
                "val/loss": val["val_loss"],
                "val/pred_loss": val["val_pred"],
                "val/rollout_loss": val["val_rollout"],
                "val/sigreg_loss": val["val_sigreg"],
                "val/var_loss": val["val_var"],
                "val/z_std": val["val_z_std"],
                "val/effective_rank": val["val_effective_rank"],
                "val/dead_dim_count": val["val_dead_dim_count"],
                "val/r2_vs_batch_mean": val["val_r2_vs_batch_mean"],
                "val/mse_model": val["val_mse_model"],
                "val/mse_batch_mean": val["val_mse_batch_mean"],
                "val/mse_identity": val["val_mse_identity"],
                "val/norm_ratio_pred_over_target": val["val_norm_ratio_pred_over_target"],
                "val/epoch": micro_step / max(1, len(train_loader)),
            },
            step,
        )
        if math.isfinite(val["val_loss"]) and val["val_loss"] < best_val:
            best_val = val["val_loss"]
            save_checkpoint(
                args.output_dir / "best.pt",
                model=model,
                optimizer=optimizer,
                scheduler=scheduler,
                step=step,
                micro_step=micro_step,
                cfg=cfg,
                extra={"best_val_loss": best_val},
            )

    save_checkpoint(
        args.output_dir / "last.pt",
        model=model,
        optimizer=optimizer,
        scheduler=scheduler,
        step=step,
        micro_step=micro_step,
        cfg=cfg,
        extra={"best_val_loss": best_val, "interrupted": interrupted["flag"]},
    )
    LOG.info("training finished at step=%d interrupted=%s best_val=%.4f", step, interrupted["flag"], best_val)
    _close_metric_loggers()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
