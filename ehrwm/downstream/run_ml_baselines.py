"""Run non-world-model Block D downstream baselines.

These baselines use the same stay-level labels, patient split, ICU-admission
anchor, and C/H eligibility filter as the EHRWM downstream probes. They only
consume the first C ICU hours, so their primary comparison target is the
leakage-safe EHRWM ``z_hist`` representation rather than retrospective
``z_full_observed_actions``.
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from ehrwm.data.structured_dataset import (
    StructuredTrajectoryDataset,
    collate_structured,
    resolve_paths as resolve_structured_paths,
)
from ehrwm.downstream.train_probe import TASKS, json_sanitize, metric_dict, sigmoid_np

LOG = logging.getLogger("ehrwm.downstream.run_ml_baselines")

BASELINES = [
    "l2_logistic_summary",
    "l2_logistic_clinjepa6_summary",
    "gbm_summary",
    "gbm_raw_hourly_values",
    "gru_raw_sequence",
    "tcn_raw_sequence",
]

SUMMARY_STATS = [
    "last",
    "mean",
    "min",
    "max",
    "std",
    "first",
    "delta",
    "observed_count",
    "missing_ratio",
    "time_since_last_24h",
    "count_sum_log1p",
    "count_max_log1p",
    "ever_observed",
]

CLINJEPA_LOGISTIC_STATS = [
    "mean",
    "last",
    "min",
    "max",
    "std",
    "delta",
]

SEVERITY_CONCEPTS = {"gcs", "kdigo_stages", "sofa"}
SEVERITY_VARIABLE_FRAGMENTS = ("sofa", "gcs", "aki_stage")


def configure_logging() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(name)-36s %(levelname)-8s %(message)s",
        stream=sys.stdout,
    )


def read_labels(path: Path) -> dict[int, dict[str, Any]]:
    return {int(row["stay_id"]): row for row in pq.read_table(path).to_pylist()}


def read_feature_metadata(processed_root: Path) -> list[dict[str, Any]]:
    path = processed_root / "structured" / "feature_metadata.parquet"
    if not path.exists():
        raise FileNotFoundError(f"missing feature metadata: {path}")
    return pq.read_table(path).to_pylist()


def is_severity_feature(spec: dict[str, Any]) -> bool:
    concept = str(spec.get("concept") or "")
    variable = str(spec.get("variable") or "")
    return concept in SEVERITY_CONCEPTS or any(fragment in variable for fragment in SEVERITY_VARIABLE_FRAGMENTS)


def build_summary_feature_specs(processed_root: Path) -> list[dict[str, Any]]:
    """Return metadata for each column in ``x_summary``.

    ``summarize_event`` concatenates all features for each summary statistic,
    so the feature-name order is stat-major within state and action blocks.
    """

    metadata = read_feature_metadata(processed_root)
    specs: list[dict[str, Any]] = []
    for event_kind in ["state", "action"]:
        rows = sorted(
            (row for row in metadata if row["event_kind"] == event_kind),
            key=lambda row: int(row["local_feature_id"]),
        )
        for stat in SUMMARY_STATS:
            for row in rows:
                spec = {
                    "feature_name": f"{event_kind}.{row['concept']}.{row['variable']}.{stat}",
                    "event_kind": event_kind,
                    "concept": str(row["concept"]),
                    "variable": str(row["variable"]),
                    "label": str(row["label"]),
                    "category": str(row["category"]),
                    "value_kind": str(row["value_kind"]),
                    "summary_stat": stat,
                    "local_feature_id": int(row["local_feature_id"]),
                    "unit": "" if row.get("unit") is None else str(row.get("unit")),
                    "severity_feature": False,
                }
                spec["severity_feature"] = is_severity_feature(spec)
                specs.append(spec)
    demo_specs = [
        ("demo.admission_age_scaled", "admission_age_scaled"),
        ("demo.first_icu_stay", "first_icu_stay"),
        ("demo.gender_unknown", "gender_unknown"),
        ("demo.gender_male", "gender_male"),
        ("demo.gender_female", "gender_female"),
        ("demo.race_hash_scaled", "race_hash_scaled"),
    ]
    for feature_name, variable in demo_specs:
        specs.append(
            {
                "feature_name": feature_name,
                "event_kind": "demo",
                "concept": "demographics",
                "variable": variable,
                "label": variable,
                "category": "demographics",
                "value_kind": "static",
                "summary_stat": "static",
                "local_feature_id": -1,
                "unit": "",
                "severity_feature": False,
            }
        )
    return specs


def demo_features(demo_numeric: np.ndarray, demo_categorical: np.ndarray) -> np.ndarray:
    """Return compact static covariates for non-neural baselines."""

    gender = demo_categorical[:, 0].astype(np.int64)
    gender_one_hot = np.zeros((gender.shape[0], 3), dtype=np.float32)
    valid_gender = (gender >= 0) & (gender < 3)
    gender_one_hot[np.arange(gender.shape[0])[valid_gender], gender[valid_gender]] = 1.0
    race_hash = (demo_categorical[:, 1].astype(np.float32) / 127.0).reshape(-1, 1)
    return np.concatenate([demo_numeric.astype(np.float32), gender_one_hot, race_hash], axis=1)


def summarize_event(value: np.ndarray, observed: np.ndarray, count: np.ndarray, delta: np.ndarray) -> np.ndarray:
    """Summarize one event-kind tensor over the first C hours.

    Inputs have shape ``[B, C, F]``. Missing values are excluded from value
    statistics and filled as zero when a feature is never observed in the
    window. This generic summary is intentionally simple and applies to both
    continuous measurements and intervention/action variables.
    """

    obs = observed > 0
    obs_count = obs.sum(axis=1).astype(np.float32)
    denom = np.maximum(obs_count, 1.0)
    value_masked = np.where(obs, value, 0.0)
    mean = value_masked.sum(axis=1) / denom

    min_value = np.where(obs, value, np.inf).min(axis=1)
    max_value = np.where(obs, value, -np.inf).max(axis=1)
    has_obs = obs.any(axis=1)
    min_value = np.where(has_obs, min_value, 0.0)
    max_value = np.where(has_obs, max_value, 0.0)

    centered = np.where(obs, value - mean[:, None, :], 0.0)
    std = np.sqrt((centered * centered).sum(axis=1) / denom)

    first_idx = obs.argmax(axis=1)
    last_idx = value.shape[1] - 1 - obs[:, ::-1, :].argmax(axis=1)
    first = np.take_along_axis(value, first_idx[:, None, :], axis=1)[:, 0, :]
    last = np.take_along_axis(value, last_idx[:, None, :], axis=1)[:, 0, :]
    first = np.where(has_obs, first, 0.0)
    last = np.where(has_obs, last, 0.0)

    missing_ratio = 1.0 - observed.mean(axis=1)
    time_since_last = delta[:, -1, :] / 24.0
    count_sum = np.log1p(count).sum(axis=1)
    count_max = np.log1p(count).max(axis=1)
    ever_observed = has_obs.astype(np.float32)

    return np.concatenate(
        [
            last,
            mean,
            min_value,
            max_value,
            std,
            first,
            last - first,
            obs_count,
            missing_ratio.astype(np.float32),
            time_since_last.astype(np.float32),
            count_sum.astype(np.float32),
            count_max.astype(np.float32),
            ever_observed,
        ],
        axis=1,
    ).astype(np.float32, copy=False)


def sequence_event_features(
    value: np.ndarray,
    observed: np.ndarray,
    count: np.ndarray,
    delta: np.ndarray,
) -> np.ndarray:
    return np.concatenate(
        [
            value.astype(np.float32),
            observed.astype(np.float32),
            np.log1p(count).astype(np.float32),
            (delta / 24.0).astype(np.float32),
        ],
        axis=2,
    )


def select_summary_stats(
    x_summary: np.ndarray,
    feature_specs: list[dict[str, Any]],
    keep_stats: list[str],
) -> tuple[np.ndarray, list[dict[str, Any]]]:
    keep = set(keep_stats)
    indices = [
        index
        for index, spec in enumerate(feature_specs)
        if spec["event_kind"] == "demo" or str(spec["summary_stat"]) in keep
    ]
    selected_specs = [feature_specs[index] for index in indices]
    return x_summary[:, indices].astype(np.float32, copy=False), selected_specs


def raw_hourly_value_features(
    x_sequence: np.ndarray,
    *,
    state_features: int,
    action_features: int,
) -> np.ndarray:
    """Flatten first-C-hour raw value channels plus static covariates.

    ``x_sequence`` stores state value/mask/count/delta blocks, action
    value/mask/count/delta blocks, and repeated demographics. This feature set
    keeps only the value channels and one copy of the static covariates, matching
    the Clin-JEPA-style LightGBM baseline more closely than ``gbm_summary``.
    Missing values follow the dense tensor convention used upstream.
    """

    state_values = x_sequence[:, :, :state_features]
    action_offset = state_features * 4
    action_values = x_sequence[:, :, action_offset : action_offset + action_features]
    static = x_sequence[:, 0, state_features * 4 + action_features * 4 :]
    return np.concatenate(
        [
            state_values.reshape(state_values.shape[0], -1),
            action_values.reshape(action_values.shape[0], -1),
            static,
        ],
        axis=1,
    ).astype(np.float32, copy=False)


def make_downstream_dataset(
    processed_root: Path,
    *,
    split: str,
    context_length: int,
    required_hours: int,
    max_stays: int | None,
    seed: int,
) -> StructuredTrajectoryDataset:
    paths = resolve_structured_paths(processed_root)
    dataset = StructuredTrajectoryDataset(
        paths,
        split=split,
        history_size=required_hours - 1,
        rollout_steps=1,
        max_windows=None,
        seed=seed,
        sample_strategy="start",
    )
    before = len(dataset.rows)
    dataset.rows = sorted(
        (row for row in dataset.rows if int(row["start_hour"]) == 0),
        key=lambda row: int(row["stay_id"]),
    )
    if max_stays is not None:
        dataset.rows = dataset.rows[:max_stays]
    LOG.info(
        "baseline dataset split=%s rows=%d/%d context=%d required_hours=%d",
        split,
        len(dataset.rows),
        before,
        context_length,
        required_hours,
    )
    return dataset


def build_feature_arrays(
    *,
    processed_root: Path,
    context_length: int,
    rollout_horizon: int,
    max_stays: int | None,
    batch_size: int,
    num_workers: int,
    seed: int,
) -> tuple[np.ndarray, np.ndarray, list[dict[str, Any]], dict[str, Any]]:
    """Build summary and raw sequence features for anchored Block D stays."""

    required_hours = context_length + rollout_horizon
    if required_hours < context_length:
        raise ValueError("context_length + rollout_horizon must be >= context_length")

    summary_chunks: list[np.ndarray] = []
    sequence_chunks: list[np.ndarray] = []
    metadata: list[dict[str, Any]] = []
    counts_by_split: dict[str, int] = {}
    dims: dict[str, int] = {}
    for split in ["train", "val", "test"]:
        dataset = make_downstream_dataset(
            processed_root,
            split=split,
            context_length=context_length,
            required_hours=required_hours,
            max_stays=max_stays,
            seed=seed,
        )
        if len(dataset) == 0:
            continue
        loader = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=False,
            collate_fn=collate_structured,
            num_workers=num_workers,
            persistent_workers=num_workers > 0,
        )
        for batch_index, batch in enumerate(loader):
            c = context_length
            demo = demo_features(
                batch["demo_numeric"].numpy(),
                batch["demo_categorical"].numpy(),
            )
            state_summary = summarize_event(
                batch["state_value"][:, :c].numpy(),
                batch["state_observed"][:, :c].numpy(),
                batch["state_count"][:, :c].numpy(),
                batch["state_delta"][:, :c].numpy(),
            )
            action_summary = summarize_event(
                batch["action_value"][:, :c].numpy(),
                batch["action_observed"][:, :c].numpy(),
                batch["action_count"][:, :c].numpy(),
                batch["action_delta"][:, :c].numpy(),
            )
            summary = np.concatenate([state_summary, action_summary, demo], axis=1)
            summary_chunks.append(summary.astype(np.float32, copy=False))

            state_seq = sequence_event_features(
                batch["state_value"][:, :c].numpy(),
                batch["state_observed"][:, :c].numpy(),
                batch["state_count"][:, :c].numpy(),
                batch["state_delta"][:, :c].numpy(),
            )
            action_seq = sequence_event_features(
                batch["action_value"][:, :c].numpy(),
                batch["action_observed"][:, :c].numpy(),
                batch["action_count"][:, :c].numpy(),
                batch["action_delta"][:, :c].numpy(),
            )
            demo_seq = np.repeat(demo[:, None, :], c, axis=1)
            sequence = np.concatenate([state_seq, action_seq, demo_seq], axis=2)
            sequence_chunks.append(sequence.astype(np.float32, copy=False))

            batch_n = int(summary.shape[0])
            for i in range(batch_n):
                metadata.append(
                    {
                        "subject_id": int(batch["subject_id"][i].item()),
                        "hadm_id": int(batch["hadm_id"][i].item()),
                        "stay_id": int(batch["stay_id"][i].item()),
                        "split": str(batch["split"][i]),
                        "sample_start_hour": int(batch["sample_start_hour"][i].item()),
                    }
                )
            if batch_index == 0 or (batch_index + 1) % 20 == 0:
                LOG.info("built features split=%s batches=%d rows=%d", split, batch_index + 1, len(metadata))
        counts_by_split[split] = sum(1 for row in metadata if row["split"] == split)
        dims = {
            "state_features": dataset.n_state_features,
            "action_features": dataset.n_action_features,
        }

    if not summary_chunks:
        raise RuntimeError("no anchored structured rows found for ML baselines")
    x_summary = np.concatenate(summary_chunks, axis=0).astype(np.float32, copy=False)
    x_sequence = np.concatenate(sequence_chunks, axis=0).astype(np.float32, copy=False)
    manifest = {
        "context_length": int(context_length),
        "rollout_horizon": int(rollout_horizon),
        "required_hours_for_cohort": int(required_hours),
        "n_rows": int(x_summary.shape[0]),
        "counts_by_split": counts_by_split,
        "summary_shape": list(x_summary.shape),
        "sequence_shape": list(x_sequence.shape),
        **dims,
        "notes": [
            "Baselines use only the first context_length ICU hours.",
            "The cohort requires context_length + rollout_horizon hours to match Block D EHRWM rows.",
        ],
    }
    return x_summary, x_sequence, metadata, manifest


def standardize_summary(x: np.ndarray, train_mask: np.ndarray) -> tuple[np.ndarray, dict[str, float]]:
    mean = x[train_mask].mean(axis=0, keepdims=True)
    std = x[train_mask].std(axis=0, keepdims=True)
    std = np.where(std < 1e-6, 1.0, std)
    out = (x - mean) / std
    return out.astype(np.float32), {
        "feature_mean_abs_mean": float(np.abs(mean).mean()),
        "feature_std_mean": float(std.mean()),
    }


def standardize_sequence(x: np.ndarray, train_mask: np.ndarray) -> tuple[np.ndarray, dict[str, float]]:
    train = x[train_mask]
    mean = train.reshape(-1, train.shape[-1]).mean(axis=0, keepdims=True)
    std = train.reshape(-1, train.shape[-1]).std(axis=0, keepdims=True)
    std = np.where(std < 1e-6, 1.0, std)
    out = (x - mean.reshape(1, 1, -1)) / std.reshape(1, 1, -1)
    return out.astype(np.float32), {
        "sequence_feature_mean_abs_mean": float(np.abs(mean).mean()),
        "sequence_feature_std_mean": float(std.mean()),
    }


def split_masks(metadata: list[dict[str, Any]]) -> dict[str, np.ndarray]:
    splits = np.asarray([row["split"] for row in metadata])
    return {split: splits == split for split in ["train", "val", "test"]}


def labels_for_task(
    metadata: list[dict[str, Any]],
    labels: dict[int, dict[str, Any]],
    task: str,
) -> tuple[np.ndarray, np.ndarray]:
    y = np.zeros(len(metadata), dtype=np.float32)
    valid = np.zeros(len(metadata), dtype=bool)
    for i, row in enumerate(metadata):
        label = labels.get(int(row["stay_id"]))
        if label is None:
            continue
        value = label.get(task)
        if value is None:
            continue
        y[i] = float(value)
        valid[i] = True
    return y, valid


def validate_splits(y: np.ndarray, masks: dict[str, np.ndarray], task: str, baseline: str) -> None:
    counts = {split: int(mask.sum()) for split, mask in masks.items()}
    if any(counts[split] == 0 for split in ["train", "val", "test"]):
        raise RuntimeError(f"{baseline}/{task}: need train/val/test rows, got {counts}")
    if np.unique(y[masks["train"]]).size < 2:
        raise RuntimeError(f"{baseline}/{task}: training split has only one class")


def prediction_rows(metadata: list[dict[str, Any]], y: np.ndarray, scores: np.ndarray) -> list[dict[str, Any]]:
    return [
        {
            "stay_id": int(row["stay_id"]),
            "split": str(row["split"]),
            "y_true": int(y_true),
            "y_score": float(score),
        }
        for row, y_true, score in zip(metadata, y.astype(np.int64).tolist(), scores.tolist(), strict=True)
    ]


def result_row(
    *,
    run_name: str,
    baseline: str,
    task: str,
    context_length: int,
    rollout_horizon: int,
    y: np.ndarray,
    scores: np.ndarray,
    masks: dict[str, np.ndarray],
    extra: dict[str, Any],
) -> dict[str, Any]:
    metrics = {split: metric_dict(y[mask].astype(np.int64), scores[mask]) for split, mask in masks.items()}
    return {
        "run_name": run_name,
        "baseline": baseline,
        "task": task,
        "context_length": context_length,
        "rollout_horizon": rollout_horizon,
        "n_train": int(masks["train"].sum()),
        "n_val": int(masks["val"].sum()),
        "n_test": int(masks["test"].sum()),
        "prevalence_test": metrics["test"]["prevalence"],
        "val_auroc": metrics["val"]["auroc"],
        "val_auprc": metrics["val"]["auprc"],
        "test_auroc": metrics["test"]["auroc"],
        "test_auprc": metrics["test"]["auprc"],
        "metrics_by_split": metrics,
        **extra,
    }


def fit_logistic(
    x: np.ndarray,
    y: np.ndarray,
    masks: dict[str, np.ndarray],
    *,
    seed: int,
    max_iter: int,
) -> tuple[np.ndarray, dict[str, Any]]:
    from sklearn.linear_model import LogisticRegression

    x_std, standardization = standardize_summary(x, masks["train"])
    model = LogisticRegression(
        penalty="l2",
        solver="lbfgs",
        max_iter=max_iter,
        random_state=seed,
    )
    model.fit(x_std[masks["train"]], y[masks["train"]].astype(np.int64))
    scores = model.predict_proba(x_std)[:, 1].astype(np.float32)
    return scores, {
        "estimator": "sklearn.linear_model.LogisticRegression",
        "standardization": standardization,
        "n_iter": int(np.max(model.n_iter_)),
    }


def fit_gbm(
    x: np.ndarray,
    y: np.ndarray,
    masks: dict[str, np.ndarray],
    *,
    seed: int,
    learning_rate: float,
    max_rounds: int,
    early_stopping_rounds: int,
) -> tuple[np.ndarray, dict[str, Any]]:
    try:
        import lightgbm as lgb  # type: ignore

        model = lgb.LGBMClassifier(
            objective="binary",
            learning_rate=learning_rate,
            n_estimators=max_rounds,
            num_leaves=31,
            min_child_samples=50,
            subsample=0.8,
            subsample_freq=1,
            colsample_bytree=0.8,
            reg_lambda=1.0,
            random_state=seed,
            n_jobs=-1,
            verbosity=-1,
        )
        model.fit(
            x[masks["train"]],
            y[masks["train"]].astype(np.int64),
            eval_set=[(x[masks["val"]], y[masks["val"]].astype(np.int64))],
            eval_metric="auc",
            callbacks=[lgb.early_stopping(early_stopping_rounds, verbose=False)],
        )
        scores = model.predict_proba(x)[:, 1].astype(np.float32)
        booster = model.booster_
        return scores, {
            "estimator": "lightgbm.LGBMClassifier",
            "best_iteration": int(getattr(model, "best_iteration_", 0) or max_rounds),
            "lightgbm_available": True,
            "feature_importance_split": model.feature_importances_.astype(float).tolist(),
            "feature_importance_gain": booster.feature_importance(importance_type="gain").astype(float).tolist(),
        }
    except ModuleNotFoundError:
        from sklearn.ensemble import HistGradientBoostingClassifier

        model = HistGradientBoostingClassifier(
            learning_rate=learning_rate,
            max_iter=min(max_rounds, 300),
            l2_regularization=1.0,
            early_stopping=True,
            random_state=seed,
        )
        model.fit(x[masks["train"]], y[masks["train"]].astype(np.int64))
        scores = model.predict_proba(x)[:, 1].astype(np.float32)
        return scores, {
            "estimator": "sklearn.ensemble.HistGradientBoostingClassifier",
            "lightgbm_available": False,
            "note": "LightGBM not installed; used sklearn fallback.",
            "n_iter": int(getattr(model, "n_iter_", 0)),
        }


class GRUBaseline(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int, dropout: float) -> None:
        super().__init__()
        self.input_proj = nn.Linear(input_dim, hidden_dim)
        self.gru = nn.GRU(hidden_dim, hidden_dim, batch_first=True)
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(hidden_dim, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = torch.relu(self.input_proj(x))
        out, _hidden = self.gru(x)
        return self.head(out[:, -1]).squeeze(-1)


class TCNBaseline(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int, dropout: float, context_length: int) -> None:
        super().__init__()
        dilations = [d for d in [1, 2, 4, 8] if d < context_length]
        layers: list[nn.Module] = []
        channels = input_dim
        for dilation in dilations:
            layers.extend(
                [
                    nn.Conv1d(channels, hidden_dim, kernel_size=3, padding=dilation, dilation=dilation),
                    nn.GELU(),
                    nn.Dropout(dropout),
                ]
            )
            channels = hidden_dim
        self.net = nn.Sequential(*layers)
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(hidden_dim, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.transpose(1, 2)
        x = self.net(x)
        pooled = x.mean(dim=-1)
        return self.head(pooled).squeeze(-1)


def tensor_loader(x: np.ndarray, y: np.ndarray, *, batch_size: int, shuffle: bool) -> DataLoader:
    return DataLoader(
        TensorDataset(torch.from_numpy(x.astype(np.float32)), torch.from_numpy(y.astype(np.float32))),
        batch_size=batch_size,
        shuffle=shuffle,
    )


@torch.no_grad()
def predict_neural(model: nn.Module, x: np.ndarray, *, batch_size: int, device: torch.device) -> np.ndarray:
    model.eval()
    scores: list[np.ndarray] = []
    dummy = np.zeros(x.shape[0], dtype=np.float32)
    for xb, _yb in tensor_loader(x, dummy, batch_size=batch_size, shuffle=False):
        logits = model(xb.to(device)).detach().float().cpu().numpy()
        scores.append(sigmoid_np(logits))
    return np.concatenate(scores) if scores else np.empty((0,), dtype=np.float32)


def fit_sequence_model(
    baseline: str,
    x: np.ndarray,
    y: np.ndarray,
    masks: dict[str, np.ndarray],
    *,
    context_length: int,
    seed: int,
    hidden_dim: int,
    dropout: float,
    lr: float,
    weight_decay: float,
    batch_size: int,
    max_epochs: int,
    patience: int,
    device: str | None,
) -> tuple[np.ndarray, dict[str, Any]]:
    torch.manual_seed(seed)
    np.random.seed(seed)
    x_std, standardization = standardize_sequence(x, masks["train"])
    device_obj = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    if baseline == "gru_raw_sequence":
        model: nn.Module = GRUBaseline(x_std.shape[-1], hidden_dim, dropout)
    elif baseline == "tcn_raw_sequence":
        model = TCNBaseline(x_std.shape[-1], hidden_dim, dropout, context_length)
    else:
        raise ValueError(f"unknown sequence baseline: {baseline}")
    model = model.to(device_obj)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    loss_fn = nn.BCEWithLogitsLoss()
    train_loader = tensor_loader(x_std[masks["train"]], y[masks["train"]], batch_size=batch_size, shuffle=True)

    best_state: dict[str, torch.Tensor] | None = None
    best_score = -math.inf
    best_epoch = 0
    stale = 0
    history: list[dict[str, float]] = []
    for epoch in range(1, max_epochs + 1):
        model.train()
        total_loss = 0.0
        total_n = 0
        for xb, yb in train_loader:
            xb = xb.to(device_obj)
            yb = yb.to(device_obj)
            optimizer.zero_grad(set_to_none=True)
            loss = loss_fn(model(xb), yb)
            loss.backward()
            optimizer.step()
            total_loss += float(loss.detach().cpu().item()) * int(yb.numel())
            total_n += int(yb.numel())
        val_scores = predict_neural(model, x_std[masks["val"]], batch_size=batch_size, device=device_obj)
        val_metrics = metric_dict(y[masks["val"]].astype(np.int64), val_scores)
        val_score = val_metrics["auroc"] if math.isfinite(val_metrics["auroc"]) else -total_loss / max(total_n, 1)
        history.append(
            {
                "epoch": float(epoch),
                "train_loss": total_loss / max(total_n, 1),
                "val_auroc": val_metrics["auroc"],
                "val_auprc": val_metrics["auprc"],
            }
        )
        if val_score > best_score:
            best_score = val_score
            best_epoch = epoch
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
            stale = 0
        else:
            stale += 1
            if stale >= patience:
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    scores = predict_neural(model, x_std, batch_size=batch_size, device=device_obj)
    return scores, {
        "estimator": type(model).__name__,
        "best_epoch": int(best_epoch),
        "history": history,
        "standardization": standardization,
    }


def write_summary(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    columns = [
        "run_name",
        "baseline",
        "task",
        "context_length",
        "rollout_horizon",
        "n_train",
        "n_val",
        "n_test",
        "prevalence_test",
        "val_auroc",
        "val_auprc",
        "test_auroc",
        "test_auprc",
        "estimator",
    ]
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        for row in rows:
            out = {}
            for column in columns:
                value = row.get(column)
                out[column] = "" if value is None or (isinstance(value, float) and not math.isfinite(value)) else value
            writer.writerow(out)


def finite_float(value: Any) -> float:
    try:
        out = float(value)
    except (TypeError, ValueError):
        return 0.0
    return out if math.isfinite(out) else 0.0


def write_gbm_feature_importance(
    *,
    output_dir: Path,
    task: str,
    feature_specs: list[dict[str, Any]],
    split_importance: list[float],
    gain_importance: list[float],
) -> dict[str, str]:
    output_dir.mkdir(parents=True, exist_ok=True)
    if len(feature_specs) != len(split_importance) or len(feature_specs) != len(gain_importance):
        raise ValueError(
            "feature importance length mismatch: "
            f"specs={len(feature_specs)} split={len(split_importance)} gain={len(gain_importance)}"
        )
    total_gain = sum(finite_float(value) for value in gain_importance)
    total_split = sum(finite_float(value) for value in split_importance)
    rows = []
    for index, (spec, split_value, gain_value) in enumerate(zip(feature_specs, split_importance, gain_importance, strict=True)):
        gain = finite_float(gain_value)
        split = finite_float(split_value)
        rows.append(
            {
                "task": task,
                "rank_gain": 0,
                "feature_index": index,
                **spec,
                "importance_split": split,
                "importance_gain": gain,
                "importance_split_fraction": split / total_split if total_split > 0 else 0.0,
                "importance_gain_fraction": gain / total_gain if total_gain > 0 else 0.0,
            }
        )
    rows.sort(key=lambda row: row["importance_gain"], reverse=True)
    for rank, row in enumerate(rows, start=1):
        row["rank_gain"] = rank

    feature_path = output_dir / f"gbm_summary_{task}_feature_importance.csv"
    feature_columns = [
        "task",
        "rank_gain",
        "feature_index",
        "feature_name",
        "event_kind",
        "category",
        "concept",
        "variable",
        "label",
        "summary_stat",
        "value_kind",
        "unit",
        "severity_feature",
        "importance_gain",
        "importance_gain_fraction",
        "importance_split",
        "importance_split_fraction",
    ]
    with feature_path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=feature_columns)
        writer.writeheader()
        for row in rows:
            writer.writerow({column: row.get(column) for column in feature_columns})

    rollups: dict[tuple[str, str, str, str], dict[str, Any]] = {}
    for row in rows:
        key = (
            str(row["event_kind"]),
            str(row["category"]),
            str(row["concept"]),
            str(bool(row["severity_feature"])),
        )
        out = rollups.setdefault(
            key,
            {
                "task": task,
                "event_kind": row["event_kind"],
                "category": row["category"],
                "concept": row["concept"],
                "severity_feature": bool(row["severity_feature"]),
                "n_features": 0,
                "importance_gain": 0.0,
                "importance_split": 0.0,
            },
        )
        out["n_features"] += 1
        out["importance_gain"] += finite_float(row["importance_gain"])
        out["importance_split"] += finite_float(row["importance_split"])
    rollup_rows = sorted(rollups.values(), key=lambda row: row["importance_gain"], reverse=True)
    for row in rollup_rows:
        row["importance_gain_fraction"] = row["importance_gain"] / total_gain if total_gain > 0 else 0.0
        row["importance_split_fraction"] = row["importance_split"] / total_split if total_split > 0 else 0.0

    rollup_path = output_dir / f"gbm_summary_{task}_concept_importance.csv"
    rollup_columns = [
        "task",
        "event_kind",
        "category",
        "concept",
        "severity_feature",
        "n_features",
        "importance_gain",
        "importance_gain_fraction",
        "importance_split",
        "importance_split_fraction",
    ]
    with rollup_path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=rollup_columns)
        writer.writeheader()
        for row in rollup_rows:
            writer.writerow({column: row.get(column) for column in rollup_columns})

    severity_gain = sum(finite_float(row["importance_gain"]) for row in rows if row["severity_feature"])
    severity_split = sum(finite_float(row["importance_split"]) for row in rows if row["severity_feature"])
    severity_path = output_dir / f"gbm_summary_{task}_severity_importance.json"
    severity_payload = {
        "task": task,
        "severity_concepts": sorted(SEVERITY_CONCEPTS),
        "severity_variable_fragments": list(SEVERITY_VARIABLE_FRAGMENTS),
        "severity_gain": severity_gain,
        "severity_gain_fraction": severity_gain / total_gain if total_gain > 0 else 0.0,
        "severity_split": severity_split,
        "severity_split_fraction": severity_split / total_split if total_split > 0 else 0.0,
        "n_total_features": len(rows),
        "n_severity_features": sum(1 for row in rows if row["severity_feature"]),
        "top_20_features": rows[:20],
    }
    severity_path.write_text(json.dumps(json_sanitize(severity_payload), indent=2, sort_keys=True) + "\n")
    return {
        "feature_importance_csv": str(feature_path),
        "concept_importance_csv": str(rollup_path),
        "severity_importance_json": str(severity_path),
    }


def run_baselines(args: argparse.Namespace) -> dict[str, Path]:
    processed_root = args.processed_root.expanduser().resolve()
    labels_path = args.labels_parquet or processed_root / "downstream" / "stay_level_labels.parquet"
    if not labels_path.exists():
        raise FileNotFoundError(f"missing labels parquet: {labels_path}")
    labels = read_labels(labels_path)
    x_summary, x_sequence, metadata, feature_manifest = build_feature_arrays(
        processed_root=processed_root,
        context_length=args.context_length,
        rollout_horizon=args.rollout_horizon,
        max_stays=args.max_stays,
        batch_size=args.feature_batch_size,
        num_workers=args.num_workers,
        seed=args.seed,
    )
    summary_feature_specs = build_summary_feature_specs(processed_root)
    if len(summary_feature_specs) != x_summary.shape[1]:
        raise RuntimeError(
            f"summary feature name count mismatch: names={len(summary_feature_specs)} columns={x_summary.shape[1]}"
        )
    x_summary6, summary6_feature_specs = select_summary_stats(
        x_summary,
        summary_feature_specs,
        CLINJEPA_LOGISTIC_STATS,
    )
    x_hourly_values = raw_hourly_value_features(
        x_sequence,
        state_features=int(feature_manifest["state_features"]),
        action_features=int(feature_manifest["action_features"]),
    )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    feature_manifest.update(
        {
            "processed_root": str(processed_root),
            "labels_parquet": str(labels_path),
            "baselines": list(args.models),
            "tasks": list(args.tasks),
            "summary_feature_names": [spec["feature_name"] for spec in summary_feature_specs],
            "clinjepa6_summary_feature_names": [spec["feature_name"] for spec in summary6_feature_specs],
            "summary_feature_name_schema": {
                "layout": "state summary stats, action summary stats, then demo/static features",
                "summary_stats": SUMMARY_STATS,
                "clinjepa_logistic_stats": CLINJEPA_LOGISTIC_STATS,
                "severity_concepts": sorted(SEVERITY_CONCEPTS),
                "severity_variable_fragments": list(SEVERITY_VARIABLE_FRAGMENTS),
            },
            "clinjepa6_summary_shape": list(x_summary6.shape),
            "raw_hourly_values_shape": list(x_hourly_values.shape),
            "raw_hourly_values_notes": [
                "Flattened first-context-hour state/action value channels plus one copy of demo/static features.",
                "Observed/missingness, count, and delta channels are excluded.",
                "Missing values use the dense tensor value convention from structured preprocessing.",
            ],
        }
    )
    manifest_path = args.output_dir / f"ml_baseline_features_C{args.context_length}_H{args.rollout_horizon}_manifest.json"
    manifest_path.write_text(json.dumps(json_sanitize(feature_manifest), indent=2, sort_keys=True) + "\n")

    all_rows: list[dict[str, Any]] = []
    run_name = args.run_name or f"ml_baselines_summary_C{args.context_length}"
    base_masks = split_masks(metadata)
    for task in args.tasks:
        y_all, valid = labels_for_task(metadata, labels, task)
        task_metadata = [row for row, keep in zip(metadata, valid.tolist(), strict=True) if keep]
        y = y_all[valid]
        masks = {split: mask[valid] for split, mask in base_masks.items()}
        for baseline in args.models:
            validate_splits(y, masks, task, baseline)
            LOG.info("training baseline=%s task=%s", baseline, task)
            if baseline == "l2_logistic_summary":
                scores, extra = fit_logistic(
                    x_summary[valid],
                    y,
                    masks,
                    seed=args.seed,
                    max_iter=args.logistic_max_iter,
                )
            elif baseline == "l2_logistic_clinjepa6_summary":
                scores, extra = fit_logistic(
                    x_summary6[valid],
                    y,
                    masks,
                    seed=args.seed,
                    max_iter=args.logistic_max_iter,
                )
            elif baseline == "gbm_summary":
                scores, extra = fit_gbm(
                    x_summary[valid],
                    y,
                    masks,
                    seed=args.seed,
                    learning_rate=args.gbm_learning_rate,
                    max_rounds=args.gbm_max_rounds,
                    early_stopping_rounds=args.gbm_early_stopping_rounds,
                )
            elif baseline == "gbm_raw_hourly_values":
                scores, extra = fit_gbm(
                    x_hourly_values[valid],
                    y,
                    masks,
                    seed=args.seed,
                    learning_rate=args.gbm_learning_rate,
                    max_rounds=args.gbm_max_rounds,
                    early_stopping_rounds=args.gbm_early_stopping_rounds,
                )
            elif baseline in {"gru_raw_sequence", "tcn_raw_sequence"}:
                scores, extra = fit_sequence_model(
                    baseline,
                    x_sequence[valid],
                    y,
                    masks,
                    context_length=args.context_length,
                    seed=args.seed,
                    hidden_dim=args.hidden_dim,
                    dropout=args.dropout,
                    lr=args.lr,
                    weight_decay=args.weight_decay,
                    batch_size=args.nn_batch_size,
                    max_epochs=args.max_epochs,
                    patience=args.patience,
                    device=args.device,
                )
            else:
                raise ValueError(f"unknown baseline: {baseline}")

            importance_paths: dict[str, str] = {}
            if baseline == "gbm_summary" and extra.get("lightgbm_available"):
                importance_paths = write_gbm_feature_importance(
                    output_dir=args.output_dir,
                    task=task,
                    feature_specs=summary_feature_specs,
                    split_importance=extra.pop("feature_importance_split"),
                    gain_importance=extra.pop("feature_importance_gain"),
                )
            row = result_row(
                run_name=run_name,
                baseline=baseline,
                task=task,
                context_length=args.context_length,
                rollout_horizon=args.rollout_horizon,
                y=y,
                scores=scores,
                masks=masks,
                extra=extra,
            )
            row.update(importance_paths)
            all_rows.append(row)
            json_path = args.output_dir / f"{baseline}_{task}.json"
            pred_path = args.output_dir / f"{baseline}_{task}_predictions.parquet"
            json_path.write_text(json.dumps(json_sanitize(row), indent=2, sort_keys=True) + "\n")
            pq.write_table(pa.Table.from_pylist(prediction_rows(task_metadata, y, scores)), pred_path, compression="zstd")
            LOG.info(
                "baseline=%s task=%s test_auroc=%s test_auprc=%s",
                baseline,
                task,
                f"{row['test_auroc']:.4f}" if math.isfinite(row["test_auroc"]) else "nan",
                f"{row['test_auprc']:.4f}" if math.isfinite(row["test_auprc"]) else "nan",
            )

    summary_path = args.output_dir / f"downstream_ml_baselines_C{args.context_length}_H{args.rollout_horizon}.csv"
    write_summary(summary_path, all_rows)
    LOG.info("wrote summary=%s", summary_path)
    LOG.info("wrote manifest=%s", manifest_path)
    return {"summary": summary_path, "manifest": manifest_path}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--processed-root", type=Path, default=Path("output/mimiciv_2_2_clinjepa_w_units"))
    parser.add_argument("--labels-parquet", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--run-name", default=None)
    parser.add_argument("--context-length", type=int, default=12)
    parser.add_argument("--rollout-horizon", type=int, default=24)
    parser.add_argument("--models", nargs="+", choices=BASELINES, default=BASELINES)
    parser.add_argument("--tasks", nargs="+", choices=TASKS, default=TASKS)
    parser.add_argument("--max-stays", type=int, default=None, help="Optional per-split cap for smoke tests.")
    parser.add_argument("--feature-batch-size", type=int, default=512)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--logistic-max-iter", type=int, default=1000)
    parser.add_argument("--gbm-learning-rate", type=float, default=0.05)
    parser.add_argument("--gbm-max-rounds", type=int, default=2000)
    parser.add_argument("--gbm-early-stopping-rounds", type=int, default=50)
    parser.add_argument("--hidden-dim", type=int, default=128)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--nn-batch-size", type=int, default=512)
    parser.add_argument("--max-epochs", type=int, default=50)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--device", default=None)
    args = parser.parse_args()
    if args.output_dir is None:
        args.output_dir = args.processed_root / "downstream" / "ml_baselines"
    return args


def main() -> int:
    configure_logging()
    args = parse_args()
    run_baselines(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
