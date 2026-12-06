"""Train shallow stay-level probes on frozen EHRWM representations."""

from __future__ import annotations

import argparse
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

LOG = logging.getLogger("ehrwm.downstream.train_probe")

TASKS = [
    "hospital_mortality",
    "true_icu_mortality",
    "mortality_7d",
    "mortality_14d",
    "mortality_30d",
    "mortality_90d",
    "prolonged_icu_stay_7d",
    "sepsis_ever",
]

FEATURE_ARRAYS = {
    "hist": "z_hist",
    "full_observed_actions": "z_full_observed_actions",
    "future_observed_actions_only": "z_fut_observed_actions",
}

PROBE_MODELS = ["mlp", "l2_logistic", "lightgbm"]


def configure_logging() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(name)-36s %(levelname)-8s %(message)s",
        stream=sys.stdout,
    )


class MLPProbe(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int, dropout: float) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


def rankdata_average_ties(values: np.ndarray) -> np.ndarray:
    order = np.argsort(values, kind="mergesort")
    ranks = np.empty(values.shape[0], dtype=np.float64)
    sorted_values = values[order]
    start = 0
    while start < values.shape[0]:
        end = start + 1
        while end < values.shape[0] and sorted_values[end] == sorted_values[start]:
            end += 1
        avg_rank = 0.5 * (start + 1 + end)
        ranks[order[start:end]] = avg_rank
        start = end
    return ranks


def auroc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    y = y_true.astype(np.int64)
    n_pos = int(y.sum())
    n_neg = int(y.shape[0] - n_pos)
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    ranks = rankdata_average_ties(y_score.astype(np.float64))
    sum_pos = float(ranks[y == 1].sum())
    return (sum_pos - n_pos * (n_pos + 1) / 2.0) / float(n_pos * n_neg)


def auprc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    y = y_true.astype(np.int64)
    n_pos = int(y.sum())
    if n_pos == 0:
        return float("nan")
    order = np.argsort(-y_score, kind="mergesort")
    y_sorted = y[order]
    tp = np.cumsum(y_sorted)
    fp = np.cumsum(1 - y_sorted)
    precision = tp / np.maximum(tp + fp, 1)
    recall = tp / n_pos
    recall_prev = np.concatenate([[0.0], recall[:-1]])
    return float(np.sum((recall - recall_prev) * precision))


def sigmoid_np(logits: np.ndarray) -> np.ndarray:
    logits = np.clip(logits, -80.0, 80.0)
    return 1.0 / (1.0 + np.exp(-logits))


def metric_dict(y_true: np.ndarray, y_score: np.ndarray) -> dict[str, float]:
    if y_true.size == 0:
        return {"n": 0.0, "prevalence": float("nan"), "auroc": float("nan"), "auprc": float("nan")}
    return {
        "n": float(y_true.size),
        "prevalence": float(y_true.mean()),
        "auroc": auroc(y_true, y_score),
        "auprc": auprc(y_true, y_score),
    }


def read_parquet_rows(path: Path) -> list[dict[str, Any]]:
    return pq.read_table(path).to_pylist()


def load_joined_data(
    *,
    representations_npz: Path,
    metadata_parquet: Path,
    labels_parquet: Path,
    task: str,
    feature_mode: str,
) -> tuple[np.ndarray, np.ndarray, list[dict[str, Any]]]:
    if feature_mode not in FEATURE_ARRAYS:
        raise ValueError(f"unknown feature_mode={feature_mode!r}; expected one of {sorted(FEATURE_ARRAYS)}")
    arrays = np.load(representations_npz)
    feature_key = FEATURE_ARRAYS[feature_mode]
    if feature_key not in arrays:
        raise KeyError(f"{representations_npz} does not contain array {feature_key!r}")
    features = arrays[feature_key].astype(np.float32, copy=False)
    metadata = read_parquet_rows(metadata_parquet)
    labels = {int(row["stay_id"]): row for row in read_parquet_rows(labels_parquet)}
    x_rows: list[np.ndarray] = []
    y_rows: list[int] = []
    out_meta: list[dict[str, Any]] = []
    for index, row in enumerate(metadata):
        label = labels.get(int(row["stay_id"]))
        if label is None:
            continue
        value = label.get(task)
        if value is None:
            continue
        x_rows.append(features[index])
        y_rows.append(int(value))
        out_meta.append(
            {
                "row_id": int(row.get("row_id", index)),
                "subject_id": int(row["subject_id"]),
                "hadm_id": int(row["hadm_id"]),
                "stay_id": int(row["stay_id"]),
                "split": str(row["split"]),
            }
        )
    if not x_rows:
        raise RuntimeError(f"no joined rows for task={task} feature_mode={feature_mode}")
    return np.stack(x_rows).astype(np.float32), np.asarray(y_rows, dtype=np.float32), out_meta


def standardize_by_train(x: np.ndarray, train_mask: np.ndarray) -> tuple[np.ndarray, dict[str, float]]:
    mean = x[train_mask].mean(axis=0, keepdims=True)
    std = x[train_mask].std(axis=0, keepdims=True)
    std = np.where(std < 1e-6, 1.0, std)
    out = (x - mean) / std
    return out.astype(np.float32), {
        "feature_mean_abs_mean": float(np.abs(mean).mean()),
        "feature_std_mean": float(std.mean()),
    }


def make_loader(x: np.ndarray, y: np.ndarray, *, batch_size: int, shuffle: bool) -> DataLoader:
    dataset = TensorDataset(torch.from_numpy(x.astype(np.float32)), torch.from_numpy(y.astype(np.float32)))
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle)


@torch.no_grad()
def predict(model: nn.Module, x: np.ndarray, *, batch_size: int, device: torch.device) -> np.ndarray:
    model.eval()
    scores: list[np.ndarray] = []
    y_dummy = np.zeros(x.shape[0], dtype=np.float32)
    for xb, _yb in make_loader(x, y_dummy, batch_size=batch_size, shuffle=False):
        logits = model(xb.to(device)).detach().float().cpu().numpy()
        scores.append(sigmoid_np(logits))
    return np.concatenate(scores) if scores else np.empty((0,), dtype=np.float32)


def fit_l2_logistic_probe(
    x: np.ndarray,
    y: np.ndarray,
    masks: dict[str, np.ndarray],
    *,
    seed: int,
    max_iter: int,
) -> tuple[np.ndarray, dict[str, Any], dict[str, float]]:
    from sklearn.linear_model import LogisticRegression

    x_std, standardization = standardize_by_train(x, masks["train"])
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
        "max_iter": int(max_iter),
        "n_iter": int(np.max(model.n_iter_)),
    }, standardization


def fit_lightgbm_probe(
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
    except ModuleNotFoundError as exc:
        raise ModuleNotFoundError(
            "LightGBM probe requested, but lightgbm is not installed. "
            "Install the downstream extra or run in the facilitate-meds env with lightgbm."
        ) from exc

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
    return scores, {
        "estimator": "lightgbm.LGBMClassifier",
        "best_iteration": int(getattr(model, "best_iteration_", 0) or max_rounds),
        "learning_rate": float(learning_rate),
        "max_rounds": int(max_rounds),
        "early_stopping_rounds": int(early_stopping_rounds),
    }


def json_sanitize(value: Any) -> Any:
    if isinstance(value, dict):
        return {key: json_sanitize(val) for key, val in value.items()}
    if isinstance(value, list):
        return [json_sanitize(val) for val in value]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        value = float(value)
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def run_probe(
    *,
    representations_npz: Path,
    metadata_parquet: Path,
    labels_parquet: Path,
    task: str,
    feature_mode: str,
    output_dir: Path,
    run_name: str | None = None,
    context_length: int | None = None,
    rollout_horizon: int | None = None,
    hidden_dim: int = 256,
    dropout: float = 0.1,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    batch_size: int = 256,
    max_epochs: int = 50,
    patience: int = 5,
    probe_model: str = "mlp",
    logistic_max_iter: int = 1000,
    lightgbm_learning_rate: float = 0.05,
    lightgbm_max_rounds: int = 2000,
    lightgbm_early_stopping_rounds: int = 50,
    seed: int = 17,
    device: str | None = None,
) -> dict[str, Any]:
    if task not in TASKS:
        raise ValueError(f"unknown task={task!r}; expected one of {TASKS}")
    if probe_model not in PROBE_MODELS:
        raise ValueError(f"unknown probe_model={probe_model!r}; expected one of {PROBE_MODELS}")
    torch.manual_seed(seed)
    np.random.seed(seed)
    output_dir.mkdir(parents=True, exist_ok=True)
    device_obj = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))

    x, y, meta = load_joined_data(
        representations_npz=representations_npz,
        metadata_parquet=metadata_parquet,
        labels_parquet=labels_parquet,
        task=task,
        feature_mode=feature_mode,
    )
    splits = np.asarray([row["split"] for row in meta])
    masks = {split: splits == split for split in ["train", "val", "test"]}
    if masks["train"].sum() == 0 or masks["val"].sum() == 0 or masks["test"].sum() == 0:
        raise RuntimeError(f"need train/val/test rows after join; counts={ {k: int(v.sum()) for k, v in masks.items()} }")
    if np.unique(y[masks["train"]]).size < 2:
        raise RuntimeError(f"training split for task={task} has only one class")

    if probe_model == "mlp":
        x, standardization = standardize_by_train(x, masks["train"])
        model = MLPProbe(x.shape[1], hidden_dim=hidden_dim, dropout=dropout).to(device_obj)
        optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
        loss_fn = nn.BCEWithLogitsLoss()
        train_loader = make_loader(x[masks["train"]], y[masks["train"]], batch_size=batch_size, shuffle=True)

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
                logits = model(xb)
                loss = loss_fn(logits, yb)
                loss.backward()
                optimizer.step()
                total_loss += float(loss.detach().cpu().item()) * int(yb.numel())
                total_n += int(yb.numel())
            val_scores = predict(model, x[masks["val"]], batch_size=batch_size, device=device_obj)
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
        scores_all = predict(model, x, batch_size=batch_size, device=device_obj)
        estimator = "MLPProbe"
        probe_extra: dict[str, Any] = {}
    elif probe_model == "l2_logistic":
        scores_all, probe_extra, standardization = fit_l2_logistic_probe(
            x,
            y,
            masks,
            seed=seed,
            max_iter=logistic_max_iter,
        )
        history = []
        best_epoch = int(probe_extra["n_iter"])
        estimator = str(probe_extra["estimator"])
    else:
        scores_all, lightgbm_extra = fit_lightgbm_probe(
            x,
            y,
            masks,
            seed=seed,
            learning_rate=lightgbm_learning_rate,
            max_rounds=lightgbm_max_rounds,
            early_stopping_rounds=lightgbm_early_stopping_rounds,
        )
        standardization = {"note": "LightGBM probe uses raw representation features without standardization."}
        history = []
        best_epoch = int(lightgbm_extra["best_iteration"])
        estimator = str(lightgbm_extra["estimator"])
        probe_extra = lightgbm_extra
    metrics_by_split = {
        split: metric_dict(y[mask].astype(np.int64), scores_all[mask])
        for split, mask in masks.items()
    }
    predictions = []
    for row, y_true, y_score in zip(meta, y.astype(np.int64).tolist(), scores_all.tolist(), strict=True):
        predictions.append(
            {
                "stay_id": int(row["stay_id"]),
                "split": str(row["split"]),
                "y_true": int(y_true),
                "y_score": float(y_score),
            }
        )

    run = run_name or representations_npz.stem.replace("representations_", "", 1)
    result = {
        "run_name": run,
        "task": task,
        "feature_mode": feature_mode,
        "probe_model": probe_model,
        "estimator": estimator,
        "context_length": context_length,
        "rollout_horizon": rollout_horizon,
        "best_epoch": best_epoch,
        "n_train": int(masks["train"].sum()),
        "n_val": int(masks["val"].sum()),
        "n_test": int(masks["test"].sum()),
        "prevalence_train": metrics_by_split["train"]["prevalence"],
        "prevalence_val": metrics_by_split["val"]["prevalence"],
        "prevalence_test": metrics_by_split["test"]["prevalence"],
        "val_auroc": metrics_by_split["val"]["auroc"],
        "val_auprc": metrics_by_split["val"]["auprc"],
        "test_auroc": metrics_by_split["test"]["auroc"],
        "test_auprc": metrics_by_split["test"]["auprc"],
        "metrics_by_split": metrics_by_split,
        "standardization": standardization,
        "history": history,
    }
    if probe_extra:
        result.update(probe_extra)
    probe_suffix = "" if probe_model == "mlp" else f"_{probe_model}"
    json_path = output_dir / f"probe_{run}_{task}_{feature_mode}{probe_suffix}.json"
    pred_path = output_dir / f"probe_{run}_{task}_{feature_mode}{probe_suffix}_predictions.parquet"
    json_path.write_text(json.dumps(json_sanitize(result), indent=2, sort_keys=True) + "\n")
    pq.write_table(pa.Table.from_pylist(predictions), pred_path, compression="zstd")
    LOG.info(
        "task=%s mode=%s probe=%s test_auroc=%s test_auprc=%s best_epoch=%d",
        task,
        feature_mode,
        probe_model,
        f"{result['test_auroc']:.4f}" if math.isfinite(result["test_auroc"]) else "nan",
        f"{result['test_auprc']:.4f}" if math.isfinite(result["test_auprc"]) else "nan",
        best_epoch,
    )
    result["json_path"] = str(json_path)
    result["predictions_path"] = str(pred_path)
    return json_sanitize(result)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--representations-npz", type=Path, required=True)
    parser.add_argument("--metadata-parquet", type=Path, required=True)
    parser.add_argument("--labels-parquet", type=Path, required=True)
    parser.add_argument("--task", choices=TASKS, required=True)
    parser.add_argument("--feature-mode", choices=sorted(FEATURE_ARRAYS), required=True)
    parser.add_argument("--probe-model", choices=PROBE_MODELS, default="mlp")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--run-name", default=None)
    parser.add_argument("--context-length", type=int, default=None)
    parser.add_argument("--rollout-horizon", type=int, default=None)
    parser.add_argument("--hidden-dim", type=int, default=256)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--max-epochs", type=int, default=50)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--logistic-max-iter", type=int, default=1000)
    parser.add_argument("--lightgbm-learning-rate", type=float, default=0.05)
    parser.add_argument("--lightgbm-max-rounds", type=int, default=2000)
    parser.add_argument("--lightgbm-early-stopping-rounds", type=int, default=50)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--device", default=None)
    return parser.parse_args()


def main() -> int:
    configure_logging()
    args = parse_args()
    run_probe(
        representations_npz=args.representations_npz,
        metadata_parquet=args.metadata_parquet,
        labels_parquet=args.labels_parquet,
        task=args.task,
        feature_mode=args.feature_mode,
        output_dir=args.output_dir,
        run_name=args.run_name,
        context_length=args.context_length,
        rollout_horizon=args.rollout_horizon,
        hidden_dim=args.hidden_dim,
        dropout=args.dropout,
        lr=args.lr,
        weight_decay=args.weight_decay,
        batch_size=args.batch_size,
        max_epochs=args.max_epochs,
        patience=args.patience,
        probe_model=args.probe_model,
        logistic_max_iter=args.logistic_max_iter,
        lightgbm_learning_rate=args.lightgbm_learning_rate,
        lightgbm_max_rounds=args.lightgbm_max_rounds,
        lightgbm_early_stopping_rounds=args.lightgbm_early_stopping_rounds,
        seed=args.seed,
        device=args.device,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
