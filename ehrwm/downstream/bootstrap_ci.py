"""Bootstrap confidence intervals for downstream binary metrics."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np

from ehrwm.downstream.train_probe import auprc, auroc


@dataclass(frozen=True)
class BootstrapCIConfig:
    samples: int = 1000
    seed: int = 0
    confidence: float = 0.95
    min_valid: int = 20


def binary_metric_ci(
    y_true: np.ndarray,
    y_score: np.ndarray,
    *,
    config: BootstrapCIConfig | None = None,
) -> dict[str, Any]:
    """Return percentile bootstrap CIs over stay-level binary predictions.

    Samples with one observed class are skipped because AUROC is undefined.
    AUPRC is computed on the same valid bootstrap samples so both intervals
    describe the same resampling distribution.
    """

    cfg = config or BootstrapCIConfig()
    y = np.asarray(y_true, dtype=np.int64).reshape(-1)
    score = np.asarray(y_score, dtype=np.float64).reshape(-1)
    if y.shape[0] != score.shape[0]:
        raise ValueError(f"y_true and y_score length mismatch: {y.shape[0]} != {score.shape[0]}")
    n = int(y.shape[0])
    out: dict[str, Any] = {
        "auroc_ci_low": math.nan,
        "auroc_ci_high": math.nan,
        "auprc_ci_low": math.nan,
        "auprc_ci_high": math.nan,
        "n_bootstrap": int(cfg.samples),
        "n_bootstrap_valid": 0,
    }
    if n == 0 or cfg.samples <= 0:
        return out

    alpha = 1.0 - float(cfg.confidence)
    low_pct = 100.0 * alpha / 2.0
    high_pct = 100.0 * (1.0 - alpha / 2.0)
    rng = np.random.default_rng(int(cfg.seed))
    aurocs: list[float] = []
    auprcs: list[float] = []
    for _ in range(int(cfg.samples)):
        index = rng.integers(0, n, size=n)
        yy = y[index]
        if np.unique(yy).size < 2:
            continue
        ss = score[index]
        auc = auroc(yy, ss)
        ap = auprc(yy, ss)
        if math.isfinite(auc) and math.isfinite(ap):
            aurocs.append(float(auc))
            auprcs.append(float(ap))

    valid = len(aurocs)
    out["n_bootstrap_valid"] = int(valid)
    if valid < int(cfg.min_valid):
        return out
    out.update(
        {
            "auroc_ci_low": float(np.percentile(aurocs, low_pct)),
            "auroc_ci_high": float(np.percentile(aurocs, high_pct)),
            "auprc_ci_low": float(np.percentile(auprcs, low_pct)),
            "auprc_ci_high": float(np.percentile(auprcs, high_pct)),
        }
    )
    return out


def test_split_ci_from_prediction_rows(
    rows: list[dict[str, Any]],
    *,
    config: BootstrapCIConfig | None = None,
) -> dict[str, Any]:
    """Compute bootstrap CIs from prediction parquet rows."""

    test = [row for row in rows if str(row.get("split")) == "test"]
    y_true = np.asarray([int(row["y_true"]) for row in test], dtype=np.int64)
    y_score = np.asarray([float(row["y_score"]) for row in test], dtype=np.float64)
    return binary_metric_ci(y_true, y_score, config=config)
