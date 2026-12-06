"""Run Block D stay-level downstream probes for one representation file."""

from __future__ import annotations

import argparse
import csv
import json
import logging
import math
import sys
from pathlib import Path
from typing import Any

from ehrwm.downstream.train_probe import FEATURE_ARRAYS, PROBE_MODELS, TASKS, run_probe

LOG = logging.getLogger("ehrwm.downstream.run_benchmark")


def configure_logging() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(name)-36s %(levelname)-8s %(message)s",
        stream=sys.stdout,
    )


def read_manifest(path: Path | None) -> dict[str, Any]:
    if path is None or not path.exists():
        return {}
    return json.loads(path.read_text())


def validate_input_paths(args: argparse.Namespace) -> None:
    required_paths = [
        ("representations npz", args.representations_npz),
        ("metadata parquet", args.metadata_parquet),
        ("labels parquet", args.labels_parquet),
    ]
    if args.representations_manifest is not None:
        required_paths.append(("representations manifest", args.representations_manifest))
    missing = [f"{label}: {path}" for label, path in required_paths if not path.exists()]
    if missing:
        raise FileNotFoundError("required input path(s) are missing:\n  " + "\n  ".join(missing))


def finite_or_blank(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, float) and not math.isfinite(value):
        return ""
    return str(value)


def write_summary(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    columns = [
        "run_name",
        "task",
        "feature_mode",
        "probe_model",
        "context_length",
        "rollout_horizon",
        "n_test",
        "prevalence_test",
        "test_auroc",
        "test_auprc",
        "auroc_ci_low",
        "auroc_ci_high",
        "auprc_ci_low",
        "auprc_ci_high",
    ]
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        for row in rows:
            writer.writerow({column: finite_or_blank(row.get(column)) for column in columns})


def write_lift(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    columns = [
        "run_name",
        "task",
        "probe_model",
        "context_length",
        "rollout_horizon",
        "AUROC_lift_full_minus_hist",
        "AUPRC_lift_full_minus_hist",
    ]
    by_task: dict[str, dict[str, dict[str, Any]]] = {}
    for row in rows:
        by_task.setdefault(str(row["task"]), {})[str(row["feature_mode"])] = row
    lift_rows = []
    for task, modes in sorted(by_task.items()):
        hist = modes.get("hist")
        full = modes.get("full_observed_actions")
        if hist is None or full is None:
            continue
        lift_rows.append(
            {
                "run_name": full["run_name"],
                "task": task,
                "probe_model": full["probe_model"],
                "context_length": full["context_length"],
                "rollout_horizon": full["rollout_horizon"],
                "AUROC_lift_full_minus_hist": (
                    full["test_auroc"] - hist["test_auroc"]
                    if full.get("test_auroc") is not None and hist.get("test_auroc") is not None
                    else None
                ),
                "AUPRC_lift_full_minus_hist": (
                    full["test_auprc"] - hist["test_auprc"]
                    if full.get("test_auprc") is not None and hist.get("test_auprc") is not None
                    else None
                ),
            }
        )
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        for row in lift_rows:
            writer.writerow({column: finite_or_blank(row.get(column)) for column in columns})


def run_benchmark(args: argparse.Namespace) -> dict[str, Path]:
    validate_input_paths(args)
    manifest = read_manifest(args.representations_manifest)
    run_name = args.run_name or manifest.get("run_name") or args.representations_npz.stem
    context_length = args.context_length if args.context_length is not None else manifest.get("context_length")
    rollout_horizon = args.rollout_horizon if args.rollout_horizon is not None else manifest.get("rollout_horizon")
    feature_modes = args.feature_modes
    tasks = args.tasks
    unknown_modes = sorted(set(feature_modes) - set(FEATURE_ARRAYS))
    if unknown_modes:
        raise ValueError(f"unknown feature modes: {unknown_modes}")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, Any]] = []
    for task in tasks:
        for mode in feature_modes:
            try:
                result = run_probe(
                    representations_npz=args.representations_npz,
                    metadata_parquet=args.metadata_parquet,
                    labels_parquet=args.labels_parquet,
                    task=task,
                    feature_mode=mode,
                    output_dir=args.output_dir,
                    run_name=run_name,
                    context_length=context_length,
                    rollout_horizon=rollout_horizon,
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
                rows.append(
                    {
                        "run_name": run_name,
                        "task": task,
                        "feature_mode": mode,
                        "probe_model": args.probe_model,
                        "context_length": context_length,
                        "rollout_horizon": rollout_horizon,
                        "n_test": result["n_test"],
                        "prevalence_test": result["prevalence_test"],
                        "test_auroc": result["test_auroc"],
                        "test_auprc": result["test_auprc"],
                        "auroc_ci_low": None,
                        "auroc_ci_high": None,
                        "auprc_ci_low": None,
                        "auprc_ci_high": None,
                    }
                )
            except Exception as exc:
                LOG.exception("probe failed task=%s mode=%s: %s", task, mode, exc)
                rows.append(
                    {
                        "run_name": run_name,
                        "task": task,
                        "feature_mode": mode,
                        "probe_model": args.probe_model,
                        "context_length": context_length,
                        "rollout_horizon": rollout_horizon,
                        "n_test": 0,
                        "prevalence_test": None,
                        "test_auroc": None,
                        "test_auprc": None,
                        "auroc_ci_low": None,
                        "auroc_ci_high": None,
                        "auprc_ci_low": None,
                        "auprc_ci_high": None,
                        "error": str(exc),
                    }
                )

    probe_suffix = "" if args.probe_model == "mlp" else f"_{args.probe_model}"
    suffix = f"{run_name}_C{context_length}_H{rollout_horizon}_observed_actions{probe_suffix}"
    summary_path = args.output_dir / f"downstream_results_{suffix}.csv"
    lift_path = args.output_dir / f"downstream_lift_{suffix}.csv"
    write_summary(summary_path, rows)
    write_lift(lift_path, rows)
    LOG.info("wrote summary=%s", summary_path)
    LOG.info("wrote lift=%s", lift_path)
    return {"summary": summary_path, "lift": lift_path}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--representations-npz", type=Path, required=True)
    parser.add_argument("--metadata-parquet", type=Path, required=True)
    parser.add_argument("--labels-parquet", type=Path, required=True)
    parser.add_argument("--representations-manifest", type=Path, default=None)
    parser.add_argument("--run-name", default=None)
    parser.add_argument("--context-length", type=int, default=None)
    parser.add_argument("--rollout-horizon", type=int, default=None)
    parser.add_argument("--tasks", nargs="+", choices=TASKS, default=TASKS)
    parser.add_argument(
        "--feature-modes",
        nargs="+",
        choices=sorted(FEATURE_ARRAYS),
        default=["hist", "full_observed_actions"],
    )
    parser.add_argument("--probe-model", choices=PROBE_MODELS, default="mlp")
    parser.add_argument("--output-dir", type=Path, required=True)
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
    run_benchmark(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
