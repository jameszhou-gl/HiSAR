"""Add bootstrap 95% CIs to existing Block D result CSVs."""

from __future__ import annotations

import argparse
import csv
import logging
import math
import sys
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq

from ehrwm.downstream.bootstrap_ci import BootstrapCIConfig, test_split_ci_from_prediction_rows

LOG = logging.getLogger("ehrwm.downstream.add_bootstrap_cis")


CI_COLUMNS = [
    "auroc_ci_low",
    "auroc_ci_high",
    "auprc_ci_low",
    "auprc_ci_high",
    "n_bootstrap",
    "n_bootstrap_valid",
]


def configure_logging() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(name)-36s %(levelname)-8s %(message)s",
        stream=sys.stdout,
    )


def finite_or_blank(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, float) and not math.isfinite(value):
        return ""
    return str(value)


def probe_prediction_path(row: dict[str, str], predictions_dir: Path) -> Path:
    run_name = row["run_name"]
    task = row["task"]
    feature_mode = row["feature_mode"]
    probe_model = row.get("probe_model") or "mlp"
    suffix = "" if probe_model == "mlp" else f"_{probe_model}"
    return predictions_dir / f"probe_{run_name}_{task}_{feature_mode}{suffix}_predictions.parquet"


def ml_baseline_prediction_path(row: dict[str, str], predictions_dir: Path) -> Path:
    baseline = row["baseline"]
    task = row["task"]
    return predictions_dir / f"{baseline}_{task}_predictions.parquet"


def resolve_prediction_path(row: dict[str, str], predictions_dir: Path) -> Path:
    if row.get("predictions_path"):
        path = Path(row["predictions_path"])
        return path if path.is_absolute() else predictions_dir / path
    if row.get("baseline"):
        return ml_baseline_prediction_path(row, predictions_dir)
    return probe_prediction_path(row, predictions_dir)


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def write_csv(path: Path, rows: list[dict[str, Any]], base_columns: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    columns = list(base_columns)
    for column in CI_COLUMNS:
        if column not in columns:
            columns.append(column)
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        for row in rows:
            writer.writerow({column: finite_or_blank(row.get(column)) for column in columns})


def add_bootstrap_cis(args: argparse.Namespace) -> Path:
    rows = read_csv(args.results_csv)
    if not rows:
        raise RuntimeError(f"empty results CSV: {args.results_csv}")
    predictions_dir = args.predictions_dir or args.results_csv.parent
    cfg = BootstrapCIConfig(
        samples=args.bootstrap_samples,
        seed=args.bootstrap_seed,
        confidence=args.confidence,
        min_valid=args.min_valid_bootstrap,
    )
    out_rows: list[dict[str, Any]] = []
    for row in rows:
        pred_path = resolve_prediction_path(row, predictions_dir)
        if not pred_path.exists():
            LOG.warning("missing prediction file for task=%s row=%s path=%s", row.get("task"), row, pred_path)
            ci = {
                "auroc_ci_low": math.nan,
                "auroc_ci_high": math.nan,
                "auprc_ci_low": math.nan,
                "auprc_ci_high": math.nan,
                "n_bootstrap": int(cfg.samples),
                "n_bootstrap_valid": 0,
            }
        else:
            ci = test_split_ci_from_prediction_rows(pq.read_table(pred_path).to_pylist(), config=cfg)
            LOG.info(
                "CI task=%s mode=%s valid=%s/%s",
                row.get("task"),
                row.get("feature_mode") or row.get("baseline"),
                ci["n_bootstrap_valid"],
                ci["n_bootstrap"],
            )
        out_rows.append({**row, **ci})

    output_csv = args.output_csv or args.results_csv.with_name(args.results_csv.stem + "_with_ci.csv")
    write_csv(output_csv, out_rows, list(rows[0].keys()))
    LOG.info("wrote %s", output_csv)
    return output_csv


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-csv", type=Path, required=True)
    parser.add_argument("--predictions-dir", type=Path, default=None)
    parser.add_argument("--output-csv", type=Path, default=None)
    parser.add_argument("--bootstrap-samples", type=int, default=1000)
    parser.add_argument("--bootstrap-seed", type=int, default=0)
    parser.add_argument("--confidence", type=float, default=0.95)
    parser.add_argument("--min-valid-bootstrap", type=int, default=20)
    return parser.parse_args()


def main() -> int:
    configure_logging()
    args = parse_args()
    add_bootstrap_cis(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
