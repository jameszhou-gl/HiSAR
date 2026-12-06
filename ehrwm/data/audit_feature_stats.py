"""Audit structured feature distributions in the Clin-JEPA MIMIC-IV data layer.

This script is intended for encoder design work.  It reads the same
Clin-JEPA-style feature inventory used by ``mimic-code-py/clinjepa_mimiciv.py``
and computes per-(concept, variable) statistics directly from the derived
parquet tables, before the values are rendered into text.
"""

from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import logging
import math
import sys
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import duckdb
import pyarrow as pa
import pyarrow.parquet as pq

from ehrwm.data.clinical_units import lookup_unit

LOG = logging.getLogger("ehrwm.data.audit_feature_stats")


@dataclass(frozen=True)
class FeatureSpec:
    event_kind: str
    concept: str
    variable: str
    label: str
    unit: str
    unit_status: str
    storage_type: str
    value_kind: str


@dataclass(frozen=True)
class FeatureStats:
    event_kind: str
    concept: str
    variable: str
    label: str
    unit: str
    unit_status: str
    storage_type: str
    value_kind: str
    n_rows: int
    n_non_null: int
    missing_rate: float
    approx_n_unique: int | None
    min_value: float | None
    p01: float | None
    p05: float | None
    p25: float | None
    p50: float | None
    p75: float | None
    p95: float | None
    p99: float | None
    max_value: float | None
    mean: float | None
    stddev: float | None
    top_values_json: str


ORDINAL_NUMERIC_FEATURES = {
    ("gcs", "gcs"),
    ("gcs", "gcs_motor"),
    ("gcs", "gcs_verbal"),
    ("gcs", "gcs_eyes"),
    ("kdigo_stages", "aki_stage_creat"),
    ("kdigo_stages", "aki_stage_uo"),
    ("kdigo_stages", "aki_stage_crrt"),
    ("kdigo_stages", "aki_stage"),
    ("kdigo_stages", "aki_stage_smoothed"),
    ("sofa", "sofa_24hours"),
    ("sofa", "respiration_24hours"),
    ("sofa", "coagulation_24hours"),
    ("sofa", "liver_24hours"),
    ("sofa", "cardiovascular_24hours"),
    ("sofa", "cns_24hours"),
    ("sofa", "renal_24hours"),
}


def repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def load_clinjepa_module() -> Any:
    path = repo_root() / "mimic-code-py" / "clinjepa_mimiciv.py"
    spec = importlib.util.spec_from_file_location("ehrwm_clinjepa_mimiciv", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not load module spec for {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def derived_path(processed_root: Path, concept: str) -> Path:
    return processed_root / "derived" / f"mimiciv_derived.{concept}.parquet"


def quote_ident(name: str) -> str:
    return '"' + name.replace('"', '""') + '"'


def sql_literal(value: str) -> str:
    return "'" + value.replace("'", "''") + "'"


def safe_float(value: Any) -> float | None:
    if value is None:
        return None
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    if math.isnan(out) or math.isinf(out):
        return None
    return out


def is_numeric_type(data_type: pa.DataType) -> bool:
    return (
        pa.types.is_integer(data_type)
        or pa.types.is_floating(data_type)
        or pa.types.is_decimal(data_type)
    )


def storage_type(schema: pa.Schema, variable: str) -> str:
    return str(schema.field(variable).type)


def exact_distinct_values(con: duckdb.DuckDBPyConnection, variable: str, limit: int = 64) -> list[str]:
    col = quote_ident(variable)
    rows = con.execute(
        f"""
        SELECT DISTINCT CAST({col} AS VARCHAR) AS value
        FROM src
        WHERE {col} IS NOT NULL
        ORDER BY value
        LIMIT {limit}
        """
    ).fetchall()
    return [row[0] for row in rows]


def classify_value_kind(
    *,
    concept: str,
    variable: str,
    data_type: pa.DataType,
    distinct_values: list[str],
    approx_n_unique: int | None,
) -> str:
    if pa.types.is_string(data_type) or pa.types.is_large_string(data_type):
        return "categorical"
    if not is_numeric_type(data_type):
        return "other"

    normalized = {value.strip().lower() for value in distinct_values}
    if normalized and normalized.issubset({"0", "1", "0.0", "1.0", "false", "true"}):
        return "binary"
    if (concept, variable) in ORDINAL_NUMERIC_FEATURES:
        return "ordinal"
    if pa.types.is_integer(data_type) and approx_n_unique is not None and approx_n_unique <= 32:
        return "ordinal"
    return "continuous"


def top_values(
    con: duckdb.DuckDBPyConnection,
    variable: str,
    *,
    top_k: int,
    max_value_chars: int,
) -> list[dict[str, Any]]:
    col = quote_ident(variable)
    rows = con.execute(
        f"""
        SELECT CAST({col} AS VARCHAR) AS value, COUNT(*) AS n
        FROM src
        WHERE {col} IS NOT NULL
        GROUP BY 1
        ORDER BY n DESC, value
        LIMIT {int(top_k)}
        """
    ).fetchall()
    output = []
    for value, count in rows:
        value = "" if value is None else str(value)
        if len(value) > max_value_chars:
            value = value[: max_value_chars - 3] + "..."
        output.append({"value": value, "n": int(count)})
    return output


def numeric_stats(con: duckdb.DuckDBPyConnection, variable: str) -> dict[str, Any]:
    col = quote_ident(variable)
    return con.execute(
        f"""
        SELECT
            COUNT(*)::BIGINT AS n_rows,
            COUNT({col})::BIGINT AS n_non_null,
            approx_count_distinct({col})::BIGINT AS approx_n_unique,
            MIN(CAST({col} AS DOUBLE)) AS min_value,
            quantile_cont(CAST({col} AS DOUBLE), 0.01) AS p01,
            quantile_cont(CAST({col} AS DOUBLE), 0.05) AS p05,
            quantile_cont(CAST({col} AS DOUBLE), 0.25) AS p25,
            quantile_cont(CAST({col} AS DOUBLE), 0.50) AS p50,
            quantile_cont(CAST({col} AS DOUBLE), 0.75) AS p75,
            quantile_cont(CAST({col} AS DOUBLE), 0.95) AS p95,
            quantile_cont(CAST({col} AS DOUBLE), 0.99) AS p99,
            MAX(CAST({col} AS DOUBLE)) AS max_value,
            AVG(CAST({col} AS DOUBLE)) AS mean,
            STDDEV_SAMP(CAST({col} AS DOUBLE)) AS stddev
        FROM src
        """
    ).fetchone()


def nonnumeric_stats(con: duckdb.DuckDBPyConnection, variable: str) -> dict[str, Any]:
    col = quote_ident(variable)
    row = con.execute(
        f"""
        SELECT
            COUNT(*)::BIGINT AS n_rows,
            COUNT({col})::BIGINT AS n_non_null,
            approx_count_distinct({col})::BIGINT AS approx_n_unique
        FROM src
        """
    ).fetchone()
    return {
        "n_rows": int(row[0]),
        "n_non_null": int(row[1]),
        "approx_n_unique": int(row[2]) if row[2] is not None else None,
        "min_value": None,
        "p01": None,
        "p05": None,
        "p25": None,
        "p50": None,
        "p75": None,
        "p95": None,
        "p99": None,
        "max_value": None,
        "mean": None,
        "stddev": None,
    }


def audit_feature_stats(
    *,
    processed_root: Path,
    output_dir: Path,
    top_k: int,
    max_value_chars: int,
) -> tuple[list[FeatureStats], dict[str, Any]]:
    module = load_clinjepa_module()
    observation_tables: dict[str, tuple[str, ...]] = module.OBSERVATION_TABLES
    action_tables: dict[str, tuple[str, ...]] = module.ACTION_TABLES
    labels: dict[str, str] = module.LABELS

    rows: list[FeatureStats] = []
    con = duckdb.connect()
    try:
        for event_kind, concept_tables in [
            ("state", observation_tables),
            ("action", action_tables),
        ]:
            for concept, variables in concept_tables.items():
                path = derived_path(processed_root, concept)
                if not path.exists():
                    raise FileNotFoundError(path)
                schema = pq.ParquetFile(path).schema_arrow
                con.execute(
                    f"CREATE OR REPLACE VIEW src AS SELECT * FROM read_parquet({sql_literal(str(path))})"
                )
                for variable in variables:
                    if variable not in schema.names:
                        raise KeyError(f"{variable} not found in {path}")
                    data_type = schema.field(variable).type
                    unit_info = lookup_unit(concept, variable)
                    storage = storage_type(schema, variable)
                    if is_numeric_type(data_type):
                        stat_row = numeric_stats(con, variable)
                        stats = {
                            "n_rows": int(stat_row[0]),
                            "n_non_null": int(stat_row[1]),
                            "approx_n_unique": int(stat_row[2]) if stat_row[2] is not None else None,
                            "min_value": safe_float(stat_row[3]),
                            "p01": safe_float(stat_row[4]),
                            "p05": safe_float(stat_row[5]),
                            "p25": safe_float(stat_row[6]),
                            "p50": safe_float(stat_row[7]),
                            "p75": safe_float(stat_row[8]),
                            "p95": safe_float(stat_row[9]),
                            "p99": safe_float(stat_row[10]),
                            "max_value": safe_float(stat_row[11]),
                            "mean": safe_float(stat_row[12]),
                            "stddev": safe_float(stat_row[13]),
                        }
                    else:
                        stats = nonnumeric_stats(con, variable)
                    distinct_values = exact_distinct_values(con, variable)
                    value_kind = classify_value_kind(
                        concept=concept,
                        variable=variable,
                        data_type=data_type,
                        distinct_values=distinct_values,
                        approx_n_unique=stats["approx_n_unique"],
                    )
                    n_rows = int(stats["n_rows"])
                    n_non_null = int(stats["n_non_null"])
                    rows.append(
                        FeatureStats(
                            event_kind=event_kind,
                            concept=concept,
                            variable=variable,
                            label=labels.get(variable, variable.replace("_", " ").title()),
                            unit=unit_info.display_unit or "",
                            unit_status=unit_info.status,
                            storage_type=storage,
                            value_kind=value_kind,
                            n_rows=n_rows,
                            n_non_null=n_non_null,
                            missing_rate=(1.0 - n_non_null / n_rows) if n_rows else 0.0,
                            approx_n_unique=stats["approx_n_unique"],
                            min_value=stats["min_value"],
                            p01=stats["p01"],
                            p05=stats["p05"],
                            p25=stats["p25"],
                            p50=stats["p50"],
                            p75=stats["p75"],
                            p95=stats["p95"],
                            p99=stats["p99"],
                            max_value=stats["max_value"],
                            mean=stats["mean"],
                            stddev=stats["stddev"],
                            top_values_json=json.dumps(
                                top_values(
                                    con,
                                    variable,
                                    top_k=top_k,
                                    max_value_chars=max_value_chars,
                                ),
                                sort_keys=True,
                            ),
                        )
                    )
    finally:
        con.close()

    by_kind = Counter(row.value_kind for row in rows)
    by_event_kind = Counter(row.event_kind for row in rows)
    by_concept = Counter(row.concept for row in rows)
    summary = {
        "processed_root": str(processed_root),
        "n_concept_variable_pairs": len(rows),
        "n_unique_variable_names": len({row.variable for row in rows}),
        "by_event_kind": dict(sorted(by_event_kind.items())),
        "by_value_kind": dict(sorted(by_kind.items())),
        "by_concept": dict(sorted(by_concept.items())),
        "continuous_fraction": by_kind.get("continuous", 0) / len(rows) if rows else 0.0,
        "discrete_fraction": (
            sum(by_kind.get(name, 0) for name in ["binary", "categorical", "ordinal"])
            / len(rows)
            if rows
            else 0.0
        ),
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    return rows, summary


def write_csv(path: Path, rows: list[FeatureStats]) -> None:
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(asdict(rows[0]).keys()))
        writer.writeheader()
        for row in rows:
            writer.writerow(asdict(row))


def configure_logging() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(name)-28s %(levelname)-8s %(message)s",
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--processed-root",
        type=Path,
        default=Path("output/mimiciv_2_2_clinjepa_w_units"),
        help="Processed root containing derived/mimiciv_derived.*.parquet.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Directory for feature_stats.csv and feature_stats_summary.json.",
    )
    parser.add_argument("--top-k", type=int, default=10)
    parser.add_argument("--max-value-chars", type=int, default=80)
    return parser.parse_args()


def main() -> int:
    configure_logging()
    args = parse_args()
    processed_root = args.processed_root.expanduser().resolve()
    output_dir = (
        args.output_dir.expanduser().resolve()
        if args.output_dir is not None
        else processed_root / "feature_stats"
    )
    LOG.info("auditing feature stats processed_root=%s", processed_root)
    rows, summary = audit_feature_stats(
        processed_root=processed_root,
        output_dir=output_dir,
        top_k=args.top_k,
        max_value_chars=args.max_value_chars,
    )
    stats_csv = output_dir / "feature_stats.csv"
    summary_json = output_dir / "feature_stats_summary.json"
    write_csv(stats_csv, rows)
    summary_json.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    LOG.info("wrote %s rows=%d", stats_csv, len(rows))
    LOG.info("wrote %s", summary_json)
    LOG.info("summary=%s", summary)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
