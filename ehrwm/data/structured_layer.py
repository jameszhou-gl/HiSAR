"""Build structured hourly EHR artifacts beside the text trajectory layer.

This module is intentionally additive: it reads the existing Clin-JEPA-style
``derived/`` and ``final/`` parquet outputs and writes a new ``structured/``
directory.  The text artifacts used by v7/v9 are not modified.
"""

from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import logging
import math
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterable

import duckdb
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from numpy.lib.format import open_memmap

from ehrwm.data.clinical_units import lookup_unit

LOG = logging.getLogger("ehrwm.data.structured_layer")


LAB_MEASUREMENT_CONCEPTS = {
    "bg",
    "blood_differential",
    "cardiac_marker",
    "chemistry",
    "coagulation",
    "complete_blood_count",
    "enzyme",
    "inflammation",
}
BEDside_MEASUREMENT_CONCEPTS = {
    "height",
    "oxygen_delivery",
    "rhythm",
    "urine_output",
    "urine_output_rate",
    "vitalsign",
    "weight_durations",
}
SCORE_CONCEPTS = {"gcs", "sofa"}
ORGAN_FAILURE_CONCEPTS = {"kdigo_stages"}
MEDICATION_ACTION_CONCEPTS = {
    "antibiotic",
    "neuroblock",
    "norepinephrine_equivalent_dose",
    "vasoactive_agent",
}
TREATMENT_ACTION_CONCEPTS = {
    "crrt",
    "invasive_line",
    "rrt",
    "ventilation",
    "ventilator_setting",
}


@dataclass(frozen=True)
class StructuredPaths:
    processed_root: Path
    final_dir: Path
    derived_dir: Path
    structured_dir: Path
    feature_metadata: Path
    normalization_stats: Path
    categorical_vocab: Path
    hourly_values: Path
    stats_json: Path


# Dense per-(stay, hour) memmap store file names (written beside hourly_values).
# These let the training dataset read O(window) rows without materializing the
# whole sparse hourly table in CPU memory (see ehrwm/data/structured_dataset.py).
DENSE_VALUES = "dense_values.npy"
DENSE_OBSERVED = "dense_observed.npy"
DENSE_COUNT = "dense_count.npy"
DENSE_CATID = "dense_category_value_id.npy"
DENSE_INDEX = "dense_index.npz"
DENSE_META = "dense_meta.json"


@dataclass(frozen=True)
class FeatureMeta:
    feature_id: int
    local_feature_id: int
    event_kind: str
    concept: str
    variable: str
    label: str
    unit: str
    unit_status: str
    storage_type: str
    value_kind: str
    category: str
    role: str
    concept_id: int
    category_id: int
    type_id: int
    role_id: int
    unit_id: int


@dataclass(frozen=True)
class NormalizationStat:
    feature_id: int
    center: float
    scale: float
    clip_min: float
    clip_max: float
    mean: float | None
    stddev: float | None
    p01: float | None
    p50: float | None
    p99: float | None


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


def resolve_paths(
    processed_root: Path,
    output_dir: Path | None = None,
    final_dir_name: str = "final",
) -> StructuredPaths:
    processed_root = processed_root.expanduser().resolve()
    structured_dir = (output_dir or processed_root / "structured").expanduser().resolve()
    return StructuredPaths(
        processed_root=processed_root,
        final_dir=processed_root / final_dir_name,
        derived_dir=processed_root / "derived",
        structured_dir=structured_dir,
        feature_metadata=structured_dir / "feature_metadata.parquet",
        normalization_stats=structured_dir / "normalization_stats.parquet",
        categorical_vocab=structured_dir / "categorical_vocab.parquet",
        hourly_values=structured_dir / "hourly_values.parquet",
        stats_json=structured_dir / "structured_layer_stats.json",
    )


def sql_path(path: Path) -> str:
    return str(path).replace("'", "''")


def quote_ident(name: str) -> str:
    return '"' + name.replace('"', '""') + '"'


def sql_string(value: str) -> str:
    return "'" + value.replace("'", "''") + "'"


def derived_path(paths: StructuredPaths, table_name: str) -> Path:
    return paths.derived_dir / f"mimiciv_derived.{table_name}.parquet"


def read_feature_stats(processed_root: Path) -> dict[tuple[str, str, str], dict[str, str]]:
    path = processed_root / "feature_stats" / "feature_stats.csv"
    if not path.exists():
        LOG.warning("feature stats not found at %s; using schema/unit fallbacks", path)
        return {}
    with path.open("r", encoding="utf-8") as handle:
        return {
            (row["event_kind"], row["concept"], row["variable"]): row
            for row in csv.DictReader(handle)
        }


def safe_float(value: Any) -> float | None:
    if value in (None, ""):
        return None
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    if math.isnan(out) or math.isinf(out):
        return None
    return out


def feature_category(event_kind: str, concept: str) -> str:
    if event_kind == "action":
        if concept in MEDICATION_ACTION_CONCEPTS:
            return "medication_action"
        if concept in TREATMENT_ACTION_CONCEPTS:
            return "treatment_action"
        return "action"
    if concept in LAB_MEASUREMENT_CONCEPTS:
        return "lab_measurement"
    if concept in BEDside_MEASUREMENT_CONCEPTS:
        return "bedside_measurement"
    if concept in SCORE_CONCEPTS:
        return "score"
    if concept in ORGAN_FAILURE_CONCEPTS:
        return "organfailure"
    return "observation"


def feature_role(event_kind: str, concept: str) -> str:
    if event_kind == "action":
        if concept in {"ventilator_setting"}:
            return "action_context"
        return "action"
    return "observation"


def storage_type_for(paths: StructuredPaths, table_name: str, variable: str) -> str:
    path = derived_path(paths, table_name)
    if not path.exists():
        return "unknown"
    schema = pq.ParquetFile(path).schema_arrow
    if variable not in schema.names:
        return "missing"
    return str(schema.field(variable).type)


def infer_value_kind(storage_type: str) -> str:
    lower = storage_type.lower()
    if "string" in lower or "large_string" in lower:
        return "categorical"
    if any(token in lower for token in ["int", "decimal", "double", "float"]):
        return "continuous"
    if lower == "bool":
        return "binary"
    return "other"


def build_feature_metadata(paths: StructuredPaths) -> tuple[list[FeatureMeta], dict[str, int]]:
    module = load_clinjepa_module()
    stats = read_feature_stats(paths.processed_root)

    raw_specs: list[tuple[str, str, str]] = []
    for concept, variables in module.OBSERVATION_TABLES.items():
        raw_specs.extend(("state", concept, variable) for variable in variables)
    for concept, variables in module.ACTION_TABLES.items():
        raw_specs.extend(("action", concept, variable) for variable in variables)

    concepts = sorted({concept for _, concept, _ in raw_specs})
    categories = sorted({feature_category(event_kind, concept) for event_kind, concept, _ in raw_specs})
    types = ["binary", "categorical", "continuous", "ordinal", "other"]
    roles = ["action", "action_context", "observation", "outcome", "static"]
    unit_values = sorted(
        {
            lookup_unit(concept, variable).display_unit or ""
            for _, concept, variable in raw_specs
        }
    )
    ids = {
        "concept": {name: idx for idx, name in enumerate(concepts)},
        "category": {name: idx for idx, name in enumerate(categories)},
        "type": {name: idx for idx, name in enumerate(types)},
        "role": {name: idx for idx, name in enumerate(roles)},
        "unit": {name: idx for idx, name in enumerate(unit_values)},
    }

    local_counter = {"state": 0, "action": 0}
    metadata: list[FeatureMeta] = []
    for feature_id, (event_kind, concept, variable) in enumerate(raw_specs):
        stat = stats.get((event_kind, concept, variable), {})
        unit_spec = lookup_unit(concept, variable)
        unit = stat.get("unit") or unit_spec.display_unit or ""
        unit_status = stat.get("unit_status") or unit_spec.status
        storage_type = stat.get("storage_type") or storage_type_for(paths, concept, variable)
        value_kind = stat.get("value_kind") or infer_value_kind(storage_type)
        category = feature_category(event_kind, concept)
        role = feature_role(event_kind, concept)
        label = stat.get("label") or module.LABELS.get(variable, variable.replace("_", " ").title())
        local_id = local_counter[event_kind]
        local_counter[event_kind] += 1
        metadata.append(
            FeatureMeta(
                feature_id=feature_id,
                local_feature_id=local_id,
                event_kind=event_kind,
                concept=concept,
                variable=variable,
                label=label,
                unit=unit,
                unit_status=unit_status,
                storage_type=storage_type,
                value_kind=value_kind,
                category=category,
                role=role,
                concept_id=ids["concept"][concept],
                category_id=ids["category"][category],
                type_id=ids["type"].get(value_kind, ids["type"]["other"]),
                role_id=ids["role"][role],
                unit_id=ids["unit"][unit],
            )
        )
    return metadata, {key: len(value) for key, value in ids.items()}


def robust_scale(row: dict[str, str]) -> NormalizationStat:
    feature_id = int(row["feature_id"])
    p01 = safe_float(row.get("p01"))
    p25 = safe_float(row.get("p25"))
    p50 = safe_float(row.get("p50"))
    p75 = safe_float(row.get("p75"))
    p99 = safe_float(row.get("p99"))
    mean = safe_float(row.get("mean"))
    stddev = safe_float(row.get("stddev"))
    center = p50 if p50 is not None else (mean if mean is not None else 0.0)
    scale = None
    if p25 is not None and p75 is not None and p75 > p25:
        scale = p75 - p25
    elif stddev is not None and stddev > 0:
        scale = stddev
    if scale is None or scale <= 0:
        scale = 1.0
    clip_min = p01 if p01 is not None else center - 5.0 * scale
    clip_max = p99 if p99 is not None else center + 5.0 * scale
    if clip_max <= clip_min:
        clip_min = center - 5.0 * scale
        clip_max = center + 5.0 * scale
    return NormalizationStat(
        feature_id=feature_id,
        center=float(center),
        scale=float(scale),
        clip_min=float(clip_min),
        clip_max=float(clip_max),
        mean=mean,
        stddev=stddev,
        p01=p01,
        p50=p50,
        p99=p99,
    )


def write_metadata(paths: StructuredPaths) -> tuple[list[FeatureMeta], dict[str, int]]:
    paths.structured_dir.mkdir(parents=True, exist_ok=True)
    metadata, id_counts = build_feature_metadata(paths)
    pq.write_table(
        pa.Table.from_pylist([asdict(row) for row in metadata]),
        paths.feature_metadata,
        compression="zstd",
    )

    stats_by_key = read_feature_stats(paths.processed_root)
    norm_rows = []
    for meta in metadata:
        row = dict(stats_by_key.get((meta.event_kind, meta.concept, meta.variable), {}))
        row["feature_id"] = str(meta.feature_id)
        norm_rows.append(asdict(robust_scale(row)))
    pq.write_table(pa.Table.from_pylist(norm_rows), paths.normalization_stats, compression="zstd")
    return metadata, id_counts


def connect(memory_limit: str, threads: int, temp_dir: Path) -> duckdb.DuckDBPyConnection:
    temp_dir.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect(":memory:")
    con.execute(f"SET memory_limit = '{memory_limit}'")
    con.execute(f"SET threads = {int(threads)}")
    con.execute("SET preserve_insertion_order = false")
    con.execute(f"SET temp_directory = '{sql_path(temp_dir)}'")
    return con


def create_views(con: duckdb.DuckDBPyConnection, paths: StructuredPaths) -> None:
    con.execute(
        f"""
        CREATE OR REPLACE TEMP VIEW cohort AS
        SELECT * FROM read_parquet('{sql_path(paths.final_dir / "cohort.parquet")}')
        """
    )
    for path in paths.derived_dir.glob("mimiciv_derived.*.parquet"):
        table_name = path.name.removeprefix("mimiciv_derived.").removesuffix(".parquet")
        con.execute(
            f"""
            CREATE OR REPLACE TEMP VIEW {quote_ident(table_name)} AS
            SELECT * FROM read_parquet('{sql_path(path)}')
            """
        )


def point_from_clause(table_name: str, event_time_col: str, join_mode: str) -> tuple[str, str, str, str]:
    src = "src"
    if join_mode == "hadm_time":
        return (
            f"""
            {quote_ident(table_name)} AS {src}
            INNER JOIN cohort AS co
                ON {src}.hadm_id = co.hadm_id
               AND {src}.{event_time_col} >= co.icu_intime
               AND {src}.{event_time_col} < co.icu_outtime
            """,
            "co.stay_id",
            "co.subject_id",
            "co.hadm_id",
        )
    if join_mode == "subject_time":
        return (
            f"""
            {quote_ident(table_name)} AS {src}
            INNER JOIN cohort AS co
                ON {src}.subject_id = co.subject_id
               AND {src}.{event_time_col} >= co.icu_intime
               AND {src}.{event_time_col} < co.icu_outtime
            """,
            "co.stay_id",
            "co.subject_id",
            "co.hadm_id",
        )
    return (
        f"""
        {quote_ident(table_name)} AS {src}
        INNER JOIN cohort AS co
            ON {src}.stay_id = co.stay_id
        """,
        f"{src}.stay_id",
        "co.subject_id",
        "co.hadm_id",
    )


def value_rows_point_sql(
    table_name: str,
    metas: Iterable[FeatureMeta],
    event_time_col: str,
    join_mode: str,
) -> str:
    src = "src"
    from_clause, stay_expr, subject_expr, hadm_expr = point_from_clause(table_name, event_time_col, join_mode)
    selects = []
    for meta in metas:
        col = quote_ident(meta.variable)
        selects.append(
            f"""
            SELECT
                {subject_expr} AS subject_id,
                {hadm_expr} AS hadm_id,
                {stay_expr} AS stay_id,
                CAST(FLOOR(date_diff('second', co.icu_intime, {src}.{event_time_col}) / 3600.0) AS INTEGER) AS hour,
                {src}.{event_time_col} AS event_time,
                {meta.feature_id} AS feature_id,
                {sql_string(meta.event_kind)} AS event_kind,
                TRY_CAST({src}.{col} AS DOUBLE) AS value_float,
                CAST({src}.{col} AS VARCHAR) AS value_text
            FROM {from_clause}
            WHERE {src}.{event_time_col} IS NOT NULL
              AND {src}.{event_time_col} >= co.icu_intime
              AND {src}.{event_time_col} < co.icu_outtime
              AND {src}.{col} IS NOT NULL
            """
        )
    return "\nUNION ALL\n".join(selects)


def value_rows_interval_sql(
    table_name: str,
    metas: Iterable[FeatureMeta],
    start_col: str,
    end_col: str,
) -> str:
    src = "src"
    interval_end = f"COALESCE({src}.{end_col}, {src}.{start_col} + INTERVAL '1' HOUR)"
    icu_hours = "CAST(CEIL(date_diff('second', co.icu_intime, co.icu_outtime) / 3600.0) AS INTEGER)"
    interval_start_hour = f"CAST(FLOOR(date_diff('second', co.icu_intime, {src}.{start_col}) / 3600.0) AS INTEGER)"
    interval_end_hour = f"CAST(CEIL(date_diff('second', co.icu_intime, {interval_end}) / 3600.0) AS INTEGER)"
    from_clause = f"""
    {quote_ident(table_name)} AS {src}
    INNER JOIN cohort AS co
        ON {src}.stay_id = co.stay_id
       AND {src}.{start_col} IS NOT NULL
       AND {src}.{start_col} < co.icu_outtime
       AND {interval_end} > co.icu_intime
    CROSS JOIN range(
        GREATEST(0, {interval_start_hour}),
        LEAST({icu_hours}, {interval_end_hour})
    ) AS h(hour)
    """
    event_time = "co.icu_intime + h.hour * INTERVAL '1' HOUR"
    selects = []
    for meta in metas:
        col = quote_ident(meta.variable)
        selects.append(
            f"""
            SELECT
                co.subject_id AS subject_id,
                co.hadm_id AS hadm_id,
                {src}.stay_id AS stay_id,
                CAST(h.hour AS INTEGER) AS hour,
                {event_time} AS event_time,
                {meta.feature_id} AS feature_id,
                {sql_string(meta.event_kind)} AS event_kind,
                TRY_CAST({src}.{col} AS DOUBLE) AS value_float,
                CAST({src}.{col} AS VARCHAR) AS value_text
            FROM {from_clause}
            WHERE {src}.{col} IS NOT NULL
            """
        )
    return "\nUNION ALL\n".join(selects)


def build_hourly_values_query(metadata: list[FeatureMeta]) -> str:
    by_concept: dict[str, list[FeatureMeta]] = {}
    for meta in metadata:
        by_concept.setdefault(meta.concept, []).append(meta)

    hadm_time_tables = {
        "bg",
        "chemistry",
        "complete_blood_count",
        "coagulation",
        "enzyme",
        "inflammation",
        "cardiac_marker",
        "blood_differential",
    }
    subject_time_tables = {"rhythm"}
    interval_observation_tables = {"weight_durations": ("starttime", "endtime")}
    endtime_observation_tables = {"sofa": "endtime"}
    action_point_tables = {"rrt", "crrt", "ventilator_setting"}
    action_interval_tables = {
        "vasoactive_agent": ("starttime", "endtime"),
        "norepinephrine_equivalent_dose": ("starttime", "endtime"),
        "antibiotic": ("starttime", "stoptime"),
        "ventilation": ("starttime", "endtime"),
        "invasive_line": ("starttime", "endtime"),
        "neuroblock": ("starttime", "endtime"),
    }

    queries = []
    for concept, metas in by_concept.items():
        event_kind = metas[0].event_kind
        if event_kind == "state":
            if concept in interval_observation_tables:
                start_col, end_col = interval_observation_tables[concept]
                queries.append(value_rows_interval_sql(concept, metas, start_col, end_col))
            elif concept in endtime_observation_tables:
                queries.append(value_rows_point_sql(concept, metas, endtime_observation_tables[concept], "stay"))
            else:
                join_mode = "stay"
                if concept in hadm_time_tables:
                    join_mode = "hadm_time"
                elif concept in subject_time_tables:
                    join_mode = "subject_time"
                queries.append(value_rows_point_sql(concept, metas, "charttime", join_mode))
        else:
            if concept in action_point_tables:
                queries.append(value_rows_point_sql(concept, metas, "charttime", "stay"))
            else:
                start_col, end_col = action_interval_tables[concept]
                queries.append(value_rows_interval_sql(concept, metas, start_col, end_col))

    union_sql = "\nUNION ALL\n".join(queries)
    return f"""
    WITH events AS (
        {union_sql}
    )
    SELECT
        subject_id,
        hadm_id,
        stay_id,
        hour,
        feature_id,
        event_kind,
        COUNT(*)::INTEGER AS count_in_hour,
        ARG_MAX(value_float, event_time) AS value_last,
        AVG(value_float) AS value_mean,
        MIN(value_float) AS value_min,
        MAX(value_float) AS value_max,
        ARG_MAX(value_text, event_time) AS value_text_last
    FROM events
    WHERE hour >= 0
    GROUP BY subject_id, hadm_id, stay_id, hour, feature_id, event_kind
    """


def build_categorical_vocab(
    con: duckdb.DuckDBPyConnection,
    paths: StructuredPaths,
    metadata: list[FeatureMeta],
) -> int:
    rows = [{"feature_id": -1, "value_text": "", "value_id": 0}]
    for meta in metadata:
        if meta.value_kind not in {"categorical", "binary", "ordinal"}:
            continue
        table_path = derived_path(paths, meta.concept)
        if not table_path.exists():
            continue
        col = quote_ident(meta.variable)
        values = con.execute(
            f"""
            SELECT DISTINCT CAST({col} AS VARCHAR) AS value_text
            FROM {quote_ident(meta.concept)}
            WHERE {col} IS NOT NULL
            ORDER BY value_text
            LIMIT 2048
            """
        ).fetchall()
        for value_id, (value_text,) in enumerate(values, start=1):
            rows.append(
                {
                    "feature_id": meta.feature_id,
                    "value_text": "" if value_text is None else str(value_text),
                    "value_id": value_id,
                }
            )
    pq.write_table(pa.Table.from_pylist(rows), paths.categorical_vocab, compression="zstd")
    return len(rows)


def load_norm_arrays(path: Path, n_features: int) -> dict[str, np.ndarray]:
    rows = pq.read_table(path).to_pylist()
    center = np.zeros(n_features, dtype=np.float64)
    scale = np.ones(n_features, dtype=np.float64)
    clip_min = np.full(n_features, -10.0, dtype=np.float64)
    clip_max = np.full(n_features, 10.0, dtype=np.float64)
    for row in rows:
        fid = int(row["feature_id"])
        if not 0 <= fid < n_features:
            continue
        center[fid] = float(row["center"])
        scale[fid] = max(float(row["scale"]), 1e-6)
        clip_min[fid] = float(row["clip_min"])
        clip_max[fid] = float(row["clip_max"])
    return {"center": center, "scale": scale, "clip_min": clip_min, "clip_max": clip_max}


def load_vocab_lookup(path: Path) -> tuple[dict[tuple[int, str], int], set[int]]:
    if not path.exists():
        return {}, set()
    rows = pq.read_table(path, columns=["feature_id", "value_text", "value_id"]).to_pylist()
    lookup: dict[tuple[int, str], int] = {}
    cat_features: set[int] = set()
    for row in rows:
        fid = int(row["feature_id"])
        if fid < 0:
            continue
        text = "" if row["value_text"] is None else str(row["value_text"])
        lookup[(fid, text)] = int(row["value_id"])
        cat_features.add(fid)
    return lookup, cat_features


def dense_store_paths(structured_dir: Path) -> dict[str, Path]:
    return {
        "values": structured_dir / DENSE_VALUES,
        "observed": structured_dir / DENSE_OBSERVED,
        "count": structured_dir / DENSE_COUNT,
        "catid": structured_dir / DENSE_CATID,
        "index": structured_dir / DENSE_INDEX,
        "meta": structured_dir / DENSE_META,
    }


def build_dense_store(
    paths: StructuredPaths,
    *,
    memory_limit: str,
    threads: int,
    overwrite: bool,
    batch_rows: int = 1_000_000,
) -> dict[str, Any]:
    """Build a dense per-(stay, hour) memmap store from ``hourly_values.parquet``.

    Output arrays have shape ``[n_cells, n_features]`` where a *cell* is a unique
    ``(stay_id, hour)`` pair (rows sorted by ``stay_id`` then ``hour``).  Values
    are pre-normalized (robust center/scale + clip) so the training dataset does
    no per-item normalization.  The companion ``dense_index.npz`` stores the
    ``(stay_id, hour)`` of every cell plus contiguous per-stay offsets.
    """

    store = dense_store_paths(paths.structured_dir)
    if store["meta"].exists() and not overwrite:
        LOG.info("dense store already exists; skipping %s", store["meta"])
        return json.loads(store["meta"].read_text())
    if not paths.hourly_values.exists():
        raise FileNotFoundError(f"hourly values parquet missing: {paths.hourly_values}")

    metadata = pq.read_table(paths.feature_metadata).to_pylist()
    n_features = len(metadata)
    norm = load_norm_arrays(paths.normalization_stats, n_features)
    vocab, cat_features = load_vocab_lookup(paths.categorical_vocab)
    cat_feature_arr = np.array(sorted(cat_features), dtype=np.int64)

    hv = sql_path(paths.hourly_values)
    con = connect(memory_limit, threads, paths.structured_dir / "_duckdb_tmp")
    try:
        n_cells = int(
            con.execute(
                f"SELECT COUNT(*) FROM (SELECT stay_id, hour FROM read_parquet('{hv}') GROUP BY stay_id, hour)"
            ).fetchone()[0]
        )
        LOG.info("dense store: n_cells=%d n_features=%d", n_cells, n_features)

        values_mm = open_memmap(store["values"], mode="w+", dtype=np.float32, shape=(n_cells, n_features))
        observed_mm = open_memmap(store["observed"], mode="w+", dtype=np.uint8, shape=(n_cells, n_features))
        count_mm = open_memmap(store["count"], mode="w+", dtype=np.float32, shape=(n_cells, n_features))
        catid_mm = open_memmap(store["catid"], mode="w+", dtype=np.int32, shape=(n_cells, n_features))
        cell_stay = np.zeros(n_cells, dtype=np.int64)
        cell_hour = np.zeros(n_cells, dtype=np.int32)

        sql = (
            f"SELECT stay_id, hour, feature_id, value_last, value_mean, count_in_hour, value_text_last "
            f"FROM read_parquet('{hv}') ORDER BY stay_id, hour"
        )
        reader = con.execute(sql).fetch_record_batch(batch_rows)
        ci_base = 0
        prev_key: int | None = None
        n_rows = 0
        t0 = time.time()
        for batch in reader:
            cols = batch.to_pydict()
            stay = np.asarray(cols["stay_id"], dtype=np.int64)
            hour = np.asarray(cols["hour"], dtype=np.int64)
            fid = np.asarray(cols["feature_id"], dtype=np.int64)
            length = stay.shape[0]
            if length == 0:
                continue
            key = stay * 100_000 + hour
            new = np.empty(length, dtype=bool)
            new[0] = prev_key is None or key[0] != prev_key
            new[1:] = key[1:] != key[:-1]
            cell_idx = ci_base + np.cumsum(new) - 1

            new_pos = np.nonzero(new)[0]
            cell_stay[cell_idx[new_pos]] = stay[new_pos]
            cell_hour[cell_idx[new_pos]] = hour[new_pos].astype(np.int32)

            raw = np.asarray(cols["value_last"], dtype=np.float64)
            mean = np.asarray(cols["value_mean"], dtype=np.float64)
            need = np.isnan(raw)
            raw[need] = mean[need]
            valid = ~np.isnan(raw)
            if valid.any():
                vf = fid[valid]
                clipped = np.clip(raw[valid], norm["clip_min"][vf], norm["clip_max"][vf])
                normed = (clipped - norm["center"][vf]) / norm["scale"][vf]
                values_mm[cell_idx[valid], vf] = normed.astype(np.float32)

            observed_mm[cell_idx, fid] = 1
            count = np.asarray(cols["count_in_hour"], dtype=np.float32)
            count_mm[cell_idx, fid] = count

            if cat_feature_arr.size:
                is_cat = np.isin(fid, cat_feature_arr)
                if is_cat.any():
                    texts = cols["value_text_last"]
                    cat_pos = np.nonzero(is_cat)[0]
                    vids = np.fromiter(
                        (
                            vocab.get((int(fid[p]), "" if texts[p] is None else str(texts[p])), 0)
                            for p in cat_pos
                        ),
                        dtype=np.int32,
                        count=cat_pos.shape[0],
                    )
                    catid_mm[cell_idx[cat_pos], fid[cat_pos]] = vids

            ci_base = int(cell_idx[-1]) + 1
            prev_key = int(key[-1])
            n_rows += length
            if n_rows % (20 * batch_rows) < length:
                LOG.info("dense store: scanned %d rows, %d cells (%.1fs)", n_rows, ci_base, time.time() - t0)

        values_mm.flush()
        observed_mm.flush()
        count_mm.flush()
        catid_mm.flush()
        if ci_base != n_cells:
            raise RuntimeError(f"dense store cell mismatch: wrote {ci_base} cells, expected {n_cells}")
    finally:
        con.close()

    stay_ids, first_index = np.unique(cell_stay, return_index=True)
    order = np.argsort(first_index)
    stay_ids = stay_ids[order]
    starts = np.sort(first_index)
    offsets = np.append(starts, n_cells).astype(np.int64)
    np.savez(
        store["index"],
        cell_stay=cell_stay,
        cell_hour=cell_hour,
        stay_ids=stay_ids.astype(np.int64),
        offsets=offsets,
    )
    meta = {
        "n_cells": n_cells,
        "n_features": n_features,
        "n_rows": n_rows,
        "n_stays": int(stay_ids.shape[0]),
        "dtype_values": "float32",
        "dtype_observed": "uint8",
        "dtype_count": "float32",
        "dtype_catid": "int32",
        "format_version": 1,
    }
    store["meta"].write_text(json.dumps(meta, indent=2, sort_keys=True) + "\n")
    LOG.info("dense store done: %s", json.dumps(meta, sort_keys=True))
    return meta


def build_structured_layer(
    *,
    processed_root: Path,
    output_dir: Path | None,
    final_dir_name: str,
    memory_limit: str,
    threads: int,
    overwrite: bool,
    rebuild_dense: bool = False,
    skip_dense: bool = False,
) -> dict[str, Any]:
    paths = resolve_paths(processed_root, output_dir, final_dir_name)
    paths.structured_dir.mkdir(parents=True, exist_ok=True)

    if paths.hourly_values.exists() and not overwrite:
        LOG.info("structured hourly values already exist; skipping %s", paths.hourly_values)
        stats = json.loads(paths.stats_json.read_text()) if paths.stats_json.exists() else {}
    else:
        metadata, id_counts = write_metadata(paths)
        con = connect(memory_limit, threads, paths.structured_dir / "_duckdb_tmp")
        try:
            create_views(con, paths)
            vocab_rows = build_categorical_vocab(con, paths, metadata)
            query = build_hourly_values_query(metadata)
            LOG.info("writing structured hourly values -> %s", paths.hourly_values)
            con.execute(
                f"""
                COPY ({query})
                TO '{sql_path(paths.hourly_values)}'
                (FORMAT PARQUET, COMPRESSION ZSTD)
                """
            )
        finally:
            con.close()

        stats = {
            "processed_root": str(paths.processed_root),
            "structured_dir": str(paths.structured_dir),
            "n_features": len(metadata),
            "n_state_features": sum(1 for row in metadata if row.event_kind == "state"),
            "n_action_features": sum(1 for row in metadata if row.event_kind == "action"),
            "id_counts": id_counts,
            "categorical_vocab_rows": vocab_rows,
            "hourly_value_rows": pq.ParquetFile(paths.hourly_values).metadata.num_rows,
        }
        paths.stats_json.write_text(json.dumps(stats, indent=2, sort_keys=True) + "\n")
        LOG.info("done structured hourly layer: %s", json.dumps(stats, sort_keys=True))

    if not skip_dense:
        dense_meta = build_dense_store(
            paths,
            memory_limit=memory_limit,
            threads=threads,
            overwrite=overwrite or rebuild_dense,
        )
        stats = dict(stats)
        stats["dense_store"] = dense_meta
    return stats


def configure_logging() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(name)-28s %(levelname)-8s %(message)s",
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--processed-root", type=Path, default=Path("output/mimiciv_2_2_clinjepa_w_units"))
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--final-dir-name", default="final")
    parser.add_argument("--duckdb-memory", default="32GB")
    parser.add_argument("--duckdb-threads", type=int, default=4)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument(
        "--rebuild-dense",
        action="store_true",
        help="Rebuild only the dense memmap store from an existing hourly_values.parquet.",
    )
    parser.add_argument("--skip-dense", action="store_true", help="Skip building the dense memmap store.")
    return parser.parse_args()


def main() -> int:
    configure_logging()
    args = parse_args()
    build_structured_layer(
        processed_root=args.processed_root,
        output_dir=args.output_dir,
        final_dir_name=args.final_dir_name,
        memory_limit=args.duckdb_memory,
        threads=args.duckdb_threads,
        overwrite=args.overwrite,
        rebuild_dense=args.rebuild_dense,
        skip_dense=args.skip_dense,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
