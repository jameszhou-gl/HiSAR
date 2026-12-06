#!/usr/bin/env python
"""Build a Clin-JEPA-style MIMIC-IV ICU data layer.

This is a Python orchestrator around two stable primitives:

1. Polars/PyArrow for raw CSV.gz to Parquet conversion.
2. DuckDB's Python API for running the canonical mimic-code DuckDB SQL.

The final phase serializes ICU trajectories into per-hour state/action text
without imputation or normalization. Missing measurements are absent from the
text, matching the representation described in Clin-JEPA.
"""
from __future__ import annotations

import argparse
import hashlib
import logging
import os
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import duckdb
import polars as pl
import pyarrow.parquet as pq

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ehrwm.data.clinical_units import lookup_unit

DEFAULT_MIMIC_ROOT = Path(
    os.environ.get(
        "MIMIC_ROOT",
        str(REPO_ROOT / "dataset" / "mimiciv" / "2.2"),
    )
)
DEFAULT_MIMIC_CODE_ROOT = Path(
    os.environ.get(
        "MIMIC_CODE_ROOT",
        str(REPO_ROOT / "external" / "mimic-code"),
    )
)
DEFAULT_OUTPUT_ROOT = Path(
    os.environ.get(
        "EHRWM_OUTPUT_ROOT",
        str(REPO_ROOT / "output" / "mimiciv_2_2_clinjepa"),
    )
)

LOG = logging.getLogger("clinjepa_mimiciv")


@dataclass(frozen=True)
class RawTable:
    schema: str
    table: str

    @property
    def duckdb_name(self) -> str:
        return f"mimiciv_{self.schema}.{self.table}"

    @property
    def parquet_dir_name(self) -> str:
        return f"mimiciv_{self.schema}.{self.table}"


RAW_TABLES: tuple[RawTable, ...] = (
    RawTable("icu", "icustays"),
    RawTable("icu", "inputevents"),
    RawTable("icu", "chartevents"),
    RawTable("icu", "outputevents"),
    RawTable("icu", "procedureevents"),
    RawTable("icu", "d_items"),
    RawTable("hosp", "admissions"),
    RawTable("hosp", "prescriptions"),
    RawTable("hosp", "patients"),
    RawTable("hosp", "labevents"),
    RawTable("hosp", "diagnoses_icd"),
    RawTable("hosp", "services"),
    RawTable("hosp", "microbiologyevents"),
)

LARGE_RAW_TABLES = {
    "chartevents",
    "inputevents",
    "labevents",
    "outputevents",
    "prescriptions",
}

SCHEMA_OVERRIDES: dict[str, dict[str, pl.DataType]] = {
    "chartevents": {"value": pl.Utf8, "valuenum": pl.Float64},
    "labevents": {"value": pl.Utf8, "valuenum": pl.Float64},
    "outputevents": {"value": pl.Float64},
}

# Minimal topological order covering every Clin-JEPA Appendix A concept plus
# support concepts needed for SOFA, sepsis labels, and cohort construction.
DERIVED_SQL_ORDER: tuple[str, ...] = (
    "demographics/icustay_times.sql",
    "demographics/icustay_hourly.sql",
    "demographics/weight_durations.sql",
    "measurement/urine_output.sql",
    "organfailure/kdigo_uo.sql",
    "demographics/age.sql",
    "demographics/icustay_detail.sql",
    "measurement/bg.sql",
    "measurement/blood_differential.sql",
    "measurement/cardiac_marker.sql",
    "measurement/chemistry.sql",
    "measurement/coagulation.sql",
    "measurement/complete_blood_count.sql",
    "measurement/creatinine_baseline.sql",
    "measurement/enzyme.sql",
    "measurement/gcs.sql",
    "measurement/height.sql",
    "measurement/inflammation.sql",
    "measurement/oxygen_delivery.sql",
    "measurement/rhythm.sql",
    "measurement/urine_output_rate.sql",
    "measurement/ventilator_setting.sql",
    "measurement/vitalsign.sql",
    "comorbidity/charlson.sql",
    "medication/antibiotic.sql",
    "medication/dobutamine.sql",
    "medication/dopamine.sql",
    "medication/epinephrine.sql",
    "medication/milrinone.sql",
    "medication/neuroblock.sql",
    "medication/norepinephrine.sql",
    "medication/phenylephrine.sql",
    "medication/vasopressin.sql",
    "treatment/crrt.sql",
    "treatment/invasive_line.sql",
    "treatment/rrt.sql",
    "treatment/ventilation.sql",
    "firstday/first_day_bg.sql",
    "firstday/first_day_bg_art.sql",
    "firstday/first_day_gcs.sql",
    "firstday/first_day_lab.sql",
    "firstday/first_day_urine_output.sql",
    "firstday/first_day_vitalsign.sql",
    "organfailure/kdigo_creatinine.sql",
    "score/sapsii.sql",
    "score/sofa.sql",
    "sepsis/suspicion_of_infection.sql",
    "organfailure/kdigo_stages.sql",
    "firstday/first_day_sofa.sql",
    "sepsis/sepsis3.sql",
    "medication/vasoactive_agent.sql",
    "medication/norepinephrine_equivalent_dose.sql",
)

OBSERVATION_TABLES: dict[str, tuple[str, ...]] = {
    "vitalsign": (
        "heart_rate",
        "sbp",
        "dbp",
        "mbp",
        "sbp_ni",
        "dbp_ni",
        "mbp_ni",
        "resp_rate",
        "temperature",
        "spo2",
        "glucose",
    ),
    "bg": (
        "so2",
        "po2",
        "pco2",
        "fio2",
        "fio2_chartevents",
        "ph",
        "baseexcess",
        "bicarbonate",
        "totalco2",
        "hematocrit",
        "hemoglobin",
        "chloride",
        "calcium",
        "potassium",
        "sodium",
        "lactate",
        "glucose",
        "aado2",
        "aado2_calc",
        "pao2fio2ratio",
    ),
    "chemistry": (
        "albumin",
        "globulin",
        "total_protein",
        "aniongap",
        "bicarbonate",
        "bun",
        "calcium",
        "chloride",
        "creatinine",
        "glucose",
        "sodium",
        "potassium",
    ),
    "complete_blood_count": (
        "hematocrit",
        "hemoglobin",
        "mch",
        "mchc",
        "mcv",
        "platelet",
        "rbc",
        "rdw",
        "rdwsd",
        "wbc",
    ),
    "coagulation": ("d_dimer", "fibrinogen", "thrombin", "inr", "pt", "ptt"),
    "enzyme": (
        "alt",
        "alp",
        "ast",
        "amylase",
        "bilirubin_total",
        "bilirubin_direct",
        "bilirubin_indirect",
        "ck_cpk",
        "ck_mb",
        "ggt",
        "ld_ldh",
    ),
    "inflammation": ("crp",),
    "cardiac_marker": ("ck_mb", "ntprobnp", "troponin_t"),
    "gcs": (
        "gcs",
        "gcs_motor",
        "gcs_verbal",
        "gcs_eyes",
        "gcs_unable",
    ),
    "urine_output": ("urineoutput",),
    "urine_output_rate": (
        "uo",
        "urineoutput_6hr",
        "urineoutput_12hr",
        "urineoutput_24hr",
        "uo_mlkghr_6hr",
        "uo_mlkghr_12hr",
        "uo_mlkghr_24hr",
        "weight",
    ),
    "kdigo_stages": (
        "creat",
        "creat_low_past_7day",
        "creat_low_past_48hr",
        "aki_stage_creat",
        "uo_rt_6hr",
        "uo_rt_12hr",
        "uo_rt_24hr",
        "aki_stage_uo",
        "aki_stage_crrt",
        "aki_stage",
        "aki_stage_smoothed",
    ),
    "oxygen_delivery": ("o2_flow", "o2_flow_additional", "o2_delivery_device_1"),
    "blood_differential": (
        "wbc",
        "neutrophils_abs",
        "lymphocytes_abs",
        "monocytes_abs",
        "eosinophils_abs",
        "basophils_abs",
        "bands",
        "immature_granulocytes",
        "nrbc",
    ),
    "height": ("height",),
    "weight_durations": ("weight", "weight_type"),
    "sofa": (
        "sofa_24hours",
        "respiration_24hours",
        "coagulation_24hours",
        "liver_24hours",
        "cardiovascular_24hours",
        "cns_24hours",
        "renal_24hours",
    ),
    "rhythm": ("heart_rhythm", "ectopy_type", "ectopy_frequency"),
}

ACTION_TABLES: dict[str, tuple[str, ...]] = {
    "vasoactive_agent": (
        "dopamine",
        "epinephrine",
        "norepinephrine",
        "phenylephrine",
        "vasopressin",
        "dobutamine",
        "milrinone",
    ),
    "norepinephrine_equivalent_dose": ("norepinephrine_equivalent_dose",),
    "antibiotic": ("antibiotic", "route"),
    "ventilation": ("ventilation_status",),
    "ventilator_setting": (
        "respiratory_rate_set",
        "respiratory_rate_total",
        "respiratory_rate_spontaneous",
        "minute_volume",
        "tidal_volume_set",
        "tidal_volume_observed",
        "tidal_volume_spontaneous",
        "plateau_pressure",
        "peep",
        "fio2",
        "flow_rate",
        "ventilator_mode",
        "ventilator_mode_hamilton",
        "ventilator_type",
    ),
    "rrt": ("dialysis_present", "dialysis_active", "dialysis_type"),
    "crrt": (
        "crrt_mode",
        "access_pressure",
        "blood_flow",
        "citrate",
        "current_goal",
        "dialysate_fluid",
        "dialysate_rate",
        "effluent_pressure",
        "filter_pressure",
        "heparin_concentration",
        "heparin_dose",
        "hourly_patient_fluid_removal",
        "prefilter_replacement_rate",
        "postfilter_replacement_rate",
        "replacement_fluid",
        "replacement_rate",
        "return_pressure",
        "ultrafiltrate_output",
        "system_active",
        "clots",
        "clots_increasing",
        "clotted",
    ),
    "invasive_line": ("line_type", "line_site"),
    "neuroblock": ("drug_rate", "drug_amount"),
}

SUPPORT_EXPORT_TABLES: tuple[str, ...] = (
    "age",
    "icustay_times",
    "icustay_hourly",
    "icustay_detail",
    "charlson",
    "sapsii",
    "suspicion_of_infection",
    "sepsis3",
    "first_day_sofa",
)

DERIVED_EXPORT_TABLES: tuple[str, ...] = tuple(
    dict.fromkeys(
        (
            *SUPPORT_EXPORT_TABLES,
            *OBSERVATION_TABLES.keys(),
            *ACTION_TABLES.keys(),
        )
    )
)

TABLE_CATEGORY: dict[str, str] = {
    **{name: "observation" for name in OBSERVATION_TABLES},
    **{name: "action" for name in ACTION_TABLES},
}

LABELS: dict[str, str] = {
    "heart_rate": "Heart rate",
    "sbp": "Systolic BP",
    "dbp": "Diastolic BP",
    "mbp": "Mean arterial pressure",
    "sbp_ni": "Non-invasive systolic BP",
    "dbp_ni": "Non-invasive diastolic BP",
    "mbp_ni": "Non-invasive mean arterial pressure",
    "resp_rate": "Respiratory rate",
    "temperature": "Temperature",
    "spo2": "SpO2",
    "fio2": "FiO2",
    "fio2_chartevents": "FiO2 from chart events",
    "ph": "pH",
    "baseexcess": "Base excess",
    "bicarbonate": "Bicarbonate",
    "totalco2": "Total CO2",
    "hematocrit": "Hematocrit",
    "hemoglobin": "Hemoglobin",
    "chloride": "Chloride",
    "calcium": "Calcium",
    "potassium": "Potassium",
    "sodium": "Sodium",
    "lactate": "Lactate",
    "glucose": "Glucose",
    "pao2fio2ratio": "PaO2/FiO2 ratio",
    "albumin": "Albumin",
    "globulin": "Globulin",
    "total_protein": "Total protein",
    "aniongap": "Anion gap",
    "bun": "BUN",
    "creatinine": "Creatinine",
    "platelet": "Platelets",
    "wbc": "White blood cells",
    "gcs": "GCS",
    "uo": "Urine output rate",
    "urineoutput": "Urine output",
    "sofa_24hours": "SOFA",
    "respiration_24hours": "SOFA respiration",
    "coagulation_24hours": "SOFA coagulation",
    "liver_24hours": "SOFA liver",
    "cardiovascular_24hours": "SOFA cardiovascular",
    "cns_24hours": "SOFA CNS",
    "renal_24hours": "SOFA renal",
    "norepinephrine_equivalent_dose": "Norepinephrine equivalent dose",
}


def configure_logging(output_root: Path) -> None:
    log_dir = output_root / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    handlers: list[logging.Handler] = [
        logging.StreamHandler(sys.stdout),
        logging.FileHandler(log_dir / "clinjepa_mimiciv.log", mode="a"),
    ]
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(name)-20s %(levelname)-8s %(message)s",
        handlers=handlers,
        force=True,
    )


def raw_csv_path(mimic_root: Path, raw: RawTable) -> Path:
    return mimic_root / raw.schema / f"{raw.table}.csv.gz"


def raw_parquet_dir(output_root: Path, raw: RawTable) -> Path:
    return output_root / "raw" / raw.parquet_dir_name


def derived_path(output_root: Path, table_name: str) -> Path:
    return output_root / "derived" / f"mimiciv_derived.{table_name}.parquet"


def ensure_parent(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)


def sql_literal_path(path: Path) -> str:
    return str(path).replace("'", "''")


def validate_inputs(args: argparse.Namespace) -> None:
    missing: list[Path] = []
    for raw in RAW_TABLES:
        path = raw_csv_path(args.mimic_root, raw)
        if not path.exists():
            missing.append(path)
        else:
            LOG.info("[OK] %s", path)

    concepts_dir = args.mimic_code_root / "mimic-iv" / "concepts_duckdb"
    for rel_path in DERIVED_SQL_ORDER:
        path = concepts_dir / rel_path
        if not path.exists():
            missing.append(path)
        else:
            LOG.info("[OK] %s", path)

    if missing:
        for path in missing:
            LOG.error("[MISSING] %s", path)
        raise SystemExit(f"Missing {len(missing)} required input files.")

    LOG.info("All raw CSV and mimic-code SQL inputs are present.")


def convert_one_raw_table(args: argparse.Namespace, raw: RawTable) -> Path:
    src = raw_csv_path(args.mimic_root, raw)
    dst_dir = raw_parquet_dir(args.output_root, raw)
    dst_file = dst_dir / "part-00000.parquet"

    if dst_file.exists() and not args.overwrite:
        LOG.info("[skip raw] %s", dst_file)
        return dst_file

    if not src.exists():
        raise FileNotFoundError(src)

    dst_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    overrides = SCHEMA_OVERRIDES.get(raw.table)
    LOG.info("[raw] %s -> %s", src, dst_file)

    if raw.table in LARGE_RAW_TABLES:
        reader = pl.read_csv_batched(
            str(src),
            try_parse_dates=True,
            infer_schema_length=50_000,
            null_values=["", "NA", "___"],
            batch_size=args.raw_batch_size,
            schema_overrides=overrides,
        )
        writer = None
        rows = 0
        try:
            while True:
                batches = reader.next_batches(1)
                if not batches:
                    break
                arrow_table = batches[0].to_arrow()
                if arrow_table.num_rows == 0:
                    continue
                rows += arrow_table.num_rows
                if writer is None:
                    writer = pq.ParquetWriter(
                        str(dst_file), arrow_table.schema, compression="zstd"
                    )
                writer.write_table(arrow_table)
        finally:
            if writer is not None:
                writer.close()
    else:
        df = pl.read_csv(
            src,
            try_parse_dates=True,
            infer_schema_length=50_000,
            null_values=["", "NA", "___"],
            schema_overrides=overrides,
        )
        rows = len(df)
        df.write_parquet(dst_file, compression="zstd")

    LOG.info("[raw done] %s rows=%d elapsed=%.1fs", raw.duckdb_name, rows, time.time() - t0)
    return dst_file


def phase_raw(args: argparse.Namespace) -> None:
    for raw in RAW_TABLES:
        convert_one_raw_table(args, raw)


def connect_duckdb(args: argparse.Namespace) -> duckdb.DuckDBPyConnection:
    temp_dir = args.output_root / "duckdb_tmp"
    temp_dir.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect(":memory:")
    con.execute(f"PRAGMA threads={args.duckdb_threads};")
    con.execute(f"PRAGMA memory_limit='{args.duckdb_memory}';")
    con.execute("PRAGMA preserve_insertion_order=false;")
    con.execute(f"PRAGMA temp_directory='{sql_literal_path(temp_dir)}';")
    con.execute("CREATE SCHEMA IF NOT EXISTS mimiciv_hosp;")
    con.execute("CREATE SCHEMA IF NOT EXISTS mimiciv_icu;")
    con.execute("CREATE SCHEMA IF NOT EXISTS mimiciv_derived;")
    return con


def create_raw_csv_views(con: duckdb.DuckDBPyConnection, mimic_root: Path) -> None:
    for raw in RAW_TABLES:
        src = raw_csv_path(mimic_root, raw)
        if not src.exists():
            raise FileNotFoundError(src)
        sql = f"""
        CREATE OR REPLACE VIEW {raw.duckdb_name} AS
        SELECT *
        FROM read_csv_auto(
            '{sql_literal_path(src)}',
            HEADER=TRUE,
            SAMPLE_SIZE=100000,
            ALL_VARCHAR=FALSE
        );
        """
        con.execute(sql)
        LOG.info("[view] %s -> %s", raw.duckdb_name, src.name)


def run_sql_file(con: duckdb.DuckDBPyConnection, sql_path: Path) -> None:
    sql = sql_path.read_text(encoding="utf-8")
    statements = [stmt.strip() for stmt in sql.split(";") if stmt.strip()]
    for stmt in statements:
        con.execute(stmt)


def export_derived_table(
    con: duckdb.DuckDBPyConnection,
    output_root: Path,
    table_name: str,
    overwrite: bool,
) -> Path:
    out_path = derived_path(output_root, table_name)
    if out_path.exists() and not overwrite:
        LOG.info("[skip derived export] %s", out_path)
        return out_path
    ensure_parent(out_path)
    con.execute(
        f"""
        COPY mimiciv_derived.{table_name}
        TO '{sql_literal_path(out_path)}'
        (FORMAT PARQUET, COMPRESSION ZSTD);
        """
    )
    rows = con.execute(f"SELECT COUNT(*) FROM mimiciv_derived.{table_name}").fetchone()[0]
    LOG.info("[derived export] %s rows=%d -> %s", table_name, rows, out_path)
    return out_path


def phase_derived(args: argparse.Namespace) -> None:
    concepts_dir = args.mimic_code_root / "mimic-iv" / "concepts_duckdb"
    if not concepts_dir.exists():
        raise FileNotFoundError(concepts_dir)

    already_done = all(derived_path(args.output_root, name).exists() for name in DERIVED_EXPORT_TABLES)
    if already_done and not args.overwrite:
        LOG.info("All %d derived exports already exist; skipping.", len(DERIVED_EXPORT_TABLES))
        return

    con = connect_duckdb(args)
    try:
        create_raw_csv_views(con, args.mimic_root)
        for idx, rel_path in enumerate(DERIVED_SQL_ORDER, 1):
            path = concepts_dir / rel_path
            if not path.exists():
                raise FileNotFoundError(path)
            t0 = time.time()
            LOG.info("[sql %02d/%02d] %s", idx, len(DERIVED_SQL_ORDER), rel_path)
            run_sql_file(con, path)
            LOG.info("[sql done] %s elapsed=%.1fs", rel_path, time.time() - t0)

        for table_name in DERIVED_EXPORT_TABLES:
            export_derived_table(con, args.output_root, table_name, args.overwrite)
    finally:
        con.close()


def create_derived_views(con: duckdb.DuckDBPyConnection, output_root: Path) -> None:
    con.execute("CREATE SCHEMA IF NOT EXISTS mimiciv_derived;")
    for table_name in DERIVED_EXPORT_TABLES:
        path = derived_path(output_root, table_name)
        if not path.exists():
            raise FileNotFoundError(
                f"Missing derived parquet for {table_name}. Run the derived phase first: {path}"
            )
        con.execute(
            f"""
            CREATE OR REPLACE VIEW mimiciv_derived.{table_name} AS
            SELECT * FROM read_parquet('{sql_literal_path(path)}');
            """
        )


def final_dir(output_root: Path, final_dir_name: str = "final") -> Path:
    return output_root / final_dir_name


def output_final_path(output_root: Path, name: str, final_dir_name: str = "final") -> Path:
    return final_dir(output_root, final_dir_name) / f"{name}.parquet"


def event_fragment_path(
    output_root: Path,
    index: int,
    table_name: str,
    event_kind: str,
    final_dir_name: str = "final",
) -> Path:
    return (
        final_dir(output_root, final_dir_name)
        / "event_fragments"
        / f"{index:02d}_{event_kind}_{table_name}.parquet"
    )


def stable_split(subject_id: int, seed: int) -> str:
    digest = hashlib.sha256(f"{seed}:{subject_id}".encode("utf-8")).hexdigest()
    value = int(digest[:12], 16) / float(16**12)
    if value < 0.70:
        return "train"
    if value < 0.85:
        return "val"
    return "test"


def write_split_lookup(args: argparse.Namespace, cohort_path: Path) -> Path:
    subject_ids = (
        pl.scan_parquet(cohort_path)
        .select("subject_id")
        .unique()
        .collect()
        .to_series()
        .to_list()
    )
    split_df = pl.DataFrame(
        {
            "subject_id": subject_ids,
            "split": [stable_split(int(subject_id), args.seed) for subject_id in subject_ids],
        }
    )
    path = final_dir(args.output_root, args.final_dir_name) / "patient_split.parquet"
    ensure_parent(path)
    split_df.write_parquet(path, compression="zstd")
    return path


def copy_table_to_path(con: duckdb.DuckDBPyConnection, query: str, out_path: Path) -> None:
    ensure_parent(out_path)
    if out_path.exists():
        out_path.unlink()
    con.execute(
        f"""
        COPY ({query})
        TO '{sql_literal_path(out_path)}'
        (FORMAT PARQUET, COMPRESSION ZSTD);
        """
    )


def sql_string(value: str) -> str:
    return "'" + value.replace("'", "''") + "'"


def row_text_expr(
    source_alias: str,
    table_name: str,
    columns: Iterable[str],
    *,
    include_units: bool = False,
) -> str:
    pieces: list[str] = []
    for column in columns:
        label = LABELS.get(column, column.replace("_", " ").title())
        unit_spec = lookup_unit(table_name, column)
        unit_suffix = f" {unit_spec.display_unit}" if include_units and unit_spec.display_unit else ""
        pieces.append(
            f"""
            CASE
                WHEN {source_alias}.{column} IS NOT NULL
                THEN {sql_string(label + ": ")}
                  || CAST({source_alias}.{column} AS VARCHAR)
                  || {sql_string(unit_suffix + ". ")}
                ELSE ''
            END
            """
        )
    return "TRIM(CONCAT(" + ", ".join(pieces) + "))"


def any_not_null_expr(source_alias: str, columns: Iterable[str]) -> str:
    return " OR ".join(f"{source_alias}.{column} IS NOT NULL" for column in columns)


def make_feature_union_sql(
    table_name: str,
    columns: Iterable[str],
    event_time_expr: str,
    event_kind: str,
    join_mode: str,
    *,
    include_units: bool = False,
) -> str:
    source_alias = "src"
    if join_mode == "hadm_time":
        from_clause = f"""
        mimiciv_derived.{table_name} AS {source_alias}
        INNER JOIN cohort AS co
            ON {source_alias}.hadm_id = co.hadm_id
           AND {source_alias}.{event_time_expr} >= co.icu_intime
           AND {source_alias}.{event_time_expr} < co.icu_outtime
        """
        stay_id_expr = "co.stay_id"
        subject_id_expr = "co.subject_id"
        hadm_id_expr = "co.hadm_id"
    elif join_mode == "subject_time":
        from_clause = f"""
        mimiciv_derived.{table_name} AS {source_alias}
        INNER JOIN cohort AS co
            ON {source_alias}.subject_id = co.subject_id
           AND {source_alias}.{event_time_expr} >= co.icu_intime
           AND {source_alias}.{event_time_expr} < co.icu_outtime
        """
        stay_id_expr = "co.stay_id"
        subject_id_expr = "co.subject_id"
        hadm_id_expr = "co.hadm_id"
    elif join_mode == "stay":
        from_clause = f"""
        mimiciv_derived.{table_name} AS {source_alias}
        INNER JOIN cohort AS co
            ON {source_alias}.stay_id = co.stay_id
        """
        stay_id_expr = f"{source_alias}.stay_id"
        subject_id_expr = "co.subject_id"
        hadm_id_expr = "co.hadm_id"
    else:
        raise ValueError(f"Unknown join mode: {join_mode}")

    text_expr = row_text_expr(source_alias, table_name, columns, include_units=include_units)
    any_value = any_not_null_expr(source_alias, columns)
    return f"""
    SELECT
        {subject_id_expr} AS subject_id,
        {hadm_id_expr} AS hadm_id,
        {stay_id_expr} AS stay_id,
        {source_alias}.{event_time_expr} AS event_time,
        '{event_kind}' AS event_kind,
        '{table_name}' AS source_table,
        CAST(FLOOR(date_diff('second', co.icu_intime, {source_alias}.{event_time_expr}) / 3600.0) AS INTEGER) AS hour,
        {text_expr} AS text
    FROM {from_clause}
    WHERE {source_alias}.{event_time_expr} IS NOT NULL
      AND {source_alias}.{event_time_expr} >= co.icu_intime
      AND {source_alias}.{event_time_expr} < co.icu_outtime
      AND ({any_value})
    """


def make_interval_feature_union_sql(
    table_name: str,
    columns: Iterable[str],
    start_col: str,
    end_col: str,
    event_kind: str,
    *,
    include_units: bool = False,
) -> str:
    source_alias = "src"
    interval_end = f"COALESCE({source_alias}.{end_col}, {source_alias}.{start_col} + INTERVAL '1' HOUR)"
    icu_hours = (
        "CAST(CEIL(date_diff('second', co.icu_intime, co.icu_outtime) / 3600.0) "
        "AS INTEGER)"
    )
    interval_start_hour = (
        f"CAST(FLOOR(date_diff('second', co.icu_intime, {source_alias}.{start_col}) "
        "/ 3600.0) AS INTEGER)"
    )
    interval_end_hour = (
        f"CAST(CEIL(date_diff('second', co.icu_intime, {interval_end}) / 3600.0) "
        "AS INTEGER)"
    )
    from_clause = f"""
    mimiciv_derived.{table_name} AS {source_alias}
    INNER JOIN cohort AS co
        ON {source_alias}.stay_id = co.stay_id
       AND {source_alias}.{start_col} IS NOT NULL
       AND {source_alias}.{start_col} < co.icu_outtime
       AND {interval_end} > co.icu_intime
    CROSS JOIN range(
        GREATEST(0, {interval_start_hour}),
        LEAST({icu_hours}, {interval_end_hour})
    ) AS h(hour)
    """
    hour_start = "co.icu_intime + h.hour * INTERVAL '1' HOUR"

    text_expr = row_text_expr(source_alias, table_name, columns, include_units=include_units)
    any_value = any_not_null_expr(source_alias, columns)
    return f"""
    SELECT
        co.subject_id AS subject_id,
        co.hadm_id AS hadm_id,
        {source_alias}.stay_id AS stay_id,
        {hour_start} AS event_time,
        '{event_kind}' AS event_kind,
        '{table_name}' AS source_table,
        h.hour AS hour,
        {text_expr} AS text
    FROM {from_clause}
    WHERE ({any_value})
    """


def build_final_dataset(args: argparse.Namespace) -> None:
    con = connect_duckdb(args)
    try:
        create_derived_views(con, args.output_root)

        cohort_base_path = output_final_path(args.output_root, "cohort_base", args.final_dir_name)
        cohort_path = output_final_path(args.output_root, "cohort", args.final_dir_name)
        split_lookup_path = final_dir(args.output_root, args.final_dir_name) / "patient_split.parquet"

        cohort_query = """
        SELECT
            subject_id,
            hadm_id,
            stay_id,
            gender,
            race,
            admission_age,
            icu_intime,
            icu_outtime,
            los_icu,
            hospital_expire_flag,
            first_icu_stay
        FROM mimiciv_derived.icustay_detail
        WHERE admission_age >= 18
          AND los_icu * 24.0 >= 6.0
        """
        copy_table_to_path(con, cohort_query, cohort_base_path)
        write_split_lookup(args, cohort_base_path)
        con.execute(
            f"""
            CREATE OR REPLACE TEMP VIEW cohort_base AS
            SELECT * FROM read_parquet('{sql_literal_path(cohort_base_path)}');
            """
        )
        con.execute(
            f"""
            CREATE OR REPLACE TEMP VIEW patient_split AS
            SELECT * FROM read_parquet('{sql_literal_path(split_lookup_path)}');
            """
        )
        con.execute(
            """
            CREATE OR REPLACE TEMP VIEW cohort AS
            SELECT cb.*, ps.split
            FROM cohort_base cb
            INNER JOIN patient_split ps USING (subject_id);
            """
        )

        event_fragment_queries: list[tuple[str, str, str]] = []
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
        interval_observation_tables = {"weight_durations"}
        endtime_observation_tables = {"sofa"}
        subject_time_tables = {"rhythm"}

        for table_name, columns in OBSERVATION_TABLES.items():
            if table_name in interval_observation_tables:
                query = (
                    make_interval_feature_union_sql(
                        table_name,
                        columns,
                        "starttime",
                        "endtime",
                        "state",
                        include_units=args.include_units,
                    )
                )
            elif table_name in endtime_observation_tables:
                query = make_feature_union_sql(
                    table_name,
                    columns,
                    "endtime",
                    "state",
                    "stay",
                    include_units=args.include_units,
                )
            else:
                join_mode = "stay"
                if table_name in hadm_time_tables:
                    join_mode = "hadm_time"
                elif table_name in subject_time_tables:
                    join_mode = "subject_time"
                query = (
                    make_feature_union_sql(
                        table_name,
                        columns,
                        "charttime",
                        "state",
                        join_mode,
                        include_units=args.include_units,
                    )
                )
            event_fragment_queries.append(("state", table_name, query))

        action_point_tables = {"rrt", "crrt", "ventilator_setting"}
        action_interval_tables = {
            "vasoactive_agent": ("starttime", "endtime"),
            "norepinephrine_equivalent_dose": ("starttime", "endtime"),
            "antibiotic": ("starttime", "stoptime"),
            "ventilation": ("starttime", "endtime"),
            "invasive_line": ("starttime", "endtime"),
            "neuroblock": ("starttime", "endtime"),
        }
        for table_name, columns in ACTION_TABLES.items():
            if table_name in action_point_tables:
                query = make_feature_union_sql(
                    table_name,
                    columns,
                    "charttime",
                    "action",
                    "stay",
                    include_units=args.include_units,
                )
            else:
                start_col, end_col = action_interval_tables[table_name]
                query = (
                    make_interval_feature_union_sql(
                        table_name,
                        columns,
                        start_col,
                        end_col,
                        "action",
                        include_units=args.include_units,
                    )
                )
            event_fragment_queries.append(("action", table_name, query))

        fragment_dir = final_dir(args.output_root, args.final_dir_name) / "event_fragments"
        fragment_dir.mkdir(parents=True, exist_ok=True)
        for old_fragment in fragment_dir.glob("*.parquet"):
            old_fragment.unlink()

        fragment_paths: list[Path] = []
        for index, (event_kind, table_name, query) in enumerate(event_fragment_queries, 1):
            fragment_path = event_fragment_path(
                args.output_root,
                index,
                table_name,
                event_kind,
                args.final_dir_name,
            )
            copy_table_to_path(con, query, fragment_path)
            fragment_paths.append(fragment_path)
            rows = pq.ParquetFile(fragment_path).metadata.num_rows
            LOG.info("[event fragment] %s.%s rows=%d", event_kind, table_name, rows)

        fragment_glob = fragment_dir / "*.parquet"
        con.execute(
            f"""
            CREATE OR REPLACE TEMP VIEW event_fragments AS
            SELECT * FROM read_parquet('{sql_literal_path(fragment_glob)}');
            """
        )

        con.execute(
            """
            CREATE OR REPLACE TEMP VIEW observed_stays AS
            SELECT DISTINCT stay_id
            FROM event_fragments
            WHERE event_kind = 'state'
            """
        )
        copy_table_to_path(
            con,
            """
            SELECT co.*
            FROM cohort co
            INNER JOIN observed_stays os USING (stay_id)
            """,
            cohort_path,
        )
        con.execute(
            f"""
            CREATE OR REPLACE TEMP VIEW cohort AS
            SELECT * FROM read_parquet('{sql_literal_path(cohort_path)}');
            """
        )

        windows_query = f"""
        WITH max_hour AS (
            SELECT
                co.*,
                CAST(FLOOR(date_diff('second', icu_intime, icu_outtime) / 3600.0) AS INTEGER)
                    AS available_hours
            FROM cohort co
            INNER JOIN observed_stays os USING (stay_id)
        ), window_starts AS (
            SELECT
                *,
                CASE
                    WHEN available_hours <= {args.max_hours} THEN [0]
                    ELSE range(0, available_hours - {args.max_hours} + 1, {args.stride_hours})
                END AS starts
            FROM max_hour
        )
        SELECT
            md5(CAST(stay_id AS VARCHAR) || ':' || CAST(start_hour AS VARCHAR)) AS window_id,
            subject_id,
            hadm_id,
            stay_id,
            split,
            gender,
            race,
            admission_age,
            hospital_expire_flag,
            first_icu_stay,
            icu_intime,
            icu_outtime,
            start_hour,
            LEAST(start_hour + {args.max_hours}, available_hours) AS end_hour,
            'Age: ' || CAST(ROUND(admission_age, 1) AS VARCHAR)
              || '. Gender: ' || COALESCE(gender, 'unknown')
              || '. Race: ' || COALESCE(race, 'unknown')
              || '. ICU admission time: ' || CAST(icu_intime AS VARCHAR)
              || '.' AS demographics_text
        FROM window_starts
        CROSS JOIN UNNEST(starts) AS s(start_hour)
        WHERE available_hours >= 6
        """
        windows_path = output_final_path(args.output_root, "windows", args.final_dir_name)
        copy_table_to_path(con, windows_query, windows_path)
        con.execute(
            f"""
            CREATE OR REPLACE TEMP VIEW windows AS
            SELECT * FROM read_parquet('{sql_literal_path(windows_path)}');
            """
        )

        stay_hour_event_text_query = """
        SELECT
            stay_id,
            hour,
            event_kind,
            string_agg(
                text,
                ' ' ORDER BY event_time, source_table, text
            ) AS text
        FROM event_fragments
        GROUP BY stay_id, hour, event_kind
        """
        stay_hour_event_text_path = output_final_path(
            args.output_root,
            "stay_hour_event_text",
            args.final_dir_name,
        )
        copy_table_to_path(con, stay_hour_event_text_query, stay_hour_event_text_path)
        con.execute(
            f"""
            CREATE OR REPLACE TEMP VIEW stay_hour_event_text AS
            SELECT * FROM read_parquet('{sql_literal_path(stay_hour_event_text_path)}');
            """
        )

        hourly_query = f"""
        WITH hours AS (
            SELECT
                w.*,
                h.hour_in_window,
                w.start_hour + h.hour_in_window AS absolute_hour
            FROM windows w
            CROSS JOIN range(0, {args.max_hours}) AS h(hour_in_window)
            WHERE w.start_hour + h.hour_in_window < w.end_hour
        )
        SELECT
            h.window_id,
            h.subject_id,
            h.hadm_id,
            h.stay_id,
            h.split,
            h.hour_in_window AS hour,
            h.absolute_hour,
            h.demographics_text,
            't=' || CAST(h.hour_in_window AS VARCHAR) || 'h | '
              || COALESCE(MAX(CASE WHEN et.event_kind = 'state' THEN et.text END), '') AS state_text,
            't=' || CAST(h.hour_in_window AS VARCHAR) || 'h | '
              || COALESCE(MAX(CASE WHEN et.event_kind = 'action' THEN et.text END), '') AS action_text
        FROM hours h
        LEFT JOIN stay_hour_event_text et
            ON h.stay_id = et.stay_id
           AND h.absolute_hour = et.hour
        GROUP BY
            h.window_id,
            h.subject_id,
            h.hadm_id,
            h.stay_id,
            h.split,
            h.hour_in_window,
            h.absolute_hour,
            h.demographics_text
        ORDER BY h.window_id, h.hour_in_window
        """
        hourly_path = output_final_path(args.output_root, "hourly_text", args.final_dir_name)
        copy_table_to_path(con, hourly_query, hourly_path)

        counts = {
            "cohort": con.execute(f"SELECT COUNT(*) FROM read_parquet('{sql_literal_path(cohort_path)}')").fetchone()[0],
            "windows": con.execute(f"SELECT COUNT(*) FROM read_parquet('{sql_literal_path(windows_path)}')").fetchone()[0],
            "hourly_text": con.execute(f"SELECT COUNT(*) FROM read_parquet('{sql_literal_path(hourly_path)}')").fetchone()[0],
        }
        for name, rows in counts.items():
            LOG.info("[final] %s rows=%d", name, rows)
    finally:
        con.close()


def validate_outputs(args: argparse.Namespace) -> None:
    missing: list[Path] = []
    for table_name in DERIVED_EXPORT_TABLES:
        path = derived_path(args.output_root, table_name)
        if not path.exists():
            missing.append(path)
        else:
            pf = pq.ParquetFile(path)
            LOG.info("[OK derived] %s rows=%d", path.name, pf.metadata.num_rows)

    for name in ("cohort", "windows", "hourly_text"):
        path = output_final_path(args.output_root, name, args.final_dir_name)
        if not path.exists():
            missing.append(path)
        else:
            pf = pq.ParquetFile(path)
            LOG.info("[OK final] %s rows=%d", path.name, pf.metadata.num_rows)

    if missing:
        for path in missing:
            LOG.error("[MISSING] %s", path)
        raise SystemExit(f"Missing {len(missing)} expected outputs.")

    LOG.info("All Clin-JEPA preprocessing outputs are present.")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "phase",
        choices=("validate-inputs", "raw", "derived", "final", "validate-outputs", "all"),
    )
    parser.add_argument("--mimic-root", type=Path, default=DEFAULT_MIMIC_ROOT)
    parser.add_argument("--mimic-code-root", type=Path, default=DEFAULT_MIMIC_CODE_ROOT)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--duckdb-threads", type=int, default=int(os.environ.get("DUCKDB_THREADS", "4")))
    parser.add_argument("--duckdb-memory", type=str, default=os.environ.get("DUCKDB_MEMORY_LIMIT", "24GB"))
    parser.add_argument("--raw-batch-size", type=int, default=500_000)
    parser.add_argument("--max-hours", type=int, default=72)
    parser.add_argument("--stride-hours", type=int, default=12)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--final-dir-name",
        default="final",
        help="Directory under output-root for final text outputs. Defaults to final.",
    )
    parser.add_argument(
        "--include-units",
        action="store_true",
        help="Append fixed display units from ehrwm.data.clinical_units to numeric feature text.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    args.output_root = args.output_root.resolve()
    args.mimic_root = args.mimic_root.resolve()
    args.mimic_code_root = args.mimic_code_root.resolve()
    args.output_root.mkdir(parents=True, exist_ok=True)
    configure_logging(args.output_root)

    LOG.info("phase=%s", args.phase)
    LOG.info("mimic_root=%s", args.mimic_root)
    LOG.info("mimic_code_root=%s", args.mimic_code_root)
    LOG.info("output_root=%s", args.output_root)
    LOG.info("final_dir=%s", final_dir(args.output_root, args.final_dir_name))
    LOG.info("include_units=%s", args.include_units)

    if args.phase == "validate-inputs":
        validate_inputs(args)
    elif args.phase == "raw":
        phase_raw(args)
    elif args.phase == "derived":
        phase_derived(args)
    elif args.phase == "final":
        build_final_dataset(args)
    elif args.phase == "validate-outputs":
        validate_outputs(args)
    elif args.phase == "all":
        validate_inputs(args)
        phase_raw(args)
        phase_derived(args)
        build_final_dataset(args)
        validate_outputs(args)
    else:
        raise AssertionError(args.phase)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
