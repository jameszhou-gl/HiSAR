"""Build stay-level labels for downstream EHRWM risk prediction.

The labels are anchored at ICU admission and use one row per ICU stay.  Death
timing uses MIMIC-IV admission ``deathtime`` when available and falls back to
the patient-level ``dod`` date for post-discharge horizon labels.  Date-only
``dod`` is necessarily approximate; the manifest records this explicitly.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from datetime import date, datetime
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.dataset as ds
import pyarrow.parquet as pq

LOG = logging.getLogger("ehrwm.downstream.build_stay_level_labels")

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


def configure_logging() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(name)-36s %(levelname)-8s %(message)s",
        stream=sys.stdout,
    )


def read_rows(path: Path, *, columns: list[str] | None = None) -> list[dict[str, Any]]:
    if path.is_dir():
        table = ds.dataset(path, format="parquet").to_table(columns=columns)
    else:
        table = pq.read_table(path, columns=columns)
    return table.to_pylist()


def as_datetime(value: Any) -> datetime | None:
    return value if isinstance(value, datetime) else None


def as_date(value: Any) -> date | None:
    if isinstance(value, datetime):
        return value.date()
    return value if isinstance(value, date) else None


def within_days_from_icu(
    *,
    death_time: datetime | None,
    death_date: date | None,
    icu_intime: datetime,
    days: int,
) -> int:
    if death_time is not None:
        delta_hours = (death_time - icu_intime).total_seconds() / 3600.0
        return int(0.0 <= delta_hours <= days * 24.0)
    if death_date is not None:
        delta_days = (death_date - icu_intime.date()).days
        return int(0 <= delta_days <= days)
    return 0


def death_during_icu(
    *,
    death_time: datetime | None,
    death_date: date | None,
    icu_intime: datetime,
    icu_outtime: datetime,
) -> int:
    if death_time is not None:
        return int(icu_intime <= death_time <= icu_outtime)
    if death_date is not None:
        # Approximation only used when an exact admission death time is absent.
        return int(icu_intime.date() <= death_date <= icu_outtime.date())
    return 0


def summarize_task(rows: list[dict[str, Any]], task: str) -> dict[str, Any]:
    values = [row.get(task) for row in rows]
    known = [int(value) for value in values if value is not None]
    positives = int(sum(known))
    total = len(known)
    return {
        "n": total,
        "positive": positives,
        "missing": len(values) - total,
        "prevalence": (positives / total) if total else None,
    }


def prevalence_by_split(rows: list[dict[str, Any]], task: str) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for split in sorted({str(row["split"]) for row in rows}):
        split_rows = [row for row in rows if str(row["split"]) == split]
        out[split] = summarize_task(split_rows, task)
    return out


def build_labels(processed_root: Path, output_dir: Path, context_length: int) -> tuple[Path, Path]:
    processed_root = processed_root.expanduser().resolve()
    output_dir = output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    cohort_path = processed_root / "final" / "cohort.parquet"
    admissions_path = processed_root / "raw" / "mimiciv_hosp.admissions"
    patients_path = processed_root / "raw" / "mimiciv_hosp.patients"
    detail_path = processed_root / "derived" / "mimiciv_derived.icustay_detail.parquet"
    sepsis_path = processed_root / "derived" / "mimiciv_derived.sepsis3.parquet"
    trajectory_index = processed_root / "text" / "trajectory_index.parquet"
    for path in [cohort_path, trajectory_index]:
        if not path.exists():
            raise FileNotFoundError(f"required input is missing: {path}")
    raw_admissions_available = admissions_path.exists()
    raw_patients_available = patients_path.exists()
    detail_available = detail_path.exists()
    if not raw_admissions_available:
        LOG.warning("raw admissions parquet not found at %s; falling back to cohort/icustay_detail fields", admissions_path)
    if not raw_patients_available:
        LOG.warning("raw patients parquet not found at %s; falling back to icustay_detail.dod", patients_path)
    if not raw_patients_available and not detail_available:
        raise FileNotFoundError(
            "need either raw/mimiciv_hosp.patients or derived/mimiciv_derived.icustay_detail.parquet "
            "to build post-ICU mortality labels"
        )

    cohort_rows = read_rows(
        cohort_path,
        columns=[
            "subject_id",
            "hadm_id",
            "stay_id",
            "split",
            "icu_intime",
            "icu_outtime",
            "los_icu",
            "hospital_expire_flag",
        ],
    )
    detail_rows = (
        read_rows(detail_path, columns=["subject_id", "hadm_id", "stay_id", "dod", "hospital_expire_flag"])
        if detail_available
        else []
    )
    detail_by_stay = {int(row["stay_id"]): row for row in detail_rows}
    if raw_admissions_available:
        admission_rows = read_rows(
            admissions_path,
            columns=["subject_id", "hadm_id", "deathtime", "hospital_expire_flag"],
        )
    else:
        admission_rows = [
            {
                "subject_id": row["subject_id"],
                "hadm_id": row["hadm_id"],
                "deathtime": None,
                "hospital_expire_flag": row.get("hospital_expire_flag"),
            }
            for row in detail_rows
        ]
    patient_rows = (
        read_rows(patients_path, columns=["subject_id", "dod"])
        if raw_patients_available
        else [{"subject_id": row["subject_id"], "dod": row.get("dod")} for row in detail_rows]
    )
    admissions_by_hadm = {int(row["hadm_id"]): row for row in admission_rows}
    dod_by_subject = {int(row["subject_id"]): as_date(row.get("dod")) for row in patient_rows}

    sepsis_stays: set[int] = set()
    if sepsis_path.exists():
        for row in read_rows(sepsis_path, columns=["stay_id", "sepsis3"]):
            if bool(row.get("sepsis3")):
                sepsis_stays.add(int(row["stay_id"]))
    else:
        LOG.warning("sepsis3 concept not found at %s; sepsis_ever will be zero", sepsis_path)

    rows: list[dict[str, Any]] = []
    approx_icu_death_count = 0
    for row in cohort_rows:
        stay_id = int(row["stay_id"])
        subject_id = int(row["subject_id"])
        hadm_id = int(row["hadm_id"])
        icu_intime = as_datetime(row["icu_intime"])
        icu_outtime = as_datetime(row["icu_outtime"])
        if icu_intime is None or icu_outtime is None:
            LOG.warning("skipping stay_id=%s with missing ICU times", stay_id)
            continue

        admission = admissions_by_hadm.get(hadm_id, {})
        deathtime = as_datetime(admission.get("deathtime"))
        detail = detail_by_stay.get(stay_id, {})
        dod = dod_by_subject.get(subject_id) or as_date(detail.get("dod"))
        if deathtime is None and dod is not None and icu_intime.date() <= dod <= icu_outtime.date():
            approx_icu_death_count += 1
        los_hours = (icu_outtime - icu_intime).total_seconds() / 3600.0
        hospital_flag = admission.get(
            "hospital_expire_flag",
            detail.get("hospital_expire_flag", row.get("hospital_expire_flag")),
        )

        out = {
            "subject_id": subject_id,
            "hadm_id": hadm_id,
            "stay_id": stay_id,
            "split": str(row["split"]),
            "icu_intime": icu_intime,
            "icu_outtime": icu_outtime,
            "icu_los_hours": float(los_hours),
            "hospital_mortality": int(hospital_flag or 0),
            "true_icu_mortality": death_during_icu(
                death_time=deathtime,
                death_date=dod,
                icu_intime=icu_intime,
                icu_outtime=icu_outtime,
            ),
            "mortality_7d": within_days_from_icu(
                death_time=deathtime, death_date=dod, icu_intime=icu_intime, days=7
            ),
            "mortality_14d": within_days_from_icu(
                death_time=deathtime, death_date=dod, icu_intime=icu_intime, days=14
            ),
            "mortality_30d": within_days_from_icu(
                death_time=deathtime, death_date=dod, icu_intime=icu_intime, days=30
            ),
            "mortality_90d": within_days_from_icu(
                death_time=deathtime, death_date=dod, icu_intime=icu_intime, days=90
            ),
            "prolonged_icu_stay_7d": int(los_hours > 7.0 * 24.0),
            "sepsis_ever": int(stay_id in sepsis_stays),
        }
        rows.append(out)

    table = pa.Table.from_pylist(rows)
    labels_path = output_dir / "stay_level_labels.parquet"
    pq.write_table(table, labels_path, compression="zstd")

    trajectory = ds.dataset(trajectory_index, format="parquet")
    start_filter = pc.field("start_hour") == 0
    context_filter = start_filter & (pc.field("num_hours") >= int(context_length))
    manifest = {
        "row_count": len(rows),
        "context_length_for_logging": context_length,
        "stays_with_start_row": int(trajectory.count_rows(filter=start_filter)),
        "stays_with_at_least_context_length_hours": int(trajectory.count_rows(filter=context_filter)),
        "tasks": {task: summarize_task(rows, task) for task in TASKS},
        "tasks_by_split": {task: prevalence_by_split(rows, task) for task in TASKS},
        "sources": {
            "cohort": str(cohort_path),
            "admissions": str(admissions_path) if raw_admissions_available else None,
            "patients": str(patients_path) if raw_patients_available else None,
            "icustay_detail_fallback": str(detail_path) if detail_available else None,
            "sepsis3": str(sepsis_path),
            "trajectory_index": str(trajectory_index),
        },
        "approximations": {
            "hospital_mortality": (
                "MIMIC-IV admissions.hospital_expire_flag when raw admissions parquet is available; "
                "otherwise cohort/detail hospital_expire_flag."
            ),
            "true_icu_mortality": (
                "Uses admissions.deathtime when available; otherwise uses patient-level dod date "
                "with an inclusive ICU date-overlap approximation."
            ),
            "horizon_mortality": (
                "Uses admissions.deathtime when available; otherwise uses date-level patients.dod. "
                "Date-only deaths are compared at day resolution from ICU admission date."
            ),
            "raw_admissions_available": raw_admissions_available,
            "raw_patients_available": raw_patients_available,
            "sepsis_ever": "Any stay_id with mimiciv_derived.sepsis3.sepsis3 == true.",
            "date_only_icu_death_overlap_count": approx_icu_death_count,
        },
    }
    manifest_path = output_dir / "stay_level_labels_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True, default=str) + "\n")

    LOG.info("wrote labels=%s rows=%d", labels_path, len(rows))
    for task in TASKS:
        stats = manifest["tasks"][task]
        LOG.info(
            "%s positives=%d n=%d prevalence=%s missing=%d",
            task,
            stats["positive"],
            stats["n"],
            "nan" if stats["prevalence"] is None else f"{stats['prevalence']:.4f}",
            stats["missing"],
        )
    LOG.info("wrote manifest=%s", manifest_path)
    return labels_path, manifest_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--processed-root", type=Path, default=Path("output/mimiciv_2_2_clinjepa_w_units"))
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--context-length", type=int, default=12)
    return parser.parse_args()


def main() -> int:
    configure_logging()
    args = parse_args()
    output_dir = args.output_dir or (args.processed_root / "downstream")
    build_labels(args.processed_root, output_dir, context_length=args.context_length)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
