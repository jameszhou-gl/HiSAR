"""Build text trajectory artifacts from Clin-JEPA-style hourly parquet outputs."""

from __future__ import annotations

import argparse
import json
import logging
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import duckdb
import pyarrow.parquet as pq

LOG = logging.getLogger("ehrwm.data.trajectory_text")


@dataclass(frozen=True)
class TrajectoryTextPaths:
    """Resolved paths for the text trajectory layer."""

    processed_root: Path
    final_dir: Path
    text_dir: Path
    windows: Path
    hourly_text: Path
    stay_hour_event_text: Path
    trajectory_index: Path
    stay_hour_text: Path
    trajectories: Path
    unique_texts: Path
    stats_json: Path


def resolve_paths(
    processed_root: Path,
    output_dir: Path | None = None,
    final_dir_name: str = "final",
) -> TrajectoryTextPaths:
    processed_root = processed_root.expanduser().resolve()
    final_dir = processed_root / final_dir_name
    text_dir = (output_dir or processed_root / "text").expanduser().resolve()
    return TrajectoryTextPaths(
        processed_root=processed_root,
        final_dir=final_dir,
        text_dir=text_dir,
        windows=final_dir / "windows.parquet",
        hourly_text=final_dir / "hourly_text.parquet",
        stay_hour_event_text=final_dir / "stay_hour_event_text.parquet",
        trajectory_index=text_dir / "trajectory_index.parquet",
        stay_hour_text=text_dir / "stay_hour_text.parquet",
        trajectories=text_dir / "trajectories.parquet",
        unique_texts=text_dir / "unique_texts.parquet",
        stats_json=text_dir / "trajectory_text_stats.json",
    )


def sql_path(path: Path) -> str:
    return str(path).replace("'", "''")


def connect(
    memory_limit: str,
    threads: int,
    temp_dir: Path | None = None,
    max_temp_size: str | None = None,
) -> duckdb.DuckDBPyConnection:
    con = duckdb.connect(database=":memory:")
    con.execute(f"SET memory_limit = '{memory_limit}'")
    con.execute(f"SET threads = {threads}")
    con.execute("SET preserve_insertion_order = false")
    if temp_dir is not None:
        temp_dir.mkdir(parents=True, exist_ok=True)
        con.execute(f"SET temp_directory = '{sql_path(temp_dir)}'")
    if max_temp_size:
        con.execute(f"SET max_temp_directory_size = '{max_temp_size}'")
    return con


def ensure_inputs(paths: TrajectoryTextPaths, layout: str) -> None:
    if layout == "compact":
        required = [paths.windows, paths.stay_hour_event_text]
    elif layout == "list":
        required = [paths.hourly_text]
    else:
        raise ValueError(f"unknown layout: {layout}")
    missing = [path for path in required if not path.exists()]
    if missing:
        missing_text = ", ".join(str(path) for path in missing)
        raise FileNotFoundError(
            f"Missing required final parquet output(s): {missing_text}. "
            "Run `python mimic-code-py/clinjepa_mimiciv.py final` first."
        )


def default_temp_dir(paths: TrajectoryTextPaths) -> Path:
    return paths.text_dir / "_duckdb_tmp"


def hourly_source_sql(paths: TrajectoryTextPaths, split: str | None, limit_windows: int | None) -> str:
    filters = []
    if split:
        split_sql = split.replace("'", "''")
        filters.append(f"split = '{split_sql}'")
    where_sql = "WHERE " + " AND ".join(filters) if filters else ""
    hourly_path = sql_path(paths.hourly_text)
    if limit_windows is None:
        return f"""
        SELECT *
        FROM read_parquet('{hourly_path}')
        {where_sql}
        """

    return f"""
    WITH selected_windows AS (
        SELECT DISTINCT window_id
        FROM read_parquet('{hourly_path}')
        {where_sql}
        ORDER BY window_id
        LIMIT {int(limit_windows)}
    )
    SELECT h.*
    FROM read_parquet('{hourly_path}') h
    INNER JOIN selected_windows sw USING (window_id)
    """


def window_index_sql(
    paths: TrajectoryTextPaths,
    split: str | None,
    limit_windows: int | None,
    min_hours: int,
) -> str:
    filters = [f"(end_hour - start_hour) >= {int(min_hours)}"]
    if split:
        split_sql = split.replace("'", "''")
        filters.append(f"split = '{split_sql}'")
    where_sql = " AND ".join(filters)
    windows_path = sql_path(paths.windows)
    base = f"""
    SELECT
        window_id,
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
        end_hour,
        end_hour - start_hour AS num_hours,
        demographics_text
    FROM read_parquet('{windows_path}')
    WHERE {where_sql}
    """
    if limit_windows is None:
        return f"""
        {base}
        ORDER BY split, window_id
        """
    return f"""
    WITH base AS (
        {base}
    )
    SELECT *
    FROM base
    ORDER BY split, window_id
    LIMIT {int(limit_windows)}
    """


def build_compact_text_layer(
    paths: TrajectoryTextPaths,
    *,
    memory_limit: str,
    threads: int,
    temp_dir: Path | None,
    max_temp_size: str,
    split: str | None = None,
    limit_windows: int | None = None,
    min_hours: int = 2,
) -> dict[str, Any]:
    """Build a non-duplicated trajectory index plus stay-hour text table."""

    ensure_inputs(paths, "compact")
    paths.text_dir.mkdir(parents=True, exist_ok=True)
    temp_dir = temp_dir or default_temp_dir(paths)
    con = connect(memory_limit, threads, temp_dir, max_temp_size)
    try:
        LOG.info("temporary spill directory=%s max_temp_size=%s", temp_dir, max_temp_size)
        LOG.info("building trajectory index -> %s", paths.trajectory_index)
        con.execute(
            f"""
            COPY (
                {window_index_sql(paths, split, limit_windows, min_hours)}
            )
            TO '{sql_path(paths.trajectory_index)}'
            (FORMAT PARQUET, COMPRESSION ZSTD)
            """
        )
        LOG.info("building stay-hour text -> %s", paths.stay_hour_text)
        con.execute(
            f"""
            COPY (
                WITH idx AS (
                    SELECT *
                    FROM read_parquet('{sql_path(paths.trajectory_index)}')
                ), stay_bounds AS (
                    SELECT
                        stay_id,
                        min(start_hour) AS min_hour,
                        max(end_hour) AS max_hour
                    FROM idx
                    GROUP BY stay_id
                ), source AS (
                    SELECT
                        et.stay_id,
                        et.hour AS absolute_hour,
                        et.event_kind,
                        et.text
                    FROM read_parquet('{sql_path(paths.stay_hour_event_text)}') et
                    INNER JOIN stay_bounds b
                        ON et.stay_id = b.stay_id
                       AND et.hour >= b.min_hour
                       AND et.hour < b.max_hour
                ), pivoted AS (
                    SELECT
                        stay_id,
                        absolute_hour,
                        COALESCE(max(CASE WHEN event_kind = 'state' THEN text END), '') AS state_events,
                        COALESCE(max(CASE WHEN event_kind = 'action' THEN text END), '') AS action_events
                    FROM source
                    GROUP BY stay_id, absolute_hour
                )
                SELECT
                    stay_id,
                    absolute_hour,
                    state_events,
                    action_events,
                    length(state_events) AS state_chars,
                    length(action_events) AS action_chars
                FROM pivoted
                ORDER BY stay_id, absolute_hour
            )
            TO '{sql_path(paths.stay_hour_text)}'
            (FORMAT PARQUET, COMPRESSION ZSTD)
            """
        )
        stats = collect_compact_stats(con, paths)
        paths.stats_json.write_text(json.dumps(stats, indent=2, sort_keys=True) + "\n")
        return stats
    finally:
        con.close()


def build_trajectories(
    paths: TrajectoryTextPaths,
    *,
    memory_limit: str,
    threads: int,
    temp_dir: Path | None,
    max_temp_size: str,
    split: str | None = None,
    limit_windows: int | None = None,
    min_hours: int = 2,
) -> dict[str, Any]:
    """Group hourly rows into one row per trajectory window."""

    ensure_inputs(paths, "list")
    paths.text_dir.mkdir(parents=True, exist_ok=True)
    source_sql = hourly_source_sql(paths, split, limit_windows)
    temp_dir = temp_dir or default_temp_dir(paths)
    con = connect(memory_limit, threads, temp_dir, max_temp_size)
    try:
        LOG.info("temporary spill directory=%s max_temp_size=%s", temp_dir, max_temp_size)
        LOG.info("building trajectories -> %s", paths.trajectories)
        con.execute(
            f"""
            COPY (
                WITH hourly AS (
                    {source_sql}
                )
                SELECT
                    window_id,
                    any_value(subject_id) AS subject_id,
                    any_value(hadm_id) AS hadm_id,
                    any_value(stay_id) AS stay_id,
                    any_value(split) AS split,
                    any_value(demographics_text) AS demographics_text,
                    list(hour ORDER BY hour) AS hours,
                    list(absolute_hour ORDER BY hour) AS absolute_hours,
                    list(state_text ORDER BY hour) AS state_texts,
                    list(action_text ORDER BY hour) AS action_texts,
                    count(*) AS num_hours,
                    sum(length(state_text)) AS state_chars,
                    sum(length(action_text)) AS action_chars
                FROM hourly
                GROUP BY window_id
                HAVING count(*) >= {int(min_hours)}
                ORDER BY split, window_id
            )
            TO '{sql_path(paths.trajectories)}'
            (FORMAT PARQUET, COMPRESSION ZSTD)
            """
        )
        stats = collect_stats(con, paths)
        paths.stats_json.write_text(json.dumps(stats, indent=2, sort_keys=True) + "\n")
        return stats
    finally:
        con.close()


def collect_compact_stats(con: duckdb.DuckDBPyConnection, paths: TrajectoryTextPaths) -> dict[str, Any]:
    index_path = sql_path(paths.trajectory_index)
    stay_hour_path = sql_path(paths.stay_hour_text)
    trajectory_rows = pq.ParquetFile(paths.trajectory_index).metadata.num_rows
    stay_hour_rows = pq.ParquetFile(paths.stay_hour_text).metadata.num_rows
    by_split = con.execute(
        f"""
        SELECT
            split,
            count(*) AS windows,
            sum(num_hours) AS target_hour_rows,
            min(num_hours) AS min_hours,
            max(num_hours) AS max_hours,
            avg(num_hours) AS mean_hours
        FROM read_parquet('{index_path}')
        GROUP BY split
        ORDER BY split
        """
    ).fetchall()
    text_stats = con.execute(
        f"""
        SELECT
            count(*) AS observed_stay_hour_rows,
            avg(state_chars) AS mean_state_chars,
            avg(action_chars) AS mean_action_chars,
            max(state_chars) AS max_state_chars,
            max(action_chars) AS max_action_chars
        FROM read_parquet('{stay_hour_path}')
        """
    ).fetchone()
    split_columns = ["split", "windows", "target_hour_rows", "min_hours", "max_hours", "mean_hours"]
    text_columns = [
        "observed_stay_hour_rows",
        "mean_state_chars",
        "mean_action_chars",
        "max_state_chars",
        "max_action_chars",
    ]
    return {
        "layout": "compact",
        "paths": {k: str(v) for k, v in asdict(paths).items()},
        "trajectory_rows": trajectory_rows,
        "stay_hour_text_rows": stay_hour_rows,
        "by_split": [dict(zip(split_columns, row)) for row in by_split],
        "stay_hour_text": dict(zip(text_columns, text_stats)),
    }


def collect_stats(con: duckdb.DuckDBPyConnection, paths: TrajectoryTextPaths) -> dict[str, Any]:
    trajectory_path = sql_path(paths.trajectories)
    row_count = pq.ParquetFile(paths.trajectories).metadata.num_rows
    by_split = con.execute(
        f"""
        SELECT
            split,
            count(*) AS windows,
            sum(num_hours) AS hour_rows,
            min(num_hours) AS min_hours,
            max(num_hours) AS max_hours,
            avg(num_hours) AS mean_hours,
            avg(state_chars) AS mean_state_chars,
            avg(action_chars) AS mean_action_chars
        FROM read_parquet('{trajectory_path}')
        GROUP BY split
        ORDER BY split
        """
    ).fetchall()
    columns = [
        "split",
        "windows",
        "hour_rows",
        "min_hours",
        "max_hours",
        "mean_hours",
        "mean_state_chars",
        "mean_action_chars",
    ]
    return {
        "layout": "list",
        "paths": {k: str(v) for k, v in asdict(paths).items()},
        "trajectory_rows": row_count,
        "by_split": [dict(zip(columns, row)) for row in by_split],
    }


def build_unique_texts_from_list(
    paths: TrajectoryTextPaths,
    *,
    memory_limit: str,
    threads: int,
    temp_dir: Path | None,
    max_temp_size: str,
) -> int:
    """Export de-duplicated text fragments for tokenizer caching."""

    if not paths.trajectories.exists():
        raise FileNotFoundError(f"Missing trajectories parquet: {paths.trajectories}")
    paths.text_dir.mkdir(parents=True, exist_ok=True)
    temp_dir = temp_dir or default_temp_dir(paths)
    con = connect(memory_limit, threads, temp_dir, max_temp_size)
    try:
        LOG.info("building unique text table -> %s", paths.unique_texts)
        con.execute(
            f"""
            COPY (
                WITH trj AS (
                    SELECT *
                    FROM read_parquet('{sql_path(paths.trajectories)}')
                ), fragments AS (
                    SELECT
                        'demographics' AS text_kind,
                        demographics_text AS text
                    FROM trj
                    UNION ALL
                    SELECT
                        'state' AS text_kind,
                        state_text AS text
                    FROM trj, UNNEST(state_texts) AS s(state_text)
                    UNION ALL
                    SELECT
                        'action' AS text_kind,
                        action_text AS text
                    FROM trj, UNNEST(action_texts) AS a(action_text)
                )
                SELECT
                    md5(text_kind || ':' || text) AS text_id,
                    text_kind,
                    text,
                    length(text) AS num_chars
                FROM fragments
                GROUP BY text_kind, text
                ORDER BY text_kind, text_id
            )
            TO '{sql_path(paths.unique_texts)}'
            (FORMAT PARQUET, COMPRESSION ZSTD)
            """
        )
        return pq.ParquetFile(paths.unique_texts).metadata.num_rows
    finally:
        con.close()


def build_unique_texts_from_compact(
    paths: TrajectoryTextPaths,
    *,
    memory_limit: str,
    threads: int,
    temp_dir: Path | None,
    max_temp_size: str,
) -> int:
    """Export de-duplicated compact text fragments for tokenizer caching."""

    if not paths.trajectory_index.exists():
        raise FileNotFoundError(f"Missing trajectory index parquet: {paths.trajectory_index}")
    if not paths.stay_hour_text.exists():
        raise FileNotFoundError(f"Missing stay-hour text parquet: {paths.stay_hour_text}")
    paths.text_dir.mkdir(parents=True, exist_ok=True)
    temp_dir = temp_dir or default_temp_dir(paths)
    con = connect(memory_limit, threads, temp_dir, max_temp_size)
    try:
        LOG.info("building unique text table -> %s", paths.unique_texts)
        con.execute(
            f"""
            COPY (
                WITH fragments AS (
                    SELECT
                        'demographics' AS text_kind,
                        demographics_text AS text
                    FROM read_parquet('{sql_path(paths.trajectory_index)}')
                    UNION ALL
                    SELECT
                        'state' AS text_kind,
                        state_events AS text
                    FROM read_parquet('{sql_path(paths.stay_hour_text)}')
                    WHERE state_events <> ''
                    UNION ALL
                    SELECT
                        'action' AS text_kind,
                        action_events AS text
                    FROM read_parquet('{sql_path(paths.stay_hour_text)}')
                    WHERE action_events <> ''
                    UNION ALL
                    SELECT 'state' AS text_kind, '' AS text
                    UNION ALL
                    SELECT 'action' AS text_kind, '' AS text
                )
                SELECT
                    md5(text_kind || ':' || text) AS text_id,
                    text_kind,
                    text,
                    length(text) AS num_chars
                FROM fragments
                GROUP BY text_kind, text
                ORDER BY text_kind, text_id
            )
            TO '{sql_path(paths.unique_texts)}'
            (FORMAT PARQUET, COMPRESSION ZSTD)
            """
        )
        return pq.ParquetFile(paths.unique_texts).metadata.num_rows
    finally:
        con.close()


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
        default=Path("output/mimiciv_2_2_clinjepa"),
        help="Root produced by mimic-code-py/clinjepa_mimiciv.py.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Directory for trajectory text artifacts. Defaults to <processed-root>/text.",
    )
    parser.add_argument(
        "--final-dir-name",
        default="final",
        help="Directory under processed-root containing final text parquet inputs.",
    )
    parser.add_argument(
        "--memory-limit",
        dest="memory_limit",
        default="64GB",
        help="Memory limit for parquet grouping/sorting.",
    )
    parser.add_argument("--duckdb-memory", dest="memory_limit", help=argparse.SUPPRESS)
    parser.add_argument(
        "--threads",
        dest="threads",
        type=int,
        default=8,
        help="Number of CPU threads for parquet grouping/sorting.",
    )
    parser.add_argument(
        "--duckdb-threads",
        dest="threads",
        type=int,
        help=argparse.SUPPRESS,
    )
    parser.add_argument(
        "--temp-dir",
        dest="temp_dir",
        type=Path,
        default=None,
        help="Temporary spill directory. Defaults to <output-dir>/_duckdb_tmp on scratch.",
    )
    parser.add_argument(
        "--duckdb-temp-dir",
        dest="temp_dir",
        type=Path,
        help=argparse.SUPPRESS,
    )
    parser.add_argument(
        "--max-temp-size",
        dest="max_temp_size",
        default="80GiB",
        help="Maximum temporary spill space. Increase if scratch has enough free space.",
    )
    parser.add_argument("--duckdb-max-temp", dest="max_temp_size", help=argparse.SUPPRESS)
    parser.add_argument(
        "--layout",
        choices=["compact", "list"],
        default="compact",
        help=(
            "compact writes trajectory_index/stay_hour_text without duplicating overlapping "
            "window text; list materializes one row per window with text arrays."
        ),
    )
    parser.add_argument("--split", choices=["train", "val", "test"], default=None)
    parser.add_argument("--limit-windows", type=int, default=None)
    parser.add_argument("--min-hours", type=int, default=2)
    parser.add_argument(
        "--skip-unique-texts",
        action="store_true",
        help="Skip unique_texts.parquet construction.",
    )
    return parser.parse_args()


def main() -> int:
    configure_logging()
    args = parse_args()
    paths = resolve_paths(args.processed_root, args.output_dir, args.final_dir_name)
    if args.layout == "compact":
        stats = build_compact_text_layer(
            paths,
            memory_limit=args.memory_limit,
            threads=args.threads,
            temp_dir=args.temp_dir,
            max_temp_size=args.max_temp_size,
            split=args.split,
            limit_windows=args.limit_windows,
            min_hours=args.min_hours,
        )
    else:
        stats = build_trajectories(
            paths,
            memory_limit=args.memory_limit,
            threads=args.threads,
            temp_dir=args.temp_dir,
            max_temp_size=args.max_temp_size,
            split=args.split,
            limit_windows=args.limit_windows,
            min_hours=args.min_hours,
        )
    LOG.info("trajectory rows=%s", stats["trajectory_rows"])
    if not args.skip_unique_texts:
        if args.layout == "compact":
            unique_rows = build_unique_texts_from_compact(
                paths,
                memory_limit=args.memory_limit,
                threads=args.threads,
                temp_dir=args.temp_dir,
                max_temp_size=args.max_temp_size,
            )
        else:
            unique_rows = build_unique_texts_from_list(
                paths,
                memory_limit=args.memory_limit,
                threads=args.threads,
                temp_dir=args.temp_dir,
                max_temp_size=args.max_temp_size,
            )
        LOG.info("unique text rows=%d", unique_rows)
    LOG.info("done")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
