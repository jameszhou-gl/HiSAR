"""Build hash-bucketed parquet token lookup files."""

from __future__ import annotations

import argparse
import json
import logging
import shutil
from collections import defaultdict
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq

from ehrwm.data.token_cache import bucket_for_text_id, qwen3_0_6b_cache_dir

LOG = logging.getLogger("ehrwm.data.token_buckets")

TOKEN_COLUMNS = [
    "text_id",
    "text_kind",
    "num_chars",
    "num_tokens",
    "hit_max_length",
    "input_ids",
    "attention_mask",
]


def output_dirs(cache_dir: Path, num_buckets: int) -> tuple[Path, Path]:
    bucket_dir = cache_dir / "token_buckets" / f"buckets_{num_buckets}"
    temp_dir = cache_dir / "token_buckets" / f".tmp_buckets_{num_buckets}"
    return bucket_dir, temp_dir


def rows_to_table(rows: dict[str, list[Any]], schema: pa.Schema) -> pa.Table:
    return pa.Table.from_pydict(rows, schema=schema)


def empty_table(schema: pa.Schema) -> pa.Table:
    return pa.Table.from_pydict({name: [] for name in TOKEN_COLUMNS}, schema=schema)


def partition_rows_for_bucket_group(
    table: pa.Table,
    *,
    num_buckets: int,
    group_start: int,
    group_end: int,
) -> dict[int, dict[str, list[Any]]]:
    data = table.to_pydict()
    by_bucket: dict[int, dict[str, list[Any]]] = defaultdict(lambda: {column: [] for column in TOKEN_COLUMNS})
    for index, text_id in enumerate(data["text_id"]):
        bucket = bucket_for_text_id(text_id, num_buckets)
        if bucket < group_start or bucket >= group_end:
            continue
        bucket_rows = by_bucket[bucket]
        for column in TOKEN_COLUMNS:
            bucket_rows[column].append(data[column][index])
    return by_bucket


def write_bucket_group(
    parts: list[Path],
    output_dir: Path,
    *,
    num_buckets: int,
    group_start: int,
    group_end: int,
    schema: pa.Schema,
) -> dict[int, int]:
    writers: dict[int, pq.ParquetWriter] = {}
    counts: dict[int, int] = {bucket: 0 for bucket in range(group_start, group_end)}
    try:
        for part_index, source_part in enumerate(parts, 1):
            table = pq.read_table(source_part, columns=TOKEN_COLUMNS)
            by_bucket = partition_rows_for_bucket_group(
                table,
                num_buckets=num_buckets,
                group_start=group_start,
                group_end=group_end,
            )
            for bucket, rows in by_bucket.items():
                if bucket not in writers:
                    writers[bucket] = pq.ParquetWriter(
                        output_dir / f"bucket_{bucket:04d}.parquet",
                        schema=schema,
                        compression="zstd",
                    )
                bucket_table = rows_to_table(rows, schema)
                writers[bucket].write_table(bucket_table)
                counts[bucket] += bucket_table.num_rows
            LOG.info(
                "bucket group %04d-%04d source %02d/%02d rows=%d group_rows=%d",
                group_start,
                group_end - 1,
                part_index,
                len(parts),
                table.num_rows,
                sum(counts.values()),
            )
    finally:
        for writer in writers.values():
            writer.close()

    for bucket in range(group_start, group_end):
        path = output_dir / f"bucket_{bucket:04d}.parquet"
        if not path.exists():
            pq.write_table(empty_table(schema), path, compression="zstd")
    return counts


def build_buckets(
    cache_dir: Path,
    *,
    num_buckets: int,
    bucket_group_size: int,
    overwrite: bool,
) -> Path:
    cache_dir = cache_dir.expanduser().resolve()
    parts = sorted(cache_dir.glob("part-*.parquet"))
    if not parts:
        raise FileNotFoundError(f"No token cache shards found under {cache_dir}")

    bucket_dir, temp_dir = output_dirs(cache_dir, num_buckets)
    if bucket_dir.exists() and not overwrite:
        raise FileExistsError(f"{bucket_dir} already exists. Use --overwrite to rebuild.")
    if temp_dir.exists() and not overwrite:
        raise FileExistsError(
            f"Found an incomplete temporary bucket directory: {temp_dir}. "
            "Use --overwrite to remove it and rebuild."
        )
    if overwrite:
        shutil.rmtree(bucket_dir, ignore_errors=True)
        shutil.rmtree(temp_dir, ignore_errors=True)
    (cache_dir / "token_buckets").mkdir(parents=True, exist_ok=True)
    temp_dir.mkdir(parents=True, exist_ok=True)

    first_table = pq.read_table(parts[0], columns=TOKEN_COLUMNS)
    schema = first_table.schema
    total_rows = sum(pq.ParquetFile(part).metadata.num_rows for part in parts)
    bucket_counts: dict[int, int] = {}
    for group_start in range(0, num_buckets, bucket_group_size):
        group_end = min(group_start + bucket_group_size, num_buckets)
        counts = write_bucket_group(
            parts,
            temp_dir,
            num_buckets=num_buckets,
            group_start=group_start,
            group_end=group_end,
            schema=schema,
        )
        bucket_counts.update(counts)
        LOG.info(
            "wrote buckets %04d-%04d rows=%d",
            group_start,
            group_end - 1,
            sum(counts.values()),
        )

    if bucket_dir.exists():
        shutil.rmtree(bucket_dir)
    temp_dir.rename(bucket_dir)
    by_bucket = [{"bucket": bucket, "rows": bucket_counts.get(bucket, 0)} for bucket in range(num_buckets)]
    manifest = {
        "cache_dir": str(cache_dir),
        "bucket_dir": str(bucket_dir),
        "bucket_group_size": bucket_group_size,
        "num_buckets": num_buckets,
        "source_shards": len(parts),
        "rows": total_rows,
        "by_bucket": by_bucket,
    }
    (bucket_dir / "bucket_manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    LOG.info("built parquet token buckets -> %s rows=%d", bucket_dir, total_rows)
    return bucket_dir


def configure_logging() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(name)-28s %(levelname)-8s %(message)s",
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="phase", required=True)
    build = subparsers.add_parser("build")
    build.add_argument("--cache-dir", type=Path, default=None)
    build.add_argument("--processed-root", type=Path, default=Path("output/mimiciv_2_2_clinjepa"))
    build.add_argument("--max-length", type=int, default=1024)
    build.add_argument("--num-buckets", type=int, default=1024)
    build.add_argument(
        "--bucket-group-size",
        type=int,
        default=256,
        help="Number of bucket files written per pass over the source token shards.",
    )
    build.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def main() -> int:
    configure_logging()
    args = parse_args()
    cache_dir = args.cache_dir or qwen3_0_6b_cache_dir(args.processed_root, args.max_length)
    bucket_dir = build_buckets(
        cache_dir,
        num_buckets=args.num_buckets,
        bucket_group_size=args.bucket_group_size,
        overwrite=args.overwrite,
    )
    LOG.info("done bucket_dir=%s", bucket_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
