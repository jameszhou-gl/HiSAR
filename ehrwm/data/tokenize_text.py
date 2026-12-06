"""Audit and cache tokenizer outputs for compact EHR text fragments."""

from __future__ import annotations

import argparse
import json
import logging
import re
from collections import defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq

LOG = logging.getLogger("ehrwm.data.tokenize_text")


@dataclass(frozen=True)
class TokenCachePaths:
    """Resolved tokenizer cache paths."""

    processed_root: Path
    text_dir: Path
    unique_texts: Path
    cache_dir: Path
    stats_json: Path


def model_slug(model_name: str) -> str:
    slug = re.sub(r"[^A-Za-z0-9._-]+", "_", model_name.strip())
    return slug.strip("_").lower()


def resolve_paths(
    processed_root: Path,
    model_name: str,
    max_length: int,
    output_dir: Path | None = None,
    text_dir: Path | None = None,
) -> TokenCachePaths:
    processed_root = processed_root.expanduser().resolve()
    text_dir = (
        text_dir.expanduser().resolve()
        if text_dir is not None
        else processed_root / "text"
    )
    cache_dir = (
        output_dir.expanduser().resolve()
        if output_dir is not None
        else text_dir / "token_cache" / model_slug(model_name) / f"max_length_{max_length}"
    )
    return TokenCachePaths(
        processed_root=processed_root,
        text_dir=text_dir,
        unique_texts=text_dir / "unique_texts.parquet",
        cache_dir=cache_dir,
        stats_json=cache_dir / "tokenization_stats.json",
    )


def load_tokenizer(model_name: str, local_files_only: bool) -> Any:
    try:
        from transformers import AutoTokenizer
    except ImportError as exc:
        raise ImportError(
            "Tokenization requires transformers. Activate facilitate-meds or install "
            "`pip install -e '.[train]'`."
        ) from exc
    tokenizer = AutoTokenizer.from_pretrained(model_name, local_files_only=local_files_only)
    if tokenizer.pad_token_id is None and tokenizer.eos_token_id is not None:
        tokenizer.pad_token = tokenizer.eos_token
    return tokenizer


def percentile(sorted_values: list[int], q: float) -> int | None:
    if not sorted_values:
        return None
    index = round((len(sorted_values) - 1) * q)
    return int(sorted_values[index])


class TokenStats:
    """Accumulate exact token-length statistics by text kind."""

    def __init__(self) -> None:
        self.lengths_by_kind: dict[str, list[int]] = defaultdict(list)
        self.max_length_hits_by_kind: dict[str, int] = defaultdict(int)
        self.total_rows = 0

    def update(self, text_kinds: list[str], lengths: list[int], max_length: int) -> None:
        for kind, length in zip(text_kinds, lengths):
            self.lengths_by_kind[kind].append(int(length))
            if length >= max_length:
                self.max_length_hits_by_kind[kind] += 1
        self.total_rows += len(lengths)

    def to_dict(self) -> dict[str, Any]:
        by_kind: dict[str, Any] = {}
        for kind, lengths in sorted(self.lengths_by_kind.items()):
            sorted_lengths = sorted(lengths)
            count = len(sorted_lengths)
            by_kind[kind] = {
                "rows": count,
                "max_length_hits": self.max_length_hits_by_kind[kind],
                "mean": sum(sorted_lengths) / count if count else None,
                "min": sorted_lengths[0] if count else None,
                "p50": percentile(sorted_lengths, 0.50),
                "p90": percentile(sorted_lengths, 0.90),
                "p95": percentile(sorted_lengths, 0.95),
                "p99": percentile(sorted_lengths, 0.99),
                "p999": percentile(sorted_lengths, 0.999),
                "max": sorted_lengths[-1] if count else None,
            }
        return {"rows": self.total_rows, "by_kind": by_kind}


def iter_unique_text_batches(
    unique_texts: Path,
    batch_size: int,
    limit_rows: int | None,
    sample_per_kind: int | None,
) -> Any:
    if limit_rows is not None and sample_per_kind is not None:
        raise ValueError("Use either --limit-rows or --sample-per-kind, not both.")
    remaining = limit_rows
    sampled_by_kind: dict[str, int] = defaultdict(int)
    parquet_file = pq.ParquetFile(unique_texts)
    for batch in parquet_file.iter_batches(
        batch_size=batch_size,
        columns=["text_id", "text_kind", "text", "num_chars"],
    ):
        table = pa.Table.from_batches([batch])
        if sample_per_kind is not None:
            data = table.to_pydict()
            keep_indices = []
            for index, kind in enumerate(data["text_kind"]):
                if sampled_by_kind[kind] < sample_per_kind:
                    keep_indices.append(index)
                    sampled_by_kind[kind] += 1
            if keep_indices:
                table = table.take(pa.array(keep_indices, type=pa.int64()))
            else:
                table = None
            if sampled_by_kind and all(count >= sample_per_kind for count in sampled_by_kind.values()):
                known_kinds = set(sampled_by_kind)
                if {"action", "demographics", "state"}.issubset(known_kinds):
                    if table is not None and table.num_rows:
                        yield table
                    break
            if table is None or table.num_rows == 0:
                continue
        elif remaining is not None:
            if remaining <= 0:
                break
            if table.num_rows > remaining:
                table = table.slice(0, remaining)
            remaining -= table.num_rows
        yield table


def sanitize_encoded_batch(
    encoded: dict[str, list[list[int]]],
    fallback_token_id: int,
) -> tuple[list[list[int]], list[list[int]], list[int]]:
    input_ids = encoded["input_ids"]
    attention_mask = encoded.get("attention_mask") or [[1] * len(ids) for ids in input_ids]
    clean_ids: list[list[int]] = []
    clean_masks: list[list[int]] = []
    lengths: list[int] = []
    for ids, mask in zip(input_ids, attention_mask):
        if not ids:
            ids = [fallback_token_id]
            mask = [1]
        clean_ids.append([int(token) for token in ids])
        clean_masks.append([int(value) for value in mask])
        lengths.append(len(ids))
    return clean_ids, clean_masks, lengths


def tokenized_table(
    source: pa.Table,
    input_ids: list[list[int]],
    attention_mask: list[list[int]],
    lengths: list[int],
    max_length: int,
) -> pa.Table:
    data = source.to_pydict()
    return pa.table(
        {
            "text_id": data["text_id"],
            "text_kind": data["text_kind"],
            "num_chars": data["num_chars"],
            "num_tokens": lengths,
            "hit_max_length": [length >= max_length for length in lengths],
            "input_ids": input_ids,
            "attention_mask": attention_mask,
        },
        schema=pa.schema(
            [
                pa.field("text_id", pa.string()),
                pa.field("text_kind", pa.string()),
                pa.field("num_chars", pa.int64()),
                pa.field("num_tokens", pa.int32()),
                pa.field("hit_max_length", pa.bool_()),
                pa.field("input_ids", pa.list_(pa.int32())),
                pa.field("attention_mask", pa.list_(pa.int8())),
            ]
        ),
    )


def prepare_cache_dir(paths: TokenCachePaths, overwrite: bool) -> None:
    paths.cache_dir.mkdir(parents=True, exist_ok=True)
    existing_parts = sorted(paths.cache_dir.glob("part-*.parquet"))
    if existing_parts and not overwrite:
        raise FileExistsError(
            f"Token cache already has {len(existing_parts)} shard(s): {paths.cache_dir}. "
            "Use --overwrite to rebuild it."
        )
    if overwrite:
        for part in existing_parts:
            part.unlink()
        if paths.stats_json.exists():
            paths.stats_json.unlink()


def write_stats(paths: TokenCachePaths, stats: dict[str, Any]) -> None:
    paths.cache_dir.mkdir(parents=True, exist_ok=True)
    paths.stats_json.write_text(json.dumps(stats, indent=2, sort_keys=True) + "\n")


def process_texts(
    *,
    phase: str,
    paths: TokenCachePaths,
    model_name: str,
    max_length: int,
    batch_size: int,
    rows_per_shard: int,
    limit_rows: int | None,
    sample_per_kind: int | None,
    local_files_only: bool,
    overwrite: bool,
) -> dict[str, Any]:
    if not paths.unique_texts.exists():
        raise FileNotFoundError(
            f"Missing {paths.unique_texts}. Run `python -m ehrwm.data.trajectory_text "
            "--processed-root output/mimiciv_2_2_clinjepa` first."
        )
    if phase == "cache":
        prepare_cache_dir(paths, overwrite)
    else:
        paths.cache_dir.mkdir(parents=True, exist_ok=True)

    tokenizer = load_tokenizer(model_name, local_files_only)
    fallback_token_id = (
        tokenizer.eos_token_id
        if tokenizer.eos_token_id is not None
        else tokenizer.pad_token_id
        if tokenizer.pad_token_id is not None
        else tokenizer.unk_token_id
    )
    if fallback_token_id is None:
        raise ValueError("Tokenizer does not define eos, pad, or unk token id for empty text fallback.")

    stats = TokenStats()
    writer: pq.ParquetWriter | None = None
    shard_index = 0
    shard_rows = 0
    written_rows = 0
    schema = None
    try:
        for batch_index, source in enumerate(
            iter_unique_text_batches(paths.unique_texts, batch_size, limit_rows, sample_per_kind), 1
        ):
            data = source.to_pydict()
            texts = [text if text is not None else "" for text in data["text"]]
            encoded = tokenizer(
                texts,
                add_special_tokens=True,
                truncation=True,
                max_length=max_length,
                padding=False,
                return_attention_mask=True,
            )
            input_ids, attention_mask, lengths = sanitize_encoded_batch(encoded, int(fallback_token_id))
            stats.update(data["text_kind"], lengths, max_length)

            if phase == "cache":
                table = tokenized_table(source, input_ids, attention_mask, lengths, max_length)
                if writer is None or shard_rows >= rows_per_shard:
                    if writer is not None:
                        writer.close()
                    shard_path = paths.cache_dir / f"part-{shard_index:05d}.parquet"
                    schema = table.schema
                    writer = pq.ParquetWriter(shard_path, schema=schema, compression="zstd")
                    shard_index += 1
                    shard_rows = 0
                writer.write_table(table)
                shard_rows += table.num_rows
                written_rows += table.num_rows

            if batch_index == 1 or batch_index % 50 == 0:
                LOG.info("processed rows=%d", stats.total_rows)
    finally:
        if writer is not None:
            writer.close()

    result = {
        "phase": phase,
        "model_name": model_name,
        "max_length": max_length,
        "batch_size": batch_size,
        "rows_per_shard": rows_per_shard if phase == "cache" else None,
        "limit_rows": limit_rows,
        "sample_per_kind": sample_per_kind,
        "paths": {k: str(v) for k, v in asdict(paths).items()},
        "tokenizer": {
            "pad_token_id": tokenizer.pad_token_id,
            "eos_token_id": tokenizer.eos_token_id,
            "unk_token_id": tokenizer.unk_token_id,
        },
        "stats": stats.to_dict(),
        "written_rows": written_rows if phase == "cache" else 0,
        "num_shards": shard_index if phase == "cache" else 0,
    }
    write_stats(paths, result)
    return result


def configure_logging() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(name)-28s %(levelname)-8s %(message)s",
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=["audit", "cache"])
    parser.add_argument(
        "--processed-root",
        type=Path,
        default=Path("output/mimiciv_2_2_clinjepa"),
        help="Root containing text/unique_texts.parquet.",
    )
    parser.add_argument("--model-name", default="Qwen/Qwen3-0.6B")
    parser.add_argument("--max-length", type=int, default=1024)
    parser.add_argument(
        "--text-dir",
        type=Path,
        default=None,
        help="Directory containing unique_texts.parquet. Defaults to <processed-root>/text.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Token cache directory. Defaults to text/token_cache/<model>/max_length_<N>.",
    )
    parser.add_argument("--batch-size", type=int, default=2048)
    parser.add_argument("--rows-per-shard", type=int, default=200_000)
    parser.add_argument("--limit-rows", type=int, default=None)
    parser.add_argument(
        "--sample-per-kind",
        type=int,
        default=None,
        help="Process up to this many rows per text_kind for balanced audits.",
    )
    parser.add_argument(
        "--local-files-only",
        action="store_true",
        help="Only load a tokenizer already present in the Hugging Face cache.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Rebuild existing cache shards in the selected output directory.",
    )
    return parser.parse_args()


def main() -> int:
    configure_logging()
    args = parse_args()
    paths = resolve_paths(
        args.processed_root,
        args.model_name,
        args.max_length,
        args.output_dir,
        args.text_dir,
    )
    result = process_texts(
        phase=args.phase,
        paths=paths,
        model_name=args.model_name,
        max_length=args.max_length,
        batch_size=args.batch_size,
        rows_per_shard=args.rows_per_shard,
        limit_rows=args.limit_rows,
        sample_per_kind=args.sample_per_kind,
        local_files_only=args.local_files_only,
        overwrite=args.overwrite,
    )
    LOG.info(
        "done phase=%s rows=%d stats=%s",
        args.phase,
        result["stats"]["rows"],
        paths.stats_json,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
