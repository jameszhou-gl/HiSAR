"""Lookup helpers for tokenized EHR text fragments."""

from __future__ import annotations

from collections import OrderedDict
from pathlib import Path
from typing import Union

import pyarrow as pa
import pyarrow.parquet as pq


class TokenCache:
    """Token lookup keyed by text_id with optional lazy shard loading."""

    def __init__(
        self,
        cache_dir: Union[str, Path],
        *,
        columns: list[str] | None = None,
        preload: bool = False,
        shard_cache_size: int = 2,
    ) -> None:
        self.cache_dir = Path(cache_dir).expanduser().resolve()
        self.columns = columns or ["text_id", "input_ids", "attention_mask", "num_tokens"]
        self.preload = preload
        self.shard_cache_size = shard_cache_size
        self.parts = sorted(self.cache_dir.glob("part-*.parquet"))
        if not self.parts:
            raise FileNotFoundError(f"No token cache shards found under {self.cache_dir}")
        self._records: dict[str, dict[str, object]] | None = None
        self._text_id_to_part: dict[str, Path] | None = None
        self._shard_cache: OrderedDict[Path, dict[str, dict[str, object]]] = OrderedDict()
        self._length: int | None = None
        if preload:
            self._records = self._load_all_records()

    @property
    def records(self) -> dict[str, dict[str, object]]:
        if self._records is None:
            self._records = self._load_all_records()
        return self._records

    @property
    def text_id_to_part(self) -> dict[str, Path]:
        if self._text_id_to_part is None:
            mapping: dict[str, Path] = {}
            length = 0
            for part in self.parts:
                table = pq.read_table(part, columns=["text_id"])
                ids = table.column("text_id").to_pylist()
                length += len(ids)
                for text_id in ids:
                    mapping[text_id] = part
            self._text_id_to_part = mapping
            self._length = length
        return self._text_id_to_part

    def _load_all_records(self) -> dict[str, dict[str, object]]:
        records: dict[str, dict[str, object]] = {}
        for part in self.parts:
            records.update(self._load_shard(part))
        return records

    def _load_shard(self, part: Path) -> dict[str, dict[str, object]]:
        table = pq.read_table(part, columns=self.columns)
        data = table.to_pydict()
        return {
            text_id: {column: data[column][index] for column in self.columns if column != "text_id"}
            for index, text_id in enumerate(data["text_id"])
        }

    def _get_shard(self, part: Path) -> dict[str, dict[str, object]]:
        if part in self._shard_cache:
            shard = self._shard_cache.pop(part)
            self._shard_cache[part] = shard
            return shard
        shard = self._load_shard(part)
        self._shard_cache[part] = shard
        while len(self._shard_cache) > self.shard_cache_size:
            self._shard_cache.popitem(last=False)
        return shard

    def __len__(self) -> int:
        if self._length is not None:
            return self._length
        if self._records is not None:
            self._length = len(self._records)
            return self._length
        self._length = sum(pq.ParquetFile(part).metadata.num_rows for part in self.parts)
        return self._length

    def get(self, text_id: str) -> dict[str, object]:
        if self._records is not None:
            try:
                return self._records[text_id]
            except KeyError as exc:
                raise KeyError(f"text_id missing from token cache: {text_id}") from exc
        try:
            part = self.text_id_to_part[text_id]
        except KeyError as exc:
            raise KeyError(f"text_id missing from token cache index: {text_id}") from exc
        shard = self._get_shard(part)
        return shard[text_id]


def qwen3_0_6b_cache_dir(processed_root: Path, max_length: int = 1024) -> Path:
    return (
        processed_root.expanduser().resolve()
        / "text"
        / "token_cache"
        / "qwen_qwen3-0.6b"
        / f"max_length_{max_length}"
    )


def bucket_for_text_id(text_id: str, num_buckets: int) -> int:
    return int(text_id[:8], 16) % num_buckets


class _ArrowBucket:
    """Per-bucket Arrow table plus a ``text_id -> row index`` lookup.

    Storing the input_ids/attention_mask as Arrow columns is roughly 10x more
    memory-efficient than materializing them as Python lists of ints. The only
    Python objects we have to keep are the text_id strings (needed as dict
    keys) and the small int row indices.
    """

    __slots__ = ("table", "row_by_text_id")

    def __init__(self, table: pa.Table) -> None:
        self.table = table
        text_ids = table.column("text_id").to_pylist()
        self.row_by_text_id: dict[str, int] = {tid: i for i, tid in enumerate(text_ids)}

    def __contains__(self, text_id: str) -> bool:
        return text_id in self.row_by_text_id

    def get(self, text_id: str) -> dict[str, object]:
        row = self.row_by_text_id[text_id]
        return {
            "input_ids": self.table.column("input_ids")[row].as_py(),
            "attention_mask": self.table.column("attention_mask")[row].as_py(),
            "num_tokens": self.table.column("num_tokens")[row].as_py(),
        }


def _read_bucket_table(path: Path) -> pa.Table | None:
    if not path.exists():
        return None
    return pq.read_table(
        path,
        columns=["text_id", "input_ids", "attention_mask", "num_tokens"],
    )


class ParquetBucketTokenResolver:
    """Resolve token rows from a hash-bucketed parquet cache.

    Two operating modes:
      * Lazy (default): bucket files are opened on demand and kept in an LRU
        cache of size ``bucket_cache_size``. Use for ad-hoc inspection.
      * ``preload=True``: every bucket is loaded into RAM as an Arrow table at
        construction time and lookups become an O(1) dict lookup plus a
        single-row pyarrow conversion. Use this for any training loop; the
        per-batch latency on network file systems otherwise dominates the
        per-step cost. Memory footprint for the full Qwen3-0.6B /
        max_length=1024 / 256-bucket cache is roughly 8-12 GB (vs 70-90 GB if
        materialized as nested Python dicts).
    """

    def __init__(
        self,
        cache_dir: Union[str, Path],
        *,
        num_buckets: int = 1024,
        bucket_cache_size: int = 128,
        preload: bool = False,
        preload_log_every: int = 32,
    ) -> None:
        self.cache_dir = Path(cache_dir).expanduser().resolve()
        self.num_buckets = num_buckets
        self.bucket_dir = self.cache_dir / "token_buckets" / f"buckets_{num_buckets}"
        self.bucket_cache_size = bucket_cache_size
        self.preload = preload
        self._bucket_cache: OrderedDict[int, _ArrowBucket | None] = OrderedDict()
        if not self.bucket_dir.exists():
            raise FileNotFoundError(
                f"Missing parquet token buckets: {self.bucket_dir}. "
                "Run `python -m ehrwm.data.token_buckets build --processed-root ...` first."
            )
        if preload:
            self._preload_all(preload_log_every)

    def bucket_path(self, bucket: int) -> Path:
        return self.bucket_dir / f"bucket_{bucket:04d}.parquet"

    def _load_bucket(self, bucket: int) -> _ArrowBucket | None:
        table = _read_bucket_table(self.bucket_path(bucket))
        return _ArrowBucket(table) if table is not None else None

    def _preload_all(self, log_every: int) -> None:
        import logging
        import time

        log = logging.getLogger("ehrwm.data.token_cache")
        start = time.time()
        for bucket in range(self.num_buckets):
            self._bucket_cache[bucket] = self._load_bucket(bucket)
            if log_every and (bucket + 1) % log_every == 0:
                elapsed = time.time() - start
                rate = (bucket + 1) / max(elapsed, 1e-6)
                log.info(
                    "preloaded %d / %d buckets (%.1fs, %.1f buckets/s)",
                    bucket + 1,
                    self.num_buckets,
                    elapsed,
                    rate,
                )
        log.info(
            "token bucket preload complete: %d buckets in %.1fs",
            self.num_buckets,
            time.time() - start,
        )

    def _get_bucket(self, bucket: int) -> _ArrowBucket | None:
        if bucket in self._bucket_cache:
            records = self._bucket_cache[bucket]
            if not self.preload:
                self._bucket_cache.move_to_end(bucket)
            return records
        records = self._load_bucket(bucket)
        self._bucket_cache[bucket] = records
        while len(self._bucket_cache) > self.bucket_cache_size:
            self._bucket_cache.popitem(last=False)
        return records

    def resolve(self, text_ids: list[str]) -> dict[str, dict[str, object]]:
        unique_ids = list(dict.fromkeys(text_ids))
        resolved: dict[str, dict[str, object]] = {}
        for text_id in unique_ids:
            bucket = bucket_for_text_id(text_id, self.num_buckets)
            records = self._get_bucket(bucket)
            if records is None or text_id not in records:
                raise KeyError(f"text_id missing from parquet token bucket {bucket}: {text_id}")
            resolved[text_id] = records.get(text_id)
        return resolved
