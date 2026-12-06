"""PyTorch dataset for compact EHR trajectory text/token artifacts."""

from __future__ import annotations

import argparse
import hashlib
import logging
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pyarrow.compute as pc
import pyarrow.dataset as ds
import pyarrow.parquet as pq
import torch
from torch.utils.data import Dataset

from ehrwm.data.token_cache import ParquetBucketTokenResolver, qwen3_0_6b_cache_dir

LOG = logging.getLogger("ehrwm.data.trajectory_dataset")


def text_id(text_kind: str, text: str) -> str:
    return hashlib.md5(f"{text_kind}:{text}".encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class TrajectoryDatasetPaths:
    processed_root: Path
    trajectory_index: Path
    stay_hour_text: Path
    stay_hour_sequences: Path
    token_cache_dir: Path


def resolve_paths(processed_root: Path, token_cache_dir: Path | None, max_length: int) -> TrajectoryDatasetPaths:
    processed_root = processed_root.expanduser().resolve()
    text_dir = processed_root / "text"
    return TrajectoryDatasetPaths(
        processed_root=processed_root,
        trajectory_index=text_dir / "trajectory_index.parquet",
        stay_hour_text=text_dir / "stay_hour_text.parquet",
        stay_hour_sequences=text_dir / "stay_hour_sequences.parquet",
        token_cache_dir=(
            token_cache_dir.expanduser().resolve()
            if token_cache_dir is not None
            else qwen3_0_6b_cache_dir(processed_root, max_length)
        ),
    )


def load_arrow_records(
    path: Path,
    columns: list[str],
    max_rows: int | None = None,
    split: str | None = None,
    min_hours: int | None = None,
) -> list[dict[str, Any]]:
    dataset = ds.dataset(path, format="parquet")
    filters = []
    if split is not None:
        filters.append(pc.field("split") == split)
    if min_hours is not None:
        filters.append(pc.field("num_hours") >= min_hours)
    filter_expr = None
    for expr in filters:
        filter_expr = expr if filter_expr is None else filter_expr & expr
    table = dataset.to_table(columns=columns, filter=filter_expr)
    if max_rows is not None:
        table = table.slice(0, max_rows)
    rows = table.to_pylist()
    return [dict(row) for row in rows]


def build_stay_hour_lookup(
    path: Path,
    stay_ids: set[int] | None = None,
    max_rows: int | None = None,
    sequences_path: Path | None = None,
) -> dict[tuple[int, int], dict[str, str]]:
    """Materialize a (stay_id, absolute_hour) -> {state, action} dict.

    Prefers ``stay_hour_sequences.parquet`` (one row per stay, lists per hour)
    when ``stay_ids`` is provided because Arrow ``isin`` push-down lets us read
    only the needed stays. Falls back to the flat ``stay_hour_text.parquet`` for
    full-data builds.
    """

    lookup: dict[tuple[int, int], dict[str, str]] = {}

    if stay_ids is not None and not stay_ids:
        return lookup

    if stay_ids and sequences_path is not None and sequences_path.exists():
        dataset = ds.dataset(sequences_path, format="parquet")
        table = dataset.to_table(
            columns=["stay_id", "absolute_hours", "state_events", "action_events"],
            filter=pc.field("stay_id").isin(sorted(stay_ids)),
        )
        for row in table.to_pylist():
            stay_id = int(row["stay_id"])
            for hour, state, action in zip(
                row["absolute_hours"],
                row["state_events"],
                row["action_events"],
            ):
                lookup[(stay_id, int(hour))] = {
                    "state": state or "",
                    "action": action or "",
                }
        return lookup

    if stay_ids:
        dataset = ds.dataset(path, format="parquet")
        table = dataset.to_table(
            columns=["stay_id", "absolute_hour", "state_events", "action_events"],
            filter=pc.field("stay_id").isin(sorted(stay_ids)),
        )
    else:
        table = pq.read_table(
            path,
            columns=["stay_id", "absolute_hour", "state_events", "action_events"],
        )
    if max_rows is not None:
        table = table.slice(0, max_rows)

    for row in table.to_pylist():
        stay_id = int(row["stay_id"])
        if stay_ids is not None and stay_id not in stay_ids:
            continue
        lookup[(stay_id, int(row["absolute_hour"]))] = {
            "state": row["state_events"] or "",
            "action": row["action_events"] or "",
        }
    return lookup


class CompactTrajectoryDataset(Dataset[dict[str, Any]]):
    """Sample fixed-length state/action histories from compact trajectory artifacts."""

    def __init__(
        self,
        paths: TrajectoryDatasetPaths,
        *,
        split: str = "train",
        history_size: int = 12,
        max_windows: int | None = None,
        max_index_rows: int | None = None,
        max_stay_hour_rows: int | None = None,
        seed: int = 17,
    ) -> None:
        self.paths = paths
        self.split = split
        self.history_size = history_size
        self.seed = seed
        self.rows = [
            row
            for row in load_arrow_records(
                paths.trajectory_index,
                columns=[
                    "window_id",
                    "subject_id",
                    "hadm_id",
                    "stay_id",
                    "split",
                    "start_hour",
                    "end_hour",
                    "num_hours",
                    "demographics_text",
                ],
                max_rows=max_index_rows,
                split=split,
                min_hours=history_size + 1,
            )
        ]
        if max_windows is not None:
            self.rows = self.rows[:max_windows]
        stay_ids = {int(row["stay_id"]) for row in self.rows} if max_windows is not None else None
        self.stay_hour_lookup = build_stay_hour_lookup(
            paths.stay_hour_text,
            stay_ids=stay_ids,
            max_rows=max_stay_hour_rows,
            sequences_path=paths.stay_hour_sequences,
        )

    def __len__(self) -> int:
        return len(self.rows)

    def _sample_start(self, row: dict[str, Any], index: int) -> int:
        start_hour = int(row["start_hour"])
        end_hour = int(row["end_hour"])
        max_start = end_hour - self.history_size - 1
        if max_start <= start_hour:
            return start_hour
        rng = random.Random(self.seed + index)
        return rng.randint(start_hour, max_start)

    def __getitem__(self, index: int) -> dict[str, Any]:
        row = self.rows[index]
        stay_id = int(row["stay_id"])
        start = self._sample_start(row, index)
        hours = list(range(start, start + self.history_size + 1))
        state_tokens = []
        action_tokens = []
        for hour in hours:
            events = self.stay_hour_lookup.get((stay_id, hour), {"state": "", "action": ""})
            state_tokens.append(text_id("state", events["state"]))
            action_tokens.append(text_id("action", events["action"]))
        return {
            "window_id": row["window_id"],
            "subject_id": int(row["subject_id"]),
            "hadm_id": int(row["hadm_id"]),
            "stay_id": stay_id,
            "split": row["split"],
            "sample_start_hour": start,
            "hours": hours,
            "demo_text_id": text_id("demographics", row["demographics_text"]),
            "state_text_ids": state_tokens,
            "action_text_ids": action_tokens,
        }


def resolve_example_tokens(
    examples: list[dict[str, Any]],
    token_resolver: ParquetBucketTokenResolver,
) -> list[dict[str, Any]]:
    text_ids: list[str] = []
    for example in examples:
        text_ids.append(example["demo_text_id"])
        text_ids.extend(example["state_text_ids"])
        text_ids.extend(example["action_text_ids"])
    records = token_resolver.resolve(text_ids)
    resolved = []
    for example in examples:
        resolved.append(
            {
                **example,
                "demo": records[example["demo_text_id"]],
                "state": [records[text_id_] for text_id_ in example["state_text_ids"]],
                "action": [records[text_id_] for text_id_ in example["action_text_ids"]],
            }
        )
    return resolved


def pad_sequences(sequences: list[list[int]], pad_value: int, dtype: torch.dtype) -> torch.Tensor:
    if not sequences:
        return torch.empty((0, 0), dtype=dtype)
    max_len = max((len(sequence) for sequence in sequences), default=0)
    out = torch.full((len(sequences), max_len), pad_value, dtype=dtype)
    for index, sequence in enumerate(sequences):
        if sequence:
            out[index, : len(sequence)] = torch.tensor(sequence, dtype=dtype)
    return out


class TrajectoryTokenCollator:
    """Pad CompactTrajectoryDataset samples into EHRLeWM input tensors."""

    def __init__(
        self,
        token_cache_dir: Path,
        pad_token_id: int = 151643,
        token_num_buckets: int = 1024,
        bucket_cache_size: int = 128,
        preload_buckets: bool = False,
    ) -> None:
        self.pad_token_id = pad_token_id
        self.token_resolver = ParquetBucketTokenResolver(
            token_cache_dir,
            num_buckets=token_num_buckets,
            bucket_cache_size=bucket_cache_size,
            preload=preload_buckets,
        )

    def __call__(self, examples: list[dict[str, Any]]) -> dict[str, Any]:
        examples = resolve_example_tokens(examples, self.token_resolver)
        batch_size = len(examples)
        steps = len(examples[0]["state"])

        demo_ids = [example["demo"]["input_ids"] for example in examples]
        demo_mask = [example["demo"]["attention_mask"] for example in examples]

        state_ids = [step["input_ids"] for example in examples for step in example["state"]]
        state_mask = [step["attention_mask"] for example in examples for step in example["state"]]
        action_ids = [step["input_ids"] for example in examples for step in example["action"]]
        action_mask = [step["attention_mask"] for example in examples for step in example["action"]]

        state_input_ids = pad_sequences(state_ids, self.pad_token_id, torch.long).reshape(batch_size, steps, -1)
        state_attention_mask = pad_sequences(state_mask, 0, torch.long).reshape(batch_size, steps, -1)
        action_input_ids = pad_sequences(action_ids, self.pad_token_id, torch.long).reshape(batch_size, steps, -1)
        action_attention_mask = pad_sequences(action_mask, 0, torch.long).reshape(batch_size, steps, -1)

        return {
            "demo_input_ids": pad_sequences(demo_ids, self.pad_token_id, torch.long),
            "demo_attention_mask": pad_sequences(demo_mask, 0, torch.long),
            "state_input_ids": state_input_ids,
            "state_attention_mask": state_attention_mask,
            "action_input_ids": action_input_ids,
            "action_attention_mask": action_attention_mask,
            "window_id": [example["window_id"] for example in examples],
            "split": [example["split"] for example in examples],
            "subject_id": torch.tensor([example["subject_id"] for example in examples], dtype=torch.long),
            "hadm_id": torch.tensor([example["hadm_id"] for example in examples], dtype=torch.long),
            "stay_id": torch.tensor([example["stay_id"] for example in examples], dtype=torch.long),
            "sample_start_hour": torch.tensor(
                [example["sample_start_hour"] for example in examples],
                dtype=torch.long,
            ),
        }


def configure_logging() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(name)-28s %(levelname)-8s %(message)s",
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Smoke-test the compact trajectory dataset.")
    parser.add_argument("--processed-root", type=Path, default=Path("output/mimiciv_2_2_clinjepa"))
    parser.add_argument("--token-cache-dir", type=Path, default=None)
    parser.add_argument("--max-length", type=int, default=1024)
    parser.add_argument("--split", choices=["train", "val", "test"], default="train")
    parser.add_argument("--history-size", type=int, default=12)
    parser.add_argument("--max-windows", type=int, default=128)
    parser.add_argument("--max-index-rows", type=int, default=None)
    parser.add_argument("--max-stay-hour-rows", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--token-num-buckets", type=int, default=256)
    parser.add_argument("--bucket-cache-size", type=int, default=128)
    parser.add_argument(
        "--preload-token-buckets",
        action="store_true",
        help="Load every bucket parquet into RAM at startup (use for training; avoids NFS round-trips per batch).",
    )
    return parser.parse_args()


def main() -> int:
    configure_logging()
    args = parse_args()
    paths = resolve_paths(args.processed_root, args.token_cache_dir, args.max_length)
    dataset = CompactTrajectoryDataset(
        paths,
        split=args.split,
        history_size=args.history_size,
        max_windows=args.max_windows,
        max_index_rows=args.max_index_rows,
        max_stay_hour_rows=args.max_stay_hour_rows,
    )
    collator = TrajectoryTokenCollator(
        paths.token_cache_dir,
        token_num_buckets=args.token_num_buckets,
        bucket_cache_size=args.bucket_cache_size,
        preload_buckets=args.preload_token_buckets,
    )
    examples = [dataset[index] for index in range(min(args.batch_size, len(dataset)))]
    batch = collator(examples)
    LOG.info("dataset rows=%d", len(dataset))
    for key in [
        "demo_input_ids",
        "state_input_ids",
        "action_input_ids",
        "state_attention_mask",
        "action_attention_mask",
    ]:
        LOG.info("%s shape=%s", key, tuple(batch[key].shape))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
