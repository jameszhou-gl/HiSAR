"""PyTorch dataset for structured hourly EHR artifacts."""

from __future__ import annotations

import argparse
import hashlib
import logging
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.compute as pc
import pyarrow.dataset as ds
import pyarrow.parquet as pq
import torch
from torch.utils.data import Dataset

from ehrwm.data.structured_layer import DENSE_META, dense_store_paths

LOG = logging.getLogger("ehrwm.data.structured_dataset")


@dataclass(frozen=True)
class StructuredDatasetPaths:
    processed_root: Path
    structured_dir: Path
    trajectory_index: Path
    feature_metadata: Path
    normalization_stats: Path
    categorical_vocab: Path
    hourly_values: Path
    dense_meta: Path


def resolve_paths(processed_root: Path, structured_dir: Path | None = None) -> StructuredDatasetPaths:
    processed_root = processed_root.expanduser().resolve()
    structured_dir = (structured_dir or processed_root / "structured").expanduser().resolve()
    return StructuredDatasetPaths(
        processed_root=processed_root,
        structured_dir=structured_dir,
        trajectory_index=processed_root / "text" / "trajectory_index.parquet",
        feature_metadata=structured_dir / "feature_metadata.parquet",
        normalization_stats=structured_dir / "normalization_stats.parquet",
        categorical_vocab=structured_dir / "categorical_vocab.parquet",
        hourly_values=structured_dir / "hourly_values.parquet",
        dense_meta=structured_dir / DENSE_META,
    )


def load_index_rows(
    path: Path,
    *,
    split: str,
    sequence_length: int,
    max_windows: int | None,
) -> list[dict[str, Any]]:
    dataset = ds.dataset(path, format="parquet")
    table = dataset.to_table(
        columns=[
            "window_id",
            "subject_id",
            "hadm_id",
            "stay_id",
            "split",
            "start_hour",
            "end_hour",
            "num_hours",
            "gender",
            "race",
            "admission_age",
            "first_icu_stay",
        ],
        filter=(pc.field("split") == split) & (pc.field("num_hours") >= sequence_length),
    )
    if max_windows is not None:
        table = table.slice(0, max_windows)
    return [dict(row) for row in table.to_pylist()]


def metadata_tensors(metadata_rows: list[dict[str, Any]], event_kind: str) -> dict[str, torch.Tensor]:
    rows = sorted(
        (row for row in metadata_rows if row["event_kind"] == event_kind),
        key=lambda row: int(row["local_feature_id"]),
    )
    fields = ["feature_id", "concept_id", "category_id", "type_id", "role_id", "unit_id"]
    return {
        field: torch.tensor([int(row[field]) for row in rows], dtype=torch.long)
        for field in fields
    }


def sample_start(row: dict[str, Any], *, index: int, sequence_length: int, seed: int) -> int:
    start_hour = int(row["start_hour"])
    end_hour = int(row["end_hour"])
    max_start = end_hour - sequence_length
    if max_start <= start_hour:
        return start_hour
    rng = random.Random(seed + index)
    return rng.randint(start_hour, max_start)


def first_start(row: dict[str, Any], *, sequence_length: int) -> int:
    """Return the deterministic window start used for anchored downstream tasks."""

    del sequence_length
    return int(row["start_hour"])


class StructuredTrajectoryDataset(Dataset[dict[str, Any]]):
    """Sample fixed-length structured state/action histories.

    Reads from the dense per-(stay, hour) memmap store built by
    :func:`ehrwm.data.structured_layer.build_dense_store`.  Only the small
    ``(stay_id, hour)`` index is held in RAM; the value/observed/count/category
    arrays are memory-mapped, so CPU memory is independent of the number of
    windows (this replaces the old eager nested-dict lookup that OOM'd on the
    full split).
    """

    def __init__(
        self,
        paths: StructuredDatasetPaths,
        *,
        split: str = "train",
        history_size: int = 12,
        rollout_steps: int = 1,
        max_windows: int | None = None,
        seed: int = 17,
        sample_strategy: str = "random",
    ) -> None:
        if history_size < 1:
            raise ValueError(f"history_size must be >= 1, got {history_size}")
        if rollout_steps < 1:
            raise ValueError(f"rollout_steps must be >= 1, got {rollout_steps}")
        self.paths = paths
        store = dense_store_paths(paths.structured_dir)
        required = [paths.trajectory_index, paths.feature_metadata, store["meta"]]
        missing = [path for path in required if not path.exists()]
        if missing:
            missing_text = ", ".join(str(path) for path in missing)
            raise FileNotFoundError(
                f"Missing structured dataset artifact(s): {missing_text}. "
                "Build them with `python -m ehrwm.data.structured_layer --processed-root ...` "
                "(use --rebuild-dense if only the dense memmap store is missing)."
            )
        self.split = split
        self.history_size = history_size
        self.rollout_steps = rollout_steps
        self.sequence_length = history_size + rollout_steps
        self.seed = seed
        if sample_strategy not in {"random", "start"}:
            raise ValueError(f"sample_strategy must be 'random' or 'start', got {sample_strategy!r}")
        self.sample_strategy = sample_strategy
        self.rows = load_index_rows(
            paths.trajectory_index,
            split=split,
            sequence_length=self.sequence_length,
            max_windows=max_windows,
        )
        metadata_rows = pq.read_table(paths.feature_metadata).to_pylist()
        self.feature_metadata = metadata_rows
        self.state_meta = metadata_tensors(metadata_rows, "state")
        self.action_meta = metadata_tensors(metadata_rows, "action")
        self.n_features = len(metadata_rows)
        self.n_state_features = int(self.state_meta["feature_id"].numel())
        self.n_action_features = int(self.action_meta["feature_id"].numel())
        # Global feature_id columns into the dense [n_cells, n_features] arrays,
        # ordered by local feature id (matches the encoder's metadata tensors).
        self._state_cols = self.state_meta["feature_id"].numpy().astype(np.int64)
        self._action_cols = self.action_meta["feature_id"].numpy().astype(np.int64)

        self._store = store
        self._values: np.memmap | None = None
        self._observed: np.memmap | None = None
        self._count: np.memmap | None = None
        self._catid: np.memmap | None = None
        index_npz = np.load(store["index"])
        self._cell_hour = index_npz["cell_hour"]
        stay_ids = index_npz["stay_ids"]
        offsets = index_npz["offsets"]
        self._stay_offsets = {
            int(stay_ids[i]): (int(offsets[i]), int(offsets[i + 1])) for i in range(stay_ids.shape[0])
        }

    def _ensure_memmaps(self) -> None:
        # Opened lazily so DataLoader workers each map the files after forking.
        if self._values is None:
            self._values = np.load(self._store["values"], mmap_mode="r")
            self._observed = np.load(self._store["observed"], mmap_mode="r")
            self._count = np.load(self._store["count"], mmap_mode="r")
            self._catid = np.load(self._store["catid"], mmap_mode="r")

    def __len__(self) -> int:
        return len(self.rows)

    def _sample_start(self, row: dict[str, Any], index: int) -> int:
        if self.sample_strategy == "start":
            return first_start(row, sequence_length=self.sequence_length)
        return sample_start(row, index=index, sequence_length=self.sequence_length, seed=self.seed)

    def _cell_rows_for(self, stay_id: int, hours: np.ndarray) -> np.ndarray:
        """Return the dense-store row for each hour, or -1 if that hour is absent."""
        bounds = self._stay_offsets.get(stay_id)
        rows = np.full(hours.shape[0], -1, dtype=np.int64)
        if bounds is None:
            return rows
        lo, hi = bounds
        block = self._cell_hour[lo:hi]
        pos = np.searchsorted(block, hours)
        in_range = pos < block.shape[0]
        match = np.zeros(hours.shape[0], dtype=bool)
        match[in_range] = block[pos[in_range]] == hours[in_range]
        rows[match] = lo + pos[match]
        return rows

    def state_targets_for(self, stay_id: int, hours: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return (value, observed) for the state features at the given hours.

        Shapes are ``[len(hours), n_state_features]``. Hours absent from the dense
        store yield zero value and zero observed. This is the shared observation
        target used to score *any* encoder (structured or text) on common ground.
        """

        self._ensure_memmaps()
        cell_rows = self._cell_rows_for(int(stay_id), np.asarray(hours, dtype=np.int64))
        cols = self._state_cols
        steps = cell_rows.shape[0]
        n = cols.shape[0]
        value = np.zeros((steps, n), dtype=np.float32)
        observed = np.zeros((steps, n), dtype=np.float32)
        valid = cell_rows >= 0
        if valid.any():
            rows = cell_rows[valid]
            value[valid] = np.asarray(self._values[rows][:, cols], dtype=np.float32)
            observed[valid] = np.asarray(self._observed[rows][:, cols], dtype=np.float32)
        return value, observed

    def _gather_event_kind(self, cell_rows: np.ndarray, cols: np.ndarray) -> dict[str, torch.Tensor]:
        steps = cell_rows.shape[0]
        n = cols.shape[0]
        value = np.zeros((steps, n), dtype=np.float32)
        observed = np.zeros((steps, n), dtype=np.float32)
        count = np.zeros((steps, n), dtype=np.float32)
        catid = np.zeros((steps, n), dtype=np.int64)
        valid = cell_rows >= 0
        if valid.any():
            rows = cell_rows[valid]
            value[valid] = np.asarray(self._values[rows][:, cols], dtype=np.float32)
            observed[valid] = np.asarray(self._observed[rows][:, cols], dtype=np.float32)
            count[valid] = np.asarray(self._count[rows][:, cols], dtype=np.float32)
            catid[valid] = np.asarray(self._catid[rows][:, cols], dtype=np.int64)

        # Time-since-last-measured within the window (default 24h until first
        # observation), matching the original per-record fill semantics.
        delta = np.full((steps, n), 24.0, dtype=np.float32)
        last_seen = np.full(n, -1, dtype=np.int64)
        for step in range(steps):
            obs_now = observed[step] > 0
            seen = last_seen >= 0
            d = np.full(n, 24.0, dtype=np.float32)
            d[seen] = (step - last_seen[seen]).astype(np.float32)
            d[obs_now] = 0.0
            delta[step] = d
            last_seen[obs_now] = step
        return {
            "value": torch.from_numpy(value),
            "observed": torch.from_numpy(observed),
            "count": torch.from_numpy(count),
            "delta": torch.from_numpy(delta),
            "category_value_id": torch.from_numpy(catid),
        }

    def __getitem__(self, index: int) -> dict[str, Any]:
        self._ensure_memmaps()
        row = self.rows[index]
        stay_id = int(row["stay_id"])
        start = self._sample_start(row, index)
        hours = np.arange(start, start + self.sequence_length, dtype=np.int64)
        cell_rows = self._cell_rows_for(stay_id, hours)
        state = self._gather_event_kind(cell_rows, self._state_cols)
        action = self._gather_event_kind(cell_rows, self._action_cols)

        age = row.get("admission_age")
        age_value = 0.0 if age is None else max(0.0, min(float(age), 100.0)) / 100.0
        gender = str(row.get("gender") or "").upper()
        gender_id = 1 if gender == "M" else 2 if gender == "F" else 0
        race_digest = hashlib.sha256(str(row.get("race") or "").encode("utf-8")).hexdigest()
        race_hash = int(race_digest[:8], 16) % 128
        first_icu = 1.0 if bool(row.get("first_icu_stay")) else 0.0

        return {
            "window_id": row["window_id"],
            "subject_id": int(row["subject_id"]),
            "hadm_id": int(row["hadm_id"]),
            "stay_id": stay_id,
            "split": row["split"],
            "sample_start_hour": start,
            "hours": torch.tensor(hours, dtype=torch.long),
            "demo_numeric": torch.tensor([age_value, first_icu], dtype=torch.float32),
            "demo_categorical": torch.tensor([gender_id, race_hash], dtype=torch.long),
            "state_value": state["value"],
            "state_observed": state["observed"],
            "state_count": state["count"],
            "state_delta": state["delta"],
            "state_category_value_id": state["category_value_id"],
            "action_value": action["value"],
            "action_observed": action["observed"],
            "action_count": action["count"],
            "action_delta": action["delta"],
            "action_category_value_id": action["category_value_id"],
        }


def collate_structured(examples: list[dict[str, Any]]) -> dict[str, Any]:
    tensor_keys = {
        "hours",
        "demo_numeric",
        "demo_categorical",
        "state_value",
        "state_observed",
        "state_count",
        "state_delta",
        "state_category_value_id",
        "action_value",
        "action_observed",
        "action_count",
        "action_delta",
        "action_category_value_id",
    }
    out: dict[str, Any] = {}
    for key in examples[0]:
        if key in tensor_keys:
            out[key] = torch.stack([example[key] for example in examples])
        elif key in {"subject_id", "hadm_id", "stay_id", "sample_start_hour"}:
            out[key] = torch.tensor([example[key] for example in examples], dtype=torch.long)
        else:
            out[key] = [example[key] for example in examples]
    return out


def configure_logging() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(name)-28s %(levelname)-8s %(message)s",
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Smoke-test the structured trajectory dataset.")
    parser.add_argument("--processed-root", type=Path, default=Path("output/mimiciv_2_2_clinjepa_w_units"))
    parser.add_argument("--structured-dir", type=Path, default=None)
    parser.add_argument("--split", choices=["train", "val", "test"], default="train")
    parser.add_argument("--history-size", type=int, default=12)
    parser.add_argument("--rollout-steps", type=int, default=1)
    parser.add_argument("--max-windows", type=int, default=128)
    parser.add_argument("--batch-size", type=int, default=2)
    return parser.parse_args()


def main() -> int:
    configure_logging()
    args = parse_args()
    paths = resolve_paths(args.processed_root, args.structured_dir)
    dataset = StructuredTrajectoryDataset(
        paths,
        split=args.split,
        history_size=args.history_size,
        rollout_steps=args.rollout_steps,
        max_windows=args.max_windows,
    )
    LOG.info(
        "dataset rows=%d state_features=%d action_features=%d",
        len(dataset), dataset.n_state_features, dataset.n_action_features,
    )
    examples = [dataset[i] for i in range(min(args.batch_size, len(dataset)))]
    batch = collate_structured(examples)
    for key, value in batch.items():
        if isinstance(value, torch.Tensor):
            LOG.info("%s shape=%s dtype=%s", key, tuple(value.shape), value.dtype)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
