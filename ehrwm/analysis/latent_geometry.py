"""Experiment Block B: latent geometry diagnosis for EHRWM.

This analysis evaluates observed encoded ICU trajectories, not predicted
rollouts.  For each model it extracts hourly encoder latents for the first
``--hours`` ICU hours of a shared stable/deteriorating cohort, computes geometry
metrics in the original latent space, and optionally writes UMAP plots when
``umap-learn`` is installed.
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import math
import os
import random
import sys
from dataclasses import dataclass
from datetime import timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.compute as pc
import pyarrow.dataset as ds
import pyarrow.parquet as pq
import torch
import yaml
from torch.utils.data import DataLoader, Dataset

from ehrwm.data.structured_dataset import (
    StructuredTrajectoryDataset,
    collate_structured,
    resolve_paths as resolve_structured_paths,
)
from ehrwm.data.trajectory_dataset import (
    TrajectoryDatasetPaths,
    TrajectoryTokenCollator,
    build_stay_hour_lookup,
    resolve_paths as resolve_text_paths,
    text_id,
)
from ehrwm.training.train_lewm import (
    build_model as build_text_model,
    load_trainable_state,
    trainable_checkpoint_payload,
)
from ehrwm.training.train_structured_lewm import build_model as build_structured_model
from ehrwm.training.train_structured_lewm import move_batch

LOG = logging.getLogger("ehrwm.analysis.latent_geometry")
EPS = 1.0e-8


@dataclass(frozen=True)
class ModelSpec:
    name: str
    config: Path
    checkpoint: Path
    family: str | None = None
    processed_root: Path | None = None
    token_cache_dir: Path | None = None
    batch_size: int | None = None


class TextGeometryDataset(Dataset[dict[str, Any]]):
    """Observed ICU-admission anchored text trajectories for Block B."""

    def __init__(
        self,
        paths: TrajectoryDatasetPaths,
        *,
        split: str,
        hours: int,
        stay_ids: set[int],
    ) -> None:
        self.paths = paths
        self.split = split
        self.hours = hours
        dataset = ds.dataset(paths.trajectory_index, format="parquet")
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
                "demographics_text",
            ],
            filter=(
                (pc.field("split") == split)
                & (pc.field("start_hour") == 0)
                & (pc.field("num_hours") >= int(hours))
            ),
        )
        rows = [
            dict(row)
            for row in table.to_pylist()
            if int(row["stay_id"]) in stay_ids
        ]
        self.rows = sorted(rows, key=lambda row: int(row["stay_id"]))
        selected_stays = {int(row["stay_id"]) for row in self.rows}
        self.stay_hour_lookup = build_stay_hour_lookup(
            paths.stay_hour_text,
            stay_ids=selected_stays,
            sequences_path=paths.stay_hour_sequences,
        )

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> dict[str, Any]:
        row = self.rows[index]
        stay_id = int(row["stay_id"])
        start = int(row["start_hour"])
        hours = list(range(start, start + self.hours))
        state_tokens: list[str] = []
        action_tokens: list[str] = []
        for hour in hours:
            events = self.stay_hour_lookup.get((stay_id, hour), {"state": "", "action": ""})
            state_tokens.append(text_id("state", events["state"]))
            # The collator expects action tokens, even though Block B only uses
            # state encodings.
            action_tokens.append(text_id("action", events["action"]))
        return {
            "window_id": str(row["window_id"]),
            "subject_id": int(row["subject_id"]),
            "hadm_id": int(row["hadm_id"]),
            "stay_id": stay_id,
            "split": str(row["split"]),
            "sample_start_hour": start,
            "hours": hours,
            "demo_text_id": text_id("demographics", str(row["demographics_text"])),
            "state_text_ids": state_tokens,
            "action_text_ids": action_tokens,
        }


def configure_logging() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(name)-32s %(levelname)-8s %(message)s",
        stream=sys.stdout,
    )


def ensure_matplotlib_cache() -> None:
    if "MPLCONFIGDIR" not in os.environ:
        cache_dir = Path("/tmp/ehrwm_matplotlib")
        cache_dir.mkdir(parents=True, exist_ok=True)
        os.environ["MPLCONFIGDIR"] = str(cache_dir)


def read_yaml(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        return yaml.safe_load(handle) or {}


def json_default(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if hasattr(value, "isoformat"):
        return value.isoformat()
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return str(value)


def clean_json(value: Any) -> Any:
    if isinstance(value, dict):
        return {k: clean_json(v) for k, v in value.items()}
    if isinstance(value, list):
        return [clean_json(v) for v in value]
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, np.generic):
        return clean_json(value.item())
    return value


def write_csv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str] | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if fieldnames is None:
        keys: list[str] = []
        seen: set[str] = set()
        for row in rows:
            for key in row:
                if key not in seen:
                    keys.append(key)
                    seen.add(key)
        fieldnames = keys
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def maybe_datetime(value: Any) -> Any:
    if value is None:
        return None
    return value


def load_anchored_index(processed_root: Path, split: str, hours: int) -> dict[int, dict[str, Any]]:
    path = processed_root / "text" / "trajectory_index.parquet"
    if not path.exists():
        raise FileNotFoundError(f"missing trajectory index: {path}")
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
            "icu_intime",
            "icu_outtime",
            "hospital_expire_flag",
        ],
        filter=(
            (pc.field("split") == split)
            & (pc.field("start_hour") == 0)
            & (pc.field("num_hours") >= int(hours))
        ),
    )
    rows = {}
    for row in table.to_pylist():
        rows[int(row["stay_id"])] = dict(row)
    return rows


def load_deathtime_by_hadm(processed_root: Path) -> tuple[dict[int, Any], bool]:
    path = processed_root / "raw" / "mimiciv_hosp.admissions"
    if not path.exists():
        return {}, False
    table = pq.read_table(path, columns=["hadm_id", "deathtime"])
    out = {
        int(row["hadm_id"]): maybe_datetime(row.get("deathtime"))
        for row in table.to_pylist()
        if row.get("deathtime") is not None
    }
    return out, True


def sofa_summary_for_stay(
    values: dict[int, float],
    *,
    hours: int,
    start_window_hours: int,
    end_window_hours: int,
    min_sofa_hours: int,
) -> tuple[float | None, float | None, str]:
    if not values:
        return None, None, "no_sofa_values"

    def window_mean(window_hours: range, target_hour: int, label: str) -> tuple[float | None, str]:
        vals = [values[hour] for hour in window_hours if hour in values and math.isfinite(values[hour])]
        if len(vals) >= min_sofa_hours:
            return float(np.mean(vals)), f"{label}_mean_n={len(vals)}"
        if vals:
            return float(np.mean(vals)), f"{label}_partial_mean_n={len(vals)}"
        closest_hour = min(values, key=lambda hour: abs(hour - target_hour))
        return float(values[closest_hour]), f"{label}_closest_hr={closest_hour}"

    sofa_start, start_note = window_mean(range(0, start_window_hours), 0, "start")
    sofa_end, end_note = window_mean(range(hours - end_window_hours, hours), hours - 1, "end")
    return sofa_start, sofa_end, f"{start_note};{end_note}"


def sofa_std_for_stay(values: dict[int, float], *, hours: int) -> tuple[float | None, int]:
    vals = [
        float(values[hour])
        for hour in range(hours)
        if hour in values and math.isfinite(float(values[hour]))
    ]
    if not vals:
        return None, 0
    if len(vals) == 1:
        return 0.0, 1
    return float(np.std(vals, ddof=1)), len(vals)


def load_sofa_by_stay(processed_root: Path, stay_ids: set[int], hours: int) -> dict[int, dict[int, float]]:
    path = processed_root / "derived" / "mimiciv_derived.sofa.parquet"
    if not path.exists():
        raise FileNotFoundError(f"missing SOFA derived table: {path}")
    dataset = ds.dataset(path, format="parquet")
    filter_expr = (pc.field("hr") >= 0) & (pc.field("hr") < int(hours))
    if stay_ids:
        filter_expr = filter_expr & pc.field("stay_id").isin(list(stay_ids))
    table = dataset.to_table(
        columns=["stay_id", "hr", "sofa_24hours"],
        filter=filter_expr,
    )
    out: dict[int, dict[int, float]] = {}
    for row in table.to_pylist():
        value = row.get("sofa_24hours")
        if value is None:
            continue
        stay_id = int(row["stay_id"])
        hour = int(row["hr"])
        out.setdefault(stay_id, {})[hour] = float(value)
    return out


def select_cohorts(args: argparse.Namespace) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    processed_root = args.processed_root
    anchored = load_anchored_index(processed_root, args.split, args.hours)
    deathtime_by_hadm, deathtime_available = load_deathtime_by_hadm(processed_root)
    sofa_by_stay = load_sofa_by_stay(processed_root, set(anchored), args.hours)

    rows: list[dict[str, Any]] = []
    skipped_no_sofa = 0
    stable_death_excluded = 0
    for stay_id, index_row in anchored.items():
        sofa_values = sofa_by_stay.get(stay_id, {})
        sofa_start, sofa_end, sofa_rule = sofa_summary_for_stay(
            sofa_values,
            hours=args.hours,
            start_window_hours=args.start_window_hours,
            end_window_hours=args.end_window_hours,
            min_sofa_hours=args.min_sofa_hours,
        )
        if sofa_start is None or sofa_end is None:
            skipped_no_sofa += 1
            continue
        sofa_std, sofa_std_n = sofa_std_for_stay(sofa_values, hours=args.hours)
        delta = sofa_end - sofa_start
        hadm_id = int(index_row["hadm_id"])
        icu_intime = maybe_datetime(index_row.get("icu_intime"))
        deathtime = deathtime_by_hadm.get(hadm_id)
        death_within_72h: bool | None = None
        if deathtime_available and icu_intime is not None and deathtime is not None:
            death_within_72h = bool(icu_intime <= deathtime <= icu_intime + timedelta(hours=args.hours))
        elif deathtime_available:
            death_within_72h = False

        cohort = None
        notes = [sofa_rule]
        if delta >= args.deterioration_delta_sofa:
            cohort = "deteriorating"
        elif args.stable_definition == "delta" and abs(delta) <= args.stable_delta_sofa:
            notes.append(f"stable_delta_abs<={args.stable_delta_sofa:g}")
            if args.exclude_stable_death_within_window and death_within_72h is True:
                stable_death_excluded += 1
                continue
            cohort = "stable"
            if args.exclude_stable_death_within_window and death_within_72h is None:
                notes.append("death_within_window_unavailable_filter_not_applied")
        elif (
            args.stable_definition == "clinjepa_std"
            and sofa_std is not None
            and sofa_std_n >= args.min_sofa_hours
            and sofa_std <= args.stable_sofa_std
        ):
            notes.append(f"stable_sofa_std<={args.stable_sofa_std:g};std_n={sofa_std_n}")
            if args.exclude_stable_death_within_window and death_within_72h is True:
                stable_death_excluded += 1
                continue
            cohort = "stable"
            if args.exclude_stable_death_within_window and death_within_72h is None:
                notes.append("death_within_window_unavailable_filter_not_applied")
        if cohort is None:
            continue

        icu_intime_str = icu_intime.isoformat() if hasattr(icu_intime, "isoformat") else None
        icu_outtime = maybe_datetime(index_row.get("icu_outtime"))
        los_hours = None
        if icu_intime is not None and icu_outtime is not None:
            los_hours = (icu_outtime - icu_intime).total_seconds() / 3600.0
        rows.append(
            {
                "stay_id": stay_id,
                "subject_id": int(index_row["subject_id"]),
                "hadm_id": hadm_id,
                "split": str(index_row["split"]),
                "cohort": cohort,
                "sofa_start": sofa_start,
                "sofa_end": sofa_end,
                "delta_sofa": delta,
                "sofa_std": sofa_std,
                "sofa_std_n": sofa_std_n,
                "los_hours": los_hours,
                "death_within_72h": death_within_72h,
                "hospital_expire_flag": index_row.get("hospital_expire_flag"),
                "icu_intime": icu_intime_str,
                "filter_notes": ";".join(notes),
                "plot_sample": False,
            }
        )

    rng = random.Random(args.seed)
    final_rows: list[dict[str, Any]] = []
    for cohort in ["stable", "deteriorating"]:
        cohort_rows = [row for row in rows if row["cohort"] == cohort]
        cohort_rows = sorted(cohort_rows, key=lambda row: int(row["stay_id"]))
        if args.max_stays_per_cohort is not None and len(cohort_rows) > args.max_stays_per_cohort:
            cohort_rows = rng.sample(cohort_rows, args.max_stays_per_cohort)
            cohort_rows = sorted(cohort_rows, key=lambda row: int(row["stay_id"]))
        plot_n = min(args.sample_per_cohort, len(cohort_rows))
        plot_ids = {id(row) for row in rng.sample(cohort_rows, plot_n)} if plot_n else set()
        for row in cohort_rows:
            row["plot_sample"] = id(row) in plot_ids
        final_rows.extend(cohort_rows)
    final_rows = sorted(final_rows, key=lambda row: (row["cohort"], int(row["stay_id"])))
    summary = {
        "processed_root": str(processed_root),
        "split": args.split,
        "hours": args.hours,
        "anchored_eligible_stays": len(anchored),
        "sofa_table_stays": len(sofa_by_stay),
        "selected_stays": len(final_rows),
        "selected_stable": sum(row["cohort"] == "stable" for row in final_rows),
        "selected_deteriorating": sum(row["cohort"] == "deteriorating" for row in final_rows),
        "skipped_no_sofa": skipped_no_sofa,
        "deathtime_available": deathtime_available,
        "exclude_stable_death_within_window": bool(args.exclude_stable_death_within_window),
        "stable_death_excluded": stable_death_excluded,
        "sofa_column": "sofa_24hours",
        "hour_indexing": "zero_based_internal_hours_0_to_71_reported_as_1_to_72",
        "min_sofa_hours": args.min_sofa_hours,
        "start_window_hours": args.start_window_hours,
        "end_window_hours": args.end_window_hours,
        "deterioration_delta_sofa": args.deterioration_delta_sofa,
        "stable_delta_sofa": args.stable_delta_sofa,
        "stable_definition": args.stable_definition,
        "stable_sofa_std": args.stable_sofa_std,
    }
    return final_rows, summary


def load_models_config(path: Path, only: set[str] | None) -> list[ModelSpec]:
    cfg = read_yaml(path)
    specs: list[ModelSpec] = []
    for item in cfg.get("models", []):
        name = str(item["name"])
        if only is not None and name not in only:
            continue
        specs.append(
            ModelSpec(
                name=name,
                family=str(item["family"]) if item.get("family") else None,
                config=Path(item["config"]),
                checkpoint=Path(item["checkpoint"]),
                processed_root=Path(item["processed_root"]) if item.get("processed_root") else None,
                token_cache_dir=Path(item["token_cache_dir"]) if item.get("token_cache_dir") else None,
                batch_size=int(item["batch_size"]) if item.get("batch_size") is not None else None,
            )
        )
    return specs


def infer_family(spec: ModelSpec, cfg: dict[str, Any]) -> str:
    if spec.family is not None:
        family = spec.family.lower()
    else:
        family = "structured" if "structured_encoder" in cfg else "text"
    if family not in {"structured", "text"}:
        raise ValueError(f"model {spec.name}: unknown family={family!r}")
    return family


def load_structured_checkpoint(model: torch.nn.Module, checkpoint: Path) -> dict[str, Any]:
    ckpt = torch.load(checkpoint, map_location="cpu", weights_only=False)
    state = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt
    missing, unexpected = model.load_state_dict(state, strict=False)
    LOG.info(
        "structured checkpoint load %s: missing=%d unexpected=%d step=%s",
        checkpoint,
        len(missing),
        len(unexpected),
        ckpt.get("step", "<unknown>") if isinstance(ckpt, dict) else "<unknown>",
    )
    if missing:
        LOG.warning("missing keys first 8: %s", list(missing)[:8])
    if unexpected:
        LOG.warning("unexpected keys first 8: %s", list(unexpected)[:8])
    return ckpt if isinstance(ckpt, dict) else {}


def load_text_checkpoint(model: torch.nn.Module, checkpoint: Path) -> dict[str, Any]:
    ckpt = torch.load(checkpoint, map_location="cpu", weights_only=False)
    loaded, skipped, missing = load_trainable_state(
        model,
        trainable_checkpoint_payload(model, ckpt),
    )
    LOG.info(
        "text checkpoint load %s: loaded=%d skipped=%d missing=%d step=%s",
        checkpoint,
        loaded,
        skipped,
        missing,
        ckpt.get("step", "<unknown>") if isinstance(ckpt, dict) else "<unknown>",
    )
    return ckpt if isinstance(ckpt, dict) else {}


@torch.no_grad()
def extract_structured_latents(
    *,
    spec: ModelSpec,
    cfg: dict[str, Any],
    processed_root: Path,
    cohort_rows: list[dict[str, Any]],
    hours: int,
    split: str,
    device: torch.device,
    batch_size: int,
    num_workers: int,
) -> tuple[np.ndarray, list[dict[str, Any]], dict[str, Any]]:
    stay_ids = {int(row["stay_id"]) for row in cohort_rows}
    data_cfg = cfg.get("data", {})
    paths = resolve_structured_paths(
        processed_root,
        Path(data_cfg["structured_dir"]) if data_cfg.get("structured_dir") and spec.processed_root is None else None,
    )
    dataset = StructuredTrajectoryDataset(
        paths,
        split=split,
        history_size=hours - 1,
        rollout_steps=1,
        max_windows=None,
        seed=17,
        sample_strategy="start",
    )
    dataset.rows = sorted(
        (
            row
            for row in dataset.rows
            if int(row["stay_id"]) in stay_ids and int(row["start_hour"]) == 0
        ),
        key=lambda row: int(row["stay_id"]),
    )
    if not dataset.rows:
        raise RuntimeError(f"model {spec.name}: no structured rows matched selected cohort")
    model = build_structured_model(cfg, dataset, device)
    ckpt = load_structured_checkpoint(model, spec.checkpoint)
    model.eval()
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        collate_fn=collate_structured,
        num_workers=num_workers,
        persistent_workers=num_workers > 0,
        pin_memory=torch.cuda.is_available() and device.type == "cuda",
    )
    chunks: list[np.ndarray] = []
    rows: list[dict[str, Any]] = []
    for batch_index, batch in enumerate(loader):
        batch = move_batch(batch, device)
        state_emb, _aux = model.encode_state(batch)
        state_space = model.projector(state_emb) if model.projector is not None else state_emb
        chunks.append(state_space.detach().float().cpu().numpy())
        for i in range(state_space.size(0)):
            rows.append(
                {
                    "stay_id": int(batch["stay_id"][i].detach().cpu().item()),
                    "subject_id": int(batch["subject_id"][i].detach().cpu().item()),
                    "hadm_id": int(batch["hadm_id"][i].detach().cpu().item()),
                    "split": str(batch["split"][i]),
                    "sample_start_hour": int(batch["sample_start_hour"][i].detach().cpu().item()),
                }
            )
        if batch_index == 0 or (batch_index + 1) % 20 == 0:
            LOG.info("model=%s structured batches=%d stays=%d", spec.name, batch_index + 1, len(rows))
    z = np.concatenate(chunks, axis=0).astype(np.float32, copy=False)
    return z, rows, {"checkpoint_step": ckpt.get("step"), "extraction": "structured.encode_state.projector"}


@torch.no_grad()
def extract_text_latents(
    *,
    spec: ModelSpec,
    cfg: dict[str, Any],
    processed_root: Path,
    cohort_rows: list[dict[str, Any]],
    hours: int,
    split: str,
    device: torch.device,
    batch_size: int,
    num_workers: int,
    preload_token_buckets: bool,
) -> tuple[np.ndarray, list[dict[str, Any]], dict[str, Any]]:
    data_cfg = cfg.get("data", {})
    max_length = int(cfg.get("text_encoder", {}).get("max_length", 1024))
    token_num_buckets = int(data_cfg.get("token_num_buckets", 256))
    paths = resolve_text_paths(
        processed_root,
        spec.token_cache_dir
        or (Path(data_cfg["token_cache_dir"]) if data_cfg.get("token_cache_dir") and spec.processed_root is None else None),
        max_length,
    )
    stay_ids = {int(row["stay_id"]) for row in cohort_rows}
    dataset = TextGeometryDataset(paths, split=split, hours=hours, stay_ids=stay_ids)
    if not dataset.rows:
        raise RuntimeError(f"model {spec.name}: no text rows matched selected cohort")
    model = build_text_model(cfg, device)
    ckpt = load_text_checkpoint(model, spec.checkpoint)
    model.eval()
    collator = TrajectoryTokenCollator(
        paths.token_cache_dir,
        token_num_buckets=token_num_buckets,
        preload_buckets=preload_token_buckets,
    )
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        collate_fn=collator,
        num_workers=num_workers,
        persistent_workers=num_workers > 0,
        pin_memory=torch.cuda.is_available() and device.type == "cuda",
    )
    chunks: list[np.ndarray] = []
    rows: list[dict[str, Any]] = []
    for batch_index, batch in enumerate(loader):
        batch = move_batch(batch, device)
        state_emb = model.encode_text_batch(batch["state_input_ids"], batch["state_attention_mask"])
        state_space = model.projector(state_emb) if model.projector is not None else state_emb
        chunks.append(state_space.detach().float().cpu().numpy())
        for i in range(state_space.size(0)):
            rows.append(
                {
                    "stay_id": int(batch["stay_id"][i].detach().cpu().item()),
                    "subject_id": int(batch["subject_id"][i].detach().cpu().item()),
                    "hadm_id": int(batch["hadm_id"][i].detach().cpu().item()),
                    "split": str(batch["split"][i]),
                    "sample_start_hour": int(batch["sample_start_hour"][i].detach().cpu().item()),
                }
            )
        if batch_index == 0 or (batch_index + 1) % 10 == 0:
            LOG.info("model=%s text batches=%d stays=%d", spec.name, batch_index + 1, len(rows))
    z = np.concatenate(chunks, axis=0).astype(np.float32, copy=False)
    return z, rows, {"checkpoint_step": ckpt.get("step"), "extraction": "text.encode_state.projector"}


def describe_values(values: np.ndarray, prefix: str) -> dict[str, float]:
    if values.size == 0:
        return {
            f"{prefix}_mean": float("nan"),
            f"{prefix}_median": float("nan"),
            f"{prefix}_std": float("nan"),
            f"{prefix}_iqr": float("nan"),
            f"{prefix}_q25": float("nan"),
            f"{prefix}_q75": float("nan"),
        }
    q25, q75 = np.percentile(values, [25, 75])
    return {
        f"{prefix}_mean": float(np.mean(values)),
        f"{prefix}_median": float(np.median(values)),
        f"{prefix}_std": float(np.std(values, ddof=1)) if values.size > 1 else 0.0,
        f"{prefix}_iqr": float(q75 - q25),
        f"{prefix}_q25": float(q25),
        f"{prefix}_q75": float(q75),
    }


def cohen_d(a: np.ndarray, b: np.ndarray) -> float:
    if a.size < 2 or b.size < 2:
        return float("nan")
    var_a = np.var(a, ddof=1)
    var_b = np.var(b, ddof=1)
    pooled = math.sqrt(((a.size - 1) * var_a + (b.size - 1) * var_b) / max(1, a.size + b.size - 2))
    if pooled <= EPS:
        return float("nan")
    return float((np.mean(b) - np.mean(a)) / pooled)


def mannwhitney_p(a: np.ndarray, b: np.ndarray) -> float:
    try:
        from scipy.stats import mannwhitneyu
    except Exception:
        return float("nan")
    if a.size == 0 or b.size == 0:
        return float("nan")
    return float(mannwhitneyu(a, b, alternative="two-sided").pvalue)


def mean_pairwise_cosine(deltas: np.ndarray, max_vectors: int, seed: int) -> float:
    if deltas.shape[0] < 2:
        return float("nan")
    if deltas.shape[0] > max_vectors:
        rng = np.random.default_rng(seed)
        idx = rng.choice(deltas.shape[0], size=max_vectors, replace=False)
        deltas = deltas[idx]
    norms = np.linalg.norm(deltas, axis=1, keepdims=True)
    valid = norms[:, 0] > EPS
    deltas = deltas[valid] / np.maximum(norms[valid], EPS)
    if deltas.shape[0] < 2:
        return float("nan")
    gram = deltas @ deltas.T
    upper = gram[np.triu_indices(gram.shape[0], k=1)]
    return float(np.mean(upper))


def compute_metrics(
    *,
    model_name: str,
    z: np.ndarray,
    rows: list[dict[str, Any]],
    cohort_by_stay: dict[int, str],
    hours: int,
    seed: int,
) -> tuple[dict[str, Any], list[dict[str, Any]], list[dict[str, Any]]]:
    if z.ndim != 3 or z.shape[1] != hours:
        raise ValueError(f"expected z shape [N,{hours},D], got {z.shape}")
    cohorts = np.array([cohort_by_stay[int(row["stay_id"])] for row in rows])
    stable_mask = cohorts == "stable"
    det_mask = cohorts == "deteriorating"
    z_stable = z[stable_mask]
    z_det = z[det_mask]
    disp = np.linalg.norm(z[:, -1] - z[:, 0], axis=1)
    stable_disp = disp[stable_mask]
    det_disp = disp[det_mask]

    per_patient = []
    for row, value in zip(rows, disp, strict=True):
        per_patient.append(
            {
                "model_name": model_name,
                "stay_id": int(row["stay_id"]),
                "subject_id": int(row["subject_id"]),
                "hadm_id": int(row["hadm_id"]),
                "split": str(row["split"]),
                "cohort": cohort_by_stay[int(row["stay_id"])],
                "net_displacement_l2": float(value),
            }
        )

    if z_stable.shape[0] == 0 or z_det.shape[0] == 0:
        raise RuntimeError(f"model {model_name}: both stable and deteriorating cohorts are required")

    mu_stable = z_stable.mean(axis=0)
    mu_det = z_det.mean(axis=0)
    stable_centroid_disp = float(np.linalg.norm(mu_stable[-1] - mu_stable[0]))
    det_centroid_disp = float(np.linalg.norm(mu_det[-1] - mu_det[0]))
    cohort_ratio = det_centroid_disp / (stable_centroid_disp + EPS)

    sep_rows: list[dict[str, Any]] = []
    centroid_sep_values = []
    relative_sep_values = []
    for hour_idx in range(hours):
        sep = float(np.linalg.norm(mu_det[hour_idx] - mu_stable[hour_idx]))
        within_stable = float(np.linalg.norm(z_stable[:, hour_idx] - mu_stable[hour_idx], axis=1).mean())
        within_det = float(np.linalg.norm(z_det[:, hour_idx] - mu_det[hour_idx], axis=1).mean())
        rel = sep / (within_stable + within_det + EPS)
        centroid_sep_values.append(sep)
        relative_sep_values.append(rel)
        sep_rows.append(
            {
                "model_name": model_name,
                "hour": hour_idx + 1,
                "centroid_separation": sep,
                "within_stable": within_stable,
                "within_deteriorating": within_det,
                "relative_separation": rel,
            }
        )

    centroid_sep = np.array(centroid_sep_values, dtype=np.float64)
    relative_sep = np.array(relative_sep_values, dtype=np.float64)
    def at_hour(values: np.ndarray, hour: int) -> float:
        idx = min(max(hour - 1, 0), values.size - 1)
        return float(values[idx])

    metrics = {
        "model_name": model_name,
        "num_stable": int(z_stable.shape[0]),
        "num_deteriorating": int(z_det.shape[0]),
        "latent_dim": int(z.shape[-1]),
        **describe_values(stable_disp, "stable_disp"),
        **describe_values(det_disp, "deteriorating_disp"),
        "disp_cohens_d_det_minus_stable": cohen_d(stable_disp, det_disp),
        "disp_mannwhitney_p": mannwhitney_p(stable_disp, det_disp),
        "stable_centroid_displacement": stable_centroid_disp,
        "deteriorating_centroid_displacement": det_centroid_disp,
        "cohort_displacement_ratio": float(cohort_ratio),
        "centroid_sep_mean": float(np.mean(centroid_sep)),
        "centroid_sep_max": float(np.max(centroid_sep)),
        "centroid_sep_argmax_hour": int(np.argmax(centroid_sep) + 1),
        "centroid_sep_h1": at_hour(centroid_sep, 1),
        "centroid_sep_h12": at_hour(centroid_sep, 12),
        "centroid_sep_h24": at_hour(centroid_sep, 24),
        "centroid_sep_h48": at_hour(centroid_sep, 48),
        "centroid_sep_h72": at_hour(centroid_sep, 72),
        "relative_sep_mean": float(np.mean(relative_sep)),
        "relative_sep_max": float(np.max(relative_sep)),
        "relative_sep_argmax_hour": int(np.argmax(relative_sep) + 1),
        "relative_sep_h1": at_hour(relative_sep, 1),
        "relative_sep_h12": at_hour(relative_sep, 12),
        "relative_sep_h24": at_hour(relative_sep, 24),
        "relative_sep_h48": at_hour(relative_sep, 48),
        "relative_sep_h72": at_hour(relative_sep, 72),
        "deteriorating_delta_cosine_mean": mean_pairwise_cosine(z_det[:, -1] - z_det[:, 0], 512, seed),
        "stable_delta_cosine_mean": mean_pairwise_cosine(z_stable[:, -1] - z_stable[:, 0], 512, seed),
    }
    return metrics, per_patient, sep_rows


def plot_displacement(model_dir: Path, model_name: str, per_patient: list[dict[str, Any]]) -> str | None:
    try:
        ensure_matplotlib_cache()
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as exc:
        LOG.warning("matplotlib unavailable; skipping displacement plot: %s", exc)
        return None
    stable = [row["net_displacement_l2"] for row in per_patient if row["cohort"] == "stable"]
    det = [row["net_displacement_l2"] for row in per_patient if row["cohort"] == "deteriorating"]
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.boxplot([stable, det], labels=["stable", "deteriorating"], showfliers=False)
    ax.scatter(np.ones(len(stable)), stable, s=8, alpha=0.25)
    ax.scatter(np.full(len(det), 2), det, s=8, alpha=0.25)
    ax.set_ylabel("L2 net displacement")
    ax.set_title(f"{model_name}: observed latent displacement")
    fig.tight_layout()
    path = model_dir / f"displacement_distribution_{model_name}.png"
    fig.savefig(path, dpi=180)
    plt.close(fig)
    return str(path)


def plot_separation_curves(model_dir: Path, model_name: str, sep_rows: list[dict[str, Any]]) -> dict[str, str]:
    out: dict[str, str] = {}
    try:
        ensure_matplotlib_cache()
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as exc:
        LOG.warning("matplotlib unavailable; skipping separation plots: %s", exc)
        return out
    hours = [row["hour"] for row in sep_rows]
    centroid = [row["centroid_separation"] for row in sep_rows]
    relative = [row["relative_separation"] for row in sep_rows]
    for values, name, ylabel in [
        (centroid, "centroid_separation", "Centroid separation (L2)"),
        (relative, "relative_separation", "Separation / within-cohort spread"),
    ]:
        fig, ax = plt.subplots(figsize=(7, 4))
        ax.plot(hours, values, linewidth=2)
        ax.set_xlabel("ICU hour")
        ax.set_ylabel(ylabel)
        ax.set_title(f"{model_name}: {ylabel}")
        ax.grid(alpha=0.25)
        fig.tight_layout()
        path = model_dir / f"{name}_{model_name}.png"
        fig.savefig(path, dpi=180)
        plt.close(fig)
        out[name] = str(path)
    return out


def set_umap_limits(ax: Any, coords: np.ndarray, pad_frac: float = 0.06) -> None:
    x_min, y_min = coords.min(axis=0)
    x_max, y_max = coords.max(axis=0)
    x_pad = (x_max - x_min) * pad_frac or 1.0
    y_pad = (y_max - y_min) * pad_frac or 1.0
    ax.set_xlim(float(x_min - x_pad), float(x_max + x_pad))
    ax.set_ylim(float(y_min - y_pad), float(y_max + y_pad))


def kde_contour(
    ax: Any,
    points: np.ndarray,
    *,
    color: str,
    linestyle: str,
    levels: int = 5,
    linewidth: float = 0.9,
) -> None:
    if points.shape[0] < 8:
        return

    x_min, y_min = points.min(axis=0)
    x_max, y_max = points.max(axis=0)
    x_pad = (x_max - x_min) * 0.2 or 1.0
    y_pad = (y_max - y_min) * 0.2 or 1.0
    xs = np.linspace(x_min - x_pad, x_max + x_pad, 120)
    ys = np.linspace(y_min - y_pad, y_max + y_pad, 120)
    xx, yy = np.meshgrid(xs, ys)

    try:
        from scipy.stats import gaussian_kde  # type: ignore

        kde = gaussian_kde(points.T)
        zz = kde(np.vstack([xx.ravel(), yy.ravel()])).reshape(xx.shape)
    except Exception:
        hist, x_edges, y_edges = np.histogram2d(points[:, 0], points[:, 1], bins=45, density=True)
        xs = 0.5 * (x_edges[:-1] + x_edges[1:])
        ys = 0.5 * (y_edges[:-1] + y_edges[1:])
        xx, yy = np.meshgrid(xs, ys, indexing="ij")
        zz = hist

    positive = zz[np.isfinite(zz) & (zz > 0)]
    if positive.size == 0:
        return
    quantiles = np.linspace(0.55, 0.92, levels)
    contour_levels = np.unique(np.quantile(positive, quantiles))
    if contour_levels.size < 2:
        return
    ax.contour(xx, yy, zz, levels=contour_levels, colors=[color], linestyles=linestyle, linewidths=linewidth)


def add_time_colored_mean_path(
    ax: Any,
    mean_curve: np.ndarray,
    *,
    cmap: Any,
    norm: Any,
    linewidth: float = 2.2,
) -> Any:
    from matplotlib.collections import LineCollection

    segments = np.stack([mean_curve[:-1], mean_curve[1:]], axis=1)
    lc = LineCollection(segments, cmap=cmap, norm=norm, linewidth=linewidth, zorder=7)
    lc.set_array(np.arange(mean_curve.shape[0] - 1, dtype=float))
    ax.add_collection(lc)
    return lc


def plot_clinjepa_style_umap_if_available(
    *,
    model_dir: Path,
    model_name: str,
    z: np.ndarray,
    rows: list[dict[str, Any]],
    cohort_manifest_by_stay: dict[int, dict[str, Any]],
    seed: int,
) -> dict[str, Any]:
    try:
        import umap  # type: ignore
        ensure_matplotlib_cache()
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from matplotlib import cm, colors as mcolors
    except Exception as exc:
        return {"status": "skipped", "reason": f"umap_or_matplotlib_unavailable: {exc}"}

    selected_idx = [
        idx
        for idx, row in enumerate(rows)
        if bool(cohort_manifest_by_stay[int(row["stay_id"])].get("plot_sample"))
    ]
    if not selected_idx:
        return {"status": "skipped", "reason": "no plot_sample rows"}

    z_sel = z[selected_idx]
    rows_sel = [rows[idx] for idx in selected_idx]
    n_sel, hours, dim = z_sel.shape
    trajectory_points = z_sel.reshape(n_sel * hours, dim)
    endpoint_points = np.concatenate([z[:, 0], z[:, -1]], axis=0)
    fit_points = np.concatenate([trajectory_points, endpoint_points], axis=0)

    reducer = umap.UMAP(n_components=2, random_state=seed, min_dist=0.1, n_neighbors=20)
    coords = reducer.fit_transform(fit_points)
    traj_coords = coords[: n_sel * hours].reshape(n_sel, hours, 2)
    endpoint_coords = coords[n_sel * hours :]
    start_coords = endpoint_coords[: z.shape[0]]
    end_coords = endpoint_coords[z.shape[0] :]
    all_coords = np.concatenate([traj_coords.reshape(-1, 2), start_coords, end_coords], axis=0)

    cohort_for_row = np.array([cohort_manifest_by_stay[int(row["stay_id"])]["cohort"] for row in rows])
    stable_mask = cohort_for_row == "stable"
    det_mask = cohort_for_row == "deteriorating"
    sample_cohort = [cohort_manifest_by_stay[int(row["stay_id"])]["cohort"] for row in rows_sel]
    plot_colors = {"stable": "#1f77b4", "deteriorating": "#d62728"}
    labels = {"stable": "SOFA stable", "deteriorating": "SOFA rising"}
    cmap = cm.get_cmap("viridis")
    norm = mcolors.Normalize(vmin=0, vmax=max(hours - 1, 1))

    fig, ax = plt.subplots(figsize=(4.0, 3.4))
    for idx, cohort in enumerate(sample_cohort):
        ax.plot(
            traj_coords[idx, :, 0],
            traj_coords[idx, :, 1],
            color=plot_colors[cohort],
            alpha=0.18,
            linewidth=0.45,
            zorder=1,
        )
    mean_line = None
    for cohort in ["deteriorating", "stable"]:
        cohort_idx = [idx for idx, value in enumerate(sample_cohort) if value == cohort]
        if not cohort_idx:
            continue
        mean_curve = traj_coords[cohort_idx].mean(axis=0)
        ax.plot(mean_curve[:, 0], mean_curve[:, 1], color="black", linewidth=3.1, alpha=0.55, zorder=5)
        mean_line = add_time_colored_mean_path(ax, mean_curve, cmap=cmap, norm=norm)
        ax.scatter(
            mean_curve[0, 0],
            mean_curve[0, 1],
            marker="*",
            s=95,
            color=plot_colors[cohort],
            edgecolor="black",
            linewidth=0.7,
            zorder=9,
            label=f"{labels[cohort]} start",
        )
        ax.scatter(
            mean_curve[-1, 0],
            mean_curve[-1, 1],
            marker="o",
            s=55,
            facecolor="white",
            edgecolor=plot_colors[cohort],
            linewidth=1.2,
            zorder=9,
            label=f"{labels[cohort]} end",
        )

    ax.set_title(model_name, fontsize=9, fontweight="bold")
    ax.set_xlabel("UMAP-1", fontsize=8, fontweight="bold")
    ax.set_ylabel("UMAP-2", fontsize=8, fontweight="bold")
    ax.tick_params(labelsize=7, width=0.6, length=2.5)
    ax.grid(alpha=0.18, linewidth=0.5)
    set_umap_limits(ax, all_coords)
    if mean_line is not None:
        cbar = fig.colorbar(mean_line, ax=ax, fraction=0.046, pad=0.03)
        cbar.set_label(f"Hour in {hours}-h window", fontsize=7, fontweight="bold")
        cbar.ax.tick_params(labelsize=6)
    handles, legend_labels = ax.get_legend_handles_labels()
    if handles:
        ax.legend(handles[:4], legend_labels[:4], loc="upper left", fontsize=6, framealpha=0.9)
    fig.tight_layout()
    traj_png = model_dir / f"clinjepa_trajectory_{model_name}.png"
    traj_pdf = model_dir / f"clinjepa_trajectory_{model_name}.pdf"
    fig.savefig(traj_png, dpi=300, bbox_inches="tight", facecolor="white")
    fig.savefig(traj_pdf, bbox_inches="tight", facecolor="white")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(4.0, 3.4))
    ax.set_facecolor("#d0c7d2")
    for cohort, mask in [("deteriorating", det_mask), ("stable", stable_mask)]:
        color = plot_colors[cohort]
        starts = start_coords[mask]
        ends = end_coords[mask]
        kde_contour(ax, starts, color=color, linestyle=":", linewidth=0.9)
        kde_contour(ax, ends, color=color, linestyle="-", linewidth=1.0)
        start_mean = starts.mean(axis=0)
        end_mean = ends.mean(axis=0)
        ax.annotate(
            "",
            xy=end_mean,
            xytext=start_mean,
            arrowprops={"arrowstyle": "->", "color": color, "lw": 1.5, "shrinkA": 0, "shrinkB": 0},
            zorder=8,
        )
        ax.scatter(
            start_mean[0],
            start_mean[1],
            marker="*",
            s=85,
            color=color,
            edgecolor="white",
            linewidth=0.7,
            zorder=9,
            label=f"{labels[cohort]} admission",
        )
        ax.scatter(
            end_mean[0],
            end_mean[1],
            marker="o",
            s=50,
            facecolor="white",
            edgecolor=color,
            linewidth=1.2,
            zorder=9,
            label=f"{labels[cohort]} end",
        )

    ax.set_title(model_name, fontsize=9, fontweight="bold")
    ax.set_xlabel("UMAP-1", fontsize=8, fontweight="bold")
    ax.set_ylabel("UMAP-2", fontsize=8, fontweight="bold")
    ax.tick_params(labelsize=7, width=0.6, length=2.5)
    ax.grid(alpha=0.16, linewidth=0.5)
    set_umap_limits(ax, all_coords)
    handles, legend_labels = ax.get_legend_handles_labels()
    if handles:
        ax.legend(handles[:4], legend_labels[:4], loc="upper left", fontsize=6, framealpha=0.9)
    fig.tight_layout()
    density_png = model_dir / f"clinjepa_density_{model_name}.png"
    density_pdf = model_dir / f"clinjepa_density_{model_name}.pdf"
    fig.savefig(density_png, dpi=300, bbox_inches="tight", facecolor="white")
    fig.savefig(density_pdf, bbox_inches="tight", facecolor="white")
    plt.close(fig)

    return {
        "status": "written",
        "trajectory_png": str(traj_png),
        "trajectory_pdf": str(traj_pdf),
        "density_png": str(density_png),
        "density_pdf": str(density_pdf),
        "umap_fit_points": int(fit_points.shape[0]),
        "sample_trajectories": int(n_sel),
    }


def plot_umap_if_available(
    *,
    model_dir: Path,
    model_name: str,
    z: np.ndarray,
    rows: list[dict[str, Any]],
    cohort_manifest_by_stay: dict[int, dict[str, Any]],
    seed: int,
) -> dict[str, Any]:
    try:
        import umap  # type: ignore
        ensure_matplotlib_cache()
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as exc:
        return {"status": "skipped", "reason": f"umap_or_matplotlib_unavailable: {exc}"}

    selected_idx = [
        idx
        for idx, row in enumerate(rows)
        if bool(cohort_manifest_by_stay[int(row["stay_id"])].get("plot_sample"))
    ]
    if not selected_idx:
        return {"status": "skipped", "reason": "no plot_sample rows"}
    z_sel = z[selected_idx]
    rows_sel = [rows[idx] for idx in selected_idx]
    n, hours, dim = z_sel.shape
    flat = z_sel.reshape(n * hours, dim)
    reducer = umap.UMAP(n_components=2, random_state=seed, min_dist=0.1, n_neighbors=20)
    coords = reducer.fit_transform(flat).reshape(n, hours, 2)

    colors = {"stable": "#1f77b4", "deteriorating": "#d62728"}
    fig, ax = plt.subplots(figsize=(7, 6))
    for idx, row in enumerate(rows_sel):
        cohort = cohort_manifest_by_stay[int(row["stay_id"])]["cohort"]
        ax.plot(coords[idx, :, 0], coords[idx, :, 1], color=colors[cohort], alpha=0.25, linewidth=0.8)
        ax.scatter(coords[idx, 0, 0], coords[idx, 0, 1], color=colors[cohort], s=10, alpha=0.5)
        ax.scatter(coords[idx, -1, 0], coords[idx, -1, 1], color=colors[cohort], marker="x", s=16, alpha=0.6)
    for cohort in ["stable", "deteriorating"]:
        cohort_idx = [i for i, row in enumerate(rows_sel) if cohort_manifest_by_stay[int(row["stay_id"])]["cohort"] == cohort]
        if cohort_idx:
            mean_curve = coords[cohort_idx].mean(axis=0)
            ax.plot(mean_curve[:, 0], mean_curve[:, 1], color=colors[cohort], linewidth=3, label=f"{cohort} mean")
    ax.set_title(f"{model_name}: UMAP observed latent trajectories")
    ax.legend()
    ax.set_xticks([])
    ax.set_yticks([])
    fig.tight_layout()
    traj_path = model_dir / f"umap_trajectories_{model_name}.png"
    fig.savefig(traj_path, dpi=180)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 6))
    for cohort in ["stable", "deteriorating"]:
        cohort_idx = [i for i, row in enumerate(rows_sel) if cohort_manifest_by_stay[int(row["stay_id"])]["cohort"] == cohort]
        if not cohort_idx:
            continue
        start = coords[cohort_idx, 0]
        end = coords[cohort_idx, -1]
        ax.scatter(start[:, 0], start[:, 1], color=colors[cohort], marker="o", s=18, alpha=0.45, label=f"{cohort} h1")
        ax.scatter(end[:, 0], end[:, 1], color=colors[cohort], marker="x", s=24, alpha=0.65, label=f"{cohort} h72")
    ax.set_title(f"{model_name}: UMAP start/end states")
    ax.legend(fontsize=8)
    ax.set_xticks([])
    ax.set_yticks([])
    fig.tight_layout()
    start_end_path = model_dir / f"umap_start_end_{model_name}.png"
    fig.savefig(start_end_path, dpi=180)
    plt.close(fig)
    return {"status": "written", "trajectories": str(traj_path), "start_end": str(start_end_path)}


def plot_distance_from_admission_curve(
    model_dir: Path,
    model_name: str,
    z: np.ndarray,
    rows: list[dict[str, Any]],
    cohort_by_stay: dict[int, str],
    hours: int,
) -> str | None:
    """Mean L2 distance from the admission latent vs ICU hour, per cohort.

    This is the honest, projection-free visualization of the exact quantity that
    ``disp_cohens_d_det_minus_stable`` summarizes: how far each cohort drifts from
    its hour-1 latent over time.  Unlike UMAP it introduces no distortion and is
    directly comparable across models (within a model, between cohorts).
    """
    try:
        ensure_matplotlib_cache()
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as exc:
        LOG.warning("matplotlib unavailable; skipping distance curve: %s", exc)
        return None

    cohorts = np.array([cohort_by_stay[int(row["stay_id"])] for row in rows])
    # distance from the hour-1 latent for every hour: [N, hours]
    dist = np.linalg.norm(z - z[:, 0:1, :], axis=2)
    hours_axis = np.arange(1, hours + 1)
    colors = {"stable": "#1f77b4", "deteriorating": "#d62728"}
    labels = {"stable": "SOFA stable", "deteriorating": "SOFA rising"}

    curve_rows: list[dict[str, Any]] = []
    fig, ax = plt.subplots(figsize=(7, 4))
    for cohort in ["stable", "deteriorating"]:
        mask = cohorts == cohort
        n = int(mask.sum())
        if n == 0:
            continue
        d = dist[mask]
        mean = d.mean(axis=0)
        if n > 1:
            sem = d.std(axis=0, ddof=1) / math.sqrt(n)
        else:
            sem = np.zeros(hours, dtype=np.float64)
        lo = mean - 1.96 * sem
        hi = mean + 1.96 * sem
        ax.plot(hours_axis, mean, color=colors[cohort], linewidth=2.2, label=f"{labels[cohort]} (n={n})")
        ax.fill_between(hours_axis, lo, hi, color=colors[cohort], alpha=0.2, linewidth=0)
        for h in range(hours):
            curve_rows.append(
                {
                    "model_name": model_name,
                    "cohort": cohort,
                    "hour": h + 1,
                    "n": n,
                    "mean_distance_from_admission": float(mean[h]),
                    "sem": float(sem[h]),
                    "ci95_lo": float(lo[h]),
                    "ci95_hi": float(hi[h]),
                }
            )
    ax.set_xlabel("ICU hour")
    ax.set_ylabel("Mean L2 distance from admission latent")
    ax.set_title(f"{model_name}: latent drift from admission")
    ax.grid(alpha=0.25)
    ax.legend()
    fig.tight_layout()
    path = model_dir / f"distance_from_admission_{model_name}.png"
    fig.savefig(path, dpi=180)
    plt.close(fig)
    write_csv(model_dir / f"distance_from_admission_{model_name}.csv", curve_rows)
    return str(path)


def _fit_pca_2d(points: np.ndarray) -> tuple[np.ndarray, np.ndarray, tuple[float, float]]:
    """Return (mean, components[2,D], explained_variance_ratio[2]) via SVD."""
    mean = points.mean(axis=0)
    centered = points - mean
    # economy SVD; right singular vectors are the principal axes
    _u, s, vt = np.linalg.svd(centered, full_matrices=False)
    comps = vt[:2]
    total = float(np.sum(s**2)) or 1.0
    ratio = (float(s[0] ** 2 / total), float(s[1] ** 2 / total) if s.size > 1 else 0.0)
    return mean, comps, ratio


def plot_shared_displacement(
    *,
    output_dir: Path,
    per_patient_all: list[dict[str, Any]],
    model_order: list[str],
) -> str | None:
    """Combined net-displacement boxplot across models on one shared y-axis.

    Per-model boxplots auto-scale to different y-ranges, which visually hides the
    real difference in the stable-vs-deteriorating gap.  This plots every model on
    a single shared axis so the effect size (Cohen's d) is directly comparable.
    """
    if not per_patient_all:
        return None
    try:
        ensure_matplotlib_cache()
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from matplotlib.patches import Patch
    except Exception as exc:
        LOG.warning("matplotlib unavailable; skipping shared displacement plot: %s", exc)
        return None

    plot_colors = {"stable": "#1f77b4", "deteriorating": "#d62728"}
    models = [m for m in model_order if any(row["model_name"] == m for row in per_patient_all)]
    if not models:
        return None

    fig, ax = plt.subplots(figsize=(1.9 * len(models) + 2.0, 4.5))
    positions: list[float] = []
    box_data: list[list[float]] = []
    box_colors: list[str] = []
    tick_positions: list[float] = []
    tick_labels: list[str] = []
    width = 0.34
    for m_idx, model in enumerate(models):
        base = m_idx * 1.2
        for offset, cohort in ((-0.18, "stable"), (0.18, "deteriorating")):
            values = [
                float(row["net_displacement_l2"])
                for row in per_patient_all
                if row["model_name"] == model and row["cohort"] == cohort
            ]
            positions.append(base + offset)
            box_data.append(values)
            box_colors.append(plot_colors[cohort])
        tick_positions.append(base)
        tick_labels.append(model)

    bp = ax.boxplot(
        box_data,
        positions=positions,
        widths=width,
        showfliers=False,
        patch_artist=True,
        medianprops={"color": "black", "linewidth": 1.4},
    )
    for patch, color in zip(bp["boxes"], box_colors, strict=True):
        patch.set_facecolor(color)
        patch.set_alpha(0.55)
        patch.set_edgecolor(color)
    for pos, values, color in zip(positions, box_data, box_colors, strict=True):
        if not values:
            continue
        jitter = (np.random.default_rng(0).random(len(values)) - 0.5) * width * 0.6
        ax.scatter(np.full(len(values), pos) + jitter, values, s=6, color=color, alpha=0.25, zorder=3)

    ax.set_xticks(tick_positions)
    ax.set_xticklabels(tick_labels, fontsize=8)
    ax.set_ylabel("L2 net displacement (hour 1 -> 72)")
    ax.set_title("Observed latent displacement by cohort (shared axis)")
    ax.grid(alpha=0.2, axis="y")
    legend_handles = [
        Patch(facecolor=plot_colors["stable"], alpha=0.55, label="SOFA stable"),
        Patch(facecolor=plot_colors["deteriorating"], alpha=0.55, label="SOFA rising"),
    ]
    ax.legend(handles=legend_handles, loc="best", fontsize=8)
    fig.tight_layout()
    path = output_dir / "shared_displacement_distribution.png"
    fig.savefig(path, dpi=200, bbox_inches="tight", facecolor="white")
    fig.savefig(output_dir / "shared_displacement_distribution.pdf", bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return str(path)


def plot_shared_pca(
    *,
    output_dir: Path,
    model_latents: list[dict[str, Any]],
    cohort_manifest_by_stay: dict[int, dict[str, Any]],
    hours: int,
) -> dict[str, Any]:
    """Side-by-side linear PCA trajectory panels, one per model.

    PCA is fit per model (each encoder lives in its own 512-D coordinate system,
    so a single PCA across models would be dominated by model identity, not
    cohort/time).  Within each panel PCA is linear and distance-respecting, and
    every model uses the same deterministic method, so the panels are honestly
    comparable -- unlike two independently-fit stochastic UMAPs.
    """
    if not model_latents:
        return {"status": "skipped", "reason": "no model latents"}
    try:
        ensure_matplotlib_cache()
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from matplotlib import cm, colors as mcolors
    except Exception as exc:
        return {"status": "skipped", "reason": f"matplotlib_unavailable: {exc}"}

    plot_colors = {"stable": "#1f77b4", "deteriorating": "#d62728"}
    labels = {"stable": "SOFA stable", "deteriorating": "SOFA rising"}
    cmap = cm.get_cmap("viridis")
    norm = mcolors.Normalize(vmin=0, vmax=max(hours - 1, 1))

    n_models = len(model_latents)
    fig, axes = plt.subplots(1, n_models, figsize=(4.4 * n_models, 3.8), squeeze=False)
    mean_line = None
    for col, entry in enumerate(model_latents):
        ax = axes[0][col]
        name = entry["name"]
        z = entry["z"]
        rows = entry["rows"]
        cohort_for_row = [cohort_manifest_by_stay[int(row["stay_id"])]["cohort"] for row in rows]
        sel_idx = [
            idx
            for idx, row in enumerate(rows)
            if bool(cohort_manifest_by_stay[int(row["stay_id"])].get("plot_sample"))
        ]
        starts = z[:, 0]
        ends = z[:, -1]
        if sel_idx:
            traj = z[sel_idx].reshape(len(sel_idx) * hours, z.shape[-1])
        else:
            traj = np.empty((0, z.shape[-1]), dtype=z.dtype)
        fit_points = np.concatenate([traj, starts, ends], axis=0)
        mean, comps, ratio = _fit_pca_2d(fit_points)

        def project(points: np.ndarray) -> np.ndarray:
            return (points - mean) @ comps.T

        sample_cohort = [cohort_for_row[idx] for idx in sel_idx]
        if sel_idx:
            traj_coords = project(traj).reshape(len(sel_idx), hours, 2)
            for i, cohort in enumerate(sample_cohort):
                ax.plot(
                    traj_coords[i, :, 0],
                    traj_coords[i, :, 1],
                    color=plot_colors[cohort],
                    alpha=0.18,
                    linewidth=0.5,
                    zorder=1,
                )
            for cohort in ["deteriorating", "stable"]:
                idxs = [i for i, value in enumerate(sample_cohort) if value == cohort]
                if not idxs:
                    continue
                mean_curve = traj_coords[idxs].mean(axis=0)
                ax.plot(mean_curve[:, 0], mean_curve[:, 1], color="black", linewidth=3.1, alpha=0.55, zorder=5)
                mean_line = add_time_colored_mean_path(ax, mean_curve, cmap=cmap, norm=norm)
                ax.scatter(
                    mean_curve[0, 0], mean_curve[0, 1], marker="*", s=95,
                    color=plot_colors[cohort], edgecolor="black", linewidth=0.7, zorder=9,
                    label=f"{labels[cohort]} start",
                )
                ax.scatter(
                    mean_curve[-1, 0], mean_curve[-1, 1], marker="o", s=55,
                    facecolor="white", edgecolor=plot_colors[cohort], linewidth=1.2, zorder=9,
                    label=f"{labels[cohort]} end",
                )

        ax.set_title(name, fontsize=9, fontweight="bold")
        ax.set_xlabel(f"PC1 ({ratio[0] * 100:.1f}% var)", fontsize=8, fontweight="bold")
        ax.set_ylabel(f"PC2 ({ratio[1] * 100:.1f}% var)", fontsize=8, fontweight="bold")
        ax.tick_params(labelsize=7)
        ax.grid(alpha=0.18, linewidth=0.5)
        handles, legend_labels = ax.get_legend_handles_labels()
        if handles:
            ax.legend(handles[:4], legend_labels[:4], loc="best", fontsize=6, framealpha=0.9)

    if mean_line is not None:
        cbar = fig.colorbar(mean_line, ax=axes[0].tolist(), fraction=0.03, pad=0.02)
        cbar.set_label(f"Hour in {hours}-h window", fontsize=7, fontweight="bold")
        cbar.ax.tick_params(labelsize=6)
    png = output_dir / "shared_pca_trajectories.png"
    pdf = output_dir / "shared_pca_trajectories.pdf"
    fig.savefig(png, dpi=300, bbox_inches="tight", facecolor="white")
    fig.savefig(pdf, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return {"status": "written", "trajectories_png": str(png), "trajectories_pdf": str(pdf)}


def run_model(
    *,
    spec: ModelSpec,
    args: argparse.Namespace,
    cohort_rows: list[dict[str, Any]],
    cohort_by_stay: dict[int, str],
    cohort_manifest_by_stay: dict[int, dict[str, Any]],
) -> tuple[
    dict[str, Any] | None,
    list[dict[str, Any]],
    list[dict[str, Any]],
    dict[str, Any],
    np.ndarray | None,
    list[dict[str, Any]],
]:
    if not spec.config.exists():
        reason = f"missing config: {spec.config}"
        LOG.warning("skip %s: %s", spec.name, reason)
        return None, [], [], {"model_name": spec.name, "status": "skipped", "reason": reason}, None, []
    if not spec.checkpoint.exists():
        reason = f"missing checkpoint: {spec.checkpoint}"
        LOG.warning("skip %s: %s", spec.name, reason)
        return None, [], [], {"model_name": spec.name, "status": "skipped", "reason": reason}, None, []
    cfg = read_yaml(spec.config)
    family = infer_family(spec, cfg)
    processed_root = spec.processed_root or args.processed_root
    device = torch.device(args.device)
    batch_size = spec.batch_size or (args.batch_size_structured if family == "structured" else args.batch_size_text)
    LOG.info("running model=%s family=%s batch_size=%d", spec.name, family, batch_size)

    if family == "structured":
        z, rows, extra = extract_structured_latents(
            spec=spec,
            cfg=cfg,
            processed_root=processed_root,
            cohort_rows=cohort_rows,
            hours=args.hours,
            split=args.split,
            device=device,
            batch_size=batch_size,
            num_workers=args.num_workers,
        )
    else:
        z, rows, extra = extract_text_latents(
            spec=spec,
            cfg=cfg,
            processed_root=processed_root,
            cohort_rows=cohort_rows,
            hours=args.hours,
            split=args.split,
            device=device,
            batch_size=batch_size,
            num_workers=args.num_workers,
            preload_token_buckets=args.preload_token_buckets,
        )

    present_stays = {int(row["stay_id"]) for row in rows}
    missing_stays = sorted({int(row["stay_id"]) for row in cohort_rows} - present_stays)
    model_dir = args.output_dir / spec.name
    model_dir.mkdir(parents=True, exist_ok=True)
    metrics, per_patient, sep_rows = compute_metrics(
        model_name=spec.name,
        z=z,
        rows=rows,
        cohort_by_stay=cohort_by_stay,
        hours=args.hours,
        seed=args.seed,
    )
    metrics.update(
        {
            "family": family,
            "checkpoint": str(spec.checkpoint),
            "config": str(spec.config),
            "checkpoint_step": extra.get("checkpoint_step"),
            "missing_selected_stays": len(missing_stays),
        }
    )

    plot_paths: dict[str, Any] = {}
    if not args.skip_plots:
        displacement_path = plot_displacement(model_dir, spec.name, per_patient)
        if displacement_path:
            plot_paths["displacement_distribution"] = displacement_path
        plot_paths.update(plot_separation_curves(model_dir, spec.name, sep_rows))
        distance_curve_path = plot_distance_from_admission_curve(
            model_dir, spec.name, z, rows, cohort_by_stay, args.hours
        )
        if distance_curve_path:
            plot_paths["distance_from_admission"] = distance_curve_path
    if not args.skip_umap:
        plot_paths["umap"] = plot_umap_if_available(
            model_dir=model_dir,
            model_name=spec.name,
            z=z,
            rows=rows,
            cohort_manifest_by_stay=cohort_manifest_by_stay,
            seed=args.seed,
        )
        if args.clinjepa_style_plots:
            plot_paths["clinjepa_style_umap"] = plot_clinjepa_style_umap_if_available(
                model_dir=model_dir,
                model_name=spec.name,
                z=z,
                rows=rows,
                cohort_manifest_by_stay=cohort_manifest_by_stay,
                seed=args.seed,
            )
    if args.save_latents:
        latent_path = model_dir / f"observed_latents_{spec.name}.npz"
        np.savez(latent_path, z=z, stay_id=np.array([int(row["stay_id"]) for row in rows], dtype=np.int64))
        plot_paths["latents_npz"] = str(latent_path)

    model_summary = {
        "model_name": spec.name,
        "status": "completed",
        "family": family,
        "config": str(spec.config),
        "checkpoint": str(spec.checkpoint),
        "processed_root": str(processed_root),
        "latent_shape": list(z.shape),
        "extraction": extra.get("extraction"),
        "checkpoint_step": extra.get("checkpoint_step"),
        "missing_selected_stays": missing_stays[:20],
        "missing_selected_stays_count": len(missing_stays),
        "plots": plot_paths,
    }
    write_csv(model_dir / f"latent_geometry_per_patient_displacement_{spec.name}.csv", per_patient)
    write_csv(model_dir / f"latent_geometry_separation_by_hour_{spec.name}.csv", sep_rows)
    (model_dir / f"latent_geometry_summary_{spec.name}.json").write_text(
        json.dumps(clean_json(model_summary), indent=2, sort_keys=True, default=json_default) + "\n",
        encoding="utf-8",
    )
    return metrics, per_patient, sep_rows, model_summary, z, rows


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--processed-root", type=Path, default=Path("output/mimiciv_2_2_clinjepa_w_units"))
    parser.add_argument("--output-dir", type=Path, default=Path("experiments/latent_geometry/results/block_b"))
    parser.add_argument("--models-config", type=Path, default=Path("configs/latent_geometry_models.yaml"))
    parser.add_argument("--models", nargs="*", default=None, help="Optional subset of model names from --models-config.")
    parser.add_argument("--split", choices=["train", "val", "test"], default="test")
    parser.add_argument("--hours", type=int, default=72)
    parser.add_argument("--start-window-hours", type=int, default=12)
    parser.add_argument("--end-window-hours", type=int, default=12)
    parser.add_argument("--min-sofa-hours", type=int, default=3)
    parser.add_argument("--deterioration-delta-sofa", type=float, default=3.0)
    parser.add_argument(
        "--stable-definition",
        choices=["delta", "clinjepa_std"],
        default="delta",
        help=(
            "Stable cohort definition. 'delta' uses |SOFA_end - SOFA_start| <= "
            "--stable-delta-sofa. 'clinjepa_std' uses std(SOFA_0:hours-1) <= "
            "--stable-sofa-std, matching the Clin-JEPA-style stable legend."
        ),
    )
    parser.add_argument("--stable-delta-sofa", type=float, default=1.0)
    parser.add_argument("--stable-sofa-std", type=float, default=1.0)
    parser.add_argument("--exclude-stable-death-within-window", action="store_true", default=True)
    parser.add_argument("--allow-stable-death-within-window", dest="exclude_stable_death_within_window", action="store_false")
    parser.add_argument("--sample-per-cohort", type=int, default=50)
    parser.add_argument("--max-stays-per-cohort", type=int, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--batch-size-structured", type=int, default=64)
    parser.add_argument("--batch-size-text", type=int, default=2)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--preload-token-buckets", action="store_true")
    parser.add_argument("--skip-plots", action="store_true")
    parser.add_argument("--skip-umap", action="store_true")
    parser.add_argument(
        "--clinjepa-style-plots",
        action="store_true",
        help="Write Clin-JEPA-style UMAP trajectory and density-contour panels.",
    )
    parser.add_argument("--save-latents", action="store_true")
    return parser.parse_args()


def main() -> int:
    configure_logging()
    args = parse_args()
    if args.hours < 2:
        raise ValueError("--hours must be at least 2")
    args.output_dir.mkdir(parents=True, exist_ok=True)

    cohort_rows, cohort_summary = select_cohorts(args)
    if not cohort_rows:
        raise RuntimeError("cohort selection produced no rows")
    cohort_manifest_path = args.output_dir / "cohort_manifest.csv"
    write_csv(cohort_manifest_path, cohort_rows)
    cohort_by_stay = {int(row["stay_id"]): str(row["cohort"]) for row in cohort_rows}
    cohort_manifest_by_stay = {int(row["stay_id"]): row for row in cohort_rows}
    LOG.info(
        "cohort selected stable=%d deteriorating=%d -> %s",
        cohort_summary["selected_stable"],
        cohort_summary["selected_deteriorating"],
        cohort_manifest_path,
    )

    only = set(args.models) if args.models else None
    specs = load_models_config(args.models_config, only)
    if not specs:
        raise RuntimeError(f"no model specs found in {args.models_config}")

    metrics_rows: list[dict[str, Any]] = []
    per_patient_all: list[dict[str, Any]] = []
    sep_all: list[dict[str, Any]] = []
    model_summaries: list[dict[str, Any]] = []
    model_latents: list[dict[str, Any]] = []
    for spec in specs:
        metrics, per_patient, sep_rows, model_summary, z, rows = run_model(
            spec=spec,
            args=args,
            cohort_rows=cohort_rows,
            cohort_by_stay=cohort_by_stay,
            cohort_manifest_by_stay=cohort_manifest_by_stay,
        )
        model_summaries.append(model_summary)
        if metrics is not None:
            metrics_rows.append(metrics)
            per_patient_all.extend(per_patient)
            sep_all.extend(sep_rows)
            if z is not None:
                model_latents.append({"name": spec.name, "z": z, "rows": rows})

    if not args.skip_plots and model_latents:
        shared_pca = plot_shared_pca(
            output_dir=args.output_dir,
            model_latents=model_latents,
            cohort_manifest_by_stay=cohort_manifest_by_stay,
            hours=args.hours,
        )
        LOG.info("shared PCA panel: %s", shared_pca.get("status"))
        shared_disp = plot_shared_displacement(
            output_dir=args.output_dir,
            per_patient_all=per_patient_all,
            model_order=[spec.name for spec in specs],
        )
        LOG.info("shared displacement boxplot: %s", shared_disp)

    metrics_path = args.output_dir / "latent_geometry_metrics.csv"
    per_patient_path = args.output_dir / "latent_geometry_per_patient_displacement.csv"
    sep_path = args.output_dir / "latent_geometry_separation_by_hour.csv"
    write_csv(metrics_path, metrics_rows)
    write_csv(per_patient_path, per_patient_all)
    write_csv(sep_path, sep_all)

    summary = {
        "block": "B_latent_geometry_diagnosis",
        "purpose": "observed encoder trajectory geometry, not autoregressive rollout quality",
        "args": vars(args),
        "cohort_summary": cohort_summary,
        "models": model_summaries,
        "outputs": {
            "cohort_manifest": str(cohort_manifest_path),
            "latent_geometry_metrics": str(metrics_path),
            "latent_geometry_per_patient_displacement": str(per_patient_path),
            "latent_geometry_separation_by_hour": str(sep_path),
        },
        "notes": [
            "Quantitative metrics are computed in the original latent space.",
            "Internal hours are zero-based; CSV hour values are reported as 1..hours.",
            "UMAP plots are qualitative only and are skipped when umap-learn is unavailable.",
        ],
    }
    summary_path = args.output_dir / "latent_geometry_summary.json"
    summary_path.write_text(
        json.dumps(clean_json(summary), indent=2, sort_keys=True, default=json_default) + "\n",
        encoding="utf-8",
    )
    LOG.info("wrote metrics=%s", metrics_path)
    LOG.info("wrote summary=%s", summary_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
