"""Build compact stay-hour sequence lookup files."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

LOG = logging.getLogger("ehrwm.data.stay_hour_index")


def default_paths(processed_root: Path) -> tuple[Path, Path]:
    processed_root = processed_root.expanduser().resolve()
    text_dir = processed_root / "text"
    return text_dir / "stay_hour_text.parquet", text_dir / "stay_hour_sequences.parquet"


SEQUENCE_SCHEMA = pa.schema(
    [
        pa.field("stay_id", pa.int64()),
        pa.field("absolute_hours", pa.list_(pa.int32())),
        pa.field("state_events", pa.list_(pa.string())),
        pa.field("action_events", pa.list_(pa.string())),
        pa.field("num_hours", pa.int32()),
    ]
)


def make_sequence_table(rows: list[dict[str, object]]) -> pa.Table:
    return pa.Table.from_pylist(rows, schema=SEQUENCE_SCHEMA)


def build_index(
    source_path: Path,
    output_path: Path,
    *,
    overwrite: bool,
    batch_size: int,
    write_batch_stays: int,
) -> Path:
    source_path = source_path.expanduser().resolve()
    output_path = output_path.expanduser().resolve()
    if not source_path.exists():
        raise FileNotFoundError(f"Missing stay-hour text parquet: {source_path}")
    if output_path.exists() and not overwrite:
        raise FileExistsError(f"{output_path} already exists. Use --overwrite to rebuild.")
    if overwrite and output_path.exists():
        output_path.unlink()
    output_path.parent.mkdir(parents=True, exist_ok=True)

    LOG.info("building stay-hour sequences %s -> %s", source_path, output_path)
    parquet_file = pq.ParquetFile(source_path)
    writer = pq.ParquetWriter(output_path, schema=SEQUENCE_SCHEMA, compression="zstd")
    current_stay_id: int | None = None
    current_hours: list[int] = []
    current_state_events: list[str] = []
    current_action_events: list[str] = []
    pending_rows: list[dict[str, object]] = []
    input_rows = 0
    output_rows = 0

    def flush_current() -> None:
        nonlocal current_stay_id, current_hours, current_state_events, current_action_events
        if current_stay_id is None:
            return
        pending_rows.append(
            {
                "stay_id": current_stay_id,
                "absolute_hours": current_hours,
                "state_events": current_state_events,
                "action_events": current_action_events,
                "num_hours": len(current_hours),
            }
        )
        current_stay_id = None
        current_hours = []
        current_state_events = []
        current_action_events = []

    try:
        for batch_index, batch in enumerate(
            parquet_file.iter_batches(
                batch_size=batch_size,
                columns=["stay_id", "absolute_hour", "state_events", "action_events"],
            ),
            1,
        ):
            data = pa.Table.from_batches([batch]).to_pydict()
            for stay_id_raw, hour_raw, state_raw, action_raw in zip(
                data["stay_id"],
                data["absolute_hour"],
                data["state_events"],
                data["action_events"],
            ):
                stay_id = int(stay_id_raw)
                if current_stay_id is None:
                    current_stay_id = stay_id
                elif stay_id != current_stay_id:
                    flush_current()
                current_hours.append(int(hour_raw))
                current_state_events.append(state_raw or "")
                current_action_events.append(action_raw or "")
                input_rows += 1

            if len(pending_rows) >= write_batch_stays:
                writer.write_table(make_sequence_table(pending_rows))
                output_rows += len(pending_rows)
                pending_rows = []

            if batch_index == 1 or batch_index % 20 == 0:
                LOG.info("processed input_rows=%d output_stays=%d", input_rows, output_rows)

        flush_current()
        if pending_rows:
            writer.write_table(make_sequence_table(pending_rows))
            output_rows += len(pending_rows)
    finally:
        writer.close()

    manifest = {
        "source_path": str(source_path),
        "output_path": str(output_path),
        "input_rows": input_rows,
        "output_stays": output_rows,
        "columns": [field.name for field in SEQUENCE_SCHEMA],
    }
    (output_path.parent / "stay_hour_sequences_manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n"
    )
    LOG.info("done input_rows=%d output_stays=%d", input_rows, output_rows)
    return output_path


def configure_logging() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(name)-28s %(levelname)-8s %(message)s",
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="phase", required=True)
    build = subparsers.add_parser("build")
    build.add_argument("--processed-root", type=Path, default=Path("output/mimiciv_2_2_clinjepa"))
    build.add_argument("--source-path", type=Path, default=None)
    build.add_argument("--output-path", type=Path, default=None)
    build.add_argument("--batch-size", type=int, default=262_144)
    build.add_argument("--write-batch-stays", type=int, default=4096)
    build.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def main() -> int:
    configure_logging()
    args = parse_args()
    default_source, default_output = default_paths(args.processed_root)
    source_path = args.source_path or default_source
    output_path = args.output_path or default_output
    build_index(
        source_path,
        output_path,
        overwrite=args.overwrite,
        batch_size=args.batch_size,
        write_batch_stays=args.write_batch_stays,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
