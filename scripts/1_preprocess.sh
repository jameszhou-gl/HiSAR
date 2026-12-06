#!/usr/bin/env bash
# Step 1. MIMIC-IV v2.2 -> hourly ICU trajectories.
#   - text layer (Clin-JEPA*): per-hour state/action text + Qwen3-0.6B token cache
#   - structured layer (HiSAR, STraTS, Flat-struct): per-variable values + metadata
#   - stay-level downstream labels (Table 3)
set -euo pipefail
cd "$(dirname "$0")/.."

MIMIC_ROOT="${MIMIC_ROOT:-dataset/mimiciv/2.2}"
MIMIC_CODE_ROOT="${MIMIC_CODE_ROOT:-external/mimic-code}"
PROCESSED_ROOT="${PROCESSED_ROOT:-output/mimiciv_2_2_clinjepa_w_units}"
DUCKDB_MEMORY="${DUCKDB_MEMORY:-64GB}"
DUCKDB_THREADS="${DUCKDB_THREADS:-8}"
MAX_TEMP_SIZE="${MAX_TEMP_SIZE:-120GiB}"

MIMIC_ARGS=(--mimic-root "${MIMIC_ROOT}" --mimic-code-root "${MIMIC_CODE_ROOT}" --output-root "${PROCESSED_ROOT}")
DUCKDB_ARGS=(--duckdb-memory "${DUCKDB_MEMORY}" --duckdb-threads "${DUCKDB_THREADS}")

python mimic-code-py/clinjepa_mimiciv.py validate-inputs "${MIMIC_ARGS[@]}"
python mimic-code-py/clinjepa_mimiciv.py raw "${MIMIC_ARGS[@]}" "${DUCKDB_ARGS[@]}"
python mimic-code-py/clinjepa_mimiciv.py derived "${MIMIC_ARGS[@]}" "${DUCKDB_ARGS[@]}"
python mimic-code-py/clinjepa_mimiciv.py final "${MIMIC_ARGS[@]}" "${DUCKDB_ARGS[@]}" --include-units
python mimic-code-py/clinjepa_mimiciv.py validate-outputs "${MIMIC_ARGS[@]}"

# Text layer and token cache (Clin-JEPA*).
python -m ehrwm.data.trajectory_text --processed-root "${PROCESSED_ROOT}" \
  "${DUCKDB_ARGS[@]}" --max-temp-size "${MAX_TEMP_SIZE}"
python -m ehrwm.data.stay_hour_index build --processed-root "${PROCESSED_ROOT}" --overwrite
python -m ehrwm.data.tokenize_text cache --processed-root "${PROCESSED_ROOT}" \
  --model-name Qwen/Qwen3-0.6B --max-length 1024 --rows-per-shard 200000
python -m ehrwm.data.token_buckets build --processed-root "${PROCESSED_ROOT}" \
  --max-length 1024 --num-buckets 256 --bucket-group-size 256 --overwrite

# Structured layer (HiSAR, STraTS, Flat-struct).
python -m ehrwm.data.audit_feature_stats --processed-root "${PROCESSED_ROOT}"
python -m ehrwm.data.structured_layer --processed-root "${PROCESSED_ROOT}" "${DUCKDB_ARGS[@]}"

# Stay-level labels for the downstream tasks.
python -m ehrwm.downstream.build_stay_level_labels --processed-root "${PROCESSED_ROOT}"
