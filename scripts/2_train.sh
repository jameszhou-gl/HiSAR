#!/usr/bin/env bash
# Step 2. Train one world model.
#   bash scripts/2_train.sh hisar          # also: strats, flat_struct, clinjepa_star
# The checkpoint with the lowest validation loss is saved to output/runs/<model>_seed<SEED>/best.pt.
set -euo pipefail
cd "$(dirname "$0")/.."

MODEL="${1:?usage: bash scripts/2_train.sh MODEL (hisar, strats, flat_struct or clinjepa_star)}"
SEED="${SEED:-17}"
RUN_DIR="output/runs/${MODEL}_seed${SEED}"

case "${MODEL}" in
  hisar|strats|flat_struct)
    python -m ehrwm.training.train_structured_lewm \
      --config "configs/${MODEL}.yaml" \
      --output-dir "${RUN_DIR}" \
      --seed "${SEED}" \
      --num-workers "${NUM_WORKERS:-6}"
    ;;
  clinjepa_star)
    # The learning-rate schedule spans 10 epochs; training ends at step 3,302.
    python -m ehrwm.training.train_lewm \
      --config configs/clinjepa_star.yaml \
      --output-dir "${RUN_DIR}" \
      --seed "${SEED}" \
      --epochs 10 \
      --stop-step 3302 \
      --val-max-batches 32 \
      --preload-token-buckets
    ;;
  *)
    echo "unknown model: ${MODEL}" >&2
    exit 2
    ;;
esac
