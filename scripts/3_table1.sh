#!/usr/bin/env bash
# Step 3. Table 1: transition forecasting in observation space.
# A readout MLP is fit on encoded training-split states, then decodes latents
# predicted autoregressively over a 24-hour horizon on the test split.
#   bash scripts/3_table1.sh                 # all four models
#   bash scripts/3_table1.sh hisar strats    # a subset
set -euo pipefail
cd "$(dirname "$0")/.."

SEED="${SEED:-17}"
OUT_DIR="${OUT_DIR:-results/table1}"
mkdir -p "${OUT_DIR}"

MODELS=("$@")
if [[ ${#MODELS[@]} -eq 0 ]]; then
  MODELS=(hisar strats flat_struct clinjepa_star)
fi

for MODEL in "${MODELS[@]}"; do
  RUN_DIR="output/runs/${MODEL}_seed${SEED}"
  OUT_JSON="${OUT_DIR}/${MODEL}_seed${SEED}.json"
  COMMON=(
    --checkpoint "${RUN_DIR}/best.pt"
    --train-split train
    --eval-split test
    --context-hours 12
    --horizon-hours 24
    --train-windows 20000
    --eval-max-windows 4096
    --sample-windows
    --readout mlp
    --num-workers "${NUM_WORKERS:-4}"
    --output-json "${OUT_JSON}"
    --output-csv "${OUT_JSON%.json}.csv"
  )
  if [[ "${MODEL}" == "clinjepa_star" ]]; then
    python -m ehrwm.training.observation_transition_probe_text \
      --config configs/clinjepa_star.yaml "${COMMON[@]}" \
      --readout-context-hours 12 \
      --batch-size 16 \
      --preload-token-buckets \
      --cache-dir "${OUT_DIR}/${MODEL}_seed${SEED}_cache"
  else
    python -m ehrwm.training.observation_transition_probe \
      --config "configs/${MODEL}.yaml" "${COMMON[@]}" \
      --context-window 12 \
      --batch-size 32
  fi
done

python - "${OUT_DIR}" <<'PY'
import json, sys
from pathlib import Path

print(f"{'run':<28}{'MSE@1h':>8}{'R2@1h':>8}" + "".join(f"{f'MSE@{h}h':>9}{f'R2@{h}h':>8}" for h in (6, 12, 24)))
for path in sorted(Path(sys.argv[1]).glob("*.json")):
    r = json.loads(path.read_text())["observation_transition"]
    row = f"{path.stem:<28}{r['mse_model'][0]:>8.3f}{r['obs_r2_climatology'][0]:>8.3f}"
    row += "".join(f"{r['mse_model'][h - 1]:>9.3f}{r['obs_r2_climatology'][h - 1]:>8.3f}" for h in (6, 12, 24))
    print(row)
PY
