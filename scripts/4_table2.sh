#!/usr/bin/env bash
# Step 4. Table 2: latent trajectory geometry on the test split.
# Encodes the first 72 ICU hours, splits stays into SOFA-stable and
# SOFA-deteriorating cohorts, and compares admission-to-final latent displacement.
#   bash scripts/4_table2.sh                 # all four models
#   bash scripts/4_table2.sh hisar strats    # a subset
set -euo pipefail
cd "$(dirname "$0")/.."

SEED="${SEED:-17}"
PROCESSED_ROOT="${PROCESSED_ROOT:-output/mimiciv_2_2_clinjepa_w_units}"
OUT_DIR="${OUT_DIR:-results/table2}"
mkdir -p "${OUT_DIR}"

MODELS=("$@")
if [[ ${#MODELS[@]} -eq 0 ]]; then
  MODELS=(hisar strats flat_struct clinjepa_star)
fi

MODELS_YAML="${OUT_DIR}/models.yaml"
{
  echo "models:"
  for MODEL in "${MODELS[@]}"; do
    if [[ "${MODEL}" == "clinjepa_star" ]]; then FAMILY=text; BATCH=8; else FAMILY=structured; BATCH=64; fi
    cat <<YAML
  - name: ${MODEL}
    family: ${FAMILY}
    config: configs/${MODEL}.yaml
    checkpoint: output/runs/${MODEL}_seed${SEED}/best.pt
    processed_root: ${PROCESSED_ROOT}
    batch_size: ${BATCH}
YAML
  done
} > "${MODELS_YAML}"

python -m ehrwm.analysis.latent_geometry \
  --processed-root "${PROCESSED_ROOT}" \
  --output-dir "${OUT_DIR}" \
  --models-config "${MODELS_YAML}" \
  --stable-definition clinjepa_std \
  --exclude-stable-death-within-window \
  --batch-size-structured 64 \
  --batch-size-text 8 \
  --preload-token-buckets \
  --num-workers "${NUM_WORKERS:-6}" \
  --skip-umap

python - "${OUT_DIR}/latent_geometry_metrics.csv" <<'PY'
import csv, sys

print(f"{'model':<16}{'stable':>9}{'deterior.':>11}{'cohen_d':>9}")
for r in csv.DictReader(open(sys.argv[1])):
    print(f"{r['model_name']:<16}{float(r['stable_disp_mean']):>9.2f}"
          f"{float(r['deteriorating_disp_mean']):>11.2f}{float(r['disp_cohens_d_det_minus_stable']):>9.3f}")
PY
