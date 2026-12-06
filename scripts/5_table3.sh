#!/usr/bin/env bash
# Step 5. Table 3: downstream stay-level prediction.
# Frozen HiSAR and Clin-JEPA* representations of the first 12 ICU hours are
# evaluated with one L2-regularized logistic probe per task, and compared with
# two task-supervised raw-feature baselines (Raw+LR, Raw+LightGBM).
#   bash scripts/5_table3.sh                       # HiSAR, Clin-JEPA* and raw baselines
#   bash scripts/5_table3.sh hisar raw_baselines   # a subset
set -euo pipefail
cd "$(dirname "$0")/.."

TARGETS=("$@")
if [[ ${#TARGETS[@]} -eq 0 ]]; then
  TARGETS=(hisar clinjepa_star raw_baselines)
fi

SEED="${SEED:-17}"
PROCESSED_ROOT="${PROCESSED_ROOT:-output/mimiciv_2_2_clinjepa_w_units}"
OUT_DIR="${OUT_DIR:-results/table3}"
REPR_DIR="${OUT_DIR}/representations"
LABELS="${PROCESSED_ROOT}/downstream/stay_level_labels.parquet"
TASKS=(hospital_mortality true_icu_mortality mortality_7d mortality_14d mortality_30d mortality_90d prolonged_icu_stay_7d sepsis_ever)
mkdir -p "${REPR_DIR}"

for MODEL in "${TARGETS[@]}"; do
  if [[ "${MODEL}" == "raw_baselines" ]]; then
    python -m ehrwm.downstream.run_ml_baselines \
      --processed-root "${PROCESSED_ROOT}" \
      --models l2_logistic_clinjepa6_summary gbm_raw_hourly_values \
      --tasks "${TASKS[@]}" \
      --context-length 12 \
      --rollout-horizon 24 \
      --output-dir "${OUT_DIR}/raw_baselines"
    continue
  fi
  RUN="${MODEL}_seed${SEED}"
  EXTRA=(--batch-size 64)
  if [[ "${MODEL}" == "clinjepa_star" ]]; then EXTRA=(--batch-size 2 --preload-token-buckets); fi
  python -m ehrwm.downstream.extract_representations \
    --processed-root "${PROCESSED_ROOT}" \
    --config "configs/${MODEL}.yaml" \
    --checkpoint "output/runs/${RUN}/best.pt" \
    --run-name "${RUN}" \
    --context-length 12 \
    --rollout-horizon 24 \
    --future-action-mode observed \
    --representation-mode context_all \
    --split all \
    --num-workers "${NUM_WORKERS:-6}" \
    --output-dir "${REPR_DIR}" \
    "${EXTRA[@]}"

  STEM="representations_${RUN}_C12_H24_observed_actions_context_all"
  PROBE_DIR="${OUT_DIR}/${RUN}_l2_logistic"
  python -m ehrwm.downstream.run_benchmark \
    --representations-npz "${REPR_DIR}/${STEM}.npz" \
    --metadata-parquet "${REPR_DIR}/${STEM}.parquet" \
    --representations-manifest "${REPR_DIR}/${STEM}_manifest.json" \
    --labels-parquet "${LABELS}" \
    --run-name "${RUN}" \
    --context-length 12 \
    --rollout-horizon 24 \
    --feature-modes hist \
    --probe-model l2_logistic \
    --output-dir "${PROBE_DIR}"
  RESULTS_CSV="${PROBE_DIR}/downstream_results_${RUN}_C12_H24_observed_actions_l2_logistic.csv"
  python -m ehrwm.downstream.add_bootstrap_cis \
    --results-csv "${RESULTS_CSV}" \
    --predictions-dir "${PROBE_DIR}" \
    --bootstrap-samples 1000 \
    --bootstrap-seed 0
done

python - "${OUT_DIR}" "${TASKS[@]}" <<'PY'
import csv, sys
from pathlib import Path

out, tasks = Path(sys.argv[1]), sys.argv[2:]
rows = {}
for path in out.glob("*_l2_logistic/downstream_results_*_l2_logistic.csv"):
    for r in csv.DictReader(open(path)):
        if r["feature_mode"] == "hist":
            rows.setdefault(path.parent.name.removesuffix("_l2_logistic") + "+LR", {})[r["task"]] = r
raw = out / "raw_baselines" / "downstream_ml_baselines_C12_H24.csv"
for r in csv.DictReader(open(raw)) if raw.exists() else []:
    name = {"l2_logistic_clinjepa6_summary": "Raw+LR", "gbm_raw_hourly_values": "Raw+LightGBM"}[r["baseline"]]
    rows.setdefault(name, {})[r["task"]] = r
for metric in ("test_auroc", "test_auprc"):
    print(metric)
    for name, by_task in rows.items():
        vals = [float(by_task[t][metric]) for t in tasks]
        print(f"  {name:<24}" + " ".join(f"{v:.3f}" for v in vals) + f"  mean {sum(vals) / len(vals):.3f}")
PY
