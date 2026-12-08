# HiSAR: Hierarchical Patient State-Action Representations for Efficient EHR World Modeling

![Overview of HiSAR](Figures/hisar-overview.png)

**HiSAR** encodes structured EHR variables directly, without text serialization. Each variable token combines clinical content, schema semantics and observation context, and is aggregated through a variable → concept → category hierarchy into patient-state and clinical-action representations. An action-conditioned causal Transformer predicts the next latent state, regularized with SIGReg.

This repository reproduces Tables 1–3 of the paper for HiSAR and the three baselines (Clin-JEPA\*, STraTS, Flat-struct).

---

## Data

Download the MIMIC-IV v2.2 dataset from [PhysioNet](https://physionet.org/content/mimiciv/2.2/) and save it to `dataset/mimiciv/2.2`.
The `dataset/mimiciv/2.2` directory should contain `hosp` and `icu` directories.

Clone [mimic-code](https://github.com/MIT-LCP/mimic-code) to `external/mimic-code`; preprocessing runs its DuckDB concept SQL (`mimic-iv/concepts_duckdb`).
```bash
git clone https://github.com/MIT-LCP/mimic-code.git external/mimic-code
```

MIMIC-IV is credentialed-access, so this repository contains code only.

## Install
```bash
conda create -n hisar python==3.13.0 -y
conda activate hisar
pip install -r requirements.txt
```

---

## Quick Start

`scripts/` holds one script per step. Run them from the repository root.

### 1. preprocessing
```bash
bash scripts/1_preprocess.sh
```
This builds hourly ICU trajectories under `output/mimiciv_2_2_clinjepa_w_units`:
1. `raw`, `derived`, `final`: MIMIC-IV tables, mimic-code concepts and the hourly state/action layer;
2. `text`: per-hour state/action text and the Qwen3-0.6B token cache used by Clin-JEPA\*;
3. `structured`: per-variable values and schema metadata used by HiSAR, STraTS and Flat-struct;
4. `downstream/stay_level_labels.parquet`: labels for the downstream tasks.

DuckDB uses up to 64 GB RAM (`DUCKDB_MEMORY`). The cohort contains 72,208 ICU stays from 50,645 patients, split by patient into train/val/test (50,599 / 10,676 / 10,933 stays). Trajectories are hourly and capped at 72 hours; longer stays are split into overlapping windows with a 12-hour stride.

### 2. world-model training
```bash
bash scripts/2_train.sh hisar
bash scripts/2_train.sh strats
bash scripts/2_train.sh flat_struct
bash scripts/2_train.sh clinjepa_star
```
Each run writes `output/runs/<model>_seed17/best.pt`, the checkpoint with the lowest validation loss. Structured models train for 10 epochs (batch size 128, AdamW, 1e-4, cosine decay); HiSAR takes about 0.56 GPU-hours on one H200.

Clin-JEPA\* uses the 10-epoch schedule but was trained for 3,302 optimizer steps (four 12-hour H200 jobs); validation loss was lowest at step 1,500 and did not improve afterwards, and that checkpoint is used. `--stop-step 3302` reproduces this budget.

The trained HiSAR checkpoint used in the paper (step 15,400, 120 MB) can be downloaded instead of training it:
```bash
mkdir -p output/runs/hisar_seed17
wget -O output/runs/hisar_seed17/best.pt https://github.com/jameszhou-gl/HiSAR/releases/download/v1.0/hisar_seed17.pt
sha256sum output/runs/hisar_seed17/best.pt   # b550037b3c464b5fa7fbfa8f4428f7d9842d3ef53b80a2f877dbf3e33acd8f07
```
It contains the model weights only (no optimizer state), which is all the evaluation steps below need.

### 3. Table 1: transition forecasting in observation space
```bash
bash scripts/3_table1.sh
```
A readout MLP maps encoded states to the 124 observation variables; it is then applied to latents predicted autoregressively from a 12-hour context, conditioned on the recorded actions, over 24 hours. Missing targets are masked, and MSE and R² are pooled over all observed values. Results are written to `results/table1/`.

### 4. Table 2: latent trajectory geometry
```bash
bash scripts/4_table2.sh
```
Test stays are grouped into SOFA-stable and SOFA-deteriorating cohorts over the first 72 hours. The script reports each model's admission-to-final latent displacement and Cohen's *d* between cohorts in `results/table2/`.

### 5. Table 3: downstream multi-task evaluation
```bash
bash scripts/5_table3.sh
```
Frozen HiSAR and Clin-JEPA\* representations of the first 12 ICU hours are evaluated with an L2-regularized logistic probe per task, alongside the task-supervised Raw+LR and Raw+LightGBM baselines. AUROC and AUPRC for the eight stay-level tasks are written to `results/table3/`.

## Citation (to be updated)

If you find our work useful in your research, please consider citing:

```tex
@misc{zhou2026hisarhierarchicalpatientstateaction,
      title={HiSAR: Hierarchical Patient State-Action Representations for Efficient EHR World Modeling}, 
      author={Guanglin Zhou and Shaoan Xie and Salman Khan and Sebastiano Barbieri},
      year={2026},
      eprint={2612.09456},
      archivePrefix={arXiv},
      primaryClass={cs.AI},
      url={https://arxiv.org/abs/2612.09456}, 
}
```

## License (to be updated)

---
