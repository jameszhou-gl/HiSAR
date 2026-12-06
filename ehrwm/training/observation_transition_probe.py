"""Observation-space, decode-anchored transition-quality probe.

Latent metrics (one-step R2, effective rank, latent L1) are computed in each
model's *own* latent space and are therefore not comparable across encoders: a
smoother / more autocorrelated latent geometry is mechanically easier to predict
one-step. This probe scores transition quality in a shared, encoder-independent
target space -- the robustly normalized clinical values -- so different
encoders (HiSAR, STraTS, flat MLP, ...) can be compared on common ground. This
is the evaluation the reviewer asked for (decode predicted latents back to
clinical variables and report error on one shared normalized scale).

Method
------
1. Freeze the encoder. Fit a fixed-capacity MLP readout ``g: z -> x`` mapping the
   projected state latent to robustly normalized clinical values, using only
   *observed* entries on a canonical train cohort. Ridge is retained as a
   predeclared sensitivity analysis. The readout is frozen after fitting.
2. On the eval split, roll the world model forward autoregressively to obtain the
   predicted next latents ``z_hat_{t+h}``, decode ``x_hat = g(z_hat_{t+h})``, and
   compare to the true next-hour clinical variables ``x_{t+h}`` on observed
   entries, in robustly normalized units.
3. Report per-horizon observation-space error and, crucially, *skill* over shared
   baselines that live in the same observation space and are identical for every
   model:
     * persistence   -- carry forward the last observed value within the context
     * climatology   -- train per-feature mean over observed entries
   ``obs_R2_persistence = 1 - MSE_model / MSE_persistence`` (and vs climatology).

Because the targets, sampled windows, and baselines are identical for every
model, these scores avoid direct dependence on model-specific latent coordinate
scale. Observation-space error still reflects both state decodability and
transition error, so the true-future-latent decoding ceiling is also reported.

Example (H200):

    python -m ehrwm.training.observation_transition_probe \
        --config configs/structured_ehr/structured_lewm_v1_n12_epochs10.yaml \
        --checkpoint output/runs/structured_lewm_v1_n12_epochs10/best.pt \
        --eval-split test --context-hours 12 --horizon-hours 24 \
        --train-windows 6000 --eval-max-windows 4096 --sample-windows \
        --batch-size 32 --num-workers 6 --device cuda \
        --output-json experiments/training_stability/results/structured_lewm_v1_n12_epochs10/obs_transition_test_mlp_canonical_v3.json \
        --output-csv  experiments/training_stability/results/structured_lewm_v1_n12_epochs10/obs_transition_test_mlp_canonical_v3.csv
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import random
import time
from pathlib import Path
from typing import Any

import torch
from torch import nn
from torch.utils.data import DataLoader

from ehrwm.data.structured_dataset import (
    StructuredTrajectoryDataset,
    collate_structured,
    resolve_paths,
)
from ehrwm.training.rollout_probe import autoregressive_rollout
from ehrwm.training.rollout_probe_structured import (
    build_rollout_dataset,
    encode_state_action,
)
from ehrwm.training.train_structured_lewm import (
    build_model,
    configure_logging,
    load_config,
    move_batch,
)

LOG = logging.getLogger("ehrwm.training.observation_transition_probe")
PROTOCOL_VERSION = "observation_transition_v3"


def state_feature_rows(dataset: StructuredTrajectoryDataset) -> list[dict[str, Any]]:
    """State-feature metadata ordered exactly like the dense state columns."""

    return sorted(
        (row for row in dataset.feature_metadata if row["event_kind"] == "state"),
        key=lambda row: int(row["local_feature_id"]),
    )


def state_feature_categories(dataset: StructuredTrajectoryDataset) -> list[str]:
    """Category label per state feature, ordered by dense state column."""

    return [str(row["category"]) for row in state_feature_rows(dataset)]


def select_state_target_features(
    dataset: StructuredTrajectoryDataset,
    value_kinds: list[str],
) -> tuple[torch.Tensor, list[dict[str, Any]], str]:
    """Resolve target columns and a fingerprint for a value-kind selection."""

    rows = state_feature_rows(dataset)
    requested = {str(kind).lower() for kind in value_kinds}
    if not requested or "all" in requested:
        selected = rows
    else:
        selected = [row for row in rows if str(row["value_kind"]).lower() in requested]
    if not selected:
        available = sorted({str(row["value_kind"]) for row in rows})
        raise ValueError(
            f"no state targets match --target-value-kinds={sorted(requested)}; available={available}"
        )

    indices = torch.tensor([int(row["local_feature_id"]) for row in selected], dtype=torch.long)
    digest = hashlib.sha256()
    for row in selected:
        digest.update(
            (
                f"{row['local_feature_id']}\t{row['feature_id']}\t{row['concept']}\t"
                f"{row['variable']}\t{row['value_kind']}\n"
            ).encode("utf-8")
        )
    return indices, selected, digest.hexdigest()


@torch.no_grad()
def collect_readout_pairs(
    model: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
    max_batches: int | None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return (Z, X, M, G): latents, targets, masks, and patient groups.

    Shapes are ``[N, d]``, ``[N, D]``, ``[N, D]`` where ``N`` pools all
    (window, hour) pairs seen. Tensors are returned on CPU to bound GPU memory.
    """

    z_chunks: list[torch.Tensor] = []
    x_chunks: list[torch.Tensor] = []
    m_chunks: list[torch.Tensor] = []
    g_chunks: list[torch.Tensor] = []
    for batch_index, batch in enumerate(loader):
        if max_batches is not None and batch_index >= max_batches:
            break
        moved = move_batch(batch, device)
        _demo, state_space, _action = encode_state_action(model, moved)
        b, t, d = state_space.shape
        z_chunks.append(state_space.reshape(b * t, d).detach().float().cpu())
        x_chunks.append(batch["state_value"].reshape(b * t, -1).float())
        m_chunks.append(batch["state_observed"].reshape(b * t, -1).float())
        g_chunks.append(batch["subject_id"].repeat_interleave(t).long())
    if not z_chunks:
        raise RuntimeError("no readout pairs collected; check the train split / caps")
    return torch.cat(z_chunks), torch.cat(x_chunks), torch.cat(m_chunks), torch.cat(g_chunks)


def shuffle_and_cap_structured_dataset(
    dataset: StructuredTrajectoryDataset,
    *,
    max_windows: int | None,
    seed: int,
) -> StructuredTrajectoryDataset:
    """Apply the canonical seeded window selection used by every model family."""

    rng = random.Random(seed)
    rng.shuffle(dataset.rows)
    if max_windows is not None:
        dataset.rows = dataset.rows[:max_windows]
    return dataset


def structured_window_fingerprint(dataset: StructuredTrajectoryDataset) -> str:
    """Hash the exact (window, stay, sampled-start) cohort used by a dataset."""

    digest = hashlib.sha256()
    for index, row in enumerate(dataset.rows):
        start = dataset._sample_start(row, index)  # deterministic and part of the protocol
        digest.update(f"{row['window_id']}\t{row['stay_id']}\t{start}\n".encode("utf-8"))
    return digest.hexdigest()


def fit_ridge_readout(
    Z: torch.Tensor,
    X: torch.Tensor,
    M: torch.Tensor,
    *,
    alpha: float,
    device: torch.device,
    min_rows: int = 32,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fit a per-feature ridge readout on observed entries.

    Returns ``(W, climatology)`` where ``W`` has shape ``[D, d+1]`` (last column
    is the intercept) and ``climatology`` has shape ``[D]`` (train per-feature
    mean over observed entries). Each feature is regressed independently using
    only its observed rows via 0/1 weighting, so missing targets never leak.
    """

    Zg = torch.cat([Z, torch.ones(Z.size(0), 1)], dim=1).to(device).float()  # [N, d+1]
    Xd = X.to(device).float()
    Md = M.to(device).float()
    n, p = Zg.shape
    num_features = Xd.size(1)

    obs_counts = Md.sum(dim=0)  # [D]
    clim = torch.where(obs_counts > 0, (Xd * Md).sum(dim=0) / obs_counts.clamp_min(1.0), torch.zeros_like(obs_counts))

    W = torch.zeros(num_features, p, device=device, dtype=torch.float32)
    eye = torch.eye(p, device=device, dtype=torch.float32)
    for j in range(num_features):
        wj = Md[:, j]
        if float(wj.sum().item()) < min_rows:
            # Too few observations: fall back to predicting the climatology mean.
            W[j, -1] = clim[j]
            continue
        Zw = Zg * wj.unsqueeze(1)  # [N, d+1]
        A = Zg.t() @ Zw  # [d+1, d+1]
        b = Zw.t() @ Xd[:, j]  # [d+1]
        mean_diag = float(A.diagonal().mean().clamp_min(1e-12).item())
        A = A + (alpha * mean_diag) * eye
        try:
            L = torch.linalg.cholesky(A)
            wsol = torch.cholesky_solve(b.unsqueeze(1), L).squeeze(1)
        except torch._C._LinAlgError:
            wsol = torch.linalg.lstsq(A, b.unsqueeze(1)).solution.squeeze(1)
        W[j] = wsol
    LOG.info("fitted ridge readout: features=%d n_pairs=%d latent=%d alpha=%.3g", num_features, n, p - 1, alpha)
    return W, clim


def decode(latents: torch.Tensor, W: torch.Tensor) -> torch.Tensor:
    """Decode latents ``[..., d]`` to observations ``[..., D]`` via readout W [D, d+1]."""

    ones = torch.ones(*latents.shape[:-1], 1, device=latents.device, dtype=latents.dtype)
    aug = torch.cat([latents, ones], dim=-1)
    return aug @ W.t()


def compute_climatology(X: torch.Tensor, M: torch.Tensor, device: torch.device) -> torch.Tensor:
    """Train per-feature mean over observed entries, shape [D]."""

    Xd = X.to(device).float()
    Md = M.to(device).float()
    counts = Md.sum(dim=0)
    return torch.where(counts > 0, (Xd * Md).sum(dim=0) / counts.clamp_min(1.0), torch.zeros_like(counts))


class MLPDecoder(nn.Module):
    """Small nonlinear decoder z -> clinical variables (equal capacity for all encoders)."""

    def __init__(self, in_dim: int, out_dim: int, hidden: int, depth: int, dropout: float) -> None:
        super().__init__()
        layers: list[nn.Module] = []
        prev = in_dim
        for _ in range(max(1, depth)):
            layers += [nn.Linear(prev, hidden), nn.GELU(), nn.Dropout(dropout)]
            prev = hidden
        layers += [nn.Linear(prev, out_dim)]
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def fit_mlp_readout(
    Z: torch.Tensor,
    X: torch.Tensor,
    M: torch.Tensor,
    groups: torch.Tensor,
    *,
    hidden: int,
    depth: int,
    dropout: float,
    lr: float,
    weight_decay: float,
    epochs: int,
    batch_size: int,
    val_frac: float,
    seed: int,
    device: torch.device,
) -> MLPDecoder:
    """Fit an MLP decoder with masked MSE and patient-grouped validation."""

    torch.manual_seed(seed)
    n, d = Z.shape
    num_features = X.size(1)
    Zt = Z.to(device).float()
    Xt = X.to(device).float()
    Mt = M.to(device).float()
    group_cpu = groups.detach().cpu().long()
    unique_groups = torch.unique(group_cpu)
    if unique_groups.numel() < 2:
        raise ValueError("MLP readout requires at least two patients for grouped validation")
    generator = torch.Generator().manual_seed(seed)
    group_order = unique_groups[torch.randperm(unique_groups.numel(), generator=generator)]
    n_val_groups = min(max(1, int(unique_groups.numel() * val_frac)), unique_groups.numel() - 1)
    val_groups = group_order[:n_val_groups]
    val_mask_cpu = torch.isin(group_cpu, val_groups)
    val_idx = torch.nonzero(val_mask_cpu, as_tuple=False).squeeze(1).to(device)
    tr_idx = torch.nonzero(~val_mask_cpu, as_tuple=False).squeeze(1).to(device)

    net = MLPDecoder(d, num_features, hidden, depth, dropout).to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=weight_decay)

    def masked_mse(pred: torch.Tensor, x: torch.Tensor, m: torch.Tensor) -> torch.Tensor:
        se = ((pred - x) ** 2) * m
        return se.sum() / m.sum().clamp_min(1.0)

    best_val = float("inf")
    best_state: dict[str, torch.Tensor] | None = None
    for epoch in range(epochs):
        net.train()
        order = tr_idx[torch.randperm(tr_idx.numel(), device=device)]
        for start in range(0, order.numel(), batch_size):
            idx = order[start : start + batch_size]
            pred = net(Zt[idx])
            loss = masked_mse(pred, Xt[idx], Mt[idx])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        net.eval()
        with torch.no_grad():
            vloss = float(masked_mse(net(Zt[val_idx]), Xt[val_idx], Mt[val_idx]).item())
        if vloss < best_val:
            best_val = vloss
            best_state = {k: v.detach().clone() for k, v in net.state_dict().items()}
    if best_state is not None:
        net.load_state_dict(best_state)
    net.eval()
    LOG.info(
        "fitted MLP readout: val_masked_mse=%.4f hidden=%d depth=%d epochs=%d "
        "train_patients=%d val_patients=%d",
        best_val,
        hidden,
        depth,
        epochs,
        unique_groups.numel() - n_val_groups,
        n_val_groups,
    )
    return net


class LinearReadout:
    def __init__(self, W: torch.Tensor) -> None:
        self.W = W

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        return decode(z, self.W)


class MLPReadout:
    def __init__(self, net: MLPDecoder) -> None:
        self.net = net

    @torch.no_grad()
    def decode(self, z: torch.Tensor) -> torch.Tensor:
        shape = z.shape
        out = self.net(z.reshape(-1, shape[-1]))
        return out.reshape(*shape[:-1], out.shape[-1])


def persistence_prediction(
    state_value: torch.Tensor,
    state_observed: torch.Tensor,
    *,
    context_hours: int,
    climatology: torch.Tensor,
) -> torch.Tensor:
    """Last-observed-within-context value per feature (deployable persistence).

    Returns ``[B, D]``: for each feature, the most recent observed value in hours
    ``[0, context_hours)``; features never observed in the context fall back to the
    train climatology mean.
    """

    ctx_val = state_value[:, :context_hours]  # [B, C, D]
    ctx_obs = state_observed[:, :context_hours]  # [B, C, D]
    b, c, d = ctx_val.shape
    positions = torch.arange(c, device=ctx_val.device).view(1, c, 1)
    obs_pos = torch.where(ctx_obs > 0, positions, torch.full_like(positions, -1).expand(b, c, d))
    last_idx = obs_pos.max(dim=1).values.clamp_min(0)  # [B, D]
    gathered = torch.gather(ctx_val, 1, last_idx.unsqueeze(1)).squeeze(1)  # [B, D]
    has_obs = ctx_obs.sum(dim=1) > 0  # [B, D]
    clim = climatology.view(1, -1).expand(b, d)
    return torch.where(has_obs, gathered, clim)


class HorizonAccumulator:
    """Masked squared-error accumulator per horizon and per feature group."""

    def __init__(
        self,
        horizon: int,
        num_features: int,
        groups: list[str],
        device: torch.device,
        *,
        min_feature_observations: int = 32,
    ) -> None:
        self.horizon = horizon
        self.device = device
        self.groups = sorted(set(groups))
        self.group_index = {name: i for i, name in enumerate(self.groups)}
        self.feature_group = torch.tensor([self.group_index[g] for g in groups], device=device, dtype=torch.long)
        self.num_features = num_features
        self.min_feature_observations = min_feature_observations
        self.sse = {key: torch.zeros(horizon, device=device, dtype=torch.float64) for key in ("model", "persist", "clim", "ceiling")}
        self.count = torch.zeros(horizon, device=device, dtype=torch.float64)
        self.feature_sse = {
            key: torch.zeros(horizon, num_features, device=device, dtype=torch.float64)
            for key in ("model", "persist", "clim", "ceiling")
        }
        self.feature_count = torch.zeros(horizon, num_features, device=device, dtype=torch.float64)
        # Group-level (summed over horizons) for the model and baselines.
        g = len(self.groups)
        self.group_sse = {key: torch.zeros(g, device=device, dtype=torch.float64) for key in ("model", "persist", "clim")}
        self.group_count = torch.zeros(g, device=device, dtype=torch.float64)

    def update(
        self,
        *,
        x_true: torch.Tensor,  # [B, H, D]
        mask: torch.Tensor,  # [B, H, D]
        x_model: torch.Tensor,
        x_persist: torch.Tensor,  # [B, D] broadcast over H
        x_clim: torch.Tensor,  # [D] broadcast
        x_ceiling: torch.Tensor,
    ) -> None:
        m = mask.to(torch.float64)
        persist = x_persist.unsqueeze(1).expand_as(x_true)
        clim = x_clim.view(1, 1, -1).expand_as(x_true)
        se_model = ((x_model - x_true) ** 2).to(torch.float64) * m
        se_persist = ((persist - x_true) ** 2).to(torch.float64) * m
        se_clim = ((clim - x_true) ** 2).to(torch.float64) * m
        se_ceiling = ((x_ceiling - x_true) ** 2).to(torch.float64) * m
        self.sse["model"] += se_model.sum(dim=(0, 2))
        self.sse["persist"] += se_persist.sum(dim=(0, 2))
        self.sse["clim"] += se_clim.sum(dim=(0, 2))
        self.sse["ceiling"] += se_ceiling.sum(dim=(0, 2))
        self.count += m.sum(dim=(0, 2))
        self.feature_sse["model"] += se_model.sum(dim=0)
        self.feature_sse["persist"] += se_persist.sum(dim=0)
        self.feature_sse["clim"] += se_clim.sum(dim=0)
        self.feature_sse["ceiling"] += se_ceiling.sum(dim=0)
        self.feature_count += m.sum(dim=0)
        # Group aggregation pooled over batch and horizon.
        for gi in range(len(self.groups)):
            cols = self.feature_group == gi
            if not bool(cols.any()):
                continue
            mg = m[:, :, cols]
            self.group_sse["model"][gi] += (se_model[:, :, cols]).sum()
            self.group_sse["persist"][gi] += (se_persist[:, :, cols]).sum()
            self.group_sse["clim"][gi] += (se_clim[:, :, cols]).sum()
            self.group_count[gi] += mg.sum()

    def result(self) -> dict[str, Any]:
        def retention(model: torch.Tensor, baseline: torch.Tensor, ceiling: torch.Tensor) -> torch.Tensor:
            denominator = baseline - ceiling
            nan = torch.full_like(denominator, float("nan"))
            return torch.where(denominator > 1e-12, (baseline - model) / denominator, nan)

        count = self.count.clamp_min(1.0)
        mse_model = (self.sse["model"] / count)
        mse_persist = (self.sse["persist"] / count)
        mse_clim = (self.sse["clim"] / count)
        mse_ceiling = (self.sse["ceiling"] / count)
        r2_persist = 1.0 - mse_model / mse_persist.clamp_min(1e-12)
        r2_clim = 1.0 - mse_model / mse_clim.clamp_min(1e-12)
        micro_retention_clim = retention(mse_model, mse_clim, mse_ceiling)

        feature_valid = self.feature_count >= self.min_feature_observations
        feature_count = self.feature_count.clamp_min(1.0)
        feature_mse = {key: self.feature_sse[key] / feature_count for key in self.feature_sse}
        valid_clim = feature_valid & (feature_mse["clim"] > 1e-12)
        valid_persist = feature_valid & (feature_mse["persist"] > 1e-12)
        valid_retention = valid_clim & ((feature_mse["clim"] - feature_mse["ceiling"]) > 1e-12)
        valid_count = feature_valid.sum(dim=1).clamp_min(1)
        macro_mse = {
            key: (value * feature_valid).sum(dim=1) / valid_count
            for key, value in feature_mse.items()
        }
        feature_r2_persist = 1.0 - feature_mse["model"] / feature_mse["persist"].clamp_min(1e-12)
        feature_r2_clim = 1.0 - feature_mse["model"] / feature_mse["clim"].clamp_min(1e-12)
        feature_retention_clim = retention(feature_mse["model"], feature_mse["clim"], feature_mse["ceiling"])
        macro_r2_persist = (feature_r2_persist * valid_persist).sum(dim=1) / valid_persist.sum(dim=1).clamp_min(1)
        macro_r2_clim = (feature_r2_clim * valid_clim).sum(dim=1) / valid_clim.sum(dim=1).clamp_min(1)
        macro_retention_clim = torch.where(
            valid_retention,
            feature_retention_clim,
            torch.zeros_like(feature_retention_clim),
        ).sum(dim=1) / valid_retention.sum(dim=1).clamp_min(1)

        total_count = self.count.sum().clamp_min(1.0)
        agg_model = self.sse["model"].sum() / total_count
        agg_persist = self.sse["persist"].sum() / total_count
        agg_clim = self.sse["clim"].sum() / total_count
        agg_ceiling = self.sse["ceiling"].sum() / total_count

        aggregate_feature_count = self.feature_count.sum(dim=0)
        aggregate_feature_valid = aggregate_feature_count >= self.min_feature_observations
        aggregate_feature_count = aggregate_feature_count.clamp_min(1.0)
        aggregate_feature_mse = {
            key: self.feature_sse[key].sum(dim=0) / aggregate_feature_count
            for key in self.feature_sse
        }
        aggregate_macro_mse = {
            key: value[aggregate_feature_valid].mean()
            for key, value in aggregate_feature_mse.items()
        }
        aggregate_valid_clim = aggregate_feature_valid & (aggregate_feature_mse["clim"] > 1e-12)
        aggregate_valid_persist = aggregate_feature_valid & (aggregate_feature_mse["persist"] > 1e-12)
        aggregate_valid_retention = aggregate_valid_clim & (
            (aggregate_feature_mse["clim"] - aggregate_feature_mse["ceiling"]) > 1e-12
        )
        aggregate_feature_r2_persist = 1.0 - (
            aggregate_feature_mse["model"] / aggregate_feature_mse["persist"].clamp_min(1e-12)
        )
        aggregate_feature_r2_clim = 1.0 - (
            aggregate_feature_mse["model"] / aggregate_feature_mse["clim"].clamp_min(1e-12)
        )
        aggregate_feature_retention_clim = retention(
            aggregate_feature_mse["model"],
            aggregate_feature_mse["clim"],
            aggregate_feature_mse["ceiling"],
        )
        aggregate_macro_r2_persist = aggregate_feature_r2_persist[aggregate_valid_persist].mean()
        aggregate_macro_r2_clim = aggregate_feature_r2_clim[aggregate_valid_clim].mean()
        aggregate_macro_retention_clim = aggregate_feature_retention_clim[aggregate_valid_retention].mean()

        gcount = self.group_count.clamp_min(1.0)
        group = {}
        for gi, name in enumerate(self.groups):
            gm = float((self.group_sse["model"][gi] / gcount[gi]).item())
            gp = float((self.group_sse["persist"][gi] / gcount[gi]).item())
            group[name] = {
                "n_obs": float(self.group_count[gi].item()),
                "mse_model": gm,
                "mse_persistence": gp,
                "obs_r2_persistence": float(1.0 - gm / max(gp, 1e-12)),
            }

        return {
            "horizon_hours": list(range(1, self.horizon + 1)),
            "n_obs_per_horizon": self.count.tolist(),
            "n_macro_features_per_horizon": valid_clim.sum(dim=1).tolist(),
            "min_feature_observations": self.min_feature_observations,
            "mse_model": mse_model.tolist(),
            "mse_persistence": mse_persist.tolist(),
            "mse_climatology": mse_clim.tolist(),
            "mse_decodability_ceiling": mse_ceiling.tolist(),
            "obs_r2_persistence": r2_persist.tolist(),
            "obs_r2_climatology": r2_clim.tolist(),
            "transition_retention_climatology": micro_retention_clim.tolist(),
            "macro_mse_model": macro_mse["model"].tolist(),
            "macro_mse_persistence": macro_mse["persist"].tolist(),
            "macro_mse_climatology": macro_mse["clim"].tolist(),
            "macro_mse_decodability_ceiling": macro_mse["ceiling"].tolist(),
            "macro_obs_r2_persistence": macro_r2_persist.tolist(),
            "macro_obs_r2_climatology": macro_r2_clim.tolist(),
            "macro_transition_retention_climatology": macro_retention_clim.tolist(),
            "onestep_obs_r2_persistence": float(r2_persist[0].item()),
            "onestep_obs_r2_climatology": float(r2_clim[0].item()),
            "onestep_transition_retention_climatology": float(micro_retention_clim[0].item()),
            "onestep_macro_obs_r2_persistence": float(macro_r2_persist[0].item()),
            "onestep_macro_obs_r2_climatology": float(macro_r2_clim[0].item()),
            "onestep_macro_transition_retention_climatology": float(macro_retention_clim[0].item()),
            "onestep_mse_model": float(mse_model[0].item()),
            "onestep_macro_mse_model": float(macro_mse["model"][0].item()),
            "aggregate_mse_model": float(agg_model.item()),
            "aggregate_mse_persistence": float(agg_persist.item()),
            "aggregate_mse_climatology": float(agg_clim.item()),
            "aggregate_mse_decodability_ceiling": float(agg_ceiling.item()),
            "aggregate_obs_r2_persistence": float((1.0 - agg_model / agg_persist.clamp_min(1e-12)).item()),
            "aggregate_obs_r2_climatology": float((1.0 - agg_model / agg_clim.clamp_min(1e-12)).item()),
            "aggregate_transition_retention_climatology": float(
                retention(agg_model, agg_clim, agg_ceiling).item()
            ),
            "aggregate_macro_mse_model": float(aggregate_macro_mse["model"].item()),
            "aggregate_macro_mse_persistence": float(aggregate_macro_mse["persist"].item()),
            "aggregate_macro_mse_climatology": float(aggregate_macro_mse["clim"].item()),
            "aggregate_macro_mse_decodability_ceiling": float(aggregate_macro_mse["ceiling"].item()),
            "aggregate_macro_obs_r2_persistence": float(aggregate_macro_r2_persist.item()),
            "aggregate_macro_obs_r2_climatology": float(aggregate_macro_r2_clim.item()),
            "aggregate_macro_transition_retention_climatology": float(
                aggregate_macro_retention_clim.item()
            ),
            "aggregate_n_macro_features": int(aggregate_valid_clim.sum().item()),
            "by_group": group,
        }


def write_csv(path: Path, result: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    columns = [
        "horizon_hour",
        "n_obs",
        "mse_model",
        "mse_persistence",
        "mse_climatology",
        "mse_decodability_ceiling",
        "obs_r2_persistence",
        "obs_r2_climatology",
        "transition_retention_climatology",
        "macro_mse_model",
        "macro_mse_persistence",
        "macro_mse_climatology",
        "macro_mse_decodability_ceiling",
        "macro_obs_r2_persistence",
        "macro_obs_r2_climatology",
        "macro_transition_retention_climatology",
    ]
    with path.open("w") as f:
        f.write(",".join(columns) + "\n")
        for i, horizon in enumerate(result["horizon_hours"]):
            f.write(
                ",".join(
                    [
                        str(horizon),
                        f"{result['n_obs_per_horizon'][i]:.0f}",
                        f"{result['mse_model'][i]:.8g}",
                        f"{result['mse_persistence'][i]:.8g}",
                        f"{result['mse_climatology'][i]:.8g}",
                        f"{result['mse_decodability_ceiling'][i]:.8g}",
                        f"{result['obs_r2_persistence'][i]:.8g}",
                        f"{result['obs_r2_climatology'][i]:.8g}",
                        f"{result['transition_retention_climatology'][i]:.8g}",
                        f"{result['macro_mse_model'][i]:.8g}",
                        f"{result['macro_mse_persistence'][i]:.8g}",
                        f"{result['macro_mse_climatology'][i]:.8g}",
                        f"{result['macro_mse_decodability_ceiling'][i]:.8g}",
                        f"{result['macro_obs_r2_persistence'][i]:.8g}",
                        f"{result['macro_obs_r2_climatology'][i]:.8g}",
                        f"{result['macro_transition_retention_climatology'][i]:.8g}",
                    ]
                )
                + "\n"
            )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--train-split", default="train", choices=["train", "val", "test"])
    parser.add_argument("--eval-split", default="test", choices=["train", "val", "test"])
    parser.add_argument("--context-hours", type=int, default=12)
    parser.add_argument("--horizon-hours", type=int, default=24)
    parser.add_argument("--context-window", type=int, default=None,
                        help="Fixed rolling context window; defaults to data.history_size.")
    parser.add_argument("--train-windows", type=int, default=6000,
                        help="Cap on train windows used to fit the readout.")
    parser.add_argument("--eval-max-windows", type=int, default=4096)
    parser.add_argument("--sample-windows", action="store_true")
    parser.add_argument("--readout", choices=["ridge", "mlp"], default="mlp",
                        help="Decoder family for latent->observation. MLP is the primary "
                             "protocol; ridge is the predeclared sensitivity analysis.")
    parser.add_argument("--ridge-alpha", type=float, default=1.0)
    parser.add_argument("--mlp-hidden", type=int, default=1024)
    parser.add_argument("--mlp-depth", type=int, default=2)
    parser.add_argument("--mlp-dropout", type=float, default=0.1)
    parser.add_argument("--mlp-lr", type=float, default=1.0e-3)
    parser.add_argument("--mlp-weight-decay", type=float, default=1.0e-4)
    parser.add_argument("--mlp-epochs", type=int, default=40)
    parser.add_argument("--mlp-batch-size", type=int, default=4096)
    parser.add_argument("--mlp-val-frac", type=float, default=0.1)
    parser.add_argument("--min-feature-observations", type=int, default=32,
                        help="Minimum evaluated observations for a variable to enter macro scores.")
    parser.add_argument(
        "--target-value-kinds",
        nargs="+",
        default=["all"],
        choices=["all", "continuous", "ordinal", "binary", "categorical"],
        help="State-feature value kinds included in the shared observation target.",
    )
    parser.add_argument(
        "--primary-aggregation",
        choices=["macro_equal_weight_per_feature", "micro_pooled_observations"],
        default="macro_equal_weight_per_feature",
        help="Declares which of the emitted macro/micro metrics is primary.",
    )
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--num-batches", type=int, default=None)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--output-json", type=Path, default=None)
    parser.add_argument("--output-csv", type=Path, default=None)
    return parser.parse_args()


def load_checkpoint_into(model: torch.nn.Module, checkpoint: Path) -> int | None:
    ckpt = torch.load(checkpoint, map_location="cpu", weights_only=False)
    state = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt
    missing, unexpected = model.load_state_dict(state, strict=False)
    if missing:
        LOG.warning("missing keys (first 5): %s", list(missing)[:5])
    if unexpected:
        LOG.warning("unexpected keys (first 5): %s", list(unexpected)[:5])
    return ckpt.get("step") if isinstance(ckpt, dict) else None


def main() -> int:
    configure_logging()
    args = parse_args()
    t0 = time.time()
    if args.context_hours < 1 or args.horizon_hours < 1:
        raise ValueError("--context-hours and --horizon-hours must both be positive")

    cfg = load_config(args.config)
    data_cfg = cfg.get("data", {})
    context_window = args.context_window if args.context_window is not None else int(data_cfg.get("history_size", args.context_hours))
    device = torch.device(args.device)

    paths = resolve_paths(
        Path(data_cfg.get("processed_root", "output/mimiciv_2_2_clinjepa_w_units")),
        Path(data_cfg["structured_dir"]) if data_cfg.get("structured_dir") else None,
    )

    # --- Fit the frozen readout on the train split --------------------------- #
    fit_dataset = StructuredTrajectoryDataset(
        paths,
        split=args.train_split,
        history_size=args.context_hours,
        rollout_steps=1,
        max_windows=None,
        seed=args.seed,
    )
    shuffle_and_cap_structured_dataset(
        fit_dataset,
        max_windows=args.train_windows,
        seed=args.seed,
    )
    target_indices, target_rows, target_feature_fingerprint = select_state_target_features(
        fit_dataset, args.target_value_kinds
    )
    train_window_fingerprint = structured_window_fingerprint(fit_dataset)
    fit_loader = DataLoader(
        fit_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        collate_fn=collate_structured,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
    )
    model = build_model(cfg, fit_dataset, device)
    step = load_checkpoint_into(model, args.checkpoint)
    model.eval()
    LOG.info("checkpoint step=%s; collecting readout pairs from split=%s ...", step, args.train_split)
    Z, X, M, G = collect_readout_pairs(model, fit_loader, device, args.num_batches)
    X = X.index_select(1, target_indices)
    M = M.index_select(1, target_indices)
    LOG.info("readout pairs: Z=%s X=%s", tuple(Z.shape), tuple(X.shape))
    clim = compute_climatology(X, M, device)
    if args.readout == "mlp":
        net = fit_mlp_readout(
            Z, X, M, G,
            hidden=args.mlp_hidden,
            depth=args.mlp_depth,
            dropout=args.mlp_dropout,
            lr=args.mlp_lr,
            weight_decay=args.mlp_weight_decay,
            epochs=args.mlp_epochs,
            batch_size=args.mlp_batch_size,
            val_frac=args.mlp_val_frac,
            seed=args.seed,
            device=device,
        )
        readout: LinearReadout | MLPReadout = MLPReadout(net)
    else:
        W, _ = fit_ridge_readout(Z, X, M, alpha=args.ridge_alpha, device=device)
        readout = LinearReadout(W)
    groups = [str(row["category"]) for row in target_rows]

    # --- Evaluate decode-anchored transition quality on the eval split ------- #
    eval_args = argparse.Namespace(
        split=args.eval_split,
        sample_windows=args.sample_windows,
        max_windows=args.eval_max_windows,
        seed=args.seed,
    )
    sequence_hours = args.context_hours + args.horizon_hours
    eval_dataset = build_rollout_dataset(cfg, eval_args, sequence_hours=sequence_hours)
    eval_window_fingerprint = structured_window_fingerprint(eval_dataset)
    eval_loader = DataLoader(
        eval_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        collate_fn=collate_structured,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
    )

    acc = HorizonAccumulator(
        args.horizon_hours,
        X.size(1),
        groups,
        device,
        min_feature_observations=args.min_feature_observations,
    )
    device_target_indices = target_indices.to(device)
    windows_seen = 0
    for batch_index, batch in enumerate(eval_loader):
        if args.num_batches is not None and batch_index >= args.num_batches:
            break
        moved = move_batch(batch, device)
        demo_emb, state_space, action_emb = encode_state_action(model, moved)
        pred, target = autoregressive_rollout(
            model,
            demo_emb=demo_emb,
            state_space=state_space,
            action_emb=action_emb,
            context_hours=args.context_hours,
            horizon_hours=args.horizon_hours,
            context_window=context_window,
        )
        x_model = readout.decode(pred)  # [B, H, D]
        x_ceiling = readout.decode(target)
        state_value = moved["state_value"].index_select(-1, device_target_indices)
        state_observed = moved["state_observed"].index_select(-1, device_target_indices)
        x_true = state_value[:, args.context_hours : args.context_hours + args.horizon_hours]
        mask = state_observed[:, args.context_hours : args.context_hours + args.horizon_hours]
        x_persist = persistence_prediction(
            state_value, state_observed, context_hours=args.context_hours, climatology=clim
        )
        acc.update(
            x_true=x_true,
            mask=mask,
            x_model=x_model,
            x_persist=x_persist,
            x_clim=clim,
            x_ceiling=x_ceiling,
        )
        windows_seen += int(state_value.size(0))
        if batch_index == 0 or (batch_index + 1) % 20 == 0:
            LOG.info("eval batches=%d windows=%d", batch_index + 1, windows_seen)

    result = acc.result()
    summary = {
        "protocol_version": PROTOCOL_VERSION,
        "target_space": "robustly_normalized_state_value_masked_by_observed",
        "target_value_kinds": sorted({str(row["value_kind"]) for row in target_rows}),
        "target_feature_fingerprint": target_feature_fingerprint,
        "target_features": [f"{row['concept']}.{row['variable']}" for row in target_rows],
        "primary_aggregation": args.primary_aggregation,
        "checkpoint": str(args.checkpoint),
        "checkpoint_step": step,
        "config": str(args.config),
        "train_split": args.train_split,
        "eval_split": args.eval_split,
        "context_hours": args.context_hours,
        "horizon_hours": args.horizon_hours,
        "context_window": context_window,
        "readout": args.readout,
        "ridge_alpha": args.ridge_alpha,
        "mlp_hidden": args.mlp_hidden,
        "mlp_depth": args.mlp_depth,
        "mlp_dropout": args.mlp_dropout,
        "mlp_epochs": args.mlp_epochs,
        "mlp_val_frac": args.mlp_val_frac,
        "min_feature_observations": args.min_feature_observations,
        "train_windows": len(fit_dataset),
        "eval_windows": windows_seen,
        "train_window_fingerprint": train_window_fingerprint,
        "eval_window_fingerprint": eval_window_fingerprint,
        "n_state_features": int(X.size(1)),
        "elapsed_seconds": time.time() - t0,
    }
    payload = {"summary": summary, "observation_transition": result}

    output_json = args.output_json or args.checkpoint.parent / f"obs_transition_{args.eval_split}.json"
    output_csv = args.output_csv or args.checkpoint.parent / f"obs_transition_{args.eval_split}.csv"
    output_json.parent.mkdir(parents=True, exist_ok=True)
    with output_json.open("w") as f:
        json.dump(payload, f, indent=2)
    write_csv(output_csv, result)

    LOG.info(
        "obs-space transition: one-step macro R2(climatology)=%.4f  "
        "one-step macro retention=%.4f  aggregate macro R2(climatology)=%.4f",
        result["onestep_macro_obs_r2_climatology"],
        result["onestep_macro_transition_retention_climatology"],
        result["aggregate_macro_obs_r2_climatology"],
    )
    LOG.info("wrote JSON=%s", output_json)
    LOG.info("wrote CSV=%s", output_csv)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
