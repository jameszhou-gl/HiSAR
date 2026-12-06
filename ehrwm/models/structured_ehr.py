"""Structured EHR encoders for patient world-model experiments."""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn

from ehrwm.models.heads import ProjectionHead
from ehrwm.models.sigreg import SIGReg, variance_hinge


@dataclass(frozen=True)
class StructuredEncoderConfig:
    latent_dim: int = 512
    metadata_dim: int = 512
    max_category_value_id: int = 2048
    delta_cap_hours: float = 72.0
    count_cap: float = 32.0
    dropout: float = 0.1
    global_pooling: str = "hierarchy"
    concept_pooling: str = "mean"
    category_pooling: str = "mean"
    include_feature_embedding: bool = True
    include_concept_embedding: bool = True
    include_category_embedding: bool = True
    include_type_embedding: bool = True
    include_role_embedding: bool = True
    include_unit_embedding: bool = True
    include_observed_embedding: bool = True
    include_category_value_embedding: bool = True
    include_delta_feature: bool = True
    include_count_feature: bool = True
    flat_category_value_dim: int = 8
    flat_hidden_dim: int = 2048
    flat_depth: int = 2
    flat_layer_norm: bool = True
    strats_depth: int = 2
    strats_num_heads: int = 8
    strats_mlp_ratio: int = 4


@dataclass(frozen=True)
class StructuredLeWMLossConfig:
    prediction_loss: str = "mse"
    sigreg_weight: float = 0.09
    var_weight: float = 0.0
    var_target_std: float = 1.0
    rollout_steps: int = 0
    rollout_weight: float = 0.0
    rollout_rho: float = 0.5
    rollout_target_detach: bool = True


class StructuredFeatureEncoder(nn.Module):
    """Encode one hour of heterogeneous variables into a global latent state.

    Input tensors are dense per-hour arrays created by
    :mod:`ehrwm.data.structured_dataset`. Missingness remains explicit through
    ``observed`` and ``delta`` features rather than being hidden by imputation.
    """

    def __init__(
        self,
        *,
        feature_ids: torch.Tensor,
        concept_ids: torch.Tensor,
        category_ids: torch.Tensor,
        type_ids: torch.Tensor,
        role_ids: torch.Tensor,
        unit_ids: torch.Tensor,
        num_total_features: int,
        num_concepts: int,
        num_categories: int,
        num_types: int,
        num_roles: int,
        num_units: int,
        config: StructuredEncoderConfig,
    ) -> None:
        super().__init__()
        self.config = config
        if config.global_pooling not in {"hierarchy", "flat_mean", "flat_attention"}:
            raise ValueError(
                f"unknown global_pooling={config.global_pooling!r}; expected "
                "'hierarchy', 'flat_mean', or 'flat_attention'"
            )
        if config.concept_pooling not in {"mean", "attention"}:
            raise ValueError(f"unknown concept_pooling={config.concept_pooling!r}; expected 'mean' or 'attention'")
        if config.category_pooling not in {"mean", "attention"}:
            raise ValueError(f"unknown category_pooling={config.category_pooling!r}; expected 'mean' or 'attention'")
        use_hierarchy = config.global_pooling == "hierarchy"
        use_global_query = use_hierarchy or config.global_pooling == "flat_attention"
        self.register_buffer("feature_ids", feature_ids.long())
        self.register_buffer("concept_ids", concept_ids.long())
        self.register_buffer("category_ids", category_ids.long())
        self.register_buffer("type_ids", type_ids.long())
        self.register_buffer("role_ids", role_ids.long())
        self.register_buffer("unit_ids", unit_ids.long())

        dim = config.metadata_dim
        self.feature_emb = nn.Embedding(num_total_features, dim) if config.include_feature_embedding else None
        self.concept_emb = nn.Embedding(num_concepts, dim) if config.include_concept_embedding else None
        self.category_emb = nn.Embedding(num_categories, dim) if config.include_category_embedding else None
        self.type_emb = nn.Embedding(num_types, dim) if config.include_type_embedding else None
        self.role_emb = nn.Embedding(num_roles, dim) if config.include_role_embedding else None
        self.unit_emb = nn.Embedding(num_units, dim) if config.include_unit_embedding else None
        self.mask_emb = nn.Embedding(2, dim) if config.include_observed_embedding else None
        self.category_value_emb = (
            nn.Embedding(config.max_category_value_id + 1, dim)
            if config.include_category_value_embedding
            else None
        )
        self.value_mlp = nn.Sequential(nn.Linear(1, dim), nn.GELU(), nn.Linear(dim, dim))
        self.delta_mlp = (
            nn.Sequential(nn.Linear(1, dim), nn.GELU(), nn.Linear(dim, dim))
            if config.include_delta_feature
            else None
        )
        self.count_mlp = (
            nn.Sequential(nn.Linear(1, dim), nn.GELU(), nn.Linear(dim, dim))
            if config.include_count_feature
            else None
        )
        self.token_norm = nn.LayerNorm(dim)
        self.dropout = nn.Dropout(config.dropout)
        self.concept_proj = nn.Linear(dim, dim) if use_hierarchy else None
        self.category_proj = nn.Linear(dim, dim) if use_hierarchy else None
        self.global_query = nn.Parameter(torch.randn(dim) * 0.02) if use_global_query else None
        self.out = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, config.latent_dim))

        if use_hierarchy:
            unique_concepts = torch.unique(self.concept_ids, sorted=True)
            unique_categories = torch.unique(self.category_ids, sorted=True)
            concept_category = []
            for concept_id in unique_concepts.tolist():
                positions = torch.nonzero(self.concept_ids == concept_id, as_tuple=False).flatten()
                concept_category.append(int(self.category_ids[positions[0]].item()))
            self.register_buffer("unique_concepts", unique_concepts)
            self.register_buffer("unique_categories", unique_categories)
            self.register_buffer("concept_category_ids", torch.tensor(concept_category, dtype=torch.long))
        else:
            self.register_buffer("unique_concepts", torch.empty(0, dtype=torch.long))
            self.register_buffer("unique_categories", torch.empty(0, dtype=torch.long))
            self.register_buffer("concept_category_ids", torch.empty(0, dtype=torch.long))

        self.concept_queries = (
            nn.Parameter(torch.randn(len(unique_concepts), dim) * 0.02)
            if use_hierarchy and config.concept_pooling == "attention"
            else None
        )
        self.category_queries = (
            nn.Parameter(torch.randn(len(unique_categories), dim) * 0.02)
            if use_hierarchy and config.category_pooling == "attention"
            else None
        )

    def _variable_tokens(
        self,
        *,
        value: torch.Tensor,
        observed: torch.Tensor,
        count: torch.Tensor,
        delta: torch.Tensor,
        category_value_id: torch.Tensor,
    ) -> torch.Tensor:
        value = value.float().unsqueeze(-1)

        if self.feature_emb is not None:
            base = self.feature_emb(self.feature_ids)
        else:
            base = value.new_zeros((self.feature_ids.numel(), self.config.metadata_dim))
        if self.concept_emb is not None:
            base = base + self.concept_emb(self.concept_ids)
        if self.category_emb is not None:
            base = base + self.category_emb(self.category_ids)
        if self.type_emb is not None:
            base = base + self.type_emb(self.type_ids)
        if self.role_emb is not None:
            base = base + self.role_emb(self.role_ids)
        if self.unit_emb is not None:
            base = base + self.unit_emb(self.unit_ids)

        token = base.unsqueeze(0).unsqueeze(0) + self.value_mlp(value)
        if self.mask_emb is not None:
            token = token + self.mask_emb(observed.long().clamp(0, 1))
        if self.category_value_emb is not None:
            category_value_id = category_value_id.long().clamp(0, self.config.max_category_value_id)
            token = token + self.category_value_emb(category_value_id)
        if self.count_mlp is not None:
            count_scaled = (
                torch.log1p(count.float().clamp_min(0.0).clamp_max(self.config.count_cap))
                / torch.log1p(value.new_tensor(self.config.count_cap))
            ).unsqueeze(-1)
            token = token + self.count_mlp(count_scaled)
        if self.delta_mlp is not None:
            delta_scaled = (
                torch.log1p(delta.float().clamp_min(0.0).clamp_max(self.config.delta_cap_hours))
                / torch.log1p(value.new_tensor(self.config.delta_cap_hours))
            ).unsqueeze(-1)
            token = token + self.delta_mlp(delta_scaled)
        return self.dropout(self.token_norm(token))

    @staticmethod
    def _query_pool(tokens: torch.Tensor, query: torch.Tensor) -> torch.Tensor:
        query = F.normalize(query, dim=0)
        scores = torch.einsum("btnd,d->btn", tokens, query) / (tokens.size(-1) ** 0.5)
        weights = scores.softmax(dim=-1)
        return torch.einsum("btn,btnd->btd", weights, tokens)

    def _pool_hierarchy(self, tokens: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if self.config.global_pooling == "flat_mean":
            empty = tokens.new_empty(tokens.size(0), tokens.size(1), 0, tokens.size(-1))
            return tokens.mean(dim=2), empty, empty
        if self.config.global_pooling == "flat_attention":
            if self.global_query is None:
                raise RuntimeError("flat-attention global query is not initialized")
            empty = tokens.new_empty(tokens.size(0), tokens.size(1), 0, tokens.size(-1))
            return self._query_pool(tokens, self.global_query), empty, empty
        if self.concept_proj is None or self.category_proj is None or self.global_query is None:
            raise RuntimeError("hierarchy pooling modules are not initialized")

        concept_tokens = []
        for concept_index, concept_id in enumerate(self.unique_concepts.tolist()):
            mask = self.concept_ids == int(concept_id)
            group = tokens[:, :, mask, :]
            if self.concept_queries is None:
                concept_tokens.append(group.mean(dim=2))
            else:
                concept_tokens.append(self._query_pool(group, self.concept_queries[concept_index]))
        concepts = self.concept_proj(torch.stack(concept_tokens, dim=2))

        category_tokens = []
        for category_index, category_id in enumerate(self.unique_categories.tolist()):
            mask = self.concept_category_ids == int(category_id)
            group = concepts[:, :, mask, :]
            if self.category_queries is None:
                category_tokens.append(group.mean(dim=2))
            else:
                category_tokens.append(self._query_pool(group, self.category_queries[category_index]))
        categories = self.category_proj(torch.stack(category_tokens, dim=2))

        query = F.normalize(self.global_query, dim=0)
        scores = torch.einsum("btgd,d->btg", categories, query) / (categories.size(-1) ** 0.5)
        weights = scores.softmax(dim=-1)
        global_token = torch.einsum("btg,btgd->btd", weights, categories)
        return global_token, categories, concepts

    def forward(
        self,
        *,
        value: torch.Tensor,
        observed: torch.Tensor,
        count: torch.Tensor,
        delta: torch.Tensor,
        category_value_id: torch.Tensor,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        tokens = self._variable_tokens(
            value=value,
            observed=observed,
            count=count,
            delta=delta,
            category_value_id=category_value_id,
        )
        global_token, categories, concepts = self._pool_hierarchy(tokens)
        return self.out(global_token), {
            "variable_tokens": tokens,
            "category_tokens": categories,
            "concept_tokens": concepts,
        }


class FlatStructuredMLPEncoder(nn.Module):
    """Encode dense per-hour variables by flattening channels into an MLP.

    This baseline sees the same dynamic per-variable information as HiSAR:
    numeric value, observed mask, recency/delta, within-hour count, and
    categorical value id. It intentionally removes explicit schema embeddings,
    token pooling, concept/category hierarchy, and global-query attention.
    Variable identity is represented only by the fixed slot in the flattened
    tabular vector.
    """

    def __init__(self, *, num_features: int, config: StructuredEncoderConfig) -> None:
        super().__init__()
        self.num_features = int(num_features)
        self.config = config
        self.category_value_emb = (
            nn.Embedding(config.max_category_value_id + 1, config.flat_category_value_dim)
            if config.include_category_value_embedding and config.flat_category_value_dim > 0
            else None
        )

        per_feature_dim = 1  # numeric value
        if config.include_observed_embedding:
            per_feature_dim += 1
        if config.include_delta_feature:
            per_feature_dim += 1
        if config.include_count_feature:
            per_feature_dim += 1
        if self.category_value_emb is not None:
            per_feature_dim += int(config.flat_category_value_dim)
        input_dim = self.num_features * per_feature_dim

        layers: list[nn.Module] = []
        hidden_dim = int(config.flat_hidden_dim)
        depth = max(1, int(config.flat_depth))
        in_dim = input_dim
        for _ in range(depth):
            layers.append(nn.Linear(in_dim, hidden_dim))
            layers.append(nn.GELU())
            layers.append(nn.Dropout(config.dropout))
            in_dim = hidden_dim
        if config.flat_layer_norm:
            layers.append(nn.LayerNorm(hidden_dim))
        layers.append(nn.Linear(hidden_dim, config.latent_dim))
        self.net = nn.Sequential(*layers)

    def forward(
        self,
        *,
        value: torch.Tensor,
        observed: torch.Tensor,
        count: torch.Tensor,
        delta: torch.Tensor,
        category_value_id: torch.Tensor,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        channels = [value.float().unsqueeze(-1)]
        if self.config.include_observed_embedding:
            channels.append(observed.float().clamp(0.0, 1.0).unsqueeze(-1))
        if self.config.include_delta_feature:
            delta_scaled = (
                torch.log1p(delta.float().clamp_min(0.0).clamp_max(self.config.delta_cap_hours))
                / torch.log1p(value.new_tensor(self.config.delta_cap_hours))
            ).unsqueeze(-1)
            channels.append(delta_scaled)
        if self.config.include_count_feature:
            count_scaled = (
                torch.log1p(count.float().clamp_min(0.0).clamp_max(self.config.count_cap))
                / torch.log1p(value.new_tensor(self.config.count_cap))
            ).unsqueeze(-1)
            channels.append(count_scaled)
        if self.category_value_emb is not None:
            category_value_id = category_value_id.long().clamp(0, self.config.max_category_value_id)
            channels.append(self.category_value_emb(category_value_id))

        flat = torch.cat(channels, dim=-1).flatten(start_dim=2)
        latent = self.net(flat)
        empty = latent.new_empty(latent.size(0), latent.size(1), 0, latent.size(-1))
        return latent, {
            "variable_tokens": empty,
            "category_tokens": empty,
            "concept_tokens": empty,
        }


class STraTSEncoder(nn.Module):
    """Flat attention set encoder over per-variable observation tokens.

    A STraTS-style baseline (Tipirneni & Reddy, 2022): each observed variable is
    embedded as a ``(feature-identity, value, time)`` token and the set is fused
    by a plain Transformer with a learned CLS query, then projected to the state
    latent. It consumes the *same dynamic per-variable signals* as HiSAR (numeric
    value, observed mask, recency/delta, within-hour count, categorical value id)
    but intentionally omits the schema-semantic embeddings (concept, category,
    type, role, unit) and the variable->concept->category hierarchy. It therefore
    isolates "our clinical schema + hierarchy" from "a strong flat structured
    encoder": the aggregator is learned self-attention rather than mean pooling.
    """

    def __init__(
        self,
        *,
        feature_ids: torch.Tensor,
        num_total_features: int,
        config: StructuredEncoderConfig,
    ) -> None:
        super().__init__()
        self.config = config
        self.register_buffer("feature_ids", feature_ids.long())

        dim = config.metadata_dim
        self.feature_emb = nn.Embedding(num_total_features, dim)
        self.value_mlp = nn.Sequential(nn.Linear(1, dim), nn.GELU(), nn.Linear(dim, dim))
        self.mask_emb = nn.Embedding(2, dim) if config.include_observed_embedding else None
        self.category_value_emb = (
            nn.Embedding(config.max_category_value_id + 1, dim)
            if config.include_category_value_embedding
            else None
        )
        self.delta_mlp = (
            nn.Sequential(nn.Linear(1, dim), nn.GELU(), nn.Linear(dim, dim))
            if config.include_delta_feature
            else None
        )
        self.count_mlp = (
            nn.Sequential(nn.Linear(1, dim), nn.GELU(), nn.Linear(dim, dim))
            if config.include_count_feature
            else None
        )
        self.token_norm = nn.LayerNorm(dim)
        self.dropout = nn.Dropout(config.dropout)

        self.cls_token = nn.Parameter(torch.randn(1, 1, dim) * 0.02)
        layer = nn.TransformerEncoderLayer(
            d_model=dim,
            nhead=int(config.strats_num_heads),
            dim_feedforward=int(dim * config.strats_mlp_ratio),
            dropout=config.dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(layer, num_layers=max(1, int(config.strats_depth)))
        self.out = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, config.latent_dim))

    def _variable_tokens(
        self,
        *,
        value: torch.Tensor,
        observed: torch.Tensor,
        count: torch.Tensor,
        delta: torch.Tensor,
        category_value_id: torch.Tensor,
    ) -> torch.Tensor:
        value = value.float().unsqueeze(-1)
        base = self.feature_emb(self.feature_ids).unsqueeze(0).unsqueeze(0)
        token = base + self.value_mlp(value)
        if self.mask_emb is not None:
            token = token + self.mask_emb(observed.long().clamp(0, 1))
        if self.category_value_emb is not None:
            category_value_id = category_value_id.long().clamp(0, self.config.max_category_value_id)
            token = token + self.category_value_emb(category_value_id)
        if self.count_mlp is not None:
            count_scaled = (
                torch.log1p(count.float().clamp_min(0.0).clamp_max(self.config.count_cap))
                / torch.log1p(value.new_tensor(self.config.count_cap))
            ).unsqueeze(-1)
            token = token + self.count_mlp(count_scaled)
        if self.delta_mlp is not None:
            delta_scaled = (
                torch.log1p(delta.float().clamp_min(0.0).clamp_max(self.config.delta_cap_hours))
                / torch.log1p(value.new_tensor(self.config.delta_cap_hours))
            ).unsqueeze(-1)
            token = token + self.delta_mlp(delta_scaled)
        return self.dropout(self.token_norm(token))

    def forward(
        self,
        *,
        value: torch.Tensor,
        observed: torch.Tensor,
        count: torch.Tensor,
        delta: torch.Tensor,
        category_value_id: torch.Tensor,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        tokens = self._variable_tokens(
            value=value,
            observed=observed,
            count=count,
            delta=delta,
            category_value_id=category_value_id,
        )
        b, t, n, d = tokens.shape
        seq = tokens.reshape(b * t, n, d)
        cls = self.cls_token.expand(seq.size(0), -1, -1)
        seq = torch.cat([cls, seq], dim=1)
        fused = self.transformer(seq)[:, 0]
        latent = self.out(fused).reshape(b, t, self.config.latent_dim)
        empty = latent.new_empty(b, t, 0, latent.size(-1))
        return latent, {
            "variable_tokens": empty,
            "category_tokens": empty,
            "concept_tokens": empty,
        }


class StructuredDemographicsEncoder(nn.Module):
    """Small admission-demographics encoder without outcome leakage."""

    def __init__(self, latent_dim: int, hidden_dim: int = 256, race_buckets: int = 128) -> None:
        super().__init__()
        self.gender_emb = nn.Embedding(3, hidden_dim)
        self.race_emb = nn.Embedding(race_buckets, hidden_dim)
        self.numeric = nn.Sequential(nn.Linear(2, hidden_dim), nn.GELU(), nn.Linear(hidden_dim, hidden_dim))
        self.out = nn.Sequential(nn.LayerNorm(hidden_dim), nn.Linear(hidden_dim, latent_dim))

    def forward(self, numeric: torch.Tensor, categorical: torch.Tensor) -> torch.Tensor:
        gender = categorical[:, 0].clamp(0, 2)
        race = categorical[:, 1].clamp(0, self.race_emb.num_embeddings - 1)
        h = self.numeric(numeric.float()) + self.gender_emb(gender) + self.race_emb(race)
        return self.out(h)


class StructuredEHRLeWM(nn.Module):
    """Structured clinical encoder plus LeWM-style latent predictor."""

    def __init__(
        self,
        *,
        state_encoder: nn.Module,
        action_encoder: nn.Module,
        demo_encoder: StructuredDemographicsEncoder,
        predictor: nn.Module,
        sigreg: SIGReg | None = None,
        loss_config: StructuredLeWMLossConfig | None = None,
        projector: ProjectionHead | None = None,
        pred_proj: ProjectionHead | None = None,
        action_conditioning: str = "observed",
    ) -> None:
        super().__init__()
        action_conditioning = str(action_conditioning).lower()
        if action_conditioning not in {"observed", "none", "zero", "state_only"}:
            raise ValueError(
                "action_conditioning must be one of observed/none/zero/state_only; "
                f"got {action_conditioning!r}"
            )
        self.state_encoder = state_encoder
        self.action_encoder = action_encoder
        self.demo_encoder = demo_encoder
        self.predictor = predictor
        self.sigreg = sigreg or SIGReg()
        self.loss_config = loss_config or StructuredLeWMLossConfig()
        self.projector = projector
        self.pred_proj = pred_proj
        self.action_conditioning = action_conditioning

    def condition_action_embeddings(self, action_emb: torch.Tensor) -> torch.Tensor:
        """Return action embeddings after applying configured action conditioning."""

        if self.action_conditioning in {"none", "zero", "state_only"}:
            return torch.zeros_like(action_emb)
        return action_emb

    def _prediction_loss(self, pred_emb: torch.Tensor, target_emb: torch.Tensor) -> torch.Tensor:
        if self.loss_config.prediction_loss == "l1":
            return F.l1_loss(pred_emb, target_emb)
        if self.loss_config.prediction_loss == "mse":
            return F.mse_loss(pred_emb, target_emb)
        raise ValueError(f"unknown prediction loss: {self.loss_config.prediction_loss}")

    def encode_state(self, batch: dict[str, torch.Tensor]) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        return self.state_encoder(
            value=batch["state_value"],
            observed=batch["state_observed"],
            count=batch["state_count"],
            delta=batch["state_delta"],
            category_value_id=batch["state_category_value_id"],
        )

    def encode_action(self, batch: dict[str, torch.Tensor]) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        return self.action_encoder(
            value=batch["action_value"],
            observed=batch["action_observed"],
            count=batch["action_count"],
            delta=batch["action_delta"],
            category_value_id=batch["action_category_value_id"],
        )

    def _native_rollout_loss(
        self,
        *,
        state_space: torch.Tensor,
        action_emb: torch.Tensor,
        demo_emb: torch.Tensor,
        context_len: int,
    ) -> torch.Tensor:
        """Short predicted-latent feedback loss, TD-MPC2-style.

        The first context is teacher-forced. Subsequent steps feed the previous
        predicted latent back into the same fixed-size rolling context while
        keeping actions teacher-forced. Future encoder targets are detached by
        default to keep the overshooting branch from moving the encoder targets.
        """

        steps = int(self.loss_config.rollout_steps)
        if steps <= 0 or self.loss_config.rollout_weight <= 0.0:
            return state_space.new_zeros(())
        if context_len < 1:
            raise ValueError(f"context_len must be >= 1 for rollout loss, got {context_len}")
        if state_space.size(1) < context_len + steps:
            raise ValueError(
                "state sequence is too short for rollout loss: "
                f"states={state_space.size(1)} context={context_len} rollout_steps={steps}"
            )
        if action_emb.size(1) < context_len + steps - 1:
            raise ValueError(
                "action sequence is too short for rollout loss: "
                f"actions={action_emb.size(1)} context={context_len} rollout_steps={steps}"
            )

        states_full = state_space[:, :context_len]
        total = state_space.new_zeros(())
        rho = float(self.loss_config.rollout_rho)
        for step in range(steps):
            cur_len = states_full.size(1)
            win_states = states_full[:, cur_len - context_len : cur_len]
            win_actions = action_emb[:, cur_len - context_len : cur_len]
            pred_raw = self.predictor(win_states, win_actions, demo_emb)
            next_pred = pred_raw[:, -1]
            if self.pred_proj is not None:
                next_pred = self.pred_proj(next_pred)
            target = state_space[:, context_len + step]
            if self.loss_config.rollout_target_detach:
                target = target.detach()
            total = total + (rho**step) * self._prediction_loss(next_pred, target)
            states_full = torch.cat([states_full, next_pred.unsqueeze(1)], dim=1)
        return total / float(steps)

    def forward(self, batch: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        demo_emb = self.demo_encoder(batch["demo_numeric"], batch["demo_categorical"])
        state_emb, state_aux = self.encode_state(batch)
        action_emb, action_aux = self.encode_action(batch)
        action_emb = self.condition_action_embeddings(action_emb)
        if state_emb.size(1) < 2:
            raise ValueError("state sequence must contain at least two hours")

        state_space = self.projector(state_emb) if self.projector is not None else state_emb
        rollout_steps = max(0, int(self.loss_config.rollout_steps))
        if rollout_steps > 0:
            if state_space.size(1) <= rollout_steps:
                raise ValueError(
                    "state sequence must contain context plus rollout targets: "
                    f"states={state_space.size(1)} rollout_steps={rollout_steps}"
                )
            one_step_context_len = state_space.size(1) - rollout_steps
        else:
            one_step_context_len = state_space.size(1) - 1

        pred_raw = self.predictor(
            state_space[:, :one_step_context_len],
            action_emb[:, :one_step_context_len],
            demo_emb,
        )
        pred_emb = self.pred_proj(pred_raw) if self.pred_proj is not None else pred_raw
        target_emb = state_space[:, 1 : one_step_context_len + 1]
        pred_loss = self._prediction_loss(pred_emb, target_emb)
        rollout_loss = self._native_rollout_loss(
            state_space=state_space,
            action_emb=action_emb,
            demo_emb=demo_emb,
            context_len=one_step_context_len,
        )

        regularized = state_space
        sigreg_loss = self.sigreg(regularized)
        if self.loss_config.var_weight > 0.0:
            var_loss = variance_hinge(regularized, target_std=self.loss_config.var_target_std)
        else:
            var_loss = regularized.new_zeros(())
        loss = (
            pred_loss
            + self.loss_config.sigreg_weight * sigreg_loss
            + self.loss_config.var_weight * var_loss
            + self.loss_config.rollout_weight * rollout_loss
        )
        return {
            "loss": loss,
            "pred_loss": pred_loss.detach(),
            "rollout_loss": rollout_loss.detach(),
            "sigreg_loss": sigreg_loss.detach(),
            "var_loss": var_loss.detach(),
            "pred_emb": pred_emb,
            "target_emb": target_emb,
            "demo_emb": demo_emb,
            "state_emb": state_space,
            "action_emb": action_emb,
            "state_category_tokens": state_aux["category_tokens"],
            "action_category_tokens": action_aux["category_tokens"],
        }
