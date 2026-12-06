"""Action-conditioned latent trajectory predictors."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn


@dataclass(frozen=True)
class PredictorConfig:
    latent_dim: int = 512
    hidden_dim: int = 512
    depth: int = 4
    num_heads: int = 8
    dropout: float = 0.1
    max_seq_len: int = 73


class ActionConditionedCausalPredictor(nn.Module):
    """Predict next state embeddings from past state/action embeddings."""

    def __init__(self, config: PredictorConfig) -> None:
        super().__init__()
        self.config = config
        self.state_proj = nn.Linear(config.latent_dim, config.hidden_dim)
        self.action_proj = nn.Linear(config.latent_dim, config.hidden_dim)
        self.demo_proj = nn.Linear(config.latent_dim, config.hidden_dim)
        self.pos_embedding = nn.Parameter(torch.randn(1, config.max_seq_len, config.hidden_dim) * 0.02)
        layer = nn.TransformerEncoderLayer(
            d_model=config.hidden_dim,
            nhead=config.num_heads,
            dim_feedforward=4 * config.hidden_dim,
            dropout=config.dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(layer, num_layers=config.depth)
        self.norm = nn.LayerNorm(config.hidden_dim)
        self.output_proj = nn.Linear(config.hidden_dim, config.latent_dim)

    def forward(
        self,
        state_emb: torch.Tensor,
        action_emb: torch.Tensor,
        demographics_emb: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Return one next-state prediction for each input state/action hour."""

        if state_emb.shape != action_emb.shape:
            raise ValueError(
                f"state_emb and action_emb must have identical shape, got "
                f"{state_emb.shape} and {action_emb.shape}"
            )
        x = self.state_proj(state_emb) + self.action_proj(action_emb)
        if demographics_emb is not None:
            x = torch.cat([self.demo_proj(demographics_emb).unsqueeze(1), x], dim=1)
        if x.size(1) > self.pos_embedding.size(1):
            raise ValueError(
                f"sequence length {x.size(1)} exceeds max_seq_len={self.pos_embedding.size(1)}"
            )
        x = x + self.pos_embedding[:, : x.size(1)]
        mask = torch.triu(
            torch.ones(x.size(1), x.size(1), device=x.device, dtype=torch.bool),
            diagonal=1,
        )
        x = self.transformer(x, mask=mask)
        if demographics_emb is not None:
            x = x[:, 1:]
        return self.output_proj(self.norm(x))


@dataclass(frozen=True)
class InterleavedPredictorConfig:
    latent_dim: int = 512
    hidden_dim: int = 512
    depth: int = 4
    num_heads: int = 8
    dropout: float = 0.1
    # Clin-JEPA interleaves state+action as separate tokens, so the sequence is
    # 2*num_steps + 1 (+1 for the demographics global token). With 72-hour
    # windows that is 2*71 + 1 = 143; the paper (Tab. 4) uses 149.
    max_seq_len: int = 149


class BlockCausalInterleavedPredictor(nn.Module):
    """Clin-JEPA-style latent trajectory predictor (paper Eq. 3 / Sec. 3.2).

    Unlike :class:`ActionConditionedCausalPredictor` (which *sums* the projected
    state and action at each hour), this predictor keeps state and action as
    distinct tokens and consumes the interleaved sequence

        [z_d, z_0, u_0, z_1, u_1, ..., z_{N-1}, u_{N-1}]    (length 2N + 1)

    with block-causal attention:

      * the demographics token ``z_d`` (position 0) is globally visible;
      * within an hour block ``(z_t, u_t)`` the two tokens attend bidirectionally
        (so the state position can read its own hour's action);
      * across hour blocks attention is strictly causal.

    The next-state prediction ``z_{t+1}`` is read out from each *state* position,
    matching the objective wiring in :class:`~ehrwm.models.lewm_ehr.EHRLeWM`
    (predict ``state[:, 1:]`` from ``state[:, :-1]`` / ``action[:, :-1]``).
    """

    def __init__(self, config: InterleavedPredictorConfig) -> None:
        super().__init__()
        self.config = config
        # Modality-specific input projections (paper Eq. 4: W_s, W_a, W_d).
        self.state_proj = nn.Linear(config.latent_dim, config.hidden_dim)
        self.action_proj = nn.Linear(config.latent_dim, config.hidden_dim)
        self.demo_proj = nn.Linear(config.latent_dim, config.hidden_dim)
        self.pos_embedding = nn.Parameter(torch.randn(1, config.max_seq_len, config.hidden_dim) * 0.02)
        layer = nn.TransformerEncoderLayer(
            d_model=config.hidden_dim,
            nhead=config.num_heads,
            dim_feedforward=4 * config.hidden_dim,
            dropout=config.dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(layer, num_layers=config.depth)
        self.norm = nn.LayerNorm(config.hidden_dim)
        self.output_proj = nn.Linear(config.hidden_dim, config.latent_dim)

    def _block_causal_mask(self, n_steps: int, device: torch.device) -> torch.Tensor:
        """Bool mask of shape (L, L); ``True`` blocks attention (PyTorch convention).

        Position 0 is the demographics token (block id ``-1``); position ``2t+1``
        is state ``z_t`` and ``2t+2`` is action ``u_t`` (both block id ``t``).
        """

        length = 2 * n_steps + 1
        positions = torch.arange(length, device=device)
        block = torch.full((length,), -1, dtype=torch.long, device=device)
        block[1:] = (positions[1:] - 1) // 2
        is_demo = positions == 0
        # Token->token: causal across hour blocks, bidirectional within a block.
        allowed = block.view(1, length) <= block.view(length, 1)
        # Demographics key is globally visible (and the rule above already limits
        # the demographics *query* row to attend to the demographics token only).
        allowed = allowed | is_demo.view(1, length)
        return ~allowed

    def forward(
        self,
        state_emb: torch.Tensor,
        action_emb: torch.Tensor,
        demographics_emb: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Return one next-state prediction for each input state/action hour."""

        if state_emb.shape != action_emb.shape:
            raise ValueError(
                f"state_emb and action_emb must have identical shape, got "
                f"{state_emb.shape} and {action_emb.shape}"
            )
        if demographics_emb is None:
            raise ValueError("BlockCausalInterleavedPredictor requires demographics_emb")

        batch, n_steps, _ = state_emb.shape
        state_h = self.state_proj(state_emb)
        action_h = self.action_proj(action_emb)
        # Interleave per hour -> [s_0, a_0, s_1, a_1, ...] of length 2N.
        interleaved = torch.stack([state_h, action_h], dim=2).reshape(batch, 2 * n_steps, -1)
        demo_h = self.demo_proj(demographics_emb).unsqueeze(1)
        x = torch.cat([demo_h, interleaved], dim=1)

        if x.size(1) > self.pos_embedding.size(1):
            raise ValueError(
                f"sequence length {x.size(1)} exceeds max_seq_len={self.pos_embedding.size(1)}"
            )
        x = x + self.pos_embedding[:, : x.size(1)]
        mask = self._block_causal_mask(n_steps, x.device)
        x = self.transformer(x, mask=mask)
        x = self.norm(x)
        # Read next-state predictions from the state positions (1, 3, 5, ...).
        state_positions = x[:, 1::2]
        return self.output_proj(state_positions)


@dataclass(frozen=True)
class AdaLNPredictorConfig:
    latent_dim: int = 512
    hidden_dim: int = 512
    depth: int = 4
    num_heads: int = 8
    dropout: float = 0.1
    max_seq_len: int = 73
    mlp_ratio: int = 4


class AdaLNZeroBlock(nn.Module):
    """Causal Transformer block with LeWM-style AdaLN-zero action modulation."""

    def __init__(self, config: AdaLNPredictorConfig) -> None:
        super().__init__()
        dim = config.hidden_dim
        self.norm_attn = nn.LayerNorm(dim, elementwise_affine=False)
        self.norm_mlp = nn.LayerNorm(dim, elementwise_affine=False)
        self.attn = nn.MultiheadAttention(
            dim,
            config.num_heads,
            dropout=config.dropout,
            batch_first=True,
        )
        mlp_hidden = config.mlp_ratio * dim
        self.mlp = nn.Sequential(
            nn.Linear(dim, mlp_hidden),
            nn.GELU(),
            nn.Dropout(config.dropout),
            nn.Linear(mlp_hidden, dim),
            nn.Dropout(config.dropout),
        )
        self.modulation = nn.Sequential(
            nn.SiLU(),
            nn.Linear(dim, 6 * dim),
        )
        nn.init.zeros_(self.modulation[-1].weight)
        nn.init.zeros_(self.modulation[-1].bias)

    @staticmethod
    def modulate(x: torch.Tensor, shift: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
        return x * (1.0 + scale) + shift

    def forward(self, x: torch.Tensor, condition: torch.Tensor, attn_mask: torch.Tensor) -> torch.Tensor:
        shift_attn, scale_attn, gate_attn, shift_mlp, scale_mlp, gate_mlp = self.modulation(
            condition
        ).chunk(6, dim=-1)

        h = self.modulate(self.norm_attn(x), shift_attn, scale_attn)
        attn_out, _ = self.attn(h, h, h, attn_mask=attn_mask, need_weights=False)
        x = x + gate_attn * attn_out

        h = self.modulate(self.norm_mlp(x), shift_mlp, scale_mlp)
        x = x + gate_mlp * self.mlp(h)
        return x


class AdaLNActionConditionedPredictor(nn.Module):
    """LeWM-style predictor: state tokens are modulated by aligned actions.

    This predictor differs from the v8 Clin-JEPA-style interleaved predictor:
    actions are not inserted as separate tokens. The main causal token stream is
    ``[z_d, z_0, z_1, ...]`` and each state token ``z_t`` is conditioned by the
    aligned action embedding ``a_t`` through AdaLN-zero in every block.
    """

    def __init__(self, config: AdaLNPredictorConfig) -> None:
        super().__init__()
        self.config = config
        self.state_proj = nn.Linear(config.latent_dim, config.hidden_dim)
        self.action_proj = nn.Linear(config.latent_dim, config.hidden_dim)
        self.demo_proj = nn.Linear(config.latent_dim, config.hidden_dim)
        self.pos_embedding = nn.Parameter(torch.randn(1, config.max_seq_len, config.hidden_dim) * 0.02)
        self.blocks = nn.ModuleList([AdaLNZeroBlock(config) for _ in range(config.depth)])
        self.norm = nn.LayerNorm(config.hidden_dim)
        self.output_proj = nn.Linear(config.hidden_dim, config.latent_dim)

    @staticmethod
    def _causal_mask(length: int, device: torch.device) -> torch.Tensor:
        return torch.triu(
            torch.ones(length, length, device=device, dtype=torch.bool),
            diagonal=1,
        )

    def forward(
        self,
        state_emb: torch.Tensor,
        action_emb: torch.Tensor,
        demographics_emb: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Return one next-state prediction for each input state/action hour."""

        if state_emb.shape != action_emb.shape:
            raise ValueError(
                f"state_emb and action_emb must have identical shape, got "
                f"{state_emb.shape} and {action_emb.shape}"
            )
        batch, n_steps, _ = state_emb.shape
        x = self.state_proj(state_emb)
        condition = self.action_proj(action_emb)

        if demographics_emb is not None:
            demo_x = self.demo_proj(demographics_emb).unsqueeze(1)
            demo_condition = condition.new_zeros(batch, 1, condition.size(-1))
            x = torch.cat([demo_x, x], dim=1)
            condition = torch.cat([demo_condition, condition], dim=1)

        if x.size(1) > self.pos_embedding.size(1):
            raise ValueError(
                f"sequence length {x.size(1)} exceeds max_seq_len={self.pos_embedding.size(1)}"
            )

        x = x + self.pos_embedding[:, : x.size(1)]
        mask = self._causal_mask(x.size(1), x.device)
        for block in self.blocks:
            x = block(x, condition, mask)
        x = self.norm(x)
        if demographics_emb is not None:
            x = x[:, 1:]
        return self.output_proj(x)
