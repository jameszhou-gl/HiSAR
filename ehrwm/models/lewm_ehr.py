"""End-to-end EHR LeWM-style objective."""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn

from ehrwm.models.heads import ProjectionHead
from ehrwm.models.sigreg import SIGReg, variance_hinge


@dataclass(frozen=True)
class EHRLeWMLossConfig:
    prediction_loss: str = "mse"
    sigreg_weight: float = 0.09
    # VICReg-style variance hinge. Defaults are no-op (weight=0) so existing
    # configs/checkpoints behave identically; opt in via YAML loss.var_weight.
    # NOTE: with LeWM-style BatchNorm projector heads enabled the hinge should
    # stay 0 -- the projector is the structural anti-collapse mechanism.
    var_weight: float = 0.0
    var_target_std: float = 1.0


class EHRLeWM(nn.Module):
    """Shared text encoder plus action-conditioned latent predictor.

    When ``projector`` / ``pred_proj`` are provided the model follows the
    official LeWM recipe: SIGReg and the next-embedding prediction loss operate
    in the *projected* embedding space (``projector(encoder(state))``), and the
    predictor output passes through ``pred_proj`` before the loss. Both heads
    carry BatchNorm (see ``ehrwm.models.heads.ProjectionHead``) which is LeWM's
    structural anti-collapse mechanism. When they are ``None`` the model keeps
    the legacy behaviour (SIGReg directly on raw encoder embeddings), so
    existing configs/checkpoints are unaffected.
    """

    def __init__(
        self,
        text_encoder: nn.Module,
        predictor: nn.Module,
        sigreg: SIGReg | None = None,
        loss_config: EHRLeWMLossConfig | None = None,
        projector: ProjectionHead | None = None,
        pred_proj: ProjectionHead | None = None,
    ) -> None:
        super().__init__()
        self.text_encoder = text_encoder
        self.predictor = predictor
        self.sigreg = sigreg or SIGReg()
        self.loss_config = loss_config or EHRLeWMLossConfig()
        self.projector = projector
        self.pred_proj = pred_proj

    def encode_text_batch(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        """Encode either (B, L) or (B, T, L) token tensors."""

        if input_ids.ndim == 2:
            return self.text_encoder(input_ids=input_ids, attention_mask=attention_mask)
        if input_ids.ndim != 3:
            raise ValueError(f"expected token ids with rank 2 or 3, got {input_ids.shape}")
        batch, steps, length = input_ids.shape
        flat_ids = input_ids.reshape(batch * steps, length)
        flat_mask = attention_mask.reshape(batch * steps, length)
        encoded = self.text_encoder(input_ids=flat_ids, attention_mask=flat_mask)
        return encoded.reshape(batch, steps, -1)

    def forward(self, batch: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        """Compute next-state prediction and SIGReg losses.

        Expected batch keys:
          demo_input_ids, demo_attention_mask: (B, L)
          state_input_ids, state_attention_mask: (B, T, L)
          action_input_ids, action_attention_mask: (B, T, L)
        """

        demo_emb = self.encode_text_batch(batch["demo_input_ids"], batch["demo_attention_mask"])
        state_emb = self.encode_text_batch(batch["state_input_ids"], batch["state_attention_mask"])
        action_emb = self.encode_text_batch(batch["action_input_ids"], batch["action_attention_mask"])

        if state_emb.size(1) < 2:
            raise ValueError("state sequence must contain at least two hours")

        # LeWM: SIGReg + prediction operate in the projected ("emb") space. When
        # no projector is configured this is identity and we keep legacy behaviour.
        if self.projector is not None:
            state_space = self.projector(state_emb)
        else:
            state_space = state_emb

        pred_raw = self.predictor(state_space[:, :-1], action_emb[:, :-1], demo_emb)
        pred_emb = self.pred_proj(pred_raw) if self.pred_proj is not None else pred_raw
        # Target carries gradient (no stop-grad) -- end-to-end, LeWM-faithful.
        target_emb = state_space[:, 1:]

        if self.loss_config.prediction_loss == "l1":
            pred_loss = F.l1_loss(pred_emb, target_emb)
        elif self.loss_config.prediction_loss == "mse":
            pred_loss = F.mse_loss(pred_emb, target_emb)
        else:
            raise ValueError(f"unknown prediction loss: {self.loss_config.prediction_loss}")

        if self.projector is not None:
            # Faithful LeWM regularizes the observation embedding space only.
            regularized = state_space
        else:
            regularized = torch.cat(
                [
                    demo_emb.unsqueeze(1),
                    state_emb,
                    action_emb,
                ],
                dim=1,
            )
        sigreg_loss = self.sigreg(regularized)
        if self.loss_config.var_weight > 0.0:
            var_loss = variance_hinge(
                regularized, target_std=self.loss_config.var_target_std
            )
        else:
            var_loss = regularized.new_zeros(())
        loss = (
            pred_loss
            + self.loss_config.sigreg_weight * sigreg_loss
            + self.loss_config.var_weight * var_loss
        )
        return {
            "loss": loss,
            "pred_loss": pred_loss.detach(),
            "sigreg_loss": sigreg_loss.detach(),
            "var_loss": var_loss.detach(),
            "pred_emb": pred_emb,
            "target_emb": target_emb,
            "demo_emb": demo_emb,
            # state_emb is the space SIGReg/prediction live in (projected when a
            # projector is set) so probes measure the right geometry.
            "state_emb": state_space,
            "action_emb": action_emb,
        }
