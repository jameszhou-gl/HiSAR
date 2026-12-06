"""Qwen text encoder wrapper with optional LoRA adapters."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import torch
from torch import nn

from ehrwm.models.pooling import last_non_pad_pool


@dataclass(frozen=True)
class QwenEncoderConfig:
    model_name: str = "Qwen/Qwen3-0.6B"
    torch_dtype: str = "bfloat16"
    freeze_base: bool = True
    gradient_checkpointing: bool = True
    lora_enabled: bool = True
    lora_r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    lora_target_modules: list[str] = field(
        default_factory=lambda: ["q_proj", "k_proj", "v_proj", "o_proj"]
    )


def resolve_torch_dtype(name: str) -> torch.dtype:
    if name in {"auto", ""}:
        return torch.bfloat16
    if not hasattr(torch, name):
        raise ValueError(f"Unknown torch dtype: {name}")
    dtype = getattr(torch, name)
    if not isinstance(dtype, torch.dtype):
        raise ValueError(f"Not a torch dtype: {name}")
    return dtype


class QwenTextEncoder(nn.Module):
    """Encode text with Qwen and pool the last non-padding hidden state."""

    def __init__(self, config: QwenEncoderConfig, latent_dim: int | None = None) -> None:
        super().__init__()
        self.config = config
        try:
            from transformers import AutoModelForCausalLM
        except ImportError as exc:
            raise ImportError(
                "QwenTextEncoder requires `transformers`. Install with `pip install -e .[train]`."
            ) from exc

        self.model = AutoModelForCausalLM.from_pretrained(
            config.model_name,
            torch_dtype=resolve_torch_dtype(config.torch_dtype),
        )
        self.model.config.use_cache = False
        hidden_size = int(self.model.config.hidden_size)

        if config.freeze_base:
            for parameter in self.model.parameters():
                parameter.requires_grad = False

        if config.lora_enabled:
            self._enable_lora(config)

        if config.gradient_checkpointing and hasattr(self.model, "gradient_checkpointing_enable"):
            # Frozen base + trainable LoRA + gradient checkpointing needs the
            # input embedding output to require grad; otherwise autograd cannot
            # propagate through the checkpointed segments and LoRA weights
            # silently never update.
            if config.freeze_base and hasattr(self.model, "enable_input_require_grads"):
                self.model.enable_input_require_grads()
            self.model.gradient_checkpointing_enable()

        self.output_dim = hidden_size
        # Keep the projection in float32 for numerical stability; the forward
        # pass casts pooled hidden states up before applying it.
        self.projection: nn.Module = nn.Identity()
        if latent_dim is not None and latent_dim != hidden_size:
            self.projection = nn.Sequential(
                nn.LayerNorm(hidden_size),
                nn.Linear(hidden_size, latent_dim),
            )
            self.output_dim = latent_dim

    def _enable_lora(self, config: QwenEncoderConfig) -> None:
        try:
            from peft import LoraConfig, get_peft_model
        except ImportError as exc:
            raise ImportError(
                "LoRA is enabled but `peft` is missing. Install with `pip install -e .[train]`."
            ) from exc

        peft_config = LoraConfig(
            r=config.lora_r,
            lora_alpha=config.lora_alpha,
            lora_dropout=config.lora_dropout,
            target_modules=config.lora_target_modules,
            bias="none",
            task_type="CAUSAL_LM",
        )
        self.model = get_peft_model(self.model, peft_config)

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor, **kwargs: Any) -> torch.Tensor:
        # We only use the pooled last-token hidden state, never the LM logits.
        # The causal-LM head projects every token over the full vocab (~152k),
        # which is both wasted compute and a huge activation (it OOMs at larger
        # batch sizes). ``logits_to_keep=1`` makes the head materialize logits
        # for a single token only; ``output_hidden_states=True`` still returns
        # the full hidden-state sequence we pool from.
        kwargs.setdefault("logits_to_keep", 1)
        outputs = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            output_hidden_states=True,
            use_cache=False,
            **kwargs,
        )
        pooled = last_non_pad_pool(outputs.hidden_states[-1], attention_mask)
        if isinstance(self.projection, nn.Identity):
            return pooled
        # The projection (LayerNorm + Linear) lives in float32; cast pooled
        # bf16/fp16 activations up to match so we get well-conditioned stats.
        projection_dtype = next(self.projection.parameters()).dtype
        return self.projection(pooled.to(projection_dtype))
