"""Bind the two H3 token-refiner layers to GGUF/Triton projections."""
from __future__ import annotations

from typing import Any

import torch
import torch.nn.functional as F

from engine.token_refiner import (
    MiniMaxH3TokenRefiner,
    MiniMaxH3TokenRefinerBlock,
    TokenRefinerWeights,
)
from runtime.h3_block_loader import LinearSpec, _linear_spec, _ref, apply_linear
from runtime.h3_transformer_runtime import _aux_tensor


class H3TokenRefinerRuntime:
    """Standalone GGUF token refiner; its quantized projections are applied on demand."""

    def __init__(
        self,
        tensors: dict[str, Any],
        *,
        device: str | torch.device = "cuda",
        attention_backend: str = "sdpa",
    ):
        self.device = torch.device(device)
        if attention_backend not in ("sdpa", "triton"):
            raise ValueError("attention_backend must be 'sdpa' or 'triton'")
        self.attention_backend = attention_backend
        blocks = []
        for index in range(2):
            prefix = f"token_refiner.blocks.{index}."
            shared = TokenRefinerWeights(
                norm1_weight=_aux_tensor(_ref(tensors, prefix + "norm1.weight"), (5376,), self.device),
                norm2_weight=_aux_tensor(_ref(tensors, prefix + "norm2.weight"), (5376,), self.device),
                q_norm_weight=_aux_tensor(_ref(tensors, prefix + "attn.q_norm.weight"), (128,), self.device),
                k_norm_weight=_aux_tensor(_ref(tensors, prefix + "attn.k_norm.weight"), (128,), self.device),
            )
            fused_name = prefix + "attn.qkv_proj.weight"
            if fused_name in tensors:
                qkv = LinearSpec(
                    "qkv", "dense", 21504, 5376,
                    dense=_ref(tensors, fused_name),
                )
                qkv_factors = None
            else:
                qkv = None
                qkv_factors = tuple(
                    _linear_spec(tensors, prefix, f"attn.{part}_proj", 7168, 5376)
                    for part in ("q", "k", "v")
                )
            out = _linear_spec(tensors, prefix, "attn.out_proj", 5376, 7168)
            fc1 = _linear_spec(tensors, prefix, "mlp.fc1", 28672, 5376)
            fc2 = _linear_spec(tensors, prefix, "mlp.fc2", 5376, 14336)

            def project(name: str, x: torch.Tensor, *, _qkv=qkv, _factors=qkv_factors,
                        _out=out, _fc1=fc1, _fc2=fc2):
                if name == "qkv":
                    if _qkv is not None:
                        return apply_linear(x, _qkv)
                    return torch.cat(tuple(apply_linear(x, spec) for spec in _factors), dim=-1)
                spec = {"attn.out_proj": _out, "mlp.fc1": _fc1, "mlp.fc2": _fc2}.get(name)
                if spec is None:
                    raise KeyError("unknown token-refiner projection: " + name)
                return apply_linear(x, spec)

            def attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
                if self.attention_backend == "triton" and q.is_cuda:
                    from runtime.h3_triton_attention import triton_attention
                    return triton_attention(q, k, v)
                qh = q.permute(1, 0, 2).unsqueeze(0)
                kh = k.permute(1, 0, 2).unsqueeze(0)
                vh = v.permute(1, 0, 2).unsqueeze(0)
                result = F.scaled_dot_product_attention(
                    qh, kh, vh, dropout_p=0.0, is_causal=False
                )
                return result.squeeze(0).permute(1, 0, 2)

            blocks.append(MiniMaxH3TokenRefinerBlock(shared, project, attention))

        final_norm = _aux_tensor(
            _ref(tensors, "token_refiner.final_norm.weight"), (5376,), self.device
        )
        self.refiner = MiniMaxH3TokenRefiner(tuple(blocks), final_norm)

    @torch.no_grad()
    def __call__(self, text_hidden: torch.Tensor) -> torch.Tensor:
        return self.refiner(text_hidden)
