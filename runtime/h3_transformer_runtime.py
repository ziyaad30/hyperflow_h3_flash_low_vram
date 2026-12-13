"""Bind a real GGUF block to the standalone transformer block implementation.

This is the correctness/reference projection path. Quantized projections are
decoded one at a time by h3_block_loader; no merged factor matrices are built.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from engine.transformer_block import (
    BlockInputs, BlockWeights, MiniMaxH3HyperFlowBlock,
)
from runtime.h3_block_loader import H3BlockDispatch, apply_linear
from runtime.h3_triton_attention import triton_attention


def _aux_tensor(ref: Any, shape: tuple[int, ...], device: torch.device,
                host_cache: dict[str, torch.Tensor] | None = None) -> torch.Tensor:
    # Token-refiner weights are materialized once for the refiner lifetime and
    # may omit a reusable cache. Transformer-block dispatches supply one so
    # their host auxiliaries persist across denoising steps.
    if host_cache is None:
        host_cache = {}
    # Decode/copy each small auxiliary from the read-only GGUF mapping once.
    # Keep the host tensor for reuse, but materialize only the active block's
    # CUDA copy. This avoids repeating NumPy conversion and host allocation on
    # every denoising step without pinning all block weights on the GPU.
    value = host_cache.get(ref.name)
    if value is None:
        tensor = ref.tensor
        name = ref.quant
        raw = np.ascontiguousarray(tensor.data)
        count = int(np.prod(shape))
        if name == "BF16":
            if raw.dtype != np.uint8 or raw.nbytes != count * 2:
                raise ValueError(f"{ref.name}: expected {count * 2} BF16 bytes")
            value = torch.from_numpy(
                raw.view("<u2").reshape(shape).copy()
            ).view(torch.bfloat16)
        elif name == "F32":
            value = torch.from_numpy(
                np.asarray(raw, dtype=np.float32).reshape(shape).copy()
            )
        else:
            raise TypeError(f"{ref.name}: unsupported auxiliary dtype {name}")
        host_cache[ref.name] = value
    elif tuple(value.shape) != shape:
        raise ValueError(f"{ref.name}: cached auxiliary shape mismatch")
    return value.to(device=device)


def build_3axis_rope(position_ids: torch.Tensor, *, rope_freq_dim: int = 16,
                     theta: float = 10000.0) -> tuple[torch.Tensor, torch.Tensor]:
    if position_ids.ndim != 2 or position_ids.shape[1] != 3:
        raise ValueError("position_ids must be [tokens,3]")
    positions = position_ids.to(torch.float32)
    inv = 1.0 / (theta ** (
        torch.arange(0, 2 * rope_freq_dim, 2, device=positions.device, dtype=torch.float32)
        / (2 * rope_freq_dim)
    ))
    axes = [(positions[:, i:i+1] * inv).squeeze(1) for i in range(3)]
    freq = torch.cat(axes, dim=-1)
    freq = torch.cat((freq, freq), dim=-1)
    return freq.cos(), freq.sin()


def _apply_3axis_rope(x: torch.Tensor, cos: torch.Tensor,
                      sin: torch.Tensor) -> torch.Tensor:
    rotary = cos.shape[-1]
    if rotary != 96 or sin.shape != cos.shape or x.shape[0] != cos.shape[0]:
        raise ValueError("H3 RoPE expects [tokens,96] cosine/sine tables")
    cos = cos.to(dtype=x.dtype)
    sin = sin.to(dtype=x.dtype)
    first, second = x[..., :rotary // 2], x[..., rotary // 2:rotary]
    rotated = torch.cat((-second, first), dim=-1)
    return torch.cat((
        x[..., :rotary] * cos[:, None, :] + rotated * sin[:, None, :],
        x[..., rotary:],
    ), dim=-1)


class H3BlockRuntime:
    """One real checkpoint block connected to the standalone block forward."""

    def __init__(self, tensors: dict[str, Any], block_index: int,
                 device: str | torch.device = "cuda", attention_backend: str = "sdpa",
                 dispatch: H3BlockDispatch | None = None):
        self.device = torch.device(device)
        self.dispatch = dispatch if dispatch is not None else H3BlockDispatch(tensors, block_index)
        if self.dispatch.block_index != block_index:
            raise ValueError(
                f"dispatch block {self.dispatch.block_index} does not match requested block {block_index}"
            )
        shared = self.dispatch.shared
        hidden, head_dim = 5376, 128
        self.weights = BlockWeights(
            adaln_weight=_aux_tensor(shared["adaln_weight"], (18 * hidden, 16), self.device, self.dispatch.host_auxiliary),
            adaln_bias=_aux_tensor(shared["adaln_bias"], (18 * hidden,), self.device, self.dispatch.host_auxiliary),
            norm1_weight=_aux_tensor(shared["norm1"], (hidden,), self.device, self.dispatch.host_auxiliary),
            norm2_weight=_aux_tensor(shared["norm2"], (hidden,), self.device, self.dispatch.host_auxiliary),
            q_norm_weight=_aux_tensor(shared["q_norm"], (head_dim,), self.device, self.dispatch.host_auxiliary),
            k_norm_weight=_aux_tensor(shared["k_norm"], (head_dim,), self.device, self.dispatch.host_auxiliary),
        )

        # Capture dispatch directly, not self. Capturing self creates a
        # runtime -> block -> project closure -> runtime cycle and delays
        # release of each block's CUDA weights until cyclic garbage collection.
        dispatch = self.dispatch

        def project(name: str, x: torch.Tensor) -> torch.Tensor:
            if name == "qkv":
                return torch.cat(dispatch.project_qkv(x), dim=-1)
            if name == "attn.out_proj":
                return apply_linear(x, dispatch.out)
            if name == "mlp.fc1":
                return apply_linear(x, dispatch.fc1)
            if name == "mlp.fc2":
                return apply_linear(x, dispatch.fc2)
            raise KeyError(f"unknown H3 projection: {name}")

        if attention_backend not in ("sdpa", "triton"):
            raise ValueError("attention_backend must be 'sdpa' or 'triton'")

        backend = attention_backend

        def attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
            if backend == "triton" and q.is_cuda:
                return triton_attention(q, k, v)
            qh = q.permute(1, 0, 2).unsqueeze(0)
            kh = k.permute(1, 0, 2).unsqueeze(0)
            vh = v.permute(1, 0, 2).unsqueeze(0)
            out = F.scaled_dot_product_attention(qh, kh, vh, dropout_p=0.0, is_causal=False)
            return out.squeeze(0).permute(1, 0, 2)

        def rope(q: torch.Tensor, k: torch.Tensor,
                 cos: torch.Tensor, sin: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            return _apply_3axis_rope(q, cos, sin), _apply_3axis_rope(k, cos, sin)

        self.attention_backend = attention_backend
        self.block = MiniMaxH3HyperFlowBlock(
            self.weights, project, attention, rope, heads=56, head_dim=128
        )

    def __call__(self, inputs: BlockInputs) -> torch.Tensor:
        return self.block(inputs)

    def describe(self) -> dict[str, Any]:
        return self.dispatch.describe()
