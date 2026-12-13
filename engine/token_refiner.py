"""Standalone MiniMax-H3 text token-refiner blocks (no AdaLN or RoPE)."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import torch
import torch.nn.functional as F

from engine.transformer_block import h3_swiglu, rms_norm, qk_rms_norm

Tensor = torch.Tensor
ProjectFn = Callable[[str, Tensor], Tensor]
AttentionFn = Callable[[Tensor, Tensor, Tensor], Tensor]


@dataclass(frozen=True)
class TokenRefinerWeights:
    norm1_weight: Tensor
    norm2_weight: Tensor
    q_norm_weight: Tensor
    k_norm_weight: Tensor


class MiniMaxH3TokenRefinerBlock:
    """One pre-norm text refiner layer using the same H3 projection geometry."""

    def __init__(
        self,
        weights: TokenRefinerWeights,
        project: ProjectFn,
        attention: AttentionFn,
        *,
        heads: int = 56,
        head_dim: int = 128,
        eps: float = 1e-5,
    ):
        self.weights = weights
        self.project = project
        self.attention = attention
        self.heads, self.head_dim, self.eps = heads, head_dim, eps
        if heads * head_dim != 7168:
            raise ValueError("H3 refiner attention width must be 7168")

    def __call__(self, hidden: Tensor) -> Tensor:
        if hidden.ndim != 2 or hidden.shape[-1] != 5376:
            raise ValueError("refiner hidden states must be [text_tokens,5376]")
        n = rms_norm(hidden, self.weights.norm1_weight, self.eps)
        qkv = self.project("qkv", n)
        if qkv.shape != (hidden.shape[0], 21504):
            raise ValueError("refiner QKV projection must return [tokens,21504]")
        q, k, v = qkv.split(7168, dim=-1)
        q = q.reshape(-1, self.heads, self.head_dim)
        k = k.reshape(-1, self.heads, self.head_dim)
        v = v.reshape(-1, self.heads, self.head_dim)
        q = qk_rms_norm(q, self.weights.q_norm_weight, self.eps)
        k = qk_rms_norm(k, self.weights.k_norm_weight, self.eps)
        attended = self.attention(q, k, v).reshape(hidden.shape[0], 7168)
        attended = self.project("attn.out_proj", attended)
        if attended.shape != hidden.shape:
            raise ValueError("refiner attention output must be [tokens,5376]")
        hidden = hidden + attended

        n = rms_norm(hidden, self.weights.norm2_weight, self.eps)
        fc = self.project("mlp.fc1", n)
        if fc.shape != (hidden.shape[0], 28672):
            raise ValueError("refiner SwiGLU fc1 must return [tokens,28672]")
        # Token-refiner FC1 uses the same original H3 GGUF [gate, value] order.
        ff = self.project("mlp.fc2", h3_swiglu(fc))
        if ff.shape != hidden.shape:
            raise ValueError("refiner fc2 must return [tokens,5376]")
        return hidden + ff


class MiniMaxH3TokenRefiner:
    """Two-layer text refiner followed by its final RMSNorm."""

    def __init__(
        self,
        blocks: tuple[MiniMaxH3TokenRefinerBlock, ...],
        final_norm_weight: Tensor,
        *,
        eps: float = 1e-5,
    ):
        if len(blocks) != 2:
            raise ValueError("MiniMax-H3 checkpoint specifies exactly two text-refiner layers")
        self.blocks = blocks
        self.final_norm_weight = final_norm_weight
        self.eps = eps

    def __call__(self, text_hidden: Tensor) -> Tensor:
        if text_hidden.ndim != 2 or text_hidden.shape[-1] != 5376:
            raise ValueError("text refiner input must be [text_tokens,5376]")
        hidden = text_hidden
        for block in self.blocks:
            hidden = block(hidden)
        return rms_norm(hidden, self.final_norm_weight, self.eps)
