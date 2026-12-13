"""Standalone MiniMax-H3 HyperFlow two-time timestep embeddings.

Matches Diffusers' Timesteps(num_channels=256, flip_sin_to_cos=True,
downscale_freq_shift=0) and TimestepEmbedding(256, 5376, out_dim=16),
without importing Diffusers or HyperFlow.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F


@dataclass(frozen=True)
class TimestepMLPWeights:
    linear1_weight: torch.Tensor   # [5376, 256]
    linear1_bias: torch.Tensor     # [5376]
    linear2_weight: torch.Tensor   # [16, 5376]
    linear2_bias: torch.Tensor     # [16]


@dataclass(frozen=True)
class HyperFlowTimeWeights:
    current: TimestepMLPWeights
    endpoint: TimestepMLPWeights


def sinusoidal_timestep_embedding(
    timesteps: torch.Tensor,
    *,
    embedding_dim: int = 256,
    max_period: int = 10000,
) -> torch.Tensor:
    """Diffusers-compatible unscaled [0,1] timestep projection, ordered cos then sin."""
    if timesteps.ndim != 1:
        raise ValueError("timesteps must be a one-dimensional tensor")
    if embedding_dim <= 0 or embedding_dim % 2:
        raise ValueError("embedding_dim must be a positive even number")
    half = embedding_dim // 2
    exponent = -torch.log(torch.tensor(float(max_period), device=timesteps.device))
    exponent = exponent * torch.arange(half, dtype=torch.float32, device=timesteps.device)
    exponent = exponent / half  # downscale_freq_shift=0
    frequencies = torch.exp(exponent)
    angles = timesteps.float()[:, None] * frequencies[None, :]
    return torch.cat((torch.cos(angles), torch.sin(angles)), dim=-1)


def _timestep_mlp(embedding: torch.Tensor, weights: TimestepMLPWeights) -> torch.Tensor:
    if weights.linear1_weight.ndim != 2 or weights.linear1_weight.shape[1] != embedding.shape[-1]:
        raise ValueError("time_embedder.linear_1 weight must be [hidden,256]")
    if weights.linear1_bias.shape != (weights.linear1_weight.shape[0],):
        raise ValueError("time_embedder.linear_1 bias shape mismatch")
    if weights.linear2_weight.ndim != 2 or weights.linear2_weight.shape[1] != weights.linear1_weight.shape[0]:
        raise ValueError("time_embedder.linear_2 weight shape mismatch")
    if weights.linear2_bias.shape != (weights.linear2_weight.shape[0],):
        raise ValueError("time_embedder.linear_2 bias shape mismatch")
    hidden = F.linear(embedding.to(weights.linear1_weight.dtype),
                      weights.linear1_weight, weights.linear1_bias)
    hidden = F.silu(hidden)
    return F.linear(hidden.to(weights.linear2_weight.dtype),
                    weights.linear2_weight, weights.linear2_bias)


def hyperflow_time_embedding(
    timestep: torch.Tensor,
    endpoint_timestep: torch.Tensor,
    weights: HyperFlowTimeWeights,
    *,
    gate: float = 0.25,
) -> torch.Tensor:
    """Return temb(t,r) = emb_t(t) + gate * (emb_r(r) - emb_t(t)); output [pairs,16]."""
    if timestep.ndim != 1 or endpoint_timestep.shape != timestep.shape:
        raise ValueError("timestep and endpoint_timestep must be equal-length one-dimensional tensors")
    if not torch.isfinite(timestep).all() or not torch.isfinite(endpoint_timestep).all():
        raise ValueError("timesteps must be finite")
    if bool(((timestep < 0) | (timestep > 1)).any()) or bool(
        ((endpoint_timestep < 0) | (endpoint_timestep > 1)).any()
    ):
        raise ValueError("HyperFlow H3 timesteps must be unscaled values in [0,1]")
    t_embed = sinusoidal_timestep_embedding(timestep)
    r_embed = sinusoidal_timestep_embedding(endpoint_timestep)
    emb_t = _timestep_mlp(t_embed, weights.current)
    emb_r = _timestep_mlp(r_embed, weights.endpoint)
    if emb_t.shape != emb_r.shape or emb_t.shape[-1] != 16:
        raise ValueError("current and endpoint timestep MLPs must both return [pairs,16]")
    return emb_t + float(gate) * (emb_r - emb_t)
