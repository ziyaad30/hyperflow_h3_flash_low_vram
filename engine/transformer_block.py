"""Standalone MiniMax-H3 HyperFlow FL2VA transformer block math.

Projection execution, rotary embedding and attention are injected so this module
can use the GGUF/Triton backend without importing Diffusers or HyperFlow.
"""
from __future__ import annotations
from dataclasses import dataclass
from typing import Callable
import torch
import torch.nn.functional as F

Tensor = torch.Tensor
ProjectFn = Callable[[str, Tensor], Tensor]
AttentionFn = Callable[[Tensor, Tensor, Tensor], Tensor]
RopeFn = Callable[[Tensor, Tensor, Tensor, Tensor], tuple[Tensor, Tensor]]

@dataclass(frozen=True)
class BlockWeights:
    adaln_weight: Tensor
    adaln_bias: Tensor
    norm1_weight: Tensor
    norm2_weight: Tensor
    q_norm_weight: Tensor
    k_norm_weight: Tensor

@dataclass(frozen=True)
class BlockInputs:
    hidden: Tensor                 # [tokens, 5376]
    temb: Tensor                   # [num_timestep_pairs, 16], two-time embedding
    adaln_indices: Tensor           # [tokens], timestep_index * 3 + modality_tag
    rope_cos: Tensor
    rope_sin: Tensor

def rms_norm(x: Tensor, weight: Tensor, eps: float = 1e-5) -> Tensor:
    xf = x.float()
    inv = torch.rsqrt(xf.square().mean(dim=-1, keepdim=True) + eps)
    return (xf * inv).to(x.dtype) * weight.to(x.dtype)

def qk_rms_norm(x: Tensor, weight: Tensor, eps: float = 1e-5) -> Tensor:
    # x: [tokens, heads, head_dim]
    return rms_norm(x, weight, eps)


def h3_swiglu(x: Tensor) -> Tensor:
    """MiniMax-H3 GGUF FC1 stores the fused SwiGLU halves as [gate, value]."""
    if x.ndim < 1 or x.shape[-1] % 2:
        raise ValueError("H3 SwiGLU input width must be divisible by two")
    gate, value = x.chunk(2, dim=-1)
    return F.silu(gate) * value

def hyperflow_two_time_embedding(emb_t: Tensor, emb_r: Tensor, gate: float) -> Tensor:
    if emb_t.shape != emb_r.shape:
        raise ValueError(f"t/r embedding shape mismatch: {tuple(emb_t.shape)} vs {tuple(emb_r.shape)}")
    return emb_t + gate * (emb_r - emb_t)

def _adaln_modulation_rows(temb: Tensor, weights: BlockWeights,
                           adaln_indices: Tensor, hidden_size: int = 5376) -> Tensor:
    """Compute and select all six modulation rows with one AdaLN projection."""
    if temb.ndim != 2 or temb.shape[-1] != 16:
        raise ValueError("timestep embedding must be [num_timestep_pairs,16]")
    if weights.adaln_weight.shape != (18 * hidden_size, 16):
        raise ValueError("AdaLN weight must have logical shape [18*hidden_size,16]")
    if weights.adaln_bias.numel() != 18 * hidden_size:
        raise ValueError("AdaLN bias must contain 18*hidden_size values")
    if adaln_indices.ndim != 1:
        raise ValueError("adaln_indices must be a flat packed-token index")
    activated = F.silu(temb).to(weights.adaln_weight.dtype)
    bias = weights.adaln_bias.to(weights.adaln_weight.dtype)
    projected = F.linear(activated, weights.adaln_weight, bias)
    projected = projected.reshape(temb.shape[0] * 3, 6, hidden_size)
    return projected.index_select(0, adaln_indices.long())


def adaln_modulate(temb: Tensor, weights: BlockWeights, adaln_indices: Tensor,
                   phase: str, hidden_size: int = 5376) -> tuple[Tensor, Tensor, Tensor]:
    """Project each distinct (t,r) once, then select flattened timestep/modality rows."""
    if phase not in ("msa", "mlp"):
        raise ValueError("phase must be 'msa' or 'mlp'")
    selected = _adaln_modulation_rows(temb, weights, adaln_indices, hidden_size)
    offset = 0 if phase == "msa" else 3
    return selected[:, offset], selected[:, offset + 1], selected[:, offset + 2]

class MiniMaxH3HyperFlowBlock:
    """One retained H3 block; quantized linears/attention are backend callbacks."""
    def __init__(self, weights: BlockWeights, project: ProjectFn,
                 attention: AttentionFn, apply_rope: RopeFn,
                 *, heads: int = 56, head_dim: int = 128, eps: float = 1e-5):
        self.weights, self.project = weights, project
        self.attention, self.apply_rope = attention, apply_rope
        self.heads, self.head_dim, self.eps = heads, head_dim, eps
        if heads * head_dim != 7168:
            raise ValueError("H3 attention geometry must produce 7168 projection features")

    def __call__(self, inputs: BlockInputs) -> Tensor:
        x, temb, indices = inputs.hidden, inputs.temb, inputs.adaln_indices
        if x.ndim != 2 or x.shape[-1] != 5376 or temb.ndim != 2 or temb.shape[-1] != 16:
            raise ValueError("hidden must be [tokens,5376] and temb [timestep_pairs,16]")
        if indices.shape != (x.shape[0],):
            raise ValueError("adaln_indices must contain one flattened timestep/modality index per token")
        if indices.numel() and (int(indices.min()) < 0 or int(indices.max()) >= temb.shape[0] * 3):
            raise ValueError("adaln_indices outside [0, num_timestep_pairs*3)")
        # AdaLN produces all six modulation tensors in one projection. Reuse
        # the selected rows for both attention and MLP instead of projecting
        # the same timestep/modality embeddings twice per transformer block.
        modulation = _adaln_modulation_rows(temb, self.weights, indices)
        shift, scale, gate = modulation[:, 0], modulation[:, 1], modulation[:, 2]
        n = rms_norm(x, self.weights.norm1_weight, self.eps)
        n = n * (1 + scale) + shift
        qkv = self.project("qkv", n)
        if qkv.shape != (x.shape[0], 3 * self.heads * self.head_dim):
            raise ValueError(f"QKV projection returned {tuple(qkv.shape)}")
        q, k, v = qkv.split(self.heads * self.head_dim, dim=-1)
        q = q.reshape(-1, self.heads, self.head_dim)
        k = k.reshape(-1, self.heads, self.head_dim)
        v = v.reshape(-1, self.heads, self.head_dim)
        q = qk_rms_norm(q, self.weights.q_norm_weight, self.eps)
        k = qk_rms_norm(k, self.weights.k_norm_weight, self.eps)
        q, k = self.apply_rope(q, k, inputs.rope_cos, inputs.rope_sin)
        a = self.attention(q, k, v).reshape(x.shape[0], -1)
        a = self.project("attn.out_proj", a)
        if a.shape != x.shape:
            raise ValueError("attention output projection must return [tokens,5376]")
        h = x + gate * a
        shift, scale, gate = modulation[:, 3], modulation[:, 4], modulation[:, 5]
        n = rms_norm(h, self.weights.norm2_weight, self.eps)
        n = n * (1 + scale) + shift
        fc = self.project("mlp.fc1", n)
        if fc.shape[-1] != 28672:
            raise ValueError("H3 SwiGLU fc1 must return 28672 features")
        # The original H3 GGUF stores FC1 halves as [gate, value].
        mlp = h3_swiglu(fc)
        mlp = self.project("mlp.fc2", mlp)
        if mlp.shape != h.shape:
            raise ValueError("MLP fc2 must return [tokens,5376]")
        return h + gate * mlp


class MiniMaxH3HyperFlowTransformer:
    """Logical-index-preserving stack; absent/dropped blocks are identity."""
    def __init__(self, blocks: dict[int, MiniMaxH3HyperFlowBlock],
                 *, logical_block_count: int = 47,
                 dropped_blocks: tuple[int, ...] = ()):
        self.logical_block_count = logical_block_count
        self.dropped_blocks = frozenset(int(i) for i in dropped_blocks)
        if logical_block_count <= 0:
            raise ValueError("logical_block_count must be positive")
        if any(i < 0 or i >= logical_block_count for i in self.dropped_blocks):
            raise ValueError("dropped block index outside logical stack")
        expected = set(range(logical_block_count)) - self.dropped_blocks
        if set(blocks) != expected:
            raise ValueError("block map must contain every retained logical index exactly once")
        self.blocks = dict(blocks)

    def __call__(self, inputs: BlockInputs) -> Tensor:
        hidden = inputs.hidden
        for index in range(self.logical_block_count):
            block = self.blocks.get(index)
            if block is not None:
                block_inputs = BlockInputs(hidden, inputs.temb, inputs.adaln_indices,
                                           inputs.rope_cos, inputs.rope_sin)
                hidden = block(block_inputs)
        return hidden
