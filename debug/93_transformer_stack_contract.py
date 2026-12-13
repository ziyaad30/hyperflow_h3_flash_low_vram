#!/usr/bin/env python3
"""Stage 93: synthetic MiniMax-H3 HyperFlow transformer stack contract."""
from __future__ import annotations
import json
import torch
from engine.transformer_block import (
    BlockInputs, BlockWeights, MiniMaxH3HyperFlowBlock,
    MiniMaxH3HyperFlowTransformer, hyperflow_two_time_embedding,
)

def emit(x):
    print(json.dumps(x, separators=(",", ":")))

def main():
    try:
        torch.manual_seed(93)
        device = "cuda" if torch.cuda.is_available() else "cpu"
        tokens, hidden, heads, dim = 4, 5376, 56, 128
        def w(*shape):
            return torch.randn(*shape, device=device, dtype=torch.float32) * 0.01
        weights = BlockWeights(w(18*hidden,16), w(18*hidden), w(hidden), w(hidden), w(dim), w(dim))
        mats = {
            "qkv": w(hidden,3*heads*dim),
            "attn.out_proj": w(heads*dim,hidden),
            "mlp.fc1": w(hidden,28672),
            "mlp.fc2": w(14336,hidden),
        }
        def project(name,x): return x @ mats[name]
        def attention(q,k,v):
            scores = torch.einsum("thd,shd->hts",q,k) / (dim ** 0.5)
            return torch.einsum("hts,shd->thd",scores.softmax(-1),v)
        def rope(q,k,cos,sin):
            if cos.numel() or sin.numel():
                raise ValueError("test expects explicit empty RoPE placeholders")
            return q,k
        block = MiniMaxH3HyperFlowBlock(weights,project,attention,rope)
        et, er = w(2,16), w(2,16)
        temb = hyperflow_two_time_embedding(et,er,0.25)
        x = w(tokens,hidden)
        adaln_indices = torch.arange(tokens,device=device)
        inputs = BlockInputs(x,temb,adaln_indices,torch.empty(0,device=device),torch.empty(0,device=device))
        stack = MiniMaxH3HyperFlowTransformer(
            {0:block,2:block}, logical_block_count=3, dropped_blocks=(1,)
        )
        y = stack(inputs)
        if y.shape != x.shape or not torch.isfinite(y).all():
            raise RuntimeError("invalid transformer stack output")
        emit({"status":"ok","device":device,"logical_blocks":3,"retained":2,
              "dropped":[1],"tokens":tokens,"output_shape":list(y.shape),"finite":True})
        return 0
    except Exception as exc:
        emit({"status":"error","type":type(exc).__name__,"message":str(exc)[-160:]})
        return 1

if __name__ == "__main__":
    raise SystemExit(main())
