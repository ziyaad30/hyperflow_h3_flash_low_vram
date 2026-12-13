#!/usr/bin/env python3
"""Stage 92: synthetic integrated MiniMax-H3 HyperFlow block contract."""
from __future__ import annotations
import json
import torch
from engine.transformer_block import (
    BlockInputs, BlockWeights, MiniMaxH3HyperFlowBlock,
    hyperflow_two_time_embedding,
)

def emit(x): print(json.dumps(x, separators=(",", ":")))

def main():
    try:
        torch.manual_seed(92)
        device = "cuda" if torch.cuda.is_available() else "cpu"
        dtype = torch.float32
        tokens, hidden, heads, dim = 8, 5376, 56, 128
        def w(*s): return torch.randn(*s, device=device, dtype=dtype) * 0.01
        weights = BlockWeights(w(18*hidden,16),w(18*hidden),w(hidden),w(hidden),w(dim),w(dim))
        mats = {
            "qkv": w(hidden,3*heads*dim), "attn.out_proj": w(heads*dim,hidden),
            "mlp.fc1": w(hidden,28672), "mlp.fc2": w(14336,hidden),
        }
        def project(name,x): return x @ mats[name]
        def attention(q,k,v):
            scores = torch.einsum("thd,shd->hts",q,k) / (dim ** 0.5)
            probs = scores.softmax(-1)
            return torch.einsum("hts,shd->thd",probs,v)
        def rope(q,k,cos,sin): return q,k
        et, er = w(3,16), w(3,16)
        temb = hyperflow_two_time_embedding(et,er,0.25)
        block = MiniMaxH3HyperFlowBlock(weights,project,attention,rope)
        x = w(tokens,hidden)
        adaln_indices = torch.arange(tokens,device=device) % 9
        y = block(BlockInputs(x,temb,adaln_indices,torch.empty(0,device=device),torch.empty(0,device=device)))
        if y.shape != x.shape or not torch.isfinite(y).all(): raise RuntimeError("invalid block output")
        emit({"status":"ok","device":device,"tokens":tokens,"heads":heads,"head_dim":dim,
              "output_shape":list(y.shape),"finite":True})
        return 0
    except Exception as exc:
        emit({"status":"error","type":type(exc).__name__,"message":str(exc)[-160:]})
        return 1

if __name__ == "__main__": raise SystemExit(main())
