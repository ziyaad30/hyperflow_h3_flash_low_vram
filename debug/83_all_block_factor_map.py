#!/usr/bin/env python3
"""Stage 83: compact all-block factor-rank/type inventory."""
from __future__ import annotations
import json, time
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from gguf import GGUFReader
from gguf.quants import dequantize

GGUF_PATH = Path(r"C:\Users\User\PycharmProjects\pythonProject\models\diffusion_models\minimax_h3_fl2va_hyperflow_flash_14b-Q4_K_M.gguf")
TOKENS, HIDDEN, HEADS, HD, INNER, RANK = 4096, 5376, 56, 128, 14336, 512
EPS, ROTARY, FREQ, MODALITIES = 1e-5, 96, 16, 3

def emit(v): print(json.dumps(v, separators=(",", ":"), ensure_ascii=False))

def tensors(reader):
    return {str(t.name): t for t in reader.tensors}

def bf16(ts, name, shape):
    t=ts[name]; raw=np.ascontiguousarray(t.data)
    if raw.dtype != np.uint8 or raw.nbytes != int(np.prod(shape))*2: raise ValueError("BF16 bytes "+name)
    return torch.from_numpy(raw.view("<u2").reshape(shape).copy()).view(torch.bfloat16).to("cuda",dtype=torch.float32)

def factor(ts, prefix, rank, out_dim, in_dim, qtype):
    def one(suffix, shape):
        t=ts[prefix+suffix]
        if getattr(t.tensor_type,"name",str(t.tensor_type)) != qtype: raise ValueError("quant "+prefix+suffix)
        block=144 if qtype=="Q4_K" else 210
        raw=np.ascontiguousarray(np.asarray(t.data,dtype=np.uint8).reshape(shape[0],-1))
        if raw.nbytes != shape[0]*(shape[1]//256)*block: raise ValueError("bytes "+prefix+suffix)
        w=dequantize(raw,t.tensor_type).astype(np.float32,copy=False)
        return torch.from_numpy(w.copy()).to("cuda")
    return one("down.weight",(rank,in_dim)),one("up.weight",(out_dim,rank))

def linear(x, pair): return F.linear(F.linear(x,pair[0]),pair[1])

def rms(x,w): return x*torch.rsqrt(x.square().mean(-1,keepdim=True)+EPS)*w

def rope(x, cos, sin):
    a,b=x[...,:ROTARY//2],x[...,ROTARY//2:ROTARY]
    r=torch.cat((-b,a),dim=-1)
    return torch.cat((x[...,:ROTARY]*cos[:,None,:]+r*sin[:,None,:],x[...,ROTARY:]),dim=-1)

def main():
    try:
        reader=GGUFReader(str(GGUF_PATH),mode="r")
        ts=tensors(reader)
        blocks={}
        for name,t in ts.items():
            parts=name.split(".")
            if len(parts)<3 or parts[0]!="blocks" or not parts[1].isdigit(): continue
            bi=int(parts[1])
            if bi not in blocks: blocks[bi]={}
            tail=".".join(parts[2:])
            shape=tuple(int(x) for x in t.shape)
            if tail.endswith(".down.weight") or tail.endswith(".up.weight"):
                base=tail.rsplit(".",2)[0]
                blocks[bi].setdefault(base,{})["down" if ".down." in tail else "up"]={"shape":shape,"type":getattr(t.tensor_type,"name",str(t.tensor_type))}
            elif tail in ("norm1.weight","norm2.weight","attn.q_norm.weight","attn.k_norm.weight","adaln_proj.linear.weight","adaln_proj.linear.bias"):
                blocks[bi][tail]={"shape":shape,"type":getattr(t.tensor_type,"name",str(t.tensor_type))}
        signatures={}
        for bi,items in sorted(blocks.items()):
            factors=[]
            for name,pair in sorted(items.items()):
                if isinstance(pair,dict) and "down" in pair and "up" in pair:
                    ds,us=pair["down"]["shape"],pair["up"]["shape"]
                    factors.append((name,ds[0],us[0],pair["down"]["type"],pair["up"]["type"]))
            signature=tuple(factors)
            signatures.setdefault(str(signature),[]).append(bi)
        emit({"status":"ok","block_count":len(blocks),"blocks":sorted(blocks),"signature_groups":[{"blocks":v,"factor_shapes":k} for k,v in signatures.items()]})
        return 0
    except Exception as exc:
        emit({"status":"error","stage":"block_tensor_map","error":type(exc).__name__,"message":str(exc)[-200:].replace("\\n"," ")})
        return 1

if __name__=="__main__": raise SystemExit(main())
