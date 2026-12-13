#!/usr/bin/env python3
"""Stage 86: integrated hybrid-projection block-46 forward using real GGUF weights."""
from __future__ import annotations
import json, time
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from gguf import GGUFReader
from gguf.quants import dequantize

GGUF_PATH = Path(r"C:\Users\User\PycharmProjects\pythonProject\models\diffusion_models\minimax_h3_fl2va_hyperflow_flash_14b-Q4_K_M.gguf")
TOKENS, HIDDEN, HEADS, HD, INNER = 128, 5376, 56, 128, 14336
EPS, ROTARY, FREQ, MODALITIES = 1e-5, 96, 16, 3

def emit(v): print(json.dumps(v, separators=(",", ":"), ensure_ascii=False))

def tensors(reader):
    return {str(t.name): t for t in reader.tensors}

def bf16(ts, name, shape):
    t=ts[name]; raw=np.ascontiguousarray(t.data)
    if raw.dtype != np.uint8 or raw.nbytes != int(np.prod(shape))*2: raise ValueError("BF16 bytes "+name)
    return torch.from_numpy(raw.view("<u2").reshape(shape).copy()).view(torch.bfloat16).to("cuda",dtype=torch.float32)

def dense(ts, name, out_dim, in_dim, qtype):
    t=ts[name]
    if getattr(t.tensor_type,"name",str(t.tensor_type)) != qtype: raise ValueError("quant "+name)
    block=210 if qtype=="Q6_K" else 144
    raw=np.ascontiguousarray(np.asarray(t.data,dtype=np.uint8).reshape(out_dim,-1))
    if raw.nbytes != out_dim*(in_dim//256)*block: raise ValueError("bytes "+name)
    w=dequantize(raw,t.tensor_type).astype(np.float32,copy=False)
    if w.shape != (out_dim,in_dim): raise ValueError("decoded shape "+name+" "+str(w.shape))
    return torch.from_numpy(w.copy()).to("cuda")

def rms(x,w): return x*torch.rsqrt(x.square().mean(-1,keepdim=True)+EPS)*w

def rope(x, cos, sin):
    a,b=x[...,:ROTARY//2],x[...,ROTARY//2:ROTARY]
    r=torch.cat((-b,a),dim=-1)
    return torch.cat((x[...,:ROTARY]*cos[:,None,:]+r*sin[:,None,:],x[...,ROTARY:]),dim=-1)

def main():
    try:
        if not torch.cuda.is_available(): emit({"status":"unavailable"}); return 2
        ts=tensors(GGUFReader(str(GGUF_PATH),mode="r"))
        torch.manual_seed(8601); dev="cuda"
        # Block 46 uses fused QKV/output/FC1 and factorized FC2.
        nw1=bf16(ts,"blocks.46.norm1.weight",(HIDDEN,))
        nw2=bf16(ts,"blocks.46.norm2.weight",(HIDDEN,))
        qw=bf16(ts,"blocks.46.attn.q_norm.weight",(HD,))
        kw=bf16(ts,"blocks.46.attn.k_norm.weight",(HD,))
        aw=bf16(ts,"blocks.46.adaln_proj.linear.weight",(6*MODALITIES*HIDDEN,16))
        ab=bf16(ts,"blocks.46.adaln_proj.linear.bias",(6*MODALITIES*HIDDEN,))
        temb=torch.linspace(-1,1,16,device=dev).reshape(1,16)
        projected=F.linear(F.silu(temb).to(torch.bfloat16),aw.to(torch.bfloat16),ab.to(torch.bfloat16))
        mods=projected.reshape(1,MODALITIES,6,HIDDEN).permute(2,0,1,3).reshape(6,MODALITIES,HIDDEN)
        tags=torch.arange(TOKENS,device=dev)%MODALITIES
        x=torch.randn((TOKENS,HIDDEN),device=dev,dtype=torch.float32)
        torch.cuda.reset_peak_memory_stats()
        start=time.perf_counter()
        h=rms(x,nw1); h=h*(1+mods[1][tags])+mods[0][tags]
        qkv_w=dense(ts,"blocks.46.attn.qkv_proj.weight",21504,HIDDEN,"Q6_K")
        qkv=F.linear(h,qkv_w); del qkv_w
        qv,kv,vv=qkv.split(7168,dim=-1); del qkv
        qv=qv.reshape(TOKENS,HEADS,HD); kv=kv.reshape(TOKENS,HEADS,HD); vv=vv.reshape(TOKENS,HEADS,HD)
        inv=1.0/(10000.0**(torch.arange(0,2*FREQ,2,device=dev,dtype=torch.float32)/(2*FREQ)))
        ids=torch.arange(TOKENS,device=dev,dtype=torch.float32)
        pos=torch.stack((ids%97,(ids//97)%31,(ids//3007)%19),dim=1)
        freq=torch.cat(tuple((pos[:,i:i+1]*inv).squeeze(1) for i in range(3)),dim=-1); freq=torch.cat((freq,freq),dim=-1)
        cos,sin=freq.cos(),freq.sin()
        qv=rope(rms(qv,qw),cos,sin).transpose(0,1).unsqueeze(0)
        kv=rope(rms(kv,kw),cos,sin).transpose(0,1).unsqueeze(0)
        vv=vv.transpose(0,1).unsqueeze(0)
        att=F.scaled_dot_product_attention(qv,kv,vv,is_causal=False).squeeze(0).transpose(0,1).reshape(TOKENS,7168)
        out_w=dense(ts,"blocks.46.attn.out_proj.weight",HIDDEN,7168,"Q6_K")
        h=x+mods[2][tags]*F.linear(att,out_w); del out_w,att
        n=rms(h,nw2); n=n*(1+mods[4][tags])+mods[3][tags]
        f1_w=dense(ts,"blocks.46.mlp.fc1.weight",2*INNER,HIDDEN,"Q6_K")
        packed=F.linear(n,f1_w); del f1_w
        value,gate=packed.chunk(2,dim=-1); del packed
        fc2_down=dense(ts,"blocks.46.mlp.fc2.down.weight",3072,HIDDEN,"Q6_K")
        fc2_up=dense(ts,"blocks.46.mlp.fc2.up.weight",HIDDEN,3072,"Q6_K")
        rank=F.linear(F.silu(gate)*value,fc2_down); del fc2_down,value,gate
        ff=F.linear(rank,fc2_up); del fc2_up,rank
        y=h+mods[5][tags]*ff
        torch.cuda.synchronize(); elapsed=time.perf_counter()-start
        finite=bool(torch.isfinite(y).all().item())
        emit({"status":"ok" if y.shape==(TOKENS,HIDDEN) and finite else "invalid","block":46,"layout":"hybrid_fused_qkv_out_fc1_factorized_fc2","quant":"Q6_K","tokens":TOKENS,"output_shape":list(y.shape),"finite":finite,"elapsed_seconds":round(elapsed,4),"peak_vram_mb":round(torch.cuda.max_memory_allocated()/1048576,2)})
        return 0 if finite else 3
    except Exception as exc:
        emit({"status":"error","stage":"hybrid_block46_integrated_forward","error":type(exc).__name__,"message":str(exc)[-220:].replace("\\n"," ")})
        return 1

if __name__=="__main__": raise SystemExit(main())
