#!/usr/bin/env python3
"""Stage 88: integrated block-2 mixed factorized/dense forward using real GGUF weights."""
from __future__ import annotations
import json, time
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from gguf import GGUFReader
from gguf.quants import dequantize

GGUF_PATH = Path(r"C:\Users\User\PycharmProjects\pythonProject\models\diffusion_models\minimax_h3_fl2va_hyperflow_flash_14b-Q4_K_M.gguf")
TOKENS, HIDDEN, HEADS, HD, INNER, RANK = 128, 5376, 56, 128, 14336, 512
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

def dense(ts, name, out_dim, in_dim, qtype):
    t=ts[name]
    if getattr(t.tensor_type,"name",str(t.tensor_type)) != qtype: raise ValueError("quant "+name)
    block=210 if qtype=="Q6_K" else 144
    raw=np.ascontiguousarray(np.asarray(t.data,dtype=np.uint8).reshape(out_dim,-1))
    if raw.nbytes != out_dim*(in_dim//256)*block: raise ValueError("bytes "+name)
    w=dequantize(raw,t.tensor_type).astype(np.float32,copy=False)
    if w.shape != (out_dim,in_dim): raise ValueError("decoded shape "+name+" "+str(w.shape))
    return torch.from_numpy(w.copy()).to("cuda")


def linear(x, pair): return F.linear(F.linear(x,pair[0]),pair[1])

def rms(x,w): return x*torch.rsqrt(x.square().mean(-1,keepdim=True)+EPS)*w

def rope(x, cos, sin):
    a,b=x[...,:ROTARY//2],x[...,ROTARY//2:ROTARY]
    r=torch.cat((-b,a),dim=-1)
    return torch.cat((x[...,:ROTARY]*cos[:,None,:]+r*sin[:,None,:],x[...,ROTARY:]),dim=-1)

def main():
    try:
        if not torch.cuda.is_available(): emit({"status":"unavailable"}); return 2
        ts=tensors(GGUFReader(str(GGUF_PATH),mode="r"))
        torch.manual_seed(8801)
        dev="cuda"
        # Load real block parameters.
        q=factor(ts,"blocks.2.attn.q_proj.",1792,7168,HIDDEN,"Q4_K")
        k=factor(ts,"blocks.2.attn.k_proj.",1792,7168,HIDDEN,"Q4_K")
        v=factor(ts,"blocks.2.attn.v_proj.",1792,7168,HIDDEN,"Q4_K")
        o=factor(ts,"blocks.2.attn.out_proj.",2304,HIDDEN,7168,"Q4_K")
        f1=factor(ts,"blocks.2.mlp.fc1.",3328,2*INNER,HIDDEN,"Q4_K")
        f2=None
        nw1=bf16(ts,"blocks.2.norm1.weight",(HIDDEN,))
        nw2=bf16(ts,"blocks.2.norm2.weight",(HIDDEN,))
        qw=bf16(ts,"blocks.2.attn.q_norm.weight",(HD,))
        kw=bf16(ts,"blocks.2.attn.k_norm.weight",(HD,))
        aw=bf16(ts,"blocks.2.adaln_proj.linear.weight",(6*MODALITIES*HIDDEN,16))
        ab=bf16(ts,"blocks.2.adaln_proj.linear.bias",(6*MODALITIES*HIDDEN,))
        temb=torch.linspace(-1,1,16,device=dev).reshape(1,16)
        projected=F.linear(F.silu(temb).to(torch.bfloat16),aw.to(torch.bfloat16),ab.to(torch.bfloat16))
        # AdaLN stores [timestep, modality, six modulation groups, hidden].
        # Reorder to [group, timestep*modality, hidden], matching Stage 75.
        mods=projected.reshape(1,MODALITIES,6,HIDDEN).permute(2,0,1,3).reshape(6,MODALITIES,HIDDEN)
        # Three modality tags represented in one packed sequence, all at timestep index zero.
        tags=torch.arange(TOKENS,device=dev)%MODALITIES
        x=torch.randn((TOKENS,HIDDEN),device=dev,dtype=torch.float32)
        start=time.perf_counter()
        sh_a,sc_a,ga_a,sh_m,sc_m,ga_m=mods
        idx=tags
        h=rms(x,nw1)
        h=h*(1+sc_a[idx])+sh_a[idx]
        qv=linear(h,q).reshape(TOKENS,HEADS,HD)
        kv=linear(h,k).reshape(TOKENS,HEADS,HD)
        vv=linear(h,v).reshape(TOKENS,HEADS,HD)
        # Deterministic (t,h,w) positions, same 3-axis frequency construction as Stage 56.
        inv=1.0/(10000.0**(torch.arange(0,2*FREQ,2,device=dev,dtype=torch.float32)/(2*FREQ)))
        ids=torch.arange(TOKENS,device=dev,dtype=torch.float32)
        pos=torch.stack((ids%97,(ids//97)%31,(ids//3007)%19),dim=1)
        freq=torch.cat(tuple((pos[:,i:i+1]*inv).squeeze(1) for i in range(3)),dim=-1)
        freq=torch.cat((freq,freq),dim=-1)
        cos,sin=freq.cos(),freq.sin()
        qv=rope(rms(qv,qw),cos,sin).transpose(0,1).unsqueeze(0)
        kv=rope(rms(kv,kw),cos,sin).transpose(0,1).unsqueeze(0)
        vv=vv.transpose(0,1).unsqueeze(0)
        att=F.scaled_dot_product_attention(qv,kv,vv,is_causal=False).squeeze(0).transpose(0,1).reshape(TOKENS,7168)
        h=x+ga_a[idx]*linear(att,o)
        n=rms(h,nw2)
        n=n*(1+sc_m[idx])+sh_m[idx]
        packed=linear(n,f1)
        value,gate=packed.chunk(2,dim=-1)
        fc2_w=dense(ts,"blocks.2.mlp.fc2.weight",HIDDEN,INNER,"Q6_K")
        ff=F.linear(F.silu(gate)*value,fc2_w)
        y=h+ga_m[idx]*ff
        torch.cuda.synchronize()
        elapsed=time.perf_counter()-start
        ok=y.shape==(TOKENS,HIDDEN) and bool(torch.isfinite(y).all().item())
        emit({"status":"ok" if ok else "invalid","block":2,"layout":"factorized_qkv_out_fc1_dense_fc2","tokens":TOKENS,"heads":HEADS,"head_dim":HD,
              "operations":["adaln","norm1","qkv_factorised","qk_rmsnorm","3axis_rope","noncausal_attention",
                            "out_factorised","attention_residual","norm2","swiglu_factorised","mlp_residual"],
              "output_shape":list(y.shape),"finite":bool(torch.isfinite(y).all().item()),
              "elapsed_seconds":round(elapsed,4),"peak_vram_mb":round(torch.cuda.max_memory_allocated()/1048576,2)})
        return 0 if ok else 3
    except Exception as exc:
        emit({"status":"error","stage":"block2_mixed_integrated_forward","error":type(exc).__name__,"message":str(exc)[-240:].replace("\n"," ")})
        return 1

if __name__=="__main__": raise SystemExit(main())
