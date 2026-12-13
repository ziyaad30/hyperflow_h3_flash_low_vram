#!/usr/bin/env python3
"""Stage 95: actual block-10 Q4_K/Q6_K Triton projection parity."""
from __future__ import annotations
import json, time
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from gguf import GGUFReader
from gguf.quants import dequantize
from runtime.h3_block_loader import H3BlockDispatch, apply_linear

GGUF_PATH=Path(r"C:\Users\User\PycharmProjects\pythonProject\models\diffusion_models\minimax_h3_fl2va_hyperflow_flash_14b-Q4_K_M.gguf")
BLOCK=10
TOKENS=6

def emit(x): print(json.dumps(x,separators=(",",":")))

def ref_linear(x,spec):
    def decode(ref,rows,cols):
        raw=np.ascontiguousarray(np.asarray(ref.tensor.data,dtype=np.uint8).reshape(rows,-1))
        return torch.from_numpy(np.asarray(dequantize(raw,ref.tensor.tensor_type),dtype=np.float32).copy()).to(device=x.device,dtype=x.dtype)
    if spec.kind=="dense": return F.linear(x,decode(spec.dense,spec.output_features,spec.input_features))
    mid=F.linear(x,decode(spec.down,spec.rank,spec.input_features))
    return F.linear(mid,decode(spec.up,spec.output_features,spec.rank))

def main():
    try:
        if not torch.cuda.is_available(): emit({"status":"unavailable","reason":"cuda"}); return 2
        reader=GGUFReader(str(GGUF_PATH),mode="r")
        tensors={str(t.name):t for t in reader.tensors}
        dispatch=H3BlockDispatch(tensors,BLOCK)
        torch.manual_seed(9501)
        device="cuda"
        cases=[]
        specs=[]
        if dispatch.qkv_kind=="factorized":
            specs.extend(dispatch.qkv_factors)
        else:
            specs.append(type("S",(),{"name":"qkv","kind":"dense","output_features":21504,"input_features":5376,"dense":dispatch.qkv})())
        specs.extend([dispatch.out,dispatch.fc1,dispatch.fc2])
        torch.cuda.reset_peak_memory_stats()
        start=time.perf_counter()
        for spec in specs:
            x=torch.randn((TOKENS,spec.input_features),device=device,dtype=torch.float32)
            actual=apply_linear(x,spec)
            expected=ref_linear(x,spec)
            err=(actual-expected).abs()
            mx=float(err.max().item())
            rm=float(err.square().mean().sqrt().item())
            ok=mx<=2e-4 and bool(torch.isfinite(actual).all().item())
            cases.append({"name":spec.name,"kind":spec.kind,"quant":spec.dense.quant if spec.kind=="dense" else spec.down.quant,"rank":spec.rank,"max_abs_error":mx,"rmse":rm,"pass":ok})
            if not ok: raise RuntimeError("projection parity failed: "+spec.name)
        torch.cuda.synchronize()
        emit({"status":"ok","block":BLOCK,"tokens":TOKENS,"projections":len(cases),"cases":cases,"elapsed_seconds":round(time.perf_counter()-start,3),"peak_vram_mb":round(torch.cuda.max_memory_allocated()/1048576,2)})
        return 0
    except Exception as exc:
        emit({"status":"error","type":type(exc).__name__,"message":str(exc)[-180:]}); return 1

if __name__=="__main__": raise SystemExit(main())
