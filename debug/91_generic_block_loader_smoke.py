#!/usr/bin/env python3
"""Stage 91: validate generic block dispatch and execute streamed projections."""
from __future__ import annotations
import json, sys, time
from pathlib import Path
import torch
from gguf import GGUFReader

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from runtime.h3_block_loader import H3BlockDispatch, apply_linear

GGUF_PATH=Path(r"C:\Users\User\PycharmProjects\pythonProject\models\diffusion_models\minimax_h3_fl2va_hyperflow_flash_14b-Q4_K_M.gguf")
CASES=(1,2,3,46)

def emit(x): print(json.dumps(x,separators=(",",":")))

def main():
    try:
        if not torch.cuda.is_available():
            emit({"status":"unavailable","reason":"cuda"}); return 2
        reader=GGUFReader(str(GGUF_PATH),mode="r")
        tensors={str(t.name):t for t in reader.tensors}
        blocks=[H3BlockDispatch(tensors,i) for i in range(47)]
        counts={}
        for b in blocks:
            d=b.describe(); key="/".join((d["qkv"],d["out"],d["fc1"],d["fc2"]))
            counts[key]=counts.get(key,0)+1
        if len(blocks)!=47:
            raise RuntimeError("block dispatch count")
        torch.manual_seed(9101)
        torch.cuda.reset_peak_memory_stats()
        started=time.perf_counter()
        checks=[]
        for index in CASES:
            b=blocks[index]
            x=torch.randn((1,5376),device="cuda",dtype=torch.float32)
            q,k,v=b.project_qkv(x)
            if any(t.shape!=(1,7168) or not torch.isfinite(t).all() for t in (q,k,v)):
                raise RuntimeError(f"block {index} QKV")
            del q,k,v
            out=apply_linear(torch.randn((1,7168),device="cuda"),b.out)
            f1=apply_linear(x,b.fc1)
            f2=apply_linear(torch.randn((1,14336),device="cuda"),b.fc2)
            if out.shape!=(1,5376) or f1.shape!=(1,28672) or f2.shape!=(1,5376):
                raise RuntimeError(f"block {index} projection shape")
            if not all(torch.isfinite(t).all() for t in (out,f1,f2)):
                raise RuntimeError(f"block {index} nonfinite")
            checks.append({"block":index,"qkv":b.qkv_kind,
                "out":b.out.kind,"fc1":b.fc1.kind,"fc2":b.fc2.kind})
            del x,out,f1,f2
            torch.cuda.empty_cache()
        emit({"status":"ok","blocks":len(blocks),"layout_counts":counts,
              "projection_cases":checks,"elapsed_seconds":round(time.perf_counter()-started,3),
              "peak_vram_mb":round(torch.cuda.max_memory_allocated()/1048576,2)})
        return 0
    except Exception as e:
        emit({"status":"error","type":type(e).__name__,"message":str(e)[-180:]})
        return 1

if __name__=="__main__": raise SystemExit(main())
