#!/usr/bin/env python3
"""Stage 7: bounded CUDA linear smoke using small real Q4_K/Q6_K GGUF slices."""
from __future__ import annotations
import json, time
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F

GGUF_PATH = Path(r"C:\Users\User\PycharmProjects\pythonProject\models\diffusion_models\minimax_h3_fl2va_hyperflow_flash_14b-Q4_K_M.gguf")
TARGETS = {
    "Q4_K": {"name":"blocks.10.attn.k_proj.down.weight","rows":32,"blocks":4},
    "Q6_K": {"name":"blocks.0.attn.out_proj.weight","rows":32,"blocks":4},
}
def emit(x): print(json.dumps(x,separators=(",",":"),ensure_ascii=False))

def main():
    if not torch.cuda.is_available():
        emit({"status":"unavailable","reason":"cuda_unavailable"}); return 2
    try:
        from gguf import GGUFReader
        from gguf.quants import dequantize
        reader=GGUFReader(str(GGUF_PATH),mode="r")
    except Exception as exc:
        emit({"status":"error","stage":"gguf_open","error":type(exc).__name__}); return 3
    device=torch.device("cuda:0")
    props=torch.cuda.get_device_properties(device)
    torch.cuda.reset_peak_memory_stats(device)
    results={}
    for qname,cfg in TARGETS.items():
        try:
            t=next(x for x in reader.tensors if str(x.name)==cfg["name"])
            block_bytes=144 if qname=="Q4_K" else 210
            raw=np.asarray(t.data,dtype=np.uint8)
            packed_rows=int(raw.shape[0])
            blocks_per_row=int(raw.shape[1])//block_bytes
            packed=raw.reshape(packed_rows,blocks_per_row,block_bytes)
            packed_sample=np.ascontiguousarray(packed[:cfg["rows"],:cfg["blocks"],:]).reshape(cfg["rows"],-1)
            weight=dequantize(packed_sample,t.tensor_type).copy()
            in_features=int(weight.shape[1])
            x=np.random.default_rng(700+len(qname)).standard_normal((4,in_features),dtype=np.float32)
            cpu_out=F.linear(torch.from_numpy(x),torch.from_numpy(weight))
            torch.cuda.synchronize()
            start=time.perf_counter()
            w_gpu=torch.from_numpy(weight).to(device=device,dtype=torch.float32)
            x_gpu=torch.from_numpy(x).to(device=device,dtype=torch.float32)
            torch.cuda.synchronize()
            transfer_s=time.perf_counter()-start
            start=time.perf_counter()
            y_gpu=F.linear(x_gpu,w_gpu)
            torch.cuda.synchronize()
            compute_s=time.perf_counter()-start
            delta=(y_gpu.cpu()-cpu_out).abs()
            max_error=float(delta.max().item())
            results[qname]={
                "status":"ok" if torch.allclose(y_gpu.cpu(),cpu_out,rtol=1e-4,atol=1e-4) else "mismatch",
                "weight_shape":list(weight.shape),"input_shape":list(x.shape),"output_shape":list(y_gpu.shape),
                "max_abs_error":max_error,"transfer_seconds":round(transfer_s,4),
                "cuda_linear_seconds":round(compute_s,4),"weight_bytes":int(weight.nbytes)
            }
            del packed_sample,weight,x,cpu_out,w_gpu,x_gpu,y_gpu,delta
            torch.cuda.empty_cache()
        except Exception as exc:
            results[qname]={"status":"error","error":type(exc).__name__}
    torch.cuda.synchronize()
    emit({"status":"ok" if all(v.get("status")=="ok" for v in results.values()) else "failed",
          "device":props.name,"vram_total_mb":round(props.total_memory/1048576),
          "peak_allocated_mb":round(torch.cuda.max_memory_allocated(device)/1048576,2),
          "sample_blocks_per_row":4,"sample_rows":32,"results":results})
    return 0 if all(v.get("status")=="ok" for v in results.values()) else 4

if __name__=="__main__": raise SystemExit(main())
