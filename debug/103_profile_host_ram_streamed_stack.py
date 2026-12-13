#!/usr/bin/env python3
"""Stage 103: profile host RAM while streaming the real 47-block GGUF stack."""
from __future__ import annotations
import ctypes,gc,json,time
from ctypes import wintypes
from pathlib import Path
import torch
from gguf import GGUFReader
from engine.transformer_block import BlockInputs,hyperflow_two_time_embedding
from runtime.h3_transformer_runtime import H3BlockRuntime,build_3axis_rope

GGUF_PATH=Path(r"C:\\Users\\User\\PycharmProjects\\pythonProject\\models\\diffusion_models\\minimax_h3_fl2va_hyperflow_flash_14b-Q4_K_M.gguf")
TOKENS=128
class MEMORYSTATUSEX(ctypes.Structure):
    _fields_=[("dwLength",wintypes.DWORD),("dwMemoryLoad",wintypes.DWORD),
      ("ullTotalPhys",ctypes.c_ulonglong),("ullAvailPhys",ctypes.c_ulonglong),
      ("ullTotalPageFile",ctypes.c_ulonglong),("ullAvailPageFile",ctypes.c_ulonglong),
      ("ullTotalVirtual",ctypes.c_ulonglong),("ullAvailVirtual",ctypes.c_ulonglong),
      ("ullAvailExtendedVirtual",ctypes.c_ulonglong)]
class PROCESS_MEMORY_COUNTERS_EX(ctypes.Structure):
    _fields_=[("cb",wintypes.DWORD),("PageFaultCount",wintypes.DWORD),
      ("PeakWorkingSetSize",ctypes.c_size_t),("WorkingSetSize",ctypes.c_size_t),
      ("QuotaPeakPagedPoolUsage",ctypes.c_size_t),("QuotaPagedPoolUsage",ctypes.c_size_t),
      ("QuotaPeakNonPagedPoolUsage",ctypes.c_size_t),("QuotaNonPagedPoolUsage",ctypes.c_size_t),
      ("PagefileUsage",ctypes.c_size_t),("PeakPagefileUsage",ctypes.c_size_t),
      ("PrivateUsage",ctypes.c_size_t)]
def memory():
    s=MEMORYSTATUSEX(); s.dwLength=ctypes.sizeof(s)
    ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(s))
    p=PROCESS_MEMORY_COUNTERS_EX(); p.cb=ctypes.sizeof(p)
    ctypes.windll.psapi.GetProcessMemoryInfo(ctypes.windll.kernel32.GetCurrentProcess(),ctypes.byref(p),p.cb)
    mb=1048576
    return {"system_used_gb":round((s.ullTotalPhys-s.ullAvailPhys)/mb/1024,2),
      "system_available_gb":round(s.ullAvailPhys/mb/1024,2),
      "process_working_set_gb":round(p.WorkingSetSize/mb/1024,2),
      "process_private_gb":round(p.PrivateUsage/mb/1024,2)}
def emit(x): print(json.dumps(x,separators=(",",":")))
def main():
    try:
        if not torch.cuda.is_available():
            emit({"status":"unavailable","reason":"cuda"}); return 2
        if __import__("os").name!="nt":
            emit({"status":"unavailable","reason":"windows_memory_api"}); return 2
        samples=[{"stage":"before_reader",**memory()}]
        reader=GGUFReader(str(GGUF_PATH),mode="r")
        samples.append({"stage":"after_reader",**memory()})
        tensors={str(t.name):t for t in reader.tensors}
        found=sorted({int(n.split(".")[1]) for n in tensors if n.startswith("blocks.") and n.split(".")[1].isdigit()})
        samples.append({"stage":"after_tensor_index",**memory()})
        if found!=list(range(47)):
            emit({"status":"invalid","block_count":len(found),"memory":samples}); return 3
        torch.manual_seed(10301); device=torch.device("cuda"); pairs=2
        et=torch.randn((pairs,16),device=device); er=torch.randn((pairs,16),device=device)
        temb=hyperflow_two_time_embedding(et,er,0.25)
        hidden=torch.randn((TOKENS,5376),device=device)
        indices=torch.arange(TOKENS,device=device,dtype=torch.long)%(pairs*3)
        pos=torch.arange(TOKENS,device=device); cos,sin=build_3axis_rope(torch.stack((pos,pos%3,pos%2),dim=1))
        started=time.perf_counter(); peak=0
        for count,i in enumerate(found,1):
            runtime=H3BlockRuntime(tensors,i,device,attention_backend="triton")
            hidden=runtime(BlockInputs(hidden,temb,indices,cos,sin))
            torch.cuda.synchronize()
            if hidden.shape!=(TOKENS,5376) or not bool(torch.isfinite(hidden).all().item()):
                emit({"status":"invalid","failed_block":i,"completed":count-1,"memory":samples}); return 4
            peak=max(peak,torch.cuda.max_memory_allocated())
            del runtime; gc.collect(); torch.cuda.empty_cache()
            if count%8==0 or count==47:
                samples.append({"stage":f"after_block_{count}",**memory()})
        emit({"status":"ok","checkpoint_blocks":47,"tokens":TOKENS,
          "attention_backend":"triton_online_softmax_bq4_bk16","finite":True,
          "elapsed_seconds":round(time.perf_counter()-started,3),
          "peak_vram_mb":round(peak/1048576,2),"memory_samples":samples})
        return 0
    except Exception as exc:
        emit({"status":"error","type":type(exc).__name__,"message":str(exc)[-160:]}); return 1
if __name__=="__main__": raise SystemExit(main())
