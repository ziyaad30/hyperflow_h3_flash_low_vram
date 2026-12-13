#!/usr/bin/env python3
"""Stage 90 (corrected): derive projection dispatch for all 47 GGUF blocks."""
from __future__ import annotations
import json
from pathlib import Path
from gguf import GGUFReader

GGUF_PATH=Path(r"C:\Users\User\PycharmProjects\pythonProject\models\diffusion_models\minimax_h3_fl2va_hyperflow_flash_14b-Q4_K_M.gguf")
SHARED=("adaln_proj.linear.weight","adaln_proj.linear.bias","norm1.weight","norm2.weight","attn.q_norm.weight","attn.k_norm.weight")

def emit(x): print(json.dumps(x,separators=(",",":")))
def qtype(t): return getattr(t.tensor_type,"name",str(t.tensor_type))
def main():
    try:
        ts={str(t.name):t for t in GGUFReader(str(GGUF_PATH),mode="r").tensors}
        indices=sorted({int(n.split(".")[1]) for n in ts if n.startswith("blocks.") and len(n.split("."))>2 and n.split(".")[1].isdigit()})
        rows=[]; layouts={}
        for i in indices:
            p=f"blocks.{i}."
            fused=p+"attn.qkv_proj.weight" in ts
            qkv_factors=all(p+f"attn.{k}_proj.{part}" in ts for k in ("q","k","v") for part in ("down.weight","up.weight"))
            modes={"qkv":"fused" if fused else "factorized" if qkv_factors else "incomplete"}
            quant={}
            ranks={}
            if fused: quant["qkv"]=qtype(ts[p+"attn.qkv_proj.weight"])
            elif qkv_factors:
                for k in ("q","k","v"):
                    t=ts[p+f"attn.{k}_proj.down.weight"]
                    ranks[k]=int(t.shape[-1]); quant[k]=qtype(t)
            for key,name in (("out","attn.out_proj"),("fc1","mlp.fc1"),("fc2","mlp.fc2")):
                down=p+name+".down.weight"; up=p+name+".up.weight"; dense=p+name+".weight"
                if down in ts and up in ts:
                    modes[key]="factorized"; ranks[key]=int(ts[down].shape[-1]); quant[key]=qtype(ts[down])
                elif dense in ts:
                    modes[key]="dense"; quant[key]=qtype(ts[dense])
                else: modes[key]="missing"
            missing=[x for x in SHARED if p+x not in ts]
            layout="/".join((modes["qkv"],modes["out"],modes["fc1"],modes["fc2"]))
            layouts[layout]=layouts.get(layout,0)+1
            rows.append({"block":i,"layout":layout,"quant":quant,"ranks":ranks,"missing_shared":missing})
        ok=len(indices)==47 and indices==list(range(47)) and all(not r["missing_shared"] and "missing" not in r["layout"] and "incomplete" not in r["layout"] for r in rows)
        emit({"status":"ok" if ok else "invalid","blocks":len(indices),"layout_counts":layouts,"dispatch":rows})
        return 0 if ok else 2
    except Exception as e:
        emit({"status":"error","error":type(e).__name__,"message":str(e)[-160:]})
        return 1
if __name__=="__main__": raise SystemExit(main())
