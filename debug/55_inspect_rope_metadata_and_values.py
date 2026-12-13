#!/usr/bin/env python3
"""Stage 55: inspect GGUF metadata keys and exact RoPE inverse frequencies."""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np
from gguf import GGUFReader

GGUF_PATH = Path(r"C:\Users\User\PycharmProjects\pythonProject\models\diffusion_models\minimax_h3_fl2va_hyperflow_flash_14b-Q4_K_M.gguf")

def clean(x):
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, (bytes, bytearray)):
        return x.decode("utf-8", errors="replace")
    if isinstance(x, (np.integer, np.floating)):
        return x.item()
    if isinstance(x, (list, tuple)):
        return [clean(v) for v in x]
    if isinstance(x, (str, int, float, bool)) or x is None:
        return x
    return str(x)

def main():
    try:
        reader = GGUFReader(str(GGUF_PATH), mode="r")
        keys = sorted(reader.fields.keys())
        selected = {}
        for key, field in reader.fields.items():
            low = key.lower()
            if any(t in low for t in ("minimax", "head", "rope", "rotary", "context", "attention", "attn")):
                item = {"types":[str(t) for t in field.types]}
                try:
                    item["contents"] = clean(field.contents())
                except Exception:
                    item["parts"] = [clean(p) for p in field.parts[:6]]
                selected[key] = item
        rope = {}
        counts = {"qkv_fused_blocks":0,"factorised_qkv_blocks":0,"q_norm":0,"k_norm":0}
        for tensor in reader.tensors:
            name = str(tensor.name)
            if name == "rope.inv_freq":
                arr = np.asarray(tensor.data).reshape(-1)
                rope = {"shape":list(arr.shape),"values":[float(x) for x in arr.tolist()]}
            if name.startswith("blocks.") and ".attn." in name:
                if name.endswith(".attn.qkv_proj.weight"):
                    counts["qkv_fused_blocks"] += 1
                if name.endswith(".attn.q_proj.down.weight"):
                    counts["factorised_qkv_blocks"] += 1
                if name.endswith(".attn.q_norm.weight"):
                    counts["q_norm"] += 1
                if name.endswith(".attn.k_norm.weight"):
                    counts["k_norm"] += 1
        print(json.dumps({"status":"ok","metadata_key_count":len(keys),
            "metadata_keys":keys,"attention_metadata":selected,
            "rope_inv_freq":rope,"attention_block_counts":counts},
            separators=(",",":"),ensure_ascii=False))
        return 0
    except Exception as exc:
        print(json.dumps({"status":"error","error":type(exc).__name__,
            "message":str(exc)[-220:].replace("\n"," ")},separators=(",",":")))
        return 1

if __name__ == "__main__":
    raise SystemExit(main())
