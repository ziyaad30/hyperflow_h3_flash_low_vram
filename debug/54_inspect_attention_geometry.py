#!/usr/bin/env python3
"""Stage 54: inspect GGUF attention tensor geometry and attention/RoPE metadata."""
from __future__ import annotations
import json
from pathlib import Path
from gguf import GGUFReader

GGUF_PATH = Path(r"C:\\Users\\User\\PycharmProjects\\pythonProject\\models\\diffusion_models\\minimax_h3_fl2va_hyperflow_flash_14b-Q4_K_M.gguf")
KEY_HINTS = ("head", "rope", "rotary", "attention", "attn", "context", "embedding", "layer_norm")
TENSOR_HINTS = ("attn", "rope", "norm")

def clean(value):
    if hasattr(value, "tolist"):
        value = value.tolist()
    if isinstance(value, (bytes, bytearray)):
        return value.decode("utf-8", errors="replace")
    if isinstance(value, (list, tuple)):
        return [clean(x) for x in value]
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return str(value)

def main():
    try:
        reader = GGUFReader(str(GGUF_PATH), mode="r")
        metadata = {}
        for key, field in reader.fields.items():
            low = key.lower()
            if any(h in low for h in KEY_HINTS):
                try:
                    value = field.contents()
                    metadata[key] = clean(value[0] if len(value) == 1 else value)
                except Exception:
                    metadata[key] = {"types":[str(t) for t in field.types],
                                     "parts":[clean(p) for p in field.parts[:4]]}
        tensors = []
        for tensor in reader.tensors:
            name = str(tensor.name)
            low = name.lower()
            if any(h in low for h in TENSOR_HINTS):
                dims = [int(x) for x in tensor.shape]
                if "attn" in low or "rope" in low:
                    tensors.append({"name":name,"gguf_shape":dims,
                                    "logical_shape":list(reversed(dims)),
                                    "type":str(tensor.tensor_type),
                                    "elements":int(tensor.n_elements)})
        print(json.dumps({"status":"ok","metadata":metadata,"attention_tensor_count":len(tensors),
                          "attention_tensors":tensors},separators=(",",":"),ensure_ascii=False))
        return 0
    except Exception as exc:
        print(json.dumps({"status":"error","error":type(exc).__name__,
                          "message":str(exc)[-240:].replace("\\n"," ")},
                         separators=(",",":")))
        return 1

if __name__ == "__main__":
    raise SystemExit(main())
