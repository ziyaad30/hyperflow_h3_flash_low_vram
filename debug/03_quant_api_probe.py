#!/usr/bin/env python3
"""Stage 3: probe installed GGUF quant API and packed tensor buffers; read-only."""
from __future__ import annotations
import importlib, inspect, json
from pathlib import Path

GGUF_PATH = Path(r"C:\Users\User\PycharmProjects\pythonProject\models\diffusion_models\minimax_h3_fl2va_hyperflow_flash_14b-Q4_K_M.gguf")

def emit(x): print(json.dumps(x, separators=(',', ':'), ensure_ascii=False))

def describe_callable(obj):
    try: return str(inspect.signature(obj))[:160]
    except Exception: return 'signature_unavailable'

def main():
    if not GGUF_PATH.is_file():
        emit({'status':'waiting_for_gguf','file':GGUF_PATH.name}); return 2
    try:
        import gguf
        from gguf import GGUFReader
        qmod = importlib.import_module('gguf.quants')
        reader = GGUFReader(str(GGUF_PATH), mode='r')
    except Exception as exc:
        emit({'status':'error','stage':'import_or_open','error':type(exc).__name__}); return 3
    api = []
    for name in ('dequantize','GGMLQuantizationType','Q4_K','Q6_K'):
        obj = getattr(qmod, name, None)
        if obj is not None:
            api.append({'name':name,'kind':'callable' if callable(obj) else type(obj).__name__,
                        'signature':describe_callable(obj) if callable(obj) else None})
    samples = {}
    for wanted in ('Q4_K','Q6_K'):
        for t in reader.tensors:
            qname = getattr(t.tensor_type, 'name', str(t.tensor_type))
            if qname != wanted: continue
            try:
                raw = t.data
                samples[wanted] = {'name':str(t.name),'shape':[int(v) for v in t.shape],
                    'raw_shape':list(raw.shape),'raw_dtype':str(raw.dtype),
                    'raw_nbytes':int(raw.nbytes),'tensor_nbytes':int(getattr(t,'n_bytes',raw.nbytes)),
                    'data_offset':int(getattr(t,'data_offset',-1))}
            except Exception as exc:
                samples[wanted] = {'name':str(t.name),'error':type(exc).__name__}
            break
    emit({'status':'ok','gguf_version':getattr(gguf,'__version__',None),
          'quants_module':qmod.__file__,'api':api,'packed_samples':samples})
    return 0

if __name__ == '__main__': raise SystemExit(main())