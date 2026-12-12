#!/usr/bin/env python3
"""Compact Stage 2 GGUF layout and metadata inventory; no GPU loading or file writes."""
from __future__ import annotations
import json, re
from collections import Counter
from pathlib import Path

GGUF_PATH = Path(r"C:\Users\User\PycharmProjects\pythonProject\models\diffusion_models\minimax_h3_fl2va_hyperflow_flash_14b-Q4_K_M.gguf")
BLOCK_RE = re.compile(r"^blocks\.(\d+)\.(.+)$")

def emit(obj):
    print(json.dumps(obj, separators=(',', ':'), ensure_ascii=False))

def main():
    if not GGUF_PATH.is_file():
        emit({'status':'waiting_for_gguf','file':GGUF_PATH.name}); return 2
    try:
        from gguf import GGUFReader
        reader = GGUFReader(str(GGUF_PATH), mode='r')
        tensors = reader.tensors
        fields = reader.fields
    except Exception as exc:
        emit({'status':'error','stage':'read','error':type(exc).__name__}); return 3

    metadata_keys = [str(k) for k in fields.keys()]
    metadata_families = Counter(k.split('.')[0] for k in metadata_keys)
    tensor_roots, components, quant_by_family = Counter(), Counter(), Counter()
    factorised, non_block_samples = [], []
    block_ids = set()
    for t in tensors:
        name = str(t.name); kind = getattr(t.tensor_type, 'name', str(t.tensor_type))
        m = BLOCK_RE.match(name)
        if m:
            block_ids.add(int(m.group(1))); family = m.group(2).split('.')[0]
            quant_by_family[(family, kind)] += 1
            if (name.endswith('.down.weight') or name.endswith('.up.weight')) and len(factorised) < 10:
                factorised.append({'n':name,'s':[int(x) for x in t.shape],'q':kind})
        else:
            root = name.split('.')[0]; tensor_roots[root] += 1
            if len(non_block_samples) < 8: non_block_samples.append(name)
        parts = name.split('.')
        if len(parts) > 2: components[parts[-2]] += 1
    ids = sorted(block_ids)
    out = {
        'status':'ok','metadata_key_count':len(metadata_keys),
        'metadata_families':dict(metadata_families.most_common(8)),
        'metadata_key_sample':metadata_keys[:12],
        'block_count':len(ids),'block_range':[ids[0],ids[-1]] if ids else [],
        'non_block_roots':dict(tensor_roots.most_common(10)),
        'block_tensor_families':dict(Counter(k for k,_ in quant_by_family).most_common(10)),
        'family_quant_counts':{f'{a}:{b}':v for (a,b),v in quant_by_family.most_common(12)},
        'factorised_sample':factorised,'non_block_name_sample':non_block_samples
    }
    emit(out); return 0

if __name__ == '__main__':
    raise SystemExit(main())