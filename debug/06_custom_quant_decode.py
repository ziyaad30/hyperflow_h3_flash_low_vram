#!/usr/bin/env python3
"""Stage 6: independent NumPy Q4_K/Q6_K block decoders vs GGUF reference."""
from __future__ import annotations
import json, time
from pathlib import Path

GGUF_PATH = Path(r"C:\Users\User\PycharmProjects\pythonProject\models\diffusion_models\minimax_h3_fl2va_hyperflow_flash_14b-Q4_K_M.gguf")
TARGETS = {'Q4_K':'blocks.10.attn.k_proj.down.weight','Q6_K':'blocks.0.attn.out_proj.weight'}
def emit(x): print(json.dumps(x,separators=(',',':'),ensure_ascii=False))

def scales_min_q4(sc):
    ds=[]; ms=[]
    for j in range(8):
        if j < 4: d=int(sc[j]) & 63; m=int(sc[j+4]) & 63
        else:
            d=(int(sc[j+4]) & 15) | ((int(sc[j-4]) >> 6) << 4)
            m=(int(sc[j+4]) >> 4) | ((int(sc[j]) >> 6) << 4)
        ds.append(d); ms.append(m)
    return ds,ms

def decode_q4(raw, rows, cols):
    block_bytes=144; per_row=cols//256
    packed=np.asarray(raw,dtype=np.uint8).reshape(rows,per_row,block_bytes)
    out=np.empty((rows,cols),dtype=np.float32)
    for r in range(rows):
        for b in range(per_row):
            z=packed[r,b]; d=float(np.frombuffer(z[:2].tobytes(),dtype=np.float16)[0]); dm=float(np.frombuffer(z[2:4].tobytes(),dtype=np.float16)[0])
            ds,ms=scales_min_q4(z[4:16]); q=z[16:144]; dst=out[r,b*256:(b+1)*256]
            for g in range(4):
                lo=q[g*32:(g+1)*32] & 15; hi=q[g*32:(g+1)*32] >> 4
                dst[g*64:g*64+32]=d*ds[g*2]*lo-dm*ms[g*2]
                dst[g*64+32:g*64+64]=d*ds[g*2+1]*hi-dm*ms[g*2+1]
    return out

def decode_q6(raw, rows, cols):
    block_bytes=210; per_row=cols//256
    packed=np.asarray(raw,dtype=np.uint8).reshape(rows,per_row,block_bytes)
    out=np.empty((rows,cols),dtype=np.float32)
    for r in range(rows):
        for b in range(per_row):
            z=packed[r,b]; ql=z[:128]; qh=z[128:192]; sc=z[192:208].view(np.int8)
            d=float(np.frombuffer(z[208:210].tobytes(),dtype=np.float16)[0]); dst=out[r,b*256:(b+1)*256]
            for n in (0,128):
                qlo=ql[n//2:n//2+32]; qhi=ql[n//2+32:n//2+64]; h=qh[n//4:n//4+32]
                for l in range(32):
                    si=l//16; hv=int(h[l]); a=int(qlo[l]); c=int(qhi[l])
                    vals=((a&15)|((hv&3)<<4)-32, (c&15)|(((hv>>2)&3)<<4)-32,
                          (a>>4)|(((hv>>4)&3)<<4)-32, (c>>4)|(((hv>>6)&3)<<4)-32)
                    # Parenthesize the signed 6-bit reconstruction before scaling.
                    vals=(((a&15)|((hv&3)<<4))-32,((c&15)|(((hv>>2)&3)<<4))-32,
                          ((a>>4)|(((hv>>4)&3)<<4))-32,((c>>4)|(((hv>>6)&3)<<4))-32)
                    dst[n+l+0]=d*int(sc[si+0])*vals[0]
                    dst[n+l+32]=d*int(sc[si+2])*vals[1]
                    dst[n+l+64]=d*int(sc[si+4])*vals[2]
                    dst[n+l+96]=d*int(sc[si+6])*vals[3]
    return out

def main():
    if not GGUF_PATH.is_file(): emit({'status':'waiting_for_gguf','file':GGUF_PATH.name}); return 2
    try:
        import numpy as np
        from gguf import GGUFReader
        from gguf.quants import dequantize
        reader=GGUFReader(str(GGUF_PATH),mode='r')
    except Exception as exc: emit({'status':'error','stage':'import_or_open','error':type(exc).__name__}); return 3
    results={}
    for qname,target in TARGETS.items():
        t=next((x for x in reader.tensors if str(x.name)==target),None)
        if t is None: results[qname]={'status':'missing_tensor'}; continue
        try:
            ref=dequantize(t.data,t.tensor_type); rows,cols=ref.shape
            start=time.perf_counter()
            custom=decode_q4(t.data,rows,cols) if qname=='Q4_K' else decode_q6(t.data,rows,cols)
            seconds=time.perf_counter()-start
            delta=np.abs(custom-ref); max_abs=float(delta.max()); rmse=float(np.sqrt(np.mean(delta*delta)))
            results[qname]={'status':'ok' if np.allclose(custom,ref,rtol=1e-6,atol=1e-7) else 'mismatch',
                'shape':[int(rows),int(cols)],'elements':int(custom.size),'max_abs_error':max_abs,
                'rmse':rmse,'custom_seconds':round(seconds,3),
                'reference_finite':bool(np.isfinite(ref).all()),'custom_finite':bool(np.isfinite(custom).all())}
            del ref,custom,delta
        except Exception as exc: results[qname]={'status':'error','error':type(exc).__name__}
    status='ok' if all(v.get('status')=='ok' for v in results.values()) else 'failed'
    emit({'status':status,'device':'cpu','results':results})
    return 0 if status=='ok' else 4

if __name__=='__main__': raise SystemExit(main())