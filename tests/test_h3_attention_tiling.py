"""Benchmark exact query-tiled H3 attention against full-sequence SDPA.

Query tiling changes only the Q rows processed per call. Every query chunk
still attends to the complete K/V sequence, so this does not introduce a
sparse mask or remove any cross-modal/frame attention.

Run from the repository root:
    python tests/test_h3_attention_tiling.py

Optional:
    python tests/test_h3_attention_tiling.py --latent-frames 1
    python tests/test_h3_attention_tiling.py --repeats 5
"""
from __future__ import annotations

import argparse
import gc
import json
import time

import torch
import torch.nn.functional as F


HEADS = 56
HEAD_DIM = 128
RESOLUTIONS = ((512, 288), (608, 320), (640, 352), (672, 384))
TILE_SIZES = (128, 256, 512, 1024)


def sync():
    torch.cuda.synchronize()


def attention(q, k, v):
    return F.scaled_dot_product_attention(
        q, k, v, dropout_p=0.0, is_causal=False
    )


def full_attention(q, k, v):
    return attention(q, k, v)


def tiled_attention(q, k, v, tile_size):
    # Full K/V are supplied to every query tile: mathematically full attention.
    output = torch.empty_like(q)
    for start in range(0, q.shape[-2], tile_size):
        end = min(start + tile_size, q.shape[-2])
        output[..., start:end, :] = attention(q[..., start:end, :], k, v)
    return output


def timed_run(fn, warmup, repeats):
    for _ in range(warmup):
        result = fn()
        del result
    sync()
    torch.cuda.reset_peak_memory_stats()
    samples = []
    for _ in range(repeats):
        start = time.perf_counter()
        result = fn()
        sync()
        samples.append((time.perf_counter() - start) * 1000)
        del result
    peak = torch.cuda.max_memory_allocated() / (1024 ** 2)
    samples.sort()
    return round(samples[len(samples) // 2], 2), round(peak, 1)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--latent-frames", type=int, default=17)
    parser.add_argument("--extra-tokens", type=int, default=0,
                        help="Optional additional packed rows; 0 isolates video rows")
    parser.add_argument("--dtype", choices=("fp16", "bf16"), default="fp16")
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise SystemExit("CUDA is not available.")
    if args.latent_frames <= 0 or args.extra_tokens < 0:
        raise SystemExit("latent-frames must be > 0 and extra-tokens >= 0")

    dtype = torch.float16 if args.dtype == "fp16" else torch.bfloat16
    props = torch.cuda.get_device_properties("cuda")
    print(json.dumps({
        "device": props.name,
        "compute_capability": f"{props.major}.{props.minor}",
        "torch": torch.__version__,
        "dtype": str(dtype),
        "heads": HEADS,
        "head_dim": HEAD_DIM,
        "latent_frames": args.latent_frames,
        "extra_tokens": args.extra_tokens,
        "method": "query tiling; every query attends to all keys and values"
    }, separators=(",", ":")), flush=True)

    for width, height in RESOLUTIONS:
        tokens_per_frame = (width // 32) * (height // 32)
        seq = tokens_per_frame * args.latent_frames + args.extra_tokens
        q = torch.randn((1, HEADS, seq, HEAD_DIM), device="cuda", dtype=dtype)
        k = torch.randn_like(q)
        v = torch.randn_like(q)
        sync()

        try:
            full_ms, full_peak = timed_run(
                lambda: full_attention(q, k, v), args.warmup, args.repeats
            )
            reference = full_attention(q, k, v)
            sync()
            print(json.dumps({
                "resolution": f"{width}x{height}",
                "tokens_per_latent_frame": tokens_per_frame,
                "sequence_rows": seq,
                "mode": "FULL",
                "median_ms": full_ms,
                "peak_allocated_mib": full_peak
            }, separators=(",", ":")), flush=True)

            for tile in TILE_SIZES:
                try:
                    tiled_ms, tiled_peak = timed_run(
                        lambda: tiled_attention(q, k, v, tile),
                        args.warmup, args.repeats
                    )
                    candidate = tiled_attention(q, k, v, tile)
                    diff = (candidate.float() - reference.float()).abs()
                    max_abs = float(diff.max().item())
                    mean_abs = float(diff.mean().item())
                    del candidate, diff
                    print(json.dumps({
                        "mode": "QUERY_TILED",
                        "tile": tile,
                        "median_ms": tiled_ms,
                        "peak_allocated_mib": tiled_peak,
                        "vs_full_speedup": round(full_ms / tiled_ms, 3),
                        "max_abs_error": round(max_abs, 7),
                        "mean_abs_error": round(mean_abs, 7)
                    }, separators=(",", ":")), flush=True)
                except Exception as exc:
                    print(json.dumps({
                        "mode": "QUERY_TILED",
                        "tile": tile,
                        "status": "FAILED",
                        "error": f"{type(exc).__name__}: {str(exc)[:140]}"
                    }, separators=(",", ":")), flush=True)
            del reference
        finally:
            del q, k, v
            gc.collect()
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
