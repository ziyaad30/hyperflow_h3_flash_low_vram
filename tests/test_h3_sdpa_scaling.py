"""Probe PyTorch SDPA backend selection and scaling for MiniMax-H3.

Run from the repository root:
    python tests/test_h3_sdpa_scaling.py
Optional:
    python tests/test_h3_sdpa_scaling.py --latent-frames 17 --extra-tokens 0
    python tests/test_h3_sdpa_scaling.py --latent-frames 1 --repeats 5

This is attention-only. It does not load the model or touch either VAE.
"""
from __future__ import annotations

import argparse
import gc
import json
import time

import torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel


HEADS = 56
HEAD_DIM = 128
RESOLUTIONS = ((512, 288), (608, 320), (640, 352), (672, 384))
BACKENDS = (
    ("FLASH", SDPBackend.FLASH_ATTENTION),
    ("EFFICIENT", SDPBackend.EFFICIENT_ATTENTION),
    ("CUDNN", SDPBackend.CUDNN_ATTENTION),
    ("MATH", SDPBackend.MATH),
)


def spatial_tokens(width: int, height: int) -> int:
    # Matches h3_request_geometry (/16 latent scale) and H3 (2x2) patchify.
    return (width // 32) * (height // 32)


def sync():
    torch.cuda.synchronize()


def backend_probe(q, k, v, backend):
    params = torch.backends.cuda.SDPAParams(q, k, v, None, 0.0, False, False)
    checks = {
        SDPBackend.FLASH_ATTENTION: torch.backends.cuda.can_use_flash_attention,
        SDPBackend.EFFICIENT_ATTENTION: torch.backends.cuda.can_use_efficient_attention,
        SDPBackend.CUDNN_ATTENTION: torch.backends.cuda.can_use_cudnn_attention,
    }
    fn = checks.get(backend)
    if fn is None:
        return True
    try:
        return bool(fn(params, debug=False))
    except Exception:
        return False


def profile_selected_backend(q, k, v, allow_math):
    # Never let the profiler accidentally launch a huge math-attention matrix.
    try:
        with sdpa_kernel(backends=[
            SDPBackend.FLASH_ATTENTION,
            SDPBackend.EFFICIENT_ATTENTION,
            SDPBackend.CUDNN_ATTENTION,
            *([SDPBackend.MATH] if allow_math else []),
        ]):
            with torch.profiler.profile(
                activities=[torch.profiler.ProfilerActivity.CPU,
                            torch.profiler.ProfilerActivity.CUDA]
            ) as prof:
                out = F.scaled_dot_product_attention(
                    q, k, v, dropout_p=0.0, is_causal=False
                )
                del out
                sync()
        names = sorted({
            event.key for event in prof.key_averages()
            if "scaled_dot_product" in event.key.lower()
            or "flash_attention" in event.key.lower()
            or "efficient_attention" in event.key.lower()
        })
        return names or ["SDPA kernel event not identified"]
    except Exception as exc:
        return [f"profile unavailable: {type(exc).__name__}: {str(exc)[:160]}"]


def benchmark(q, k, v, backend, warmup, repeats):
    try:
        with sdpa_kernel(backends=[backend]):
            for _ in range(warmup):
                out = F.scaled_dot_product_attention(
                    q, k, v, dropout_p=0.0, is_causal=False
                )
                del out
            sync()
            torch.cuda.reset_peak_memory_stats()
            samples = []
            for _ in range(repeats):
                start = time.perf_counter()
                out = F.scaled_dot_product_attention(
                    q, k, v, dropout_p=0.0, is_causal=False
                )
                sync()
                samples.append((time.perf_counter() - start) * 1000)
                del out
            peak = torch.cuda.max_memory_allocated() / (1024 ** 2)
        samples.sort()
        return {"status": "OK", "median_ms": round(samples[len(samples)//2], 2),
                "peak_allocated_mib": round(peak, 1)}
    except Exception as exc:
        return {"status": "UNAVAILABLE", "reason": f"{type(exc).__name__}: {str(exc)[:160]}"}
    finally:
        gc.collect()
        torch.cuda.empty_cache()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--latent-frames", type=int, default=17,
                        help="H3 latent frames (56 output frames maps to 17 here)")
    parser.add_argument("--extra-tokens", type=int, default=0,
                        help="Optional packed audio/text/conditioning rows; 0 isolates video rows")
    parser.add_argument("--dtype", choices=("fp16", "bf16"), default="fp16")
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--math-limit-mib", type=int, default=384,
                        help="Skip math backend if estimated FP32 score matrix exceeds this size")
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise SystemExit("CUDA is not available in this Python environment.")
    if args.latent_frames <= 0 or args.extra_tokens < 0:
        raise SystemExit("latent-frames must be > 0 and extra-tokens must be >= 0")

    device = torch.device("cuda")
    dtype = torch.float16 if args.dtype == "fp16" else torch.bfloat16
    props = torch.cuda.get_device_properties(device)
    print(json.dumps({
        "device": props.name, "compute_capability": f"{props.major}.{props.minor}",
        "torch": torch.__version__, "dtype": str(dtype),
        "heads": HEADS, "head_dim": HEAD_DIM,
        "latent_frames": args.latent_frames, "extra_tokens": args.extra_tokens,
        "note": "attention-only; extra_tokens=0 isolates video rows, not full multimodal sequence"
    }, separators=(",", ":")), flush=True)

    for width, height in RESOLUTIONS:
        per_frame = spatial_tokens(width, height)
        seq = per_frame * args.latent_frames + args.extra_tokens
        score_mib = HEADS * seq * seq * 4 / (1024 ** 2)
        q = torch.randn((1, HEADS, seq, HEAD_DIM), device=device, dtype=dtype)
        k = torch.randn_like(q)
        v = torch.randn_like(q)
        sync()

        supported_fast = [
            backend for _, backend in BACKENDS[:-1]
            if backend_probe(q, k, v, backend)
        ]
        allow_math = score_mib <= args.math_limit_mib
        if supported_fast or allow_math:
            selected = profile_selected_backend(q, k, v, allow_math)
        else:
            selected = ["AUTO_PROFILE_SKIPPED: only math is available and exceeds safety limit"]

        print(json.dumps({
            "resolution": f"{width}x{height}",
            "spatial_tokens_per_latent_frame": per_frame,
            "video_sequence_rows": per_frame * args.latent_frames,
            "sdpa_sequence_rows_tested": seq,
            "estimated_math_score_mib": round(score_mib, 1),
            "auto_selected_kernel": selected
        }, separators=(",", ":")), flush=True)

        for label, backend in BACKENDS:
            if backend == SDPBackend.MATH and not allow_math:
                result = {"status": "SKIPPED", "reason": "estimated math score tensor exceeds safety limit"}
            elif backend != SDPBackend.MATH and backend not in supported_fast:
                result = {"status": "UNSUPPORTED"}
            else:
                result = benchmark(q, k, v, backend, args.warmup, args.repeats)
            print(json.dumps({"backend": label, **result}, separators=(",", ":")), flush=True)

        del q, k, v
        gc.collect()
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
