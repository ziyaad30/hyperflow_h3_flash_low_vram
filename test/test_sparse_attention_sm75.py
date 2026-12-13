"""GPU smoke/throughput test for the H3 Optimizations native sparse kernel.

This is an isolated backend test, not a production integration. It validates:
1. the native INT8 library loads on the local GPU (including SM75);
2. a 100% sparse route matches the native dense INT8 path;
3. a 25% route executes and reports measured latency.

The synthetic sequence uses H3's 56 heads x 128 head dimension. The 25% route
is a kernel throughput probe, not a calibrated H3 video-token route.
"""
from __future__ import annotations

import importlib
import statistics
import sys
from pathlib import Path

import torch


def _load_native_backend():
    repo_root = Path(__file__).resolve().parents[1]
    candidates = (
        repo_root.parent / "custom_nodes" / "H3-Optimizations",
        repo_root.parent / "H3-Optimizations",
        repo_root / "H3-Optimizations",
    )
    for candidate in candidates:
        package_dir = candidate / "h3_optimizations"
        if (package_dir / "native" / "int8_attention.py").is_file():
            sys.path.insert(0, str(candidate))
            try:
                return importlib.import_module(
                    "h3_optimizations.native.int8_attention"
                )
            except ImportError as exc:
                raise ImportError(
                    f"Found H3-Optimizations at {candidate}, but its native "
                    f"attention module could not be imported: {exc}"
                ) from exc

    searched = "\n".join(f"  - {path}" for path in candidates)
    raise FileNotFoundError(
        "H3-Optimizations source not found. Checked:\n" + searched
    )


def _route(native, *, sequence: int, heads: int, keep_fraction: float):
    q_tile = kv_tile = 64
    q_tiles = (sequence + q_tile - 1) // q_tile
    kv_tiles = (sequence + kv_tile - 1) // kv_tile
    keep = max(1, min(kv_tiles, round(kv_tiles * keep_fraction)))
    selected = torch.linspace(
        0, kv_tiles - 1, steps=keep, device="cuda"
    ).round().to(torch.int32).unique(sorted=True)
    if selected.numel() != keep:
        selected = torch.arange(keep, device="cuda", dtype=torch.int32)
    indices = selected.view(1, 1, 1, keep).expand(
        1, heads, q_tiles, keep
    ).contiguous()
    counts = torch.full(
        (1, heads, q_tiles), keep, device="cuda", dtype=torch.int32
    )
    return native.BlockSparseRoute(
        indices=indices,
        counts=counts,
        q_tile=q_tile,
        kv_tile=kv_tile,
        encoding="absolute",
    ), keep / kv_tiles


def _median_ms(fn, repeats: int = 5) -> float:
    samples = []
    for _ in range(2):
        fn()
    torch.cuda.synchronize()
    for _ in range(repeats):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        fn()
        end.record()
        end.synchronize()
        samples.append(start.elapsed_time(end))
    return statistics.median(samples)


def main() -> int:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable; run this test in the CUDA environment.")

    native = _load_native_backend()
    device = torch.device("cuda")
    props = torch.cuda.get_device_properties(device)
    capability = torch.cuda.get_device_capability(device)
    print(
        f"GPU={props.name} | SM={capability[0]}.{capability[1]} | "
        f"torch={torch.__version__} | CUDA={torch.version.cuda}"
    )
    if capability < (7, 5):
        raise RuntimeError(f"Native Kitchen sparse attention needs SM75+; found {capability}.")
    if not native.int8_attention_is_available(device):
        raise RuntimeError("Native INT8 attention library is unavailable on this GPU.")
    if not native.sparse_geometry_is_available(64, 64, device):
        raise RuntimeError("Native 64Q x 64KV sparse geometry failed its GPU self-test.")
    print("NATIVE_SPARSE=AVAILABLE | GEOMETRY=64Qx64KV")

    sequence, heads, head_dim = 2048, 56, 128
    generator = torch.Generator(device=device).manual_seed(20261213)
    q, k, v = (
        torch.randn(
            (1, heads, sequence, head_dim),
            device=device,
            dtype=torch.float16,
            generator=generator,
        ).contiguous()
        for _ in range(3)
    )
    carrier = native.prequantize_int8_attention(q, k, v, cta_k=64)

    dense = native.int8_attention_from_prequantized(carrier)
    full_route, _ = _route(
        native, sequence=sequence, heads=heads, keep_fraction=1.0
    )
    sparse_full = native.block_sparse_int8_attention_from_prequantized(
        carrier, full_route, validate_geometry=True
    )
    torch.cuda.synchronize()
    if not torch.equal(dense, sparse_full):
        max_abs = (dense.float() - sparse_full.float()).abs().max().item()
        raise AssertionError(
            f"100% sparse route differs from native dense output (max_abs={max_abs:.7g})."
        )
    print("FULL_ROUTE_PARITY=PASS")

    sparse_route, actual_density = _route(
        native, sequence=sequence, heads=heads, keep_fraction=0.25
    )
    sparse_out = native.block_sparse_int8_attention_from_prequantized(
        carrier, sparse_route, validate_geometry=True
    )
    torch.cuda.synchronize()
    if not bool(torch.isfinite(sparse_out).all()):
        raise AssertionError("25% sparse route produced non-finite output.")
    dense_ms = _median_ms(lambda: native.int8_attention_from_prequantized(carrier))
    sparse_ms = _median_ms(
        lambda: native.block_sparse_int8_attention_from_prequantized(
            carrier, sparse_route, validate_geometry=True
        )
    )
    speedup = dense_ms / sparse_ms if sparse_ms > 0 else 0.0
    print(
        f"QKV=[1,{heads},{sequence},{head_dim}] fp16 | "
        f"KV_DENSITY={actual_density:.1%} | FINITE=PASS"
    )
    print(
        f"DENSE={dense_ms:.3f}ms | SPARSE={sparse_ms:.3f}ms | "
        f"SPEEDUP={speedup:.2f}x"
    )
    print("NOTE=synthetic kernel test only; not yet wired into the standalone H3 runtime.")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"SPARSE_TEST=FAIL | {type(exc).__name__}: {exc}")
        raise SystemExit(1)
