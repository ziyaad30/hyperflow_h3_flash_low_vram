"""Standalone Veda SM75 CUDA sparse-attention probe for MiniMax-H3.

This is an isolated kernel feasibility test. It reuses Veda's hand-written
SM75 DP4A CUDA kernel and its INT8 Q/K quantisation, but deliberately does
NOT import ComfyUI or HyperFlow.

Routing is a deterministic pooled-QK proxy, not Veda's learned predictor.
The purpose is to measure whether the SM75 CUDA kernel itself can beat the
current dense SDPA path on this GPU before porting predictor/layout code.

Run:
  python tests/test_veda_sm75_attention.py
  python tests/test_veda_sm75_attention.py --width 672 --height 384
  python tests/test_veda_sm75_attention.py --all-resolutions

Requires: CUDA-enabled PyTorch, CUDA Toolkit (nvcc), and MSVC Build Tools.
The first run downloads the pinned Veda .cu source and compiles it once.
"""

from __future__ import annotations

import argparse
import os
import statistics
import subprocess
import sys
import tempfile
import urllib.request
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.cpp_extension import CUDA_HOME, load


VEDA_COMMIT = "3b80fa7ea6be54e44dcbf912610024eac21c0b6a"
VEDA_SOURCE_URL = (
    "https://raw.githubusercontent.com/kanglehao/"
    "Veda-on-ComfyUI-sm75-2080ti/"
    f"{VEDA_COMMIT}/veda_comfy/kernels/sage_cuda/src/sparse_int8_cuda.cu"
)
TILE = 128
KEY_BLOCK = 64
HEAD_DIM = 128
LOG2E = 1.4426950408889634
DEFAULT_RESOLUTIONS = ((640, 352),)
ALL_RESOLUTIONS = ((512, 288), (608, 320), (640, 352), (672, 384))


def fail(message: str, code: int = 1) -> None:
    print(f"ERROR: {message}")
    raise SystemExit(code)


def initialize_msvc_environment() -> None:
    """Run the same vcvars64.bat used by the VS Developer Command Prompt."""
    vcvars = Path(
        r"C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools"
        r"\VC\Auxiliary\Build\vcvars64.bat"
    )
    if not vcvars.is_file():
        fail(f"Visual Studio x64 environment script not found: {vcvars}")

    # Avoid passing an embedded quoted batch path through CreateProcess'
    # argv quoting. That turns the quotes into literal backslash-quote
    # characters for cmd.exe on some Python/Windows combinations.
    # Put the ordinary CALL command in a temporary .cmd file instead.
    bootstrap_dir = Path(tempfile.gettempdir())
    bootstrap = bootstrap_dir / f"veda_msvc_env_{os.getpid()}.cmd"
    try:
        bootstrap.write_text(
            "@echo off\r\n"
            f'call "{vcvars}" x64 >nul\r\n'
            "if errorlevel 1 exit /b %errorlevel%\r\n"
            "set\r\n",
            encoding="utf-8",
        )
        result = subprocess.run(
            ["cmd.exe", "/d", "/c", str(bootstrap)],
            capture_output=True,
            text=True,
            check=True,
        )
    except (OSError, subprocess.CalledProcessError) as exc:
        detail = ""
        if isinstance(exc, subprocess.CalledProcessError):
            detail = (exc.stderr or exc.stdout or "").strip().splitlines()[-3:]
            detail = " | ".join(detail)
        fail(f"Could not initialise Visual Studio environment: {exc} {detail}")
    finally:
        try:
            bootstrap.unlink(missing_ok=True)
        except OSError:
            pass

    for line in result.stdout.splitlines():
        if line.startswith("=") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ[key] = value

    where_exe = Path(os.environ.get("WINDIR", r"C:\Windows")) / "System32" / "where.exe"
    check = subprocess.run(
        [str(where_exe), "cl.exe"],
        capture_output=True,
        text=True,
    )
    if check.returncode != 0:
        fail("vcvars64.bat ran, but where.exe still cannot find cl.exe.")

    compiler = check.stdout.strip().splitlines()[0]
    print(f"MSVC compiler ready: {compiler}")

def load_veda_kernel():
    if not torch.cuda.is_available():
        fail("CUDA is unavailable in this PyTorch environment.")
    initialize_msvc_environment()
    if CUDA_HOME is None:
        fail("CUDA Toolkit / nvcc not found. PyTorch CUDA alone is not enough.")
    capability = torch.cuda.get_device_capability()
    if capability != (7, 5):
        fail(f"This probe targets SM75 exactly; detected SM{capability[0]}{capability[1]}.")

    cache = Path(tempfile.gettempdir()) / "veda_sm75_probe"
    cache.mkdir(parents=True, exist_ok=True)
    source = cache / "sparse_int8_cuda.cu"
    if not source.exists() or source.stat().st_size < 10000:
        print("Fetching pinned Veda SM75 CUDA source...")
        try:
            urllib.request.urlretrieve(VEDA_SOURCE_URL, source)
        except Exception as exc:
            fail(f"Could not fetch Veda CUDA source: {type(exc).__name__}: {exc}")

    version = torch.__version__.split("+")[0].replace(".", "_")
    name = f"veda_sm75_dp4a_{version}"
    build_dir = cache / "build"
    build_dir.mkdir(exist_ok=True)
    print("Compiling Veda DP4A kernel for sm_75 (first run only)...")
    try:
        return load(
            name=name,
            sources=[str(source)],
            build_directory=str(build_dir),
            extra_cuda_cflags=[
                "-O3",
                "-DUSE_CUDA=1",
                "-Xcompiler=/Zc:preprocessor",
                "-gencode=arch=compute_75,code=sm_75",
            ],
            with_cuda=True,
            verbose=False,
        )
    except Exception as exc:
        lines = str(exc).splitlines()
        brief = "\n".join(lines[-8:])
        fail(f"CUDA extension build failed:\n{brief}")


@torch.no_grad()
def quantize(x: torch.Tensor, block: int, pre_scale: float = 1.0):
    slots, heads, dim = x.shape
    xv = (x.float() * pre_scale).view(slots // block, block, heads, dim)
    scale = xv.abs().amax(dim=(1, 3)) / 127.0
    scale = torch.where(scale > 0, scale, torch.ones_like(scale))
    q = xv / scale[:, None, :, None]
    q = q + 0.5 * torch.sign(q)
    return (
        q.to(torch.int8).view(slots, heads, dim).contiguous(),
        scale.t().contiguous(),
    )


@torch.no_grad()
def pack_indices(selected_tiles: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    # One Veda routing tile is 128 rows; its CUDA kernel consumes 64-row blocks.
    # [H, Qtiles, keep] -> [H, Qtiles, keep*2]
    heads, qtiles, keep = selected_tiles.shape
    offsets = torch.tensor((0, 1), device=selected_tiles.device, dtype=torch.int32)
    index = (
        selected_tiles.to(torch.int32).unsqueeze(-1) * 2 + offsets
    ).reshape(heads, qtiles, keep * 2).contiguous()
    count = torch.full(
        (heads, qtiles), keep * 2, device=selected_tiles.device, dtype=torch.int32
    )
    return index, count


@torch.no_grad()
def pooled_qk_routes(q: torch.Tensor, k: torch.Tensor, real_rows: int,
                     keep_tiles: int) -> torch.Tensor:
    """Fast proxy routing; intentionally not Veda's learned predictor."""
    padded_rows, heads, dim = q.shape
    qtiles = padded_rows // TILE
    qv = q.view(qtiles, TILE, heads, dim)
    kv = k.view(qtiles, TILE, heads, dim)
    counts = torch.clamp(real_rows - torch.arange(
        qtiles, device=q.device
    ) * TILE, min=0, max=TILE).float()
    qmean = qv.float().sum(dim=1) / counts.clamp_min(1)[:, None, None]
    kmean = kv.float().sum(dim=1) / counts.clamp_min(1)[:, None, None]
    scores = torch.einsum("qhd,khd->hqk", qmean, kmean) * (dim ** -0.5)

    # Keep each query tile's own key tile, then fill remaining slots by score.
    diagonal = torch.arange(qtiles, device=q.device)
    scores[:, diagonal, diagonal] = float("inf")
    return scores.topk(min(keep_tiles, qtiles), dim=-1).indices.to(torch.int32)


def make_problem(width: int, height: int, latent_frames: int, heads: int, device):
    if width % 32 or height % 32:
        fail("Width and height must be multiples of 32.")
    tokens_per_frame = (width // 32) * (height // 32)
    real_rows = tokens_per_frame * latent_frames
    padded_rows = ((real_rows + TILE - 1) // TILE) * TILE
    if real_rows <= 0:
        fail("Invalid token geometry.")

    generator = torch.Generator(device=device).manual_seed(20261213)
    q = torch.zeros((padded_rows, heads, HEAD_DIM), device=device, dtype=torch.float16)
    k = torch.zeros_like(q)
    v = torch.zeros_like(q)
    q[:real_rows] = torch.randn(
        (real_rows, heads, HEAD_DIM), generator=generator, device=device
    ).half()
    k[:real_rows] = torch.randn(
        (real_rows, heads, HEAD_DIM), generator=generator, device=device
    ).half()
    v[:real_rows] = torch.randn(
        (real_rows, heads, HEAD_DIM), generator=generator, device=device
    ).half()
    return q, k, v, real_rows, tokens_per_frame


def dense_sdpa(q, k, v, real_rows):
    qh = q[:real_rows].permute(1, 0, 2).unsqueeze(0)
    kh = k[:real_rows].permute(1, 0, 2).unsqueeze(0)
    vh = v[:real_rows].permute(1, 0, 2).unsqueeze(0)
    out = F.scaled_dot_product_attention(
        qh, kh, vh, dropout_p=0.0, is_causal=False
    )
    return out.squeeze(0).permute(1, 0, 2).contiguous()


def veda_attend(kernel, q, k, v, index, count, valid):
    q_i8, q_scale = quantize(q, TILE, pre_scale=(HEAD_DIM ** -0.5) * LOG2E)
    k_i8, k_scale = quantize(k, KEY_BLOCK)
    return kernel.sparse_int8_attention(
        q_i8, q_scale, k_i8, k_scale, v.contiguous(),
        index, count, valid,
    )


def timed_ms(fn, repeats: int) -> tuple[float, torch.Tensor]:
    for _ in range(2):
        result = fn()
    torch.cuda.synchronize()
    samples = []
    for _ in range(repeats):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        result = fn()
        end.record()
        end.synchronize()
        samples.append(start.elapsed_time(end))
    return statistics.median(samples), result


def rel_l2(actual: torch.Tensor, reference: torch.Tensor) -> float:
    a = actual.float()
    b = reference.float()
    return (a - b).norm().item() / max(b.norm().item(), 1e-12)


def run_case(kernel, width, height, args):
    device = torch.device("cuda")
    q, k, v, real_rows, tokens_per_frame = make_problem(
        width, height, args.latent_frames, args.heads, device
    )
    padded_rows = q.shape[0]
    qtiles = padded_rows // TILE
    kblocks = padded_rows // KEY_BLOCK
    valid = torch.clamp(
        real_rows - torch.arange(kblocks, device=device) * KEY_BLOCK,
        min=0, max=KEY_BLOCK
    ).to(torch.int32)

    torch.cuda.reset_peak_memory_stats()
    dense_ms, dense = timed_ms(
        lambda: dense_sdpa(q, k, v, real_rows), args.repeats
    )
    dense_peak = torch.cuda.max_memory_allocated() / (1024 ** 2)

    print(
        f"\n{width}x{height} | {tokens_per_frame} spatial tokens/frame | "
        f"N={real_rows} (pad {padded_rows}) | SDPA {dense_ms:.2f} ms "
        f"| peak {dense_peak:.1f} MiB"
    )

    # First validate the CUDA kernel's INT8 arithmetic with every key tile kept.
    all_tiles = torch.arange(qtiles, device=device, dtype=torch.int32)
    full = all_tiles.view(1, 1, qtiles).expand(args.heads, qtiles, qtiles).contiguous()
    full_index, full_count = pack_indices(full)
    full_ms, full_out = timed_ms(
        lambda: veda_attend(kernel, q, k, v, full_index, full_count, valid),
        args.repeats,
    )
    full_error = rel_l2(full_out[:real_rows], dense)
    print(f"  Veda full-key check: {full_ms:.2f} ms | INT8 rel-L2 {full_error:.3%}")

    for keep in args.budgets:
        keep = min(max(1, keep), qtiles)
        selected = pooled_qk_routes(q, k, real_rows, keep)
        index, count = pack_indices(selected)
        torch.cuda.reset_peak_memory_stats()
        sparse_ms, sparse_out = timed_ms(
            lambda: veda_attend(kernel, q, k, v, index, count, valid),
            args.repeats,
        )
        peak = torch.cuda.max_memory_allocated() / (1024 ** 2)
        error = rel_l2(sparse_out[:real_rows], dense)
        print(
            f"  keep {keep:>2}/{qtiles} tiles ({keep/qtiles:>5.1%}) | "
            f"{sparse_ms:>8.2f} ms | {dense_ms/sparse_ms:>5.2f}x "
            f"| rel-L2 {error:>6.2%} | peak {peak:.1f} MiB"
        )


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=352)
    parser.add_argument("--latent-frames", type=int, default=17)
    parser.add_argument("--heads", type=int, default=56)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--budgets", type=int, nargs="+", default=[4, 8, 12, 16, 20])
    parser.add_argument("--all-resolutions", action="store_true")
    return parser.parse_args()


def main():
    args = parse_args()
    if args.heads <= 0 or args.repeats <= 0:
        fail("--heads and --repeats must be positive.")
    kernel = load_veda_kernel()
    resolutions = ALL_RESOLUTIONS if args.all_resolutions else ((args.width, args.height),)
    print(
        f"GPU: {torch.cuda.get_device_name(0)} | "
        f"SM{torch.cuda.get_device_capability()[0]}{torch.cuda.get_device_capability()[1]} "
        f"| PyTorch {torch.__version__}"
    )
    print("Note: routing is pooled-QK proxy, NOT Veda's learned predictor.")
    for width, height in resolutions:
        run_case(kernel, width, height, args)


if __name__ == "__main__":
    main()
