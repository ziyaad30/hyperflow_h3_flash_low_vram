"""First-frame MiniMax-H3 FL2VA image-to-video smoke test.

Run directly from the IDE. The source image is resized on CUDA with the
Scalerack Magic Kernel Sharp 2021 filter before H3 VAE keyframe encoding.
"""
from __future__ import annotations

import ctypes
import json
import os
import time
from ctypes import wintypes
from pathlib import Path
from uuid import uuid4

import numpy as np
import torch
from PIL import Image

from engine.pipeline import generate_h3_fl2va_to_file
from management import settings

try:
    from scalerack.common.kernels import make_magic_kernel_sharp
    from scalerack.common.resample import build_kernel_weights
except ImportError as exc:
    raise ImportError(
        "test_i2v.py requires Scalerack. Install it with: pip install scalerack"
    ) from exc


PROMPT = "A cinematic shot of the scene, natural movement, realistic lighting."
IMAGE = Path(__file__).resolve().parent / "input.png"
FRAMES = 22
WIDTH = 256
HEIGHT = 256
STEPS = 4
SEED = 1234
SIGMA_SEQUENCE = (1.0, 0.0) if STEPS == 1 else None
TRIM_BLOCK_INTERVAL = 7
OUTPUT_DIR = Path(__file__).resolve().parent / "videos"
OUTPUT = OUTPUT_DIR / f"i2v_{uuid4().hex[:8]}_{FRAMES}frames_{STEPS}steps_{WIDTH}x{HEIGHT}.mp4"


def report(event: str, **values) -> None:
    print(json.dumps({"event": event, **values}, separators=(",", ":"), default=str), flush=True)


def _filter_axis_cuda(values: torch.Tensor, indices: np.ndarray,
                      weights: np.ndarray, axis: int) -> torch.Tensor:
    moved = values.movedim(axis, 0)
    index_tensor = torch.as_tensor(indices, device=values.device, dtype=torch.long)
    weight_tensor = torch.as_tensor(weights, device=values.device, dtype=values.dtype)
    output = torch.zeros(
        (indices.shape[0], *moved.shape[1:]),
        device=values.device,
        dtype=values.dtype,
    )
    weight_shape = (indices.shape[0],) + (1,) * (moved.ndim - 1)
    for tap in range(indices.shape[1]):
        selected = moved.index_select(0, index_tensor[:, tap])
        output.add_(selected * weight_tensor[:, tap].view(weight_shape))
    return output.movedim(0, axis)


@torch.no_grad()
def scalerack_magic_kernel_sharp(
    image: Image.Image,
    *,
    width: int,
    height: int,
    version: int = 2021,
    device: str | torch.device = "cuda",
) -> Image.Image:
    """Scalerack Magic Kernel Sharp weights with CUDA pixel resampling."""
    if not torch.cuda.is_available() and torch.device(device).type == "cuda":
        raise RuntimeError("CUDA is required for GPU Magic Kernel Sharp resizing")
    source = np.asarray(image.convert("RGB"), dtype=np.uint8)
    input_height, input_width = source.shape[:2]
    if (input_width, input_height) == (width, height):
        return image.convert("RGB").copy()

    kernel = make_magic_kernel_sharp(version)
    row_indices, row_weights = build_kernel_weights(input_height, height, kernel)
    col_indices, col_weights = build_kernel_weights(input_width, width, kernel)

    pixels = torch.from_numpy(np.array(source, copy=True, order="C")).to(
        device=device, dtype=torch.float32
    )
    pixels = _filter_axis_cuda(pixels, row_indices, row_weights, axis=0)
    pixels = _filter_axis_cuda(pixels, col_indices, col_weights, axis=1)
    result = pixels.round().clamp_(0, 255).to(torch.uint8).cpu().numpy()
    return Image.fromarray(result, mode="RGB")


def memory_snapshot() -> dict[str, int] | None:
    """Compact Windows process-private and system-available RAM telemetry."""
    if os.name != "nt":
        return None

    class PROCESS_MEMORY_COUNTERS_EX(ctypes.Structure):
        _fields_ = [
            ("cb", wintypes.DWORD),
            ("PageFaultCount", wintypes.DWORD),
            ("PeakWorkingSetSize", ctypes.c_size_t),
            ("WorkingSetSize", ctypes.c_size_t),
            ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
            ("QuotaPagedPoolUsage", ctypes.c_size_t),
            ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
            ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
            ("PagefileUsage", ctypes.c_size_t),
            ("PeakPagefileUsage", ctypes.c_size_t),
            ("PrivateUsage", ctypes.c_size_t),
        ]

    class MEMORYSTATUSEX(ctypes.Structure):
        _fields_ = [
            ("dwLength", wintypes.DWORD),
            ("dwMemoryLoad", wintypes.DWORD),
            ("ullTotalPhys", ctypes.c_ulonglong),
            ("ullAvailPhys", ctypes.c_ulonglong),
            ("ullTotalPageFile", ctypes.c_ulonglong),
            ("ullAvailPageFile", ctypes.c_ulonglong),
            ("ullTotalVirtual", ctypes.c_ulonglong),
            ("ullAvailVirtual", ctypes.c_ulonglong),
            ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
        ]

    counters = PROCESS_MEMORY_COUNTERS_EX()
    counters.cb = ctypes.sizeof(counters)
    psapi = ctypes.WinDLL("psapi", use_last_error=True)
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    psapi.GetProcessMemoryInfo.argtypes = [
        wintypes.HANDLE, ctypes.POINTER(PROCESS_MEMORY_COUNTERS_EX), wintypes.DWORD
    ]
    psapi.GetProcessMemoryInfo.restype = wintypes.BOOL
    kernel32.GetCurrentProcess.restype = wintypes.HANDLE
    kernel32.GlobalMemoryStatusEx.argtypes = [ctypes.POINTER(MEMORYSTATUSEX)]
    kernel32.GlobalMemoryStatusEx.restype = wintypes.BOOL
    if not psapi.GetProcessMemoryInfo(
        kernel32.GetCurrentProcess(), ctypes.byref(counters), counters.cb
    ):
        return None
    status = MEMORYSTATUSEX()
    status.dwLength = ctypes.sizeof(status)
    if not kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
        return None
    mib = 1024 * 1024
    return {
        "private_mib": round(counters.PrivateUsage / mib),
        "working_set_mib": round(counters.WorkingSetSize / mib),
        "pagefile_mib": round(counters.PagefileUsage / mib),
        "available_ram_mib": round(status.ullAvailPhys / mib),
        "system_load_pct": int(status.dwMemoryLoad),
    }


def main() -> int:
    if isinstance(TRIM_BLOCK_INTERVAL, bool) or not isinstance(TRIM_BLOCK_INTERVAL, int) or TRIM_BLOCK_INTERVAL < 1:
        raise ValueError("TRIM_BLOCK_INTERVAL must be a positive integer")
    if not IMAGE.is_file():
        raise FileNotFoundError(f"Set IMAGE to an existing first-frame image: {IMAGE}")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for Scalerack Magic Kernel Sharp resizing")

    settings.WORKING_SET_TRIM_BLOCK_INTERVAL = TRIM_BLOCK_INTERVAL
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    report(
        "config",
        image=str(IMAGE),
        prompt=PROMPT,
        frames=FRAMES,
        resolution=[WIDTH, HEIGHT],
        steps=STEPS,
        seed=SEED,
        resize="scalerack_magic_kernel_sharp_2021_cuda",
        trim_block_interval=TRIM_BLOCK_INTERVAL,
        output_dir=str(OUTPUT_DIR),
    )

    started = time.perf_counter()
    resize_started = time.perf_counter()
    with Image.open(IMAGE) as source:
        original_size = list(source.size)
        first_frame = scalerack_magic_kernel_sharp(
            source.convert("RGB"),
            width=WIDTH,
            height=HEIGHT,
            version=2021,
            device=settings.DEVICE,
        )
    report(
        "image_prepared",
        original_size=original_size,
        resized_size=list(first_frame.size),
        resize_elapsed_s=round(time.perf_counter() - resize_started, 3),
        cuda_peak_mib=(
            round(torch.cuda.max_memory_allocated() / (1024 * 1024))
            if torch.cuda.is_available() else None
        ),
    )

    def on_stage(stage: str) -> None:
        report(
            "stage",
            name=stage,
            elapsed_s=round(time.perf_counter() - started, 1),
            memory=memory_snapshot(),
        )

    def on_step(step: int, total: int) -> None:
        report("denoise", step=step, total=total, elapsed_s=round(time.perf_counter() - started, 1))

    block_started_at: dict[tuple[int, int], float] = {}

    def on_transformer_block_start(step: int, stored: int, logical: int) -> None:
        block_started_at[(step, stored)] = time.perf_counter()

    def on_transformer_block(step: int, stored: int, logical: int) -> None:
        block_start = block_started_at.pop((step, stored), None)
        block_elapsed_s = (
            None if block_start is None else round(time.perf_counter() - block_start, 3)
        )
        total_blocks = STEPS * 47
        completed_blocks = (step - 1) * 47 + stored + 1
        report(
            "progress",
            memory=memory_snapshot() if completed_blocks == 1 or completed_blocks % 7 == 0 or completed_blocks == total_blocks else None,
            progress=f"{completed_blocks}/{total_blocks}",
            completed=completed_blocks,
            total=total_blocks,
            step=step,
            block=stored + 1,
            logical=logical,
            block_elapsed_s=block_elapsed_s,
            elapsed_s=round(time.perf_counter() - started, 1),
        )

    def on_encoder_progress(tile: int, stage: int, layer: int) -> None:
        report("keyframe_encoder", tile=tile, stage=stage, layer=layer)

    def on_mux_frame(frame: int, total: int) -> None:
        if frame == total or frame % 5 == 0:
            report("mux", frame=frame, total=total)

    try:
        result = generate_h3_fl2va_to_file(
            output_path=OUTPUT,
            prompt=PROMPT,
            image=first_frame,
            last_image=None,
            num_frames=FRAMES,
            width=WIDTH,
            height=HEIGHT,
            num_inference_steps=STEPS,
            sigma_sequence=SIGMA_SEQUENCE,
            seed=SEED,
            video_decoder_backend="minimax",
            on_stage=on_stage,
            on_denoise_step=on_step,
            on_transformer_block=on_transformer_block,
            on_transformer_block_start=on_transformer_block_start,
            on_video_encoder_progress=on_encoder_progress,
            on_mux_frame=on_mux_frame,
        )
        report(
            "ok",
            output=str(OUTPUT),
            input_image=str(IMAGE),
            requested_frames=FRAMES,
            decoded_frames=int(result.video.shape[2]),
            resolution=[int(result.video.shape[4]), int(result.video.shape[3])],
            audio_shape=list(result.audio.shape),
            sample_rate=result.sample_rate,
            duration_s=round(result.geometry.duration_seconds, 3),
            elapsed_s=round(time.perf_counter() - started, 1),
        )
        del result
        return 0
    except Exception as exc:
        report(
            "failed",
            error=type(exc).__name__,
            message=str(exc)[:700],
            elapsed_s=round(time.perf_counter() - started, 1),
        )
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
