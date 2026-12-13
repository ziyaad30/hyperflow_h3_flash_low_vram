"""Small end-to-end MiniMax-H3 FL2VA quality smoke test.

Run directly from the IDE. Uses the official 4-step HyperFlow schedule
at 256x256 so the first visual check stays small and inexpensive.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

from engine.pipeline import generate_h3_fl2va_to_file
from management import settings


PROMPT = "A small red kite flying slowly across a clear blue sky."
FRAMES = 22
WIDTH = 256
HEIGHT = 256
STEPS = 4
SEED = 1234
# A one-step diagnostic is not an official quality schedule. When STEPS=1,
# use one explicit interval so the full transformer path can still be exercised.
SIGMA_SEQUENCE = (1.0, 0.0) if STEPS == 1 else None
# User-adjustable host RAM working-set trim cadence (in completed blocks).
# Try 4, 7, 10, or 14 and compare the trim reports; must be >= 1.
TRIM_BLOCK_INTERVAL = 7
# Keep test renders with this test project, not the model installation.
# Change this path to choose another destination.
OUTPUT_DIR = Path(__file__).resolve().parent / "videos"
OUTPUT = OUTPUT_DIR / f"smoke_22frames_{STEPS}steps_256x256.mp4"


def report(event: str, **values) -> None:
    print(json.dumps({"event": event, **values}, separators=(",", ":"), default=str), flush=True)


def main() -> int:
    if isinstance(TRIM_BLOCK_INTERVAL, bool) or not isinstance(TRIM_BLOCK_INTERVAL, int) or TRIM_BLOCK_INTERVAL < 1:
        raise ValueError("TRIM_BLOCK_INTERVAL must be a positive integer")
    # The pipeline reads this setting when it creates the streaming runner.
    settings.WORKING_SET_TRIM_BLOCK_INTERVAL = TRIM_BLOCK_INTERVAL
    report("config", trim_block_interval=TRIM_BLOCK_INTERVAL, output_dir=str(OUTPUT_DIR))

    started = time.perf_counter()

    def on_stage(stage: str) -> None:
        report("stage", name=stage, elapsed_s=round(time.perf_counter() - started, 1))

    def on_step(step: int, total: int) -> None:
        report("denoise", step=step, total=total, elapsed_s=round(time.perf_counter() - started, 1))

    def on_transformer_block_start(step: int, stored: int, logical: int) -> None:
        total_blocks = STEPS * 47
        block_number = (step - 1) * 47 + stored + 1
        report("block_start", progress=f"{block_number}/{total_blocks}", step=step,
               block=stored + 1, elapsed_s=round(time.perf_counter() - started, 1))

    def on_transformer_block(step: int, stored: int, logical: int) -> None:
        # One continuous counter across every step and every stored block.
        total_blocks = STEPS * 47
        completed_blocks = (step - 1) * 47 + stored + 1
        report(
            "progress",
            progress=f"{completed_blocks}/{total_blocks}",
            completed=completed_blocks,
            total=total_blocks,
            step=step,
            block=stored + 1,
            logical=logical,
            elapsed_s=round(time.perf_counter() - started, 1),
        )

    def on_mux_frame(frame: int, total: int) -> None:
        if frame == total or frame % 5 == 0:
            report("mux", frame=frame, total=total)

    try:
        result = generate_h3_fl2va_to_file(
            output_path=OUTPUT,
            prompt=PROMPT,
            num_frames=FRAMES,
            width=WIDTH,
            height=HEIGHT,
            num_inference_steps=STEPS,
            # None selects official 4/6/8 grids; STEPS=1 uses the diagnostic interval above.
            sigma_sequence=SIGMA_SEQUENCE,
            seed=SEED,
            on_stage=on_stage,
            on_denoise_step=on_step,
            on_transformer_block=on_transformer_block,
            on_transformer_block_start=on_transformer_block_start,
            on_mux_frame=on_mux_frame,
        )
        report(
            "ok",
            output=str(OUTPUT),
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
