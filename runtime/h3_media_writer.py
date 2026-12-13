"""Final MP4 muxing for H3 video and stereo audio tensors."""
from __future__ import annotations

import shutil
import subprocess
import tempfile
import wave
from pathlib import Path
from collections.abc import Callable

import numpy as np
import torch


def write_h3_mp4(
    video: torch.Tensor,
    audio: torch.Tensor,
    output_path: str | Path,
    *,
    fps: int = 24,
    sample_rate: int = 32000,
    ffmpeg_path: str | None = None,
    crf: int = 18,
    on_frame: Callable[[int, int], None] | None = None,
    should_abort: Callable[[], bool] | None = None,
) -> Path:
    """Mux CPU/GPU decoded H3 tensors into H.264/AAC MP4 without latent intermediates."""
    if video.ndim != 5 or video.shape[0] != 1 or video.shape[1] != 3:
        raise ValueError("video must be [1,3,frames,height,width]")
    if audio.ndim != 3 or audio.shape[0] != 1 or audio.shape[1] != 2:
        raise ValueError("audio must be [1,2,samples]")
    if fps <= 0 or sample_rate <= 0:
        raise ValueError("fps and sample_rate must be positive")
    if not torch.isfinite(video).all() or not torch.isfinite(audio).all():
        raise FloatingPointError("video/audio tensors must be finite before muxing")
    executable = ffmpeg_path or shutil.which("ffmpeg")
    if not executable:
        raise FileNotFoundError("ffmpeg executable was not found")

    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    frames = int(video.shape[2])
    height, width = int(video.shape[3]), int(video.shape[4])
    target_samples = int(round(frames / fps * sample_rate))

    samples = audio[0].detach().float().cpu().transpose(0, 1).numpy()
    if samples.shape[0] < target_samples:
        samples = np.pad(samples, ((0, target_samples - samples.shape[0]), (0, 0)))
    else:
        samples = samples[:target_samples]
    pcm16 = (np.clip(samples, -1.0, 1.0) * 32767.0).round().astype("<i2")

    temp_wav = None
    try:
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False, dir=output.parent) as handle:
            temp_wav = Path(handle.name)
        with wave.open(str(temp_wav), "wb") as wav:
            wav.setnchannels(2)
            wav.setsampwidth(2)
            wav.setframerate(sample_rate)
            wav.writeframes(pcm16.tobytes())

        command = [
            executable, "-y",
            "-f", "rawvideo", "-pix_fmt", "rgb24",
            "-s:v", f"{width}x{height}", "-r", str(fps), "-i", "pipe:0",
            "-i", str(temp_wav),
            "-map", "0:v:0", "-map", "1:a:0",
            "-c:v", "libx264", "-preset", "medium", "-crf", str(int(crf)),
            "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "192k",
            "-shortest", "-movflags", "+faststart", str(output),
        ]
        with tempfile.TemporaryFile() as stderr_file:
            process = subprocess.Popen(
                command, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=stderr_file
            )
            try:
                assert process.stdin is not None
                for frame_index in range(frames):
                    if should_abort is not None and should_abort():
                        raise InterruptedError("H3 MP4 writing cancelled")
                    frame = (
                        video[0, :, frame_index].detach().float().cpu()
                        .permute(1, 2, 0).clamp(0, 1).mul(255)
                        .round().to(torch.uint8).contiguous()
                    )
                    process.stdin.write(frame.numpy().tobytes())
                    if on_frame is not None:
                        on_frame(frame_index + 1, frames)
                process.stdin.close()
                code = process.wait()
            except Exception:
                process.kill()
                process.wait()
                output.unlink(missing_ok=True)
                raise
            if code != 0:
                stderr_file.seek(0, 2)
                stderr_file.seek(max(0, stderr_file.tell() - 500))
                message = stderr_file.read().decode("utf-8", errors="replace")
                output.unlink(missing_ok=True)
                raise RuntimeError(f"ffmpeg mux failed ({code}): {message}")
        return output
    finally:
        if temp_wav is not None:
            temp_wav.unlink(missing_ok=True)
