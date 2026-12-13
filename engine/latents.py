"""Initial FL2VA video/audio latent noise creation."""
from __future__ import annotations

from dataclasses import dataclass

import torch

from engine.layout import patchify_video_latents
from engine.random import randn_tensor


@dataclass(frozen=True)
class H3InitialLatents:
    video_latents: torch.Tensor
    video_patches: torch.Tensor
    audio_rows: torch.Tensor


def initialize_h3_latents(
    *,
    num_latent_frames: int,
    latent_height: int,
    latent_width: int,
    num_audio_latents: int,
    generator: torch.Generator | None = None,
    device: str | torch.device = "cuda",
    video_channels: int = 24,
    audio_latent_channels: int = 32,
    audio_channels: int = 2,
    patch_size: tuple[int, int, int] = (1, 2, 2),
) -> H3InitialLatents:
    """Draw video noise first, then channel-major audio rows, matching H3's generator order."""
    dimensions = (num_latent_frames, latent_height, latent_width, num_audio_latents,
                  video_channels, audio_latent_channels, audio_channels)
    if any(int(v) <= 0 for v in dimensions):
        raise ValueError("all latent dimensions and channel counts must be positive")
    device = torch.device(device)
    video = randn_tensor(
        (1, video_channels, num_latent_frames, latent_height, latent_width),
        generator=generator, device=device, dtype=torch.float32,
    )
    video_patches = patchify_video_latents(video, patch_size)
    audio = randn_tensor(
        (num_audio_latents * audio_channels, audio_latent_channels),
        generator=generator, device=device, dtype=torch.float32,
    )
    return H3InitialLatents(video, video_patches, audio)
