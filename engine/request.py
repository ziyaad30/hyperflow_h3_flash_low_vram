"""H3 FL2VA request geometry and initial packed latent preparation."""
from __future__ import annotations

from dataclasses import dataclass

import torch

from engine.latents import H3InitialLatents, initialize_h3_latents
from engine.layout import H3PackedLayout, build_h3_packed_layout


@dataclass(frozen=True)
class H3RequestGeometry:
    requested_frames: int
    aligned_frames: int
    fps: int
    width: int
    height: int
    latent_frames: int
    latent_height: int
    latent_width: int
    audio_latents: int

    @property
    def duration_seconds(self) -> float:
        return self.aligned_frames / self.fps


@dataclass(frozen=True)
class H3PreparedRequest:
    geometry: H3RequestGeometry
    layout: H3PackedLayout
    latents: H3InitialLatents


def align_h3_frames(num_frames: int, *, frames_per_chunk: int = 17,
                    latents_per_chunk: int = 5) -> int:
    if num_frames <= 0:
        raise ValueError("num_frames must be positive")
    while num_frames % frames_per_chunk != latents_per_chunk:
        num_frames += 1
    return num_frames


def h3_request_geometry(
    *,
    num_frames: int,
    width: int = 512,
    height: int = 288,
    fps: int = 24,
) -> H3RequestGeometry:
    if width <= 0 or height <= 0 or width % 32 or height % 32:
        raise ValueError("H3 video width and height must be positive multiples of 32")
    if fps != 24:
        raise ValueError("released MiniMax-H3 FL2VA operates at 24 FPS")
    aligned = align_h3_frames(num_frames)
    return H3RequestGeometry(
        requested_frames=num_frames,
        aligned_frames=aligned,
        fps=fps,
        width=width,
        height=height,
        latent_frames=(aligned - 5) // 17 * 5 + 2,
        latent_height=height // 16,
        latent_width=width // 16,
        audio_latents=int(round(aligned / fps * 40)),
    )


def prepare_h3_fl2va_request(
    *,
    text_token_count: int,
    num_frames: int,
    width: int = 512,
    height: int = 288,
    fps: int = 24,
    generator: torch.Generator | None = None,
    device: str | torch.device = "cuda",
) -> H3PreparedRequest:
    if text_token_count <= 0:
        raise ValueError("text_token_count must be positive")
    geometry = h3_request_geometry(
        num_frames=num_frames, width=width, height=height, fps=fps
    )
    tags = torch.ones(text_token_count, dtype=torch.long)
    layout = build_h3_packed_layout(
        text_token_tags=tags,
        num_latent_frames=geometry.latent_frames,
        latent_height=geometry.latent_height,
        latent_width=geometry.latent_width,
        num_audio_latents=geometry.audio_latents,
        audio_channels=2,
    )
    latents = initialize_h3_latents(
        num_latent_frames=geometry.latent_frames,
        latent_height=geometry.latent_height,
        latent_width=geometry.latent_width,
        num_audio_latents=geometry.audio_latents,
        generator=generator,
        device=device,
    )
    return H3PreparedRequest(geometry, layout, latents)
