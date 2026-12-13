"""H3 FL2VA request geometry and initial packed latent preparation."""
from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import scalerack
import torch
from PIL import Image

from engine.latents import H3InitialLatents, initialize_h3_latents
from engine.layout import H3PackedLayout, build_h3_packed_layout, patchify_video_latents
from engine.random import randn_tensor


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


def _open_rgb_image(source) -> Image.Image:
    if isinstance(source, Image.Image):
        return source.convert("RGB")
    if isinstance(source, (str, Path)):
        with Image.open(source) as image:
            return image.convert("RGB")
    if isinstance(source, np.ndarray):
        array = source
        if array.ndim == 2:
            array = np.repeat(array[..., None], 3, axis=-1)
        if array.ndim == 3 and array.shape[-1] == 1:
            array = np.repeat(array, 3, axis=-1)
        if array.ndim == 3 and array.shape[-1] == 4:
            array = array[..., :3]
        if np.issubdtype(array.dtype, np.floating):
            array = np.clip(array, 0.0, 1.0) * 255.0
        return Image.fromarray(np.clip(array, 0, 255).astype(np.uint8)).convert("RGB")
    if isinstance(source, torch.Tensor):
        value = source.detach().cpu()
        if value.ndim == 3 and value.shape[0] in (1, 3, 4):
            value = value.permute(1, 2, 0)
        array = value.numpy()
        if array.ndim == 2:
            array = np.repeat(array[..., None], 3, axis=-1)
        if array.ndim == 3 and array.shape[-1] == 1:
            array = np.repeat(array, 3, axis=-1)
        if array.ndim == 3 and array.shape[-1] == 4:
            array = array[..., :3]
        if np.issubdtype(array.dtype, np.floating):
            array = np.clip(array, 0.0, 1.0) * 255.0
        return Image.fromarray(np.clip(array, 0, 255).astype(np.uint8)).convert("RGB")
    raise TypeError("keyframes must be PIL images, image paths, RGB arrays or image tensors")


def _scalerack_cover_crop(image: Image.Image, width: int, height: int) -> Image.Image:
    """Scale with Scalerack, preserving aspect ratio, then centre-crop to canvas."""
    if width <= 0 or height <= 0:
        raise ValueError("keyframe width and height must be positive")
    if image.size == (width, height):
        return image

    scale = max(width / image.width, height / image.height)
    resized_width = max(width, math.ceil(image.width * scale))
    resized_height = max(height, math.ceil(image.height * scale))
    resized = scalerack.magic_kernel_sharp(
        image,
        width=resized_width,
        height=resized_height,
        version=2021,
    )
    if not isinstance(resized, Image.Image):
        resized = Image.fromarray(np.asarray(resized))
    resized = resized.convert("RGB")

    left = (resized.width - width) // 2
    top = (resized.height - height) // 2
    return resized.crop((left, top, left + width, top + height))


def prepare_h3_keyframes(
    *,
    image=None,
    last_image=None,
    width: int = 512,
    height: int = 288,
) -> tuple[tuple[Image.Image, ...], tuple[str, ...]]:
    """Prepare keyframes with Scalerack magic_kernel_sharp and centre cropping."""
    prepared: list[Image.Image] = []
    anchors: list[str] = []
    if image is not None:
        first = _scalerack_cover_crop(_open_rgb_image(image), width, height)
        prepared.append(first)
        anchors.append("first")
    if last_image is not None:
        last = _scalerack_cover_crop(_open_rgb_image(last_image), width, height)
        prepared.append(last)
        anchors.append("last")
    return tuple(prepared), tuple(anchors)


def prepare_h3_fl2va_request(
    *,
    text_token_count: int | None = None,
    text_token_tags: torch.Tensor | None = None,
    condition_latents: tuple[torch.Tensor, ...] = (),
    keyframe_anchors: tuple[str, ...] = (),
    keyframe_noise_aug: float = 0.999,
    num_frames: int,
    width: int = 512,
    height: int = 288,
    fps: int = 24,
    generator: torch.Generator | None = None,
    device: str | torch.device = "cuda",
) -> H3PreparedRequest:
    if text_token_tags is None:
        if text_token_count is None or text_token_count <= 0:
            raise ValueError("text_token_count must be positive")
        tags = torch.ones(text_token_count, dtype=torch.long)
    else:
        tags = text_token_tags.detach().to(device="cpu", dtype=torch.long).flatten()
        if tags.numel() <= 0:
            raise ValueError("text_token_tags must contain at least one token")
        if text_token_count is not None and text_token_count != tags.numel():
            raise ValueError("text_token_count does not match text_token_tags")
    if len(condition_latents) != len(keyframe_anchors):
        raise ValueError("condition_latents and keyframe_anchors must have matching lengths")
    if not 0.0 <= keyframe_noise_aug <= 1.0:
        raise ValueError("keyframe_noise_aug must be within [0,1]")
    geometry = h3_request_geometry(
        num_frames=num_frames, width=width, height=height, fps=fps
    )
    layout = build_h3_packed_layout(
        text_token_tags=tags,
        keyframe_anchors=keyframe_anchors,
        num_latent_frames=geometry.latent_frames,
        latent_height=geometry.latent_height,
        latent_width=geometry.latent_width,
        num_audio_latents=geometry.audio_latents,
        audio_channels=2,
    )
    condition_patches = []
    for condition in condition_latents:
        expected = (1, 24, 1, geometry.latent_height, geometry.latent_width)
        if tuple(condition.shape) != expected:
            raise ValueError(f"keyframe latent shape {tuple(condition.shape)} != {expected}")
        condition = condition.to(device=device, dtype=torch.float32)
        noise = randn_tensor(condition.shape, generator=generator, device=device, dtype=torch.float32)
        noisy_condition = condition * keyframe_noise_aug + noise * (1.0 - keyframe_noise_aug)
        condition_patches.append(patchify_video_latents(noisy_condition))
    latents = initialize_h3_latents(
        num_latent_frames=geometry.latent_frames,
        latent_height=geometry.latent_height,
        latent_width=geometry.latent_width,
        num_audio_latents=geometry.audio_latents,
        generator=generator,
        device=device,
    )
    if condition_patches:
        combined_video_patches = torch.cat((*condition_patches, latents.video_patches), dim=0)
        latents = H3InitialLatents(
            video_latents=latents.video_latents,
            video_patches=combined_video_patches,
            audio_rows=latents.audio_rows,
        )
    return H3PreparedRequest(geometry, layout, latents)
