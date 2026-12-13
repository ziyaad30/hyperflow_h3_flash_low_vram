"""Complete standalone H3 FL2VA generation orchestration."""
from __future__ import annotations

import gc
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import torch
from gguf import GGUFReader

from engine.generation import denoise_h3_fl2va
from engine.request import H3RequestGeometry, prepare_h3_fl2va_request
from runtime.h3_audio_decoder import H3AudioVAEDecoder
from runtime.h3_model_loader import load_h3_top_level_weights
from runtime.h3_video_decoder import H3LightVAELiteVideoDecoder
from management import settings


@dataclass(frozen=True)
class H3GenerationResult:
    geometry: H3RequestGeometry
    video: torch.Tensor
    audio: torch.Tensor
    sample_rate: int


TextConditioner = Callable[[str], torch.Tensor]


def _require_file(path: Path, label: str) -> None:
    if not path.is_file():
        raise FileNotFoundError(f"{label} not found: {path}")


def _release_cuda() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


@torch.no_grad()
def generate_h3_fl2va(
    *,
    prompt: str,
    text_conditioner: TextConditioner,
    num_frames: int,
    width: int = settings.DEFAULT_WIDTH,
    height: int = settings.DEFAULT_HEIGHT,
    num_inference_steps: int = settings.DEFAULT_INFERENCE_STEPS,
    sigma_sequence: tuple[float, ...] | None = None,
    seed: int = 0,
    device: str | torch.device = settings.DEVICE,
    attention_backend: str = settings.ATTENTION_BACKEND,
    stochastic_sampling: bool = False,
    update_form: str = "blend",
    on_denoise_step: Callable[[int, int], None] | None = None,
    on_video_layer: Callable[[int], None] | None = None,
    on_audio_progress: Callable[[int, int, int], None] | None = None,
    should_abort: Callable[[], bool] | None = None,
) -> H3GenerationResult:
    """Generate and decode a complete text-to-video-and-audio H3 sample.

    The Qwen3-VL-4B block-24 encoder is supplied through text_conditioner,
    allowing the user's custom llama-cpp capture build to remain independent.
    The DiT GGUF is released before either VAE is loaded.
    """
    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError("prompt must be a non-empty string")
    if not callable(text_conditioner):
        raise TypeError("text_conditioner must be callable")
    device = torch.device(device)
    for path, label in (
        (settings.TRANSFORMER_GGUF, "transformer GGUF"),
        (settings.TEXT_ENCODER_GGUF, "Qwen3-VL text encoder GGUF"),
        (settings.VIDEO_VAE, "video VAE"),
        (settings.AUDIO_VAE, "audio VAE"),
    ):
        _require_file(path, label)
    _require_file(settings.CLIP_PROJECTION, "Qwen/H3 ClipProj")

    text_condition = text_conditioner(prompt)
    del text_conditioner
    if text_condition.ndim == 3:
        if text_condition.shape[0] != 1:
            raise ValueError("text conditioning batch size must be one")
        text_condition = text_condition[0]
    if text_condition.ndim != 2 or text_condition.shape[-1] != 5120:
        raise ValueError("text_conditioner must return [tokens,5120] H3 conditioning")
    if not torch.isfinite(text_condition).all():
        raise FloatingPointError("text conditioner returned non-finite values")
    text_condition = text_condition.to(device=device, dtype=torch.float32)
    _release_cuda()

    generator = torch.Generator(device="cpu")
    generator.manual_seed(int(seed))
    prepared = prepare_h3_fl2va_request(
        text_token_count=text_condition.shape[0],
        num_frames=num_frames,
        width=width,
        height=height,
        generator=generator,
        device=device,
    )

    reader = GGUFReader(str(settings.TRANSFORMER_GGUF), mode="r")
    tensor_map = {str(t.name): t for t in reader.tensors}
    top_weights = load_h3_top_level_weights(tensor_map, device=device)
    geometry = prepared.geometry
    denoised = denoise_h3_fl2va(
        video_patches=prepared.latents.video_patches,
        audio_rows=prepared.latents.audio_rows,
        text_condition=text_condition,
        layout=prepared.layout,
        time_weights=top_weights.time,
        input_weights=top_weights.inputs,
        output_weights=top_weights.outputs,
        gguf_tensors=tensor_map,
        num_latent_frames=prepared.geometry.latent_frames,
        latent_height=prepared.geometry.latent_height,
        latent_width=prepared.geometry.latent_width,
        num_audio_latents=prepared.geometry.audio_latents,
        num_inference_steps=num_inference_steps,
        sigma_sequence=sigma_sequence,
        attention_backend=attention_backend,
        update_form=update_form,
        stochastic_sampling=stochastic_sampling,
        generator=generator,
        on_step=on_denoise_step,
        should_abort=should_abort,
    )
    audio_latents = denoised.audio_latents
    del top_weights, tensor_map, reader, text_condition, prepared
    _release_cuda()

    video_decoder = H3LightVAELiteVideoDecoder(
        settings.VIDEO_VAE,
        device=device,
        tile_size=settings.VIDEO_TILE_SIZE,
        tile_overlap_min=settings.VIDEO_TILE_OVERLAP,
    )
    video = video_decoder.decode(
        denoised.video_latents, on_layer=on_video_layer, should_abort=should_abort
    )
    if not torch.isfinite(video).all():
        raise FloatingPointError("video VAE returned non-finite frames")
    if video.shape[2] != geometry.aligned_frames:
        raise RuntimeError(
            f"video VAE decoded {video.shape[2]} frames; expected {geometry.aligned_frames}"
        )
    del video_decoder, denoised
    _release_cuda()

    audio_decoder = H3AudioVAEDecoder(settings.AUDIO_VAE, device=device)
    audio = audio_decoder.decode(
        audio_latents, on_progress=on_audio_progress, should_abort=should_abort
    )
    if not torch.isfinite(audio).all():
        raise FloatingPointError("audio VAE returned non-finite samples")
    expected_samples = geometry.audio_latents * 800
    if audio.shape[-1] != expected_samples:
        raise RuntimeError(
            f"audio VAE decoded {audio.shape[-1]} samples; expected {expected_samples}"
        )
    del audio_latents
    del audio_decoder
    _release_cuda()

    return H3GenerationResult(
        geometry=geometry,
        video=video,
        audio=audio,
        sample_rate=32000,
    )
