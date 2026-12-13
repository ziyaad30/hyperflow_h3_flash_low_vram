"""Standalone MiniMax-H3 modality-specific Euler updates."""
from __future__ import annotations

import torch

from engine.random import randn_tensor


def euler_step(
    sample: torch.Tensor,
    velocity: torch.Tensor,
    sigma: float | torch.Tensor,
    sigma_next: float | torch.Tensor,
    *,
    timestep: float | torch.Tensor | None = None,
    update_form: str = "blend",
    stochastic_sampling: bool = False,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Advance one MiniMax-H3 data-ward flow step.

    Supports the reference scheduler's velocity and x_t/x0 blend arithmetic.
    Optional stochastic sampling predicts x0 and re-noises at sigma_next.
    """
    if sample.shape != velocity.shape:
        raise ValueError("sample and predicted velocity must have identical shapes")
    if update_form not in ("velocity", "blend"):
        raise ValueError("update_form must be 'velocity' or 'blend'")
    if stochastic_sampling and update_form != "blend":
        raise ValueError("stochastic_sampling requires update_form='blend'")
    device = sample.device
    compute_dtype = torch.float32 if sample.dtype in (torch.float16, torch.bfloat16) else sample.dtype
    s = torch.as_tensor(sigma, device=device, dtype=compute_dtype)
    sn = torch.as_tensor(sigma_next, device=device, dtype=compute_dtype)
    if s.numel() != 1 or sn.numel() != 1:
        raise ValueError("sigma and sigma_next must be scalar values")
    if not bool(torch.isfinite(s)) or not bool(torch.isfinite(sn)):
        raise ValueError("sigma values must be finite")
    if bool(s < 0) or bool(sn < 0) or bool(s > 1) or bool(sn > 1):
        raise ValueError("sigma values must be within [0,1]")
    if bool(sn > s):
        raise ValueError("denoising schedule must be non-increasing")
    x = sample.to(compute_dtype)
    v = velocity.to(compute_dtype)

    if stochastic_sampling:
        if timestep is None:
            raise ValueError("stochastic sampling requires the model timestep")
        t = torch.as_tensor(timestep, device=device, dtype=sample.dtype)
        sigma_t = 1.0 - t
        while sigma_t.ndim < sample.ndim:
            sigma_t = sigma_t.unsqueeze(-1)
        x0 = sample.to(torch.float32) + sigma_t.to(torch.float32) * velocity.to(torch.float32)
        noise = randn_tensor(sample.shape, generator=generator, device=device, dtype=torch.float32)
        result = (1.0 - sn) * x0 + sn * noise
    elif update_form == "velocity":
        result = x + (s - sn) * v
    else:
        if timestep is None:
            raise ValueError("blend update requires the model timestep")
        t = torch.as_tensor(timestep, device=device, dtype=sample.dtype)
        sigma_t = 1.0 - t
        while sigma_t.ndim < sample.ndim:
            sigma_t = sigma_t.unsqueeze(-1)
        x0 = sample + sigma_t * velocity
        ratio = sn / s if bool(s != 0) else torch.zeros_like(s)
        result = ratio * x + (1.0 - ratio) * x0.to(compute_dtype)
    return result.to(sample.dtype)


def update_generated_modalities(
    video_latents: torch.Tensor,
    audio_latents: torch.Tensor,
    video_velocity: torch.Tensor,
    audio_velocity: torch.Tensor,
    *,
    video_sigma: float | torch.Tensor,
    video_sigma_next: float | torch.Tensor,
    audio_sigma: float | torch.Tensor,
    audio_sigma_next: float | torch.Tensor,
    video_timestep: float | torch.Tensor,
    audio_timestep: float | torch.Tensor,
    num_condition_video_rows: int = 0,
    num_condition_audio_rows: int = 0,
    update_form: str = "blend",
    stochastic_sampling: bool = False,
    video_generator: torch.Generator | None = None,
    audio_generator: torch.Generator | None = None,
    inplace: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Update generated rows; optionally reuse input storage to reduce peak memory."""
    if video_latents.ndim < 2 or audio_latents.ndim < 2:
        raise ValueError("video and audio latent tensors must include row and feature dimensions")
    if video_velocity.shape != video_latents.shape or audio_velocity.shape != audio_latents.shape:
        raise ValueError("predicted velocities must match their modality latent shapes")
    if not 0 <= num_condition_video_rows <= video_latents.shape[0]:
        raise ValueError("invalid conditioning video row count")
    if not 0 <= num_condition_audio_rows <= audio_latents.shape[0]:
        raise ValueError("invalid conditioning audio row count")

    # In the denoising loop the previous latent state is dead after this
    # update. Reuse its storage when requested instead of cloning both full
    # modality tensors; conditioning rows are never written. The default
    # remains non-mutating for external callers.
    video = video_latents if inplace else video_latents.clone()
    audio = audio_latents if inplace else audio_latents.clone()
    video[num_condition_video_rows:] = euler_step(
        video_latents[num_condition_video_rows:], video_velocity[num_condition_video_rows:],
        video_sigma, video_sigma_next, timestep=video_timestep, update_form=update_form,
        stochastic_sampling=stochastic_sampling, generator=video_generator,
    )
    audio[num_condition_audio_rows:] = euler_step(
        audio_latents[num_condition_audio_rows:], audio_velocity[num_condition_audio_rows:],
        audio_sigma, audio_sigma_next, timestep=audio_timestep, update_form=update_form,
        stochastic_sampling=stochastic_sampling, generator=audio_generator,
    )
    return video, audio
