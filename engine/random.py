"""Generator-compatible random tensor helper (CPU generators may feed CUDA)."""
from __future__ import annotations

import torch


def randn_tensor(
    shape: tuple[int, ...] | torch.Size,
    *,
    generator: torch.Generator | None,
    device: str | torch.device,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    target = torch.device(device)
    source = torch.device(generator.device) if generator is not None else target
    value = torch.randn(
        tuple(int(v) for v in shape),
        generator=generator,
        device=source,
        dtype=dtype,
    )
    return value.to(device=target) if source != target else value
