"""Standalone MiniMax-H3 FP32 BigVGAN audio VAE decoder."""
from __future__ import annotations

import math
from pathlib import Path
from collections.abc import Callable

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors import safe_open
from torch.nn.utils import weight_norm


AUDIO_LATENTS_MEAN = (
    -0.020211687488382354, 0.3876466479950502, -0.04398279799186767, -0.28591514936373,
    0.08179686214561671, -0.35782641352446604, 0.040623809960919084, -0.01552534501956604,
    -0.223362481667332, 0.1821006842509091, 0.2941778783780663, -0.07901167601970885,
    -0.056815072777201, -0.3699028221860095, -0.31616315591624855, 0.5905951377425391,
    -0.052139568068853864, 0.013673160263486295, -0.03691647864630577, 0.09732660653298163,
    -0.3394662328788498, -0.30685677538541667, -0.24504598907458763, -0.034698524462007344,
    0.02868032184767538, -0.21217779266454084, -0.1678263169941987, 0.3221287889040614,
    -0.1223055851554907, 0.4356604928128464, -0.0502599202236253, 0.3979258376211797,
)
AUDIO_LATENTS_STD = (
    1.6895524230479284, 2.76263727217653, 1.7945344281264435, 1.6801681847309828,
    1.6390226546605453, 2.778829834888466, 1.7659090095747236, 1.6199757612137327,
    2.6336525640336896, 1.8539356672813895, 2.505649789691925, 1.811019237886178,
    1.9579657790720237, 1.6685498243529284, 1.4922469314455992, 3.298670198067373,
    1.9491804496832168, 1.8720003270435, 1.8334080103291832, 1.6488070487976074,
    1.6176957693099976, 1.9131449234774398, 1.5695245398428617, 1.694365978240967,
    1.831842064857483, 1.5540636777877808, 1.934493064880371, 1.5991982221603394,
    1.718045949935913, 1.630721926689148, 1.8661226034164429, 1.5613768100738525,
)


def _kaiser_sinc_filter(cutoff: float, half_width: float, kernel_size: int) -> torch.Tensor:
    half_size = kernel_size // 2
    attenuation = 2.285 * (half_size - 1) * math.pi * (4 * half_width) + 7.95
    if attenuation > 50:
        beta = 0.1102 * (attenuation - 8.7)
    elif attenuation >= 21:
        beta = 0.5842 * (attenuation - 21)**0.4 + 0.07886 * (attenuation - 21)
    else:
        beta = 0.0
    window = torch.kaiser_window(kernel_size, beta=beta, periodic=False, dtype=torch.float32)
    if kernel_size % 2 == 0:
        time = torch.arange(-half_size, half_size, dtype=torch.float32) + 0.5
    else:
        time = torch.arange(kernel_size, dtype=torch.float32) - half_size
    filt = 2 * cutoff * window * torch.sinc(2 * cutoff * time)
    filt /= filt.sum()
    return filt.view(1, 1, kernel_size)


class _SnakeBeta(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.alpha = nn.Parameter(torch.zeros(channels))
        self.beta = nn.Parameter(torch.zeros(channels))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        alpha = torch.exp(self.alpha[None, :, None])
        beta = torch.exp(self.beta[None, :, None])
        return x + (beta + 1e-9).reciprocal() * torch.sin(alpha * x).square()


class _LowPass1d(nn.Module):
    def __init__(self, cutoff: float, half_width: float, stride: int, kernel_size: int):
        super().__init__()
        even = kernel_size % 2 == 0
        self.pad_left = kernel_size // 2 - int(even)
        self.pad_right = kernel_size // 2
        self.stride = stride
        self.register_buffer("filter", _kaiser_sinc_filter(cutoff, half_width, kernel_size))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.pad(x, (self.pad_left, self.pad_right), mode="replicate")
        return F.conv1d(x, self.filter.expand(x.shape[1], -1, -1),
                        stride=self.stride, groups=x.shape[1])


class _UpSample1d(nn.Module):
    def __init__(self, ratio: int, kernel_size: int):
        super().__init__()
        self.ratio = ratio
        self.stride = ratio
        self.pad = kernel_size // ratio - 1
        self.pad_left = self.pad * ratio + (kernel_size - ratio) // 2
        self.pad_right = self.pad * ratio + (kernel_size - ratio + 1) // 2
        self.register_buffer("filter", _kaiser_sinc_filter(0.5 / ratio, 0.6 / ratio, kernel_size))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.pad(x, (self.pad, self.pad), mode="replicate")
        x = self.ratio * F.conv_transpose1d(
            x, self.filter.expand(x.shape[1], -1, -1), stride=self.stride, groups=x.shape[1]
        )
        return x[..., self.pad_left:-self.pad_right]


class _Activation1d(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.act = _SnakeBeta(channels)
        self.upsample = _UpSample1d(2, 12)
        self.downsample = _LowPass1d(0.25, 0.3, 2, 12)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.downsample(self.act(self.upsample(x)))


def _wn_conv1d(*args, **kwargs):
    return weight_norm(nn.Conv1d(*args, **kwargs))


class _AMPBlock(nn.Module):
    def __init__(self, channels: int, kernel_size: int, dilations: tuple[int, ...]):
        super().__init__()
        self.convs1 = nn.ModuleList([
            _wn_conv1d(channels, channels, kernel_size, dilation=d,
                       padding=(kernel_size * d - d) // 2)
            for d in dilations
        ])
        self.convs2 = nn.ModuleList([
            _wn_conv1d(channels, channels, kernel_size, dilation=1,
                       padding=(kernel_size - 1) // 2)
            for _ in dilations
        ])
        self.activations = nn.ModuleList([
            _Activation1d(channels) for _ in range(2 * len(dilations))
        ])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for conv1, conv2, act1, act2 in zip(
            self.convs1, self.convs2, self.activations[::2], self.activations[1::2]
        ):
            residual = conv1(act1(x))
            residual = conv2(act2(residual))
            x = residual + x
        return x


class _BigVGANDecoder(nn.Module):
    def __init__(self):
        super().__init__()
        rates = (5, 5, 2, 2, 2, 2, 2)
        kernels = (9, 9, 4, 4, 4, 4, 4)
        res_kernels = (3, 7, 11)
        dilations = ((1, 3, 5), (1, 3, 5), (1, 3, 5))
        initial = 1024
        self.num_kernels = len(res_kernels)
        self.num_upsamples = len(rates)
        self.conv_pre = _wn_conv1d(2048, initial, 7, 1, padding=3)
        self.ups = nn.ModuleList()
        for i, (rate, kernel) in enumerate(zip(rates, kernels)):
            self.ups.append(nn.ModuleList([
                weight_norm(nn.ConvTranspose1d(
                    initial // (2**i), initial // (2**(i + 1)),
                    kernel, rate, padding=(kernel - rate) // 2,
                ))
            ]))
        self.resblocks = nn.ModuleList()
        for i in range(self.num_upsamples):
            channels = initial // (2**(i + 1))
            for kernel, dilation in zip(res_kernels, dilations):
                self.resblocks.append(_AMPBlock(channels, kernel, tuple(dilation)))
        final_channels = initial // (2**self.num_upsamples)
        self.activation_post = _Activation1d(final_channels)
        self.conv_post = _wn_conv1d(final_channels, 1, 7, 1, padding=3, bias=False)

    def forward(
        self, x: torch.Tensor,
        on_progress: Callable[[int, int], None] | None = None,
        should_abort: Callable[[], bool] | None = None,
    ) -> torch.Tensor:
        x = self.conv_pre(x)
        for i in range(self.num_upsamples):
            if should_abort is not None and should_abort():
                raise InterruptedError("H3 audio VAE decode cancelled")
            x = self.ups[i][0](x)
            residual = None
            for j in range(self.num_kernels):
                if should_abort is not None and should_abort():
                    raise InterruptedError("H3 audio VAE decode cancelled")
                block = self.resblocks[i * self.num_kernels + j](x)
                residual = block if residual is None else residual + block
                if on_progress is not None:
                    on_progress(i + 1, j + 1)
            x = residual / self.num_kernels
        x = self.activation_post(x)
        return self.conv_post(x).clamp(-1.0, 1.0)


class H3AudioVAEDecoder:
    """FP32 mono BigVGAN decoder; stereo is decoded as two independent batch items."""

    sample_rate = 32000
    samples_per_latent = 800

    def __init__(self, checkpoint_path: str | Path, device: str | torch.device = "cuda"):
        self.path = str(checkpoint_path)
        self.device = torch.device(device)
        self.decoder = _BigVGANDecoder().to(device=self.device, dtype=torch.float32).eval()
        self.dec_in_proj = nn.Conv1d(32, 2048, 1).to(device=self.device, dtype=torch.float32).eval()
        self.latents_mean = torch.tensor(AUDIO_LATENTS_MEAN, device=self.device).view(1, 32, 1)
        self.latents_std = torch.tensor(AUDIO_LATENTS_STD, device=self.device).view(1, 32, 1)
        with safe_open(self.path, framework="pt", device="cpu") as f:
            keys = set(f.keys())
            modules = {"dec_in_proj": self.dec_in_proj, "decoder": self.decoder}
            for prefix, module in modules.items():
                for name, param in module.named_parameters():
                    key = prefix + "." + name
                    matches = [k for k in keys if k == key or k.endswith("." + key)]
                    if len(matches) == 1:
                        value = f.get_tensor(matches[0])
                    elif len(matches) == 0 and (name.endswith(".weight_g") or name.endswith(".weight_v")):
                        raw_name = key[:-2]
                        raw_matches = [k for k in keys if k == raw_name or k.endswith("." + raw_name)]
                        if len(raw_matches) != 1:
                            raise KeyError(f"expected one audio VAE tensor for {key}, found {len(matches)}")
                        raw_weight = f.get_tensor(raw_matches[0]).float()
                        if name.endswith(".weight_g"):
                            dims = tuple(range(1, raw_weight.ndim))
                            value = torch.linalg.vector_norm(raw_weight, dim=dims, keepdim=True)
                        else:
                            value = raw_weight
                    else:
                        raise KeyError(f"expected one audio VAE tensor for {key}, found {len(matches)}")
                    if tuple(value.shape) != tuple(param.shape):
                        raise ValueError(f"{key} shape {tuple(value.shape)} != {tuple(param.shape)}")
                    param.data.copy_(value.to(device=self.device, dtype=torch.float32))
        self.decoder.eval()

    @torch.no_grad()
    def decode(
        self,
        audio_latents: torch.Tensor,
        on_progress: Callable[[int, int, int], None] | None = None,
        should_abort: Callable[[], bool] | None = None,
    ) -> torch.Tensor:
        """Decode normalized [2,32,T] latents to [1,2,T*800] float32 waveform."""
        if audio_latents.ndim != 3 or audio_latents.shape[0] != 2 or audio_latents.shape[1] != 32:
            raise ValueError("audio latents must have shape [2,32,num_audio_latents]")
        z = audio_latents.to(device=self.device, dtype=torch.float32)
        z = z * self.latents_std + self.latents_mean
        channels = []
        for channel in range(2):
            if should_abort is not None and should_abort():
                raise InterruptedError("H3 audio VAE decode cancelled")
            hidden = self.dec_in_proj(z[channel:channel + 1])
            progress = None if on_progress is None else (
                lambda stage, block, ch=channel: on_progress(ch, stage, block)
            )
            waveform = self.decoder(hidden, on_progress=progress, should_abort=should_abort)
            channels.append(waveform[0, 0].float().cpu())
            del hidden, waveform
        lengths = {int(x.numel()) for x in channels}
        if len(lengths) != 1:
            raise RuntimeError("stereo audio VAE channel lengths differ")
        return torch.stack(channels, dim=0).unsqueeze(0)
