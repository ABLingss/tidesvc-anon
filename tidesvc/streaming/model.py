"""Minimal streaming model components for frozen TideSVC inference."""

from __future__ import annotations

import math
from types import SimpleNamespace
from typing import Any, Mapping

import torch
from torch import nn
from torch.nn import functional as F

from tidesvc.model.architecture import TideSVCModel
from tidesvc.streaming.content_pitch import install as install_content_pitch
from tidesvc.streaming.target_identity import install as install_target_identity


def constant_power_ramp(count: int, device: Any) -> tuple[torch.Tensor, torch.Tensor]:
    ramp = (torch.arange(count, device=device, dtype=torch.float64) + 0.5) / (2 * count)
    phase = math.pi * ramp
    return phase.sin().float(), phase.cos().float()


def render_ddsp(
    official: Any,
    source: Any,
    f0: Any,
    volume: Any,
    speaker: Any,
    phase: Any,
    noise: Any,
) -> tuple[Any, Any, Any]:
    """Project-owned DSP adapter: bounded controls, ZOH F0, explicit phase/noise.

    Same filter head and overlap-add as B-v5. ZOH intentionally replaces its
    future-interpolated excitation so adjacent windows share one phase clock.
    """
    ddsp = official.ddsp_model
    hop = ddsp.block_size_int
    frequency = f0.float().repeat_interleave(hop, dim=1)
    phase_dtype_frequency = frequency if official.training else frequency.double()
    cycles = torch.cumsum(phase_dtype_frequency / 44100, dim=1) + phase.to(
        phase_dtype_frequency
    )
    cycles = (cycles - torch.round(cycles)).float()
    phase_frames = (2 * math.pi * cycles[:, ::hop]).unsqueeze(-1)
    controls, hidden, timbre = ddsp.unit2ctrl(
        source,
        f0.unsqueeze(-1),
        phase_frames,
        volume.unsqueeze(-1),
        speaker,
        is_infer=not official.training,
    )
    target_route = getattr(official, "target_identity", None)
    if target_route is not None:
        hidden = target_route(hidden, speaker)
    # Keep FFT/complex filters in float32, including BF16 graph execution.
    harmonic = torch.exp(
        controls["harmonic_magnitude"].float()
        + 1j * math.pi * controls["harmonic_phase"].float()
    )
    noise_filter = torch.exp(controls["noise_magnitude"].float()) / 128
    harmonic = torch.cat((harmonic, harmonic[:, -1:]), dim=1)
    noise_filter = torch.cat((noise_filter, noise_filter[:, -1:]), dim=1)
    excitation = torch.sinc(44100 * cycles / (frequency + 1e-3)) * (frequency > 0)
    window = ddsp.window.float()
    exc_frames = F.pad(excitation, (hop, hop)).unfold(1, 2 * hop, hop) * window
    noise_frames = F.pad(noise.float(), (hop, hop)).unfold(1, 2 * hop, hop) * window
    filtered = torch.fft.rfft(exc_frames, 2 * hop) * harmonic
    filtered = filtered + torch.fft.rfft(noise_frames, 2 * hop) * noise_filter
    frames = torch.fft.irfft(filtered, 2 * hop) * window
    waveform = F.fold(
        frames.transpose(1, 2),
        (1, (frames.shape[1] + 1) * hop),
        kernel_size=(1, 2 * hop),
        stride=(1, hop),
    )[:, 0, 0, hop:-hop]
    return waveform, hidden, timbre


class _LazyVocoder:
    """Construct the mel extractor only when the first forward needs it."""

    def __init__(self, factory: Callable[[], Any]):
        self._factory = factory
        self._instance: Any | None = None

    def _get(self) -> Any:
        if self._instance is None:
            self._instance = self._factory()
        return self._instance

    def extract(self, *args: Any, **kwargs: Any) -> Any:
        return self._get().extract(*args, **kwargs)


class CarriedSine(nn.Module):
    """Bounded waveform-replay exciter, not an original NSF-equivalence claim."""

    def __init__(self, original: Any, device: Any, generator: Any) -> None:
        super().__init__()
        self.amplitude = original.sine_amp
        self.rate = original.sampling_rate
        offsets = torch.rand((1, 1, original.dim), device=device, generator=generator)
        offsets[..., 0] = 0
        self.register_buffer("offsets", offsets)
        self.phase = torch.zeros((1, 1), device=device, dtype=torch.float64)
        self.out_dtype = None

    def forward(self, f0: Any, upp: int) -> Any:
        frequency = f0.double().repeat_interleave(upp, dim=1)
        cycles = (torch.cumsum(frequency / self.rate, dim=1) + self.phase).remainder(1)
        harmonics = torch.arange(1, self.offsets.shape[-1] + 1, device=f0.device)
        sine = torch.sin(2 * math.pi * (cycles[..., None] * harmonics + self.offsets))
        out_dtype = self.offsets.dtype if self.out_dtype is None else self.out_dtype
        return (sine * self.amplitude * (frequency > 0)[..., None]).to(out_dtype)




class StreamingModel(nn.Module):
    def __init__(
        self,
        official: Any,
        k_step: int,
        window: int,
        emit: int,
        history: int,
        history_source: str,
    ) -> None:
        super().__init__()
        self.official = official
        self.vocoder = None
        self.k_step = int(k_step)
        self.window = int(window)
        self.emit = int(emit)
        self.history = int(history)
        self.history_source = str(history_source)


def build_streaming_model(
    recipe: Mapping[str, Any], speaker_count: int | None = None
) -> StreamingModel:
    model_cfg = recipe["model"]
    official = TideSVCModel(
        int(recipe["preprocessing"]["hop_size"]),
        SimpleNamespace(
            guidance_scale=float(model_cfg["guidance_scale"]),
            drop_rate=float(model_cfg["drop_rate"]),
            use_tfm=bool(model_cfg["use_tfm"]),
            mode=list(model_cfg["modes"]),
            use_mi_loss=bool(model_cfg["use_mi_loss"]),
            use_style_loss=bool(model_cfg["use_style_loss"]),
        ),
    )
    install_content_pitch(official, recipe["target_identity"]["content_pitch"])
    install_target_identity(official, recipe["target_identity"]["router"])
    ddsp = official.ddsp_model
    if not hasattr(ddsp, "block_size_int") and hasattr(ddsp, "block_size"):
        ddsp.block_size_int = int(ddsp.block_size)
    stream = recipe["streaming"]
    window = int(stream["window_frames"])
    emit = int(stream["emit_frames"])
    return StreamingModel(
        official,
        k_step=int(stream["diffusion_k_step"]),
        window=window,
        emit=emit,
        history=window - emit,
        history_source=str(stream.get("history_source", "coarse")),
    )
