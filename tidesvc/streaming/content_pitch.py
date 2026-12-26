"""Bounded source-content connections and pitch-aware denoiser messages."""

from __future__ import annotations

from contextvars import ContextVar
from typing import Any, Mapping

import torch
from torch import nn
import torch.nn.functional as F

PREFIX = "content_pitch"
_pitch_context = ContextVar("content_pitch_denoiser_inputs", default=None)


class PitchMessage(nn.Module):
    def __init__(self, channels: int, width: int) -> None:
        super().__init__()
        self.value = nn.Conv1d(channels, width, 1)
        self.relation = nn.Sequential(nn.Linear(5, width), nn.SiLU(), nn.Linear(width, 2 * width))
        self.output = nn.Conv1d(width, channels, 1, bias=False)
        nn.init.zeros_(self.output.weight)

    def forward(self, hidden: torch.Tensor, indices: torch.Tensor, weights: torch.Tensor,
                scale: torch.Tensor, shift: torch.Tensor) -> torch.Tensor:
        values = self.value(hidden).transpose(1, 2)
        batch = torch.arange(hidden.shape[0], device=hidden.device)[:, None, None]
        messages = values[batch, indices] * (1 + scale) + shift
        pooled = (messages * weights.unsqueeze(-1)).sum(2).transpose(1, 2)
        # ``output`` is zero-initialized so the S1 warm start is bit-identical
        # on the first step. Keep the relation/value path in autograd even
        # while that zero projection cuts its ordinary gradient, otherwise DDP
        # treats the first relation block as unused and fails on the next step.
        return hidden + self.output(pooled) + pooled.sum() * 0.0


class ContentPitch(nn.Module):
    def __init__(self, settings: Mapping[str, Any], channels: int) -> None:
        super().__init__()
        self.settings = dict(settings)
        self.blocks = nn.ModuleList(PitchMessage(channels, settings["width"]) for _ in settings["layers"])

    def connections(self, content: torch.Tensor, f0: torch.Tensor) -> tuple[torch.Tensor, ...]:
        radius = self.settings["radius"]
        frames = content.shape[1]
        content = F.normalize(content.float(), dim=-1)
        windows = F.pad(content.transpose(1, 2), (radius, radius)).unfold(2, 2 * radius + 1, 1)
        scores = torch.einsum("btc,bctw->btw", content, windows)
        positions = torch.arange(frames, device=content.device)[:, None]
        candidates = positions + torch.arange(-radius, radius + 1, device=content.device)[None]
        scores = scores.masked_fill((candidates < 0) | (candidates >= frames), -torch.inf)
        scores, offsets = scores.topk(min(self.settings["neighbors"], frames), dim=-1)
        indices = positions[None] + offsets - radius
        weights = torch.softmax(scores.float() / self.settings["temperature"], dim=-1)
        pitch = f0.squeeze(-1).float()
        batch = torch.arange(pitch.shape[0], device=pitch.device)[:, None, None]
        neighbor = pitch[batch, indices]
        current = pitch.unsqueeze(-1).expand_as(neighbor)
        voiced_i, voiced_j = current > 0, neighbor > 0
        interval = (neighbor.clamp_min(1).log2() - current.clamp_min(1).log2()).clamp(-4, 4) / 4
        interval = interval * (voiced_i & voiced_j)
        relations = torch.stack((torch.log1p(current / 700), torch.log1p(neighbor / 700),
                                 interval, voiced_i.float(), voiced_j.float()), dim=-1)
        return indices, weights, relations


def batch_context(contexts: list[Mapping[str, Any]]) -> dict[str, Any]:
    """Keep source connections in the same order as the denoiser batch."""
    result = {key: torch.cat([context[key] for context in contexts])
              for key in ("indices", "weights", "relations")}
    result["affine"] = tuple(tuple(torch.cat([context["affine"][layer][part] for context in contexts])
                                   for part in range(2)) for layer in range(len(contexts[0]["affine"])))
    return result


def parameter_count(settings: Mapping[str, Any], channels: int = 512) -> int:
    width = settings["width"]
    return len(settings["layers"]) * (2 * channels * width + 2 * width * width + 9 * width)


def install(official: Any, settings: Mapping[str, Any]) -> ContentPitch:
    """Build connections once per DDSP call and reuse them for all diffusion NFEs.

    Hooks leave released parameter names and the DDSP/denoiser signatures intact.
    The block pre-hooks modify the residual input, reaching both residual and skip
    outputs, including at the last layer. All operations are CUDA-graph capturable.
    """
    existing = getattr(official, PREFIX, None)
    existing_handles = getattr(official, "_content_pitch_handles", None)
    if existing is not None and existing_handles:
        return existing
    for handle in existing_handles or ():
        handle.remove()
    denoiser = official.diff_model.denoise_fn
    adapter = ContentPitch(settings, denoiser.n_chans)
    reference = next(official.parameters())
    adapter.to(device=reference.device, dtype=reference.dtype)
    official.add_module(PREFIX, adapter)
    context: dict[str, Any] = {}

    def prepare(module: Any, args: tuple[Any, ...], kwargs: dict[str, Any]) -> None:
        content = args[0] if args else kwargs["units"]
        f0 = args[1] if len(args) > 1 else kwargs["f0"]
        indices, weights, relations = adapter.connections(content, f0)
        context["indices"], context["weights"] = indices, weights
        context["relations"] = relations
        # Relation adapters depend only on source features: retain their gradient
        # graphs during training, and reuse their outputs across sampling steps.
        context["affine"] = tuple(block.relation(relations).chunk(2, dim=-1) for block in adapter.blocks)

    def before_block(index: int) -> Any:
        def apply(module: Any, args: tuple[Any, ...]) -> tuple[Any, ...]:
            pitch = _pitch_context.get()
            indices, weights, affine = (
                (context["indices"], context["weights"], context["affine"]) if pitch is None else pitch
            )
            scale, shift = affine[index]
            hidden = adapter.blocks[index](args[0], indices, weights, scale, shift)
            return (hidden, *args[1:])
        return apply

    handles = [official.ddsp_model.unit2ctrl.register_forward_pre_hook(prepare, with_kwargs=True)]
    handles.extend(denoiser.residual_layers[layer - 1].register_forward_pre_hook(before_block(i))
                   for i, layer in enumerate(settings["layers"]))
    object.__setattr__(official, "_content_pitch_handles", handles)
    object.__setattr__(official, "_content_pitch_context", context)
    return adapter
