"""Direct target routing for frozen TideSVC inference."""

from __future__ import annotations

from typing import Any

import torch
from torch import nn

PREFIX = 'target_identity'


class TargetRoute(nn.Module):
    def __init__(self, settings):
        super().__init__()
        self.bound = settings['bound']
        self.projection = nn.Sequential(nn.Linear(256, settings['width']), nn.SiLU(),
                                        nn.Linear(settings['width'], 512))
        nn.init.zeros_(self.projection[-1].weight)
        nn.init.zeros_(self.projection[-1].bias)

    def forward(self, hidden, speaker):
        route = self.projection(speaker.reshape(-1, 256))
        scale, shift = route.tanh().chunk(2, -1)
        # The final projection is zero-initialized to preserve the S1 warm
        # start. Keep the preceding projection in DDP's autograd graph while
        # that zero route cuts its ordinary gradient.
        return (
            hidden * (1. + self.bound * scale[:, None])
            + self.bound * shift[:, None]
            + route.sum() * 0.0
        )


def install(official, settings):
    existing = getattr(official, PREFIX, None)
    if existing is not None and getattr(official, "_target_identity_handle", None) is not None:
        return existing
    route = TargetRoute(settings).to(next(official.parameters()))
    official.add_module(PREFIX, route)

    def apply(module, args, kwargs, result):
        speaker = args[3] if len(args) > 3 else kwargs['spk']
        return (result[0], route(result[1], speaker), *result[2:])

    handle = official.ddsp_model.register_forward_hook(apply, with_kwargs=True)
    object.__setattr__(official, "_target_identity_handle", handle)
    return route


def assert_installed(official, device: torch.device, label: str) -> None:
    route = getattr(official, PREFIX, None)
    if route is None:
        raise RuntimeError(f"{label} has no installed target-identity route")
    hooks = official.ddsp_model._forward_hooks
    if len(hooks) != 1:
        raise RuntimeError(f"{label} expected one ddsp target hook, found {len(hooks)}")
    hook = next(iter(hooks.values()))
    if not any(cell.cell_contents is route for cell in (hook.__closure__ or ())):
        raise RuntimeError(f"{label} ddsp hook is bound to a stale target-identity route")
    for name, parameter in route.named_parameters():
        if parameter.device != device:
            raise RuntimeError(f"{label} route parameter {name} is on {parameter.device}, expected {device}")
    for name, buffer in route.named_buffers():
        if buffer.device != device:
            raise RuntimeError(f"{label} route buffer {name} is on {buffer.device}, expected {device}")
