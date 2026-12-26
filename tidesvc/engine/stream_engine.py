"""V2 fast bounded PCM streaming engine for the frozen TideSVC release.

Key changes vs the v1 optimized engine:
- Frontend runs a true streaming soxr resampler on fixed global 16 kHz grid slices
  (no per-window resample/repeat-pad phase drift), with bounded look-ahead.
- FACodec content graph uses a small fixed slice (52 raw frames = 10400 samples)
  aligned to the global 80 Hz content grid.
- RMVPE f0 graph runs on a fixed 2.6 s slice aligned to the global 100 Hz grid,
  with synthetic right padding to remove the model's right-edge boundary artifact.
- Block stream graph is generalized to emit/history/window shapes (e.g.
  emit=16, history=144, window=160) and supports OLA and NFE configuration.
"""
from __future__ import annotations

import math
import time
from typing import Any

import numpy as np

from .sampler import make_dpmpp_coeffs, graph_sample_block


CONTENT_RATIO = 40960.0 / 44100.0  # content frames (80 Hz) per mel frame
F0_RATIO = 51200.0 / 44100.0      # f0 raw frames (100 Hz) per mel frame
INPUT_PER_RAW_CONTENT = 551.25    # 200 samples @16k -> input samples @44.1k
MEL_SAMPLES = 512




def _wavenet_radius(denoise_fn: Any) -> int | None:
    """Return exact receptive-field radius for the simple WaveNet residual stack."""
    import torch

    layers = getattr(denoise_fn, "residual_layers", None)
    if not layers or not hasattr(denoise_fn, "input_projection"):
        return None
    total = 0
    try:
        for layer in layers:
            if type(layer).__name__ != "ResidualBlock":
                return None
            conv = layer.dilated_conv
            if not isinstance(conv, torch.nn.Conv1d):  # type: ignore[name-defined]
                return None
            total += (conv.kernel_size[0] // 2) * conv.dilation[0]
        for name in ("diffusion_embedding", "mlp", "skip_projection", "output_projection"):
            if not hasattr(denoise_fn, name):
                return None
    except Exception:
        return None
    return int(total)


def _fast_wavenet_forward(denoise_fn: Any, spec: Any, t: Any, layer_conds: list[Any]) -> Any:
    import math as _math
    import torch
    import torch.nn.functional as F

    x = spec.squeeze(1)
    x = denoise_fn.input_projection(x)
    x = F.relu(x)
    dtype = x.dtype
    diffusion_step = denoise_fn.diffusion_embedding(t)
    if diffusion_step.dtype != dtype:
        diffusion_step = diffusion_step.to(dtype)
    diffusion_step = denoise_fn.mlp(diffusion_step)
    skips = []
    for layer, conditioner in zip(denoise_fn.residual_layers, layer_conds):
        step = layer.diffusion_projection(diffusion_step).unsqueeze(-1)
        y = x + step
        y = layer.dilated_conv(y) + conditioner
        gate, filt = torch.split(y, [layer.residual_channels, layer.residual_channels], dim=1)
        y = torch.sigmoid(gate) * torch.tanh(filt)
        y = layer.output_projection(y)
        residual, skip = torch.split(y, [layer.residual_channels, layer.residual_channels], dim=1)
        x = (x + residual) / _math.sqrt(2.0)
        skips.append(skip)
    x = torch.sum(torch.stack(skips), dim=0) / _math.sqrt(len(denoise_fn.residual_layers))
    x = denoise_fn.skip_projection(x)
    x = F.relu(x)
    x = denoise_fn.output_projection(x)
    return x[:, None, :, :]


def _fast_wavenet_forward_precomputed(denoise_fn: Any, spec: Any, layer_steps: Any, layer_conds: list[Any]) -> Any:
    import math as _math
    import torch
    import torch.nn.functional as F

    x = spec.squeeze(1)
    x = denoise_fn.input_projection(x)
    x = F.relu(x)
    skips = []
    for layer, step, conditioner in zip(denoise_fn.residual_layers, layer_steps, layer_conds):
        y = x + step
        y = layer.dilated_conv(y) + conditioner
        gate, filt = torch.split(y, [layer.residual_channels, layer.residual_channels], dim=1)
        y = torch.sigmoid(gate) * torch.tanh(filt)
        y = layer.output_projection(y)
        residual, skip = torch.split(y, [layer.residual_channels, layer.residual_channels], dim=1)
        x = (x + residual) / _math.sqrt(2.0)
        skips.append(skip)
    x = torch.sum(torch.stack(skips), dim=0) / _math.sqrt(len(denoise_fn.residual_layers))
    x = denoise_fn.skip_projection(x)
    x = F.relu(x)
    x = denoise_fn.output_projection(x)
    return x[:, None, :, :]


class FastWaveNetRows:
    """Exact-math row-layout GEMM implementation of the fp16 WaveNet denoiser.

    Converts the 20 Conv1d(k=3, dilation=1, pad=1) residual convolutions into
    im2col GEMMs and the 1x1 projections into GEMMs (torch F.linear / cuBLAS).
    Weights are copied/reordered once at init; the checkpoint is untouched.
    """

    def __init__(self, denoise_fn: Any, device: Any) -> None:
        import torch

        self.denoise_fn = denoise_fn
        self.device = device
        self.layers = list(denoise_fn.residual_layers)
        self.n_layers = len(self.layers)
        self.inv_sqrt2 = 2.0 ** -0.5
        fp16 = torch.float16

        def param(x: Any) -> Any:
            return x.detach().to(device=device, dtype=fp16).contiguous()

        self.W_in = param(denoise_fn.input_projection.weight.squeeze(-1))
        self.b_in = param(denoise_fn.input_projection.bias)
        self.W_conv = []
        self.b_conv = []
        self.W_out = []
        self.b_out = []
        for layer in self.layers:
            w = param(layer.dilated_conv.weight)  # [1024,512,3]
            self.W_conv.append(w.permute(0, 2, 1).contiguous().view(w.shape[0], 3 * w.shape[1]))
            self.b_conv.append(param(layer.dilated_conv.bias))
            self.W_out.append(param(layer.output_projection.weight.squeeze(-1)))  # [1024,512]
            self.b_out.append(param(layer.output_projection.bias))
        self.W_skip = param(denoise_fn.skip_projection.weight.squeeze(-1))  # [512,512]
        self.b_skip = param(denoise_fn.skip_projection.bias)
        self.W_final = param(denoise_fn.output_projection.weight.squeeze(-1))  # [128,512]
        self.b_final = param(denoise_fn.output_projection.bias)

    def install_compile(self, mode: str = "default", warm_steps: Any = None) -> None:
        import torch

        def fwd(spec: Any, step_rows: Any, cond_rows: Any) -> Any:
            return self.forward(spec, step_rows, cond_rows)

        self._compiled_forward = torch.compile(fwd, mode=mode, fullgraph=True, dynamic=False)
        # Warmup with static-shape dummy inputs to trigger compilation before graph capture.
        dev = self.device
        spec = torch.zeros((1, 1, 128, 52), device=dev, dtype=torch.float16)
        if warm_steps is None:
            step = tuple(torch.zeros((1, 1, 512), device=dev, dtype=torch.float16) for _ in range(self.n_layers))
        else:
            step = warm_steps
        conds = [torch.zeros((1, 52, 1024), device=dev, dtype=torch.float16) for _ in range(self.n_layers)]
        with torch.inference_mode():
            _ = self._compiled_forward(spec, step, conds)
            _ = self._compiled_forward(spec, step, conds)
        torch.cuda.synchronize()

    def forward_dispatch(self, spec: Any, step_rows: Any, cond_rows: Any) -> Any:
        fn = getattr(self, "_compiled_forward", None)
        if fn is not None:
            return fn(spec, step_rows, cond_rows)
        return self.forward(spec, step_rows, cond_rows)

    def precompute_steps(self, layer_steps: Any) -> Any:
        import torch

        out = []
        for step_layers in layer_steps:
            out.append(tuple(
                s.reshape(1, 1, -1).to(device=self.device, dtype=torch.float16).contiguous()
                for s in step_layers
            ))
        return out

    def precompute_conds(self, layer_conds: Any) -> Any:
        import torch

        return [
            c.transpose(1, 2).to(device=self.device, dtype=torch.float16).contiguous()
            for c in layer_conds
        ]

    def forward(self, spec: Any, step_row_list: Any, cond_row_list: Any) -> Any:
        import torch
        import torch.nn.functional as F

        x = spec.squeeze(1).transpose(1, 2)  # [B,T,128]
        x = F.relu(F.linear(x, self.W_in, self.b_in))
        T = x.shape[1]
        skips = []
        for i in range(self.n_layers):
            y = x + step_row_list[i]
            xpad = F.pad(y, (0, 0, 1, 1))
            xim = torch.cat((xpad[:, :T], xpad[:, 1:T + 1], xpad[:, 2:T + 2]), dim=-1)
            y = F.linear(xim, self.W_conv[i], self.b_conv[i]) + cond_row_list[i]
            half = y.shape[-1] // 2
            gate = y[..., :half]
            filt = y[..., half:]
            y = torch.sigmoid(gate) * torch.tanh(filt)
            y = F.linear(y, self.W_out[i], self.b_out[i])
            residual = y[..., :half]
            skip = y[..., half:]
            x = (x + residual) * self.inv_sqrt2
            skips.append(skip)
        y = torch.stack(skips, dim=0).sum(dim=0) * (self.n_layers ** -0.5)
        y = F.relu(F.linear(y, self.W_skip, self.b_skip))
        y = F.linear(y, self.W_final, self.b_final)
        return y.transpose(1, 2).unsqueeze(1)


def _graph_sample_block_sliced(
    diffusion: Any, x_last: Any, history_last: Any, cond: Any,
    coeffs: dict[str, Any], emit: int, radius: int,
    precomputed_steps: Any = None,
) -> Any:
    """Exact DPM-Solver++ block sample using only the denoiser's needed receptive tail.

    The WaveNet residual stack is purely local (kernel 3, dilation 1 per layer):
    eps for the last ``emit`` frames depends only on the last ``radius+emit``
    input/condition frames.  Conditioning projections are precomputed once per
    block instead of once per NFE step.
    """
    import torch

    hist_keep = min(int(radius), int(history_last.shape[-1]))
    tail_len = hist_keep + int(emit)
    hist_tail = history_last[..., history_last.shape[-1] - hist_keep:] if hist_keep > 0 else history_last[..., :0]
    denoise_fn = diffusion.denoise_fn
    dtype = next(denoise_fn.parameters()).dtype
    if dtype != torch.float32:
        hist_tail = hist_tail.to(dtype)
        cond_tail = cond[..., -tail_len:].to(dtype)
    else:
        cond_tail = cond[..., -tail_len:]
    layer_conds = [
        layer.conditioner_projection(cond_tail) for layer in denoise_fn.residual_layers
    ]

    def model_eval(x_in: Any, idx: int) -> Any:
        x_d = x_in if x_in.dtype == dtype else x_in.to(dtype)
        spec_tail = torch.cat((hist_tail, x_d), dim=-1)
        if precomputed_steps is not None:
            eps_tail = _fast_wavenet_forward_precomputed(
                denoise_fn, spec_tail, precomputed_steps[idx], layer_conds
            )
        else:
            eps_tail = _fast_wavenet_forward(
                denoise_fn, spec_tail, coeffs["t_inputs"][idx], layer_conds
            )
        eps_last = eps_tail[..., -emit:]
        if eps_last.dtype != x_in.dtype:
            eps_last = eps_last.to(x_in.dtype)
        alpha_t, sigma_t = coeffs["alpha_sigma"][idx]
        return (x_in - sigma_t * eps_last) / alpha_t

    x = x_last
    m0 = model_eval(x, 0)
    first = coeffs["first"]
    x = first["c_x"] * x - first["c_m"] * m0
    m1 = model_eval(x, 1)
    m_prev1, m_prev0 = m0, m1
    steps = coeffs["steps"]
    for idx, c in enumerate(coeffs["seconds"], start=2):
        x = (
            c["x_scale"] * x
            - c["m0_scale"] * m_prev0
            - c["d1_scale"] * (m_prev0 - m_prev1)
        )
        if idx < steps:
            m_new = model_eval(x, idx)
            m_prev1, m_prev0 = m_prev0, m_new
    return x


def _graph_sample_block_sliced_fast(
    fast: "FastWaveNetRows", x_last: Any, history_last: Any, cond: Any,
    coeffs: dict[str, Any], emit: int, radius: int,
    precomputed_steps_rows: Any = None,
) -> Any:
    """Same DPM-Solver++ block sample as _graph_sample_block_sliced using GEMM WaveNet."""
    import torch

    hist_keep = min(int(radius), int(history_last.shape[-1]))
    tail_len = hist_keep + int(emit)
    hist_tail = history_last[..., history_last.shape[-1] - hist_keep:] if hist_keep > 0 else history_last[..., :0]
    hist_tail = hist_tail.to(torch.float16)
    cond_tail = cond[..., -tail_len:].to(torch.float16)
    layer_conds = [layer.conditioner_projection(cond_tail) for layer in fast.layers]
    cond_rows = fast.precompute_conds(layer_conds)

    def model_eval(x_in: Any, idx: int) -> Any:
        x_d = x_in if x_in.dtype == torch.float16 else x_in.to(torch.float16)
        spec_tail = torch.cat((hist_tail, x_d), dim=-1)
        eps_tail = fast.forward_dispatch(spec_tail, precomputed_steps_rows[idx], cond_rows)
        eps_last = eps_tail[..., -emit:]
        if eps_last.dtype != x_in.dtype:
            eps_last = eps_last.to(x_in.dtype)
        alpha_t, sigma_t = coeffs["alpha_sigma"][idx]
        return (x_in - sigma_t * eps_last) / alpha_t

    x = x_last
    m0 = model_eval(x, 0)
    first = coeffs["first"]
    x = first["c_x"] * x - first["c_m"] * m0
    m1 = model_eval(x, 1)
    m_prev1, m_prev0 = m0, m1
    steps = coeffs["steps"]
    for idx, c in enumerate(coeffs["seconds"], start=2):
        x = (
            c["x_scale"] * x
            - c["m0_scale"] * m_prev0
            - c["d1_scale"] * (m_prev0 - m_prev1)
        )
        if idx < steps:
            m_new = model_eval(x, idx)
            m_prev1, m_prev0 = m_prev0, m_new
    return x


def _materialize_weight_norm(module: Any) -> None:
    """Replace legacy weight_norm parameterizations with plain materialized weights in place."""
    import torch

    for m in list(module.modules()):
        if hasattr(m, "weight_g") and hasattr(m, "weight_v"):
            try:
                torch.nn.utils.remove_weight_norm(m)
            except Exception:
                pass
        elif hasattr(m, "parametrizations") and hasattr(m.parametrizations, "weight"):
            try:
                torch.nn.utils.parametrize.remove_parametrizations(m, "weight")
            except Exception:
                pass


def _fold_rmvpe_bn_(module: Any) -> None:
    """Fold eval BatchNorm2d into preceding Conv2d/ConvTranspose2d and make ReLU inplace."""
    import torch
    import torch.nn as nn

    def fold_pair(conv: Any, bn: Any) -> None:
        with torch.no_grad():
            w = conv.weight
            mean = bn.running_mean
            var = bn.running_var
            eps = bn.eps
            gamma = bn.weight if bn.weight is not None else torch.ones_like(mean)
            beta = bn.bias if bn.bias is not None else torch.zeros_like(mean)
            scale = gamma / torch.sqrt(var + eps)
            if isinstance(conv, nn.ConvTranspose2d):
                new_w = w * scale.view(1, -1, *([1] * (w.dim() - 2)))
            else:
                new_w = w * scale.view(-1, *([1] * (w.dim() - 1)))
            new_b = (beta - mean * scale) if conv.bias is None else (conv.bias - mean) * scale + beta
            conv.weight = nn.Parameter(new_w.detach())
            conv.bias = nn.Parameter(new_b.detach())

    for _, child in list(module.named_children()):
        if isinstance(child, nn.Sequential):
            items = list(child._modules.items())
            i = 0
            new_items = []
            while i < len(items):
                k, mod = items[i]
                if (
                    isinstance(mod, (nn.Conv2d, nn.ConvTranspose2d))
                    and i + 1 < len(items)
                    and isinstance(items[i + 1][1], nn.BatchNorm2d)
                ):
                    fold_pair(mod, items[i + 1][1])
                    new_items.append((k, mod))
                    i += 2
                else:
                    if isinstance(mod, nn.ReLU):
                        mod.inplace = True
                    new_items.append((k, mod))
                    i += 1
            child._modules.clear()
            for k, m in new_items:
                child._modules[k] = m
        else:
            _fold_rmvpe_bn_(child)


class FastPCMFrontendV2:
    """Bounded incremental PCM frontend with global-grid content/f0/volume."""

    def __init__(
        self,
        extractor: Any,
        *,
        sample_rate: int = 44100,
        encoder_rate: int = 16000,
        hop_samples: int = 512,
        history_frames: int = 144,
        emit_frames: int = 16,
        lookahead_frames: int = 8,
        f0_tail_mode: str = "reflect",
        f0_slice_frames: int = 260,
        f0_left_ctx: int = 128,
        content_stretch: float = 0.0,
        content_tail_mode: str = "zero",
        device: str = "cuda",
        pair_compute: bool = False,
        rmvpe_fp16: bool = False,
        rmvpe_bn_fuse: bool = False,
        content_batch2: bool = False,
        fast_finish: bool = False,
        rmvpe_channels_last: bool = False,
        content_compile: bool = False,
        first_block_extrapolate: bool = False,
        first_block_extrap_window: int = 4096,
        first_block_extrap_min_corr: float = 0.5,
    ) -> None:
        import torch
        import soxr  # noqa: F401
        from tidesvc.frontend import feature_extractor as pre

        self.torch = torch
        self.fast_finish = bool(fast_finish)
        self._fast_xp_cache = {}
        self.rmvpe_channels_last = bool(rmvpe_channels_last)
        self.content_compile = bool(content_compile)
        self.first_block_extrapolate = bool(first_block_extrapolate)
        self.first_block_extrap_window = int(first_block_extrap_window)
        self.first_block_extrap_min_corr = float(first_block_extrap_min_corr)
        self.first_block_extrap_min_rms = 0.005
        self.first_block_extrap_ratio_range = (0.4, 2.5)
        self._first_extrap_stats: dict[str, float] = {}
        self.pair_compute = bool(pair_compute)
        self.content_batch2 = bool(content_batch2 and pair_compute)
        self.rmvpe_fp16 = bool(rmvpe_fp16)
        self.rmvpe_bn_fuse = bool(rmvpe_bn_fuse)
        self._rmvpe_batch = 2 if self.pair_compute else 1
        self.extractor = extractor
        self.sample_rate = int(sample_rate)
        self.encoder_rate = int(encoder_rate)
        self.hop_samples = int(hop_samples)
        self.history_frames = int(history_frames)
        self.emit_frames = int(emit_frames)
        self.lookahead_frames = int(lookahead_frames)
        self.f0_tail_mode = str(f0_tail_mode)
        self.f0_loop_samples = 8820  # 0.2 s at 44.1 kHz
        self.f0_preview_frames = 8
        self.window_frames = self.history_frames + self.emit_frames
        self.chunk_samples = self.emit_frames * self.hop_samples
        self.device = torch.device(device)
        self._pre = pre

        # Fixed content slice: 52 raw frames (10400 samples @16k), aligned to
        # a 4-raw-frame input boundary (2205 input samples per 4 raw frames).
        self._content_raw_frames = 52
        self._content_input_frames = 52
        self._content_in_len = self._content_input_frames // 4 * 2205  # 28665
        self._content_res_len = self._content_input_frames * 200      # 10400
        self._content_graph_len = self._content_raw_frames * 200      # 10400
        self.content_stretch = float(content_stretch)
        self.content_tail_mode = str(content_tail_mode)
        if self.content_stretch > 0.0:
            self._content_in_len = 67 * 441  # 29547 input samples -> 10720 output samples
            self._content_res_out_len = 10720

        # Fixed RMVPE slice: 260 raw 100 Hz frames = 260*441 input samples.
        self._f0_slice_frames = int(f0_slice_frames)
        self._f0_input_len = self._f0_slice_frames * 441
        self._f0_res_len = self._f0_slice_frames * 160
        self._f0_left_ctx = int(f0_left_ctx)
        # Precomputed analysis window for rare spectral f0 outlier checks.
        self._spec_win_len = 2816
        self._spec_nfft = 8192
        self._spec_window = np.hanning(self._spec_win_len).astype(np.float32)
        self._spec_freqs = np.fft.rfftfreq(self._spec_nfft, 1.0 / self.sample_rate)
        self._spec_bg_mask = (self._spec_freqs >= 100.0) & (self._spec_freqs <= 2000.0)

        # Raw PCM history buffer (grown on demand).
        self._buf = np.zeros(1 << 20, dtype=np.float32)
        self._total_in = 0
        self._next_block = 0
        self.last_timings: dict[str, float] = {}

        self._setup_content_graph()
        self._setup_rmvpe_graph()
        # Pinned host buffers + side streams for overlapped content/RMVPE.
        self._content_stream = torch.cuda.Stream(device=self.device)
        self._f0_stream = torch.cuda.Stream(device=self.device)
        self._content_pin = torch.empty(self._content_graph_len, dtype=torch.float32, pin_memory=True)
        self._content_pin_np = self._content_pin.numpy()
        self._content_slice_buf = np.zeros(max(self._content_in_len, 67 * 441), dtype=np.float32)
        self._f0_pin = torch.empty((self._rmvpe_batch, self._f0_input_len), dtype=torch.float32, pin_memory=True)
        self._f0_pin_np = self._f0_pin.numpy()
        self._content_out_pin = torch.empty(tuple(self._content_out.shape), dtype=torch.float32, pin_memory=True)
        self._content_out_np = self._content_out_pin.numpy()
        self._f0_out_pin = torch.empty(tuple(self._rmvpe_f0_out.shape), dtype=torch.float32, pin_memory=True)
        self._f0_out_np = self._f0_out_pin.numpy()
        if self.pair_compute:
            if self.content_stretch > 0.0:
                raise ValueError("pair_compute does not support content_stretch")
            if self.content_batch2:
                self._pair_content_in_pin = torch.empty(
                    (2, self._content_graph_len), dtype=torch.float32, pin_memory=True
                )
                self._pair_content_in_np = self._pair_content_in_pin.numpy()
                self._pair_content_out_pin = torch.empty(
                    tuple(self._content_out.shape), dtype=torch.float32, pin_memory=True
                )
                self._pair_content_out_np = self._pair_content_out_pin.numpy()
            else:
                self._pair_content_in_pin = [
                    torch.empty(self._content_graph_len, dtype=torch.float32, pin_memory=True)
                    for _ in range(2)
                ]
                self._pair_content_in_np = [t.numpy() for t in self._pair_content_in_pin]
                self._pair_content_out_pin = [
                    torch.empty(tuple(self._content_out.shape), dtype=torch.float32, pin_memory=True)
                    for _ in range(2)
                ]
                self._pair_content_out_np = [t.numpy() for t in self._pair_content_out_pin]
            self._pair_mid_avail = None

    # ------------------------------------------------------------------ graphs
    def _setup_content_graph(self) -> None:
        import torch

        torch = self.torch
        dev = self.device
        ex = self.extractor
        if self.content_batch2:
            self._content_in_buf = torch.zeros(
                (2, 1, self._content_graph_len), device=dev, dtype=torch.float32
            )
        else:
            self._content_in_buf = torch.zeros(
                (1, 1, self._content_graph_len), device=dev, dtype=torch.float32
            )
        encoder = ex.encoder
        phone_quantizer = ex.decoder.quantizer[1]
        if self.content_compile:
            _materialize_weight_norm(encoder)
            compiled_encoder = torch.compile(encoder, mode="default", dynamic=False)
            self._content_encoder_compiled = compiled_encoder
            self._content_encoder_orig = encoder
            encoder = compiled_encoder

        def content_body() -> Any:
            enc = encoder(self._content_in_buf)
            _, _, _, qz = phone_quantizer(enc, n_quantizers=None)
            content = qz.sum(0)  # [B, 256, T_raw]
            if self.content_batch2:
                return content.transpose(1, 2).contiguous()  # [2, T_raw, 256]
            return content[0].transpose(0, 1).contiguous()  # [T_raw, 256]

        stream = torch.cuda.Stream(device=dev)
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream), torch.inference_mode():
            for _ in range(3):
                _ = content_body()
        torch.cuda.current_stream().wait_stream(stream)
        torch.cuda.synchronize()
        g = torch.cuda.CUDAGraph()
        pool = torch.cuda.graph_pool_handle()
        with torch.inference_mode(), torch.cuda.graph(g, pool=pool):
            self._content_out = content_body()
        torch.cuda.synchronize()
        self._content_graph = g
        self._content_graph_pool = pool

    def _setup_rmvpe_graph(self) -> None:
        import torch
        import torch.nn.functional as F
        from torchaudio.transforms import Resample

        dev = self.device
        rmvpe = self.extractor.rmvpe
        rmvpe.model.to(dev).eval()
        # Prepare model weights exactly once per process: mutating/re-halving
        # weights after an earlier CUDA graph capture would leave that graph
        # pointing at freed/replaced parameter storage (silent bad output).
        if self.rmvpe_bn_fuse and not getattr(rmvpe.model, "_tidesvc_bn_folded", False):
            _fold_rmvpe_bn_(rmvpe.model)
            rmvpe.model._tidesvc_bn_folded = True
        if self.rmvpe_fp16 and not getattr(rmvpe.model, "_tidesvc_fp16_prepared", False):
            rmvpe.model.half()
            rmvpe.model._tidesvc_fp16_prepared = True
        self._rmvpe_use_cl = bool(self.rmvpe_channels_last and self.rmvpe_fp16)
        if self._rmvpe_use_cl and not getattr(rmvpe.model, "_tidesvc_cl_prepared", False):
            rmvpe.model.to(memory_format=torch.channels_last)
            try:
                rmvpe.model.fc[0].gru.flatten_parameters()
            except Exception:
                pass
            rmvpe.model._tidesvc_cl_prepared = True
        if hasattr(rmvpe, "mel_extractor"):
            rmvpe.mel_extractor.to(dev).eval()
        key = str(self.sample_rate)
        if key not in rmvpe.resample_kernel:
            rmvpe.resample_kernel[key] = Resample(
                self.sample_rate, 16000, lowpass_filter_width=128
            )
        rmvpe.resample_kernel[key] = rmvpe.resample_kernel[key].to(dev)
        self._rmvpe_resample = rmvpe.resample_kernel[key]
        self._rmvpe_mel = rmvpe.mel_extractor
        self._rmvpe_model = rmvpe.model
        from tidesvc.model.rmvpe.constants import N_CLASS, CONST

        if (
            getattr(self, "_rmvpe_idx_cents", None) is None
            or self._rmvpe_idx_cents.device != dev
            or self._rmvpe_idx_cents.shape[-1] != N_CLASS
        ):
            self._rmvpe_idx_cents = (
                torch.arange(N_CLASS, device=dev)[None, None, :] * 20 + CONST
            )
            self._rmvpe_idx = torch.arange(N_CLASS, device=dev)[None, None, :]
        self._rmvpe_audio_buf = torch.zeros(
            (self._rmvpe_batch, self._f0_input_len), device=dev, dtype=torch.float32
        )

        def rmvpe_body() -> Any:
            audio_res = self._rmvpe_resample(self._rmvpe_audio_buf)
            mel = self._rmvpe_mel(audio_res, center=True)
            n_frames = mel.shape[-1]
            mel_pad = F.pad(
                mel, (0, 32 * ((n_frames - 1) // 32 + 1) - n_frames), mode="constant"
            )
            if self._rmvpe_use_cl:
                m = self._rmvpe_model
                x = mel_pad.transpose(-1, -2).unsqueeze(1).contiguous(
                    memory_format=torch.channels_last
                ).half()
                u = m.unet(x)
                c = m.cnn(u)
                flat = c.transpose(1, 2).flatten(-2)
                h = torch.sigmoid(m.fc[1](m.fc[0](flat)))
                hidden = h[:, :n_frames].float()
            elif self.rmvpe_fp16:
                hidden = self._rmvpe_model(mel_pad.half())[:, :n_frames].float()
            else:
                hidden = self._rmvpe_model(mel_pad)[:, :n_frames]
            idx = self._rmvpe_idx
            idx_cents = self._rmvpe_idx_cents
            center = torch.argmax(hidden, dim=2, keepdim=True)
            start = torch.clip(center - 4, min=0)
            end = torch.clip(center + 5, max=N_CLASS)
            idx_mask = (idx >= start) & (idx < end)
            weights = hidden * idx_mask
            product_sum = torch.sum(weights * idx_cents, dim=2)
            weight_sum = torch.sum(weights, dim=2)
            cents = product_sum / (weight_sum + (weight_sum == 0))
            f0 = 10 * 2 ** (cents / 1200)
            uv = hidden.max(dim=2)[0] < 0.03
            return (f0 * ~uv).contiguous()

        stream = torch.cuda.Stream(device=dev)
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream), torch.inference_mode():
            for _ in range(3):
                _ = rmvpe_body()
        torch.cuda.current_stream().wait_stream(stream)
        torch.cuda.synchronize()
        g = torch.cuda.CUDAGraph()
        pool = torch.cuda.graph_pool_handle()
        with torch.cuda.graph(g, pool=pool):
            self._rmvpe_f0_out = rmvpe_body()
        torch.cuda.synchronize()
        self._rmvpe_graph = g
        self._rmvpe_graph_pool = pool

    # ---------------------------------------------------------------- buffer io
    def _append(self, value: np.ndarray) -> None:
        n = int(value.size)
        need = self._total_in + n
        if need > self._buf.size:
            cap = self._buf.size
            while cap < need:
                cap *= 2
            new = np.zeros(cap, dtype=np.float32)
            new[: self._total_in] = self._buf[: self._total_in]
            self._buf = new
        self._buf[self._total_in : need] = value
        self._total_in = need

    def _need_input_samples(self, block: int) -> int:
        j0 = block * self.emit_frames
        j1 = j0 + self.emit_frames
        # Wait until audio for target frames plus bounded look-ahead has arrived.
        need_frames = j1 + self.lookahead_frames
        return need_frames * self.hop_samples

    # -------------------------------------------------------------- extraction
    def _extract_content(self, j0: int) -> tuple[np.ndarray, int]:
        import soxr
        import torch

        j = np.arange(j0, j0 + self.emit_frames)
        g = np.floor(j * CONTENT_RATIO).astype(np.int64)
        g0 = int(g[0])
        b_slice = max(0, ((g0 - 16) // 4) * 4)
        start_in = (b_slice // 4) * 2205
        # Build 56-raw-frame input slice = 30870 input samples.
        sl = np.zeros(self._content_in_len, dtype=np.float32)
        avail = max(0, min(self._total_in - start_in, self._content_in_len))
        if avail > 0:
            sl[:avail] = self._buf[start_in : start_in + avail]
        graph_sl = np.asarray(
            soxr.resample(sl, self.sample_rate, self.encoder_rate, quality="HQ"),
            dtype=np.float32,
        )
        if graph_sl.size < self._content_graph_len:
            graph_sl = np.pad(graph_sl, (0, self._content_graph_len - graph_sl.size))
        else:
            graph_sl = graph_sl[: self._content_graph_len]
        with torch.inference_mode():
            self._content_in_buf[0, 0].copy_(torch.from_numpy(graph_sl).to(self.device))
            self._content_graph.replay()
            raw = self._content_out.detach().cpu().numpy().copy()  # [52,256]
        local_idx = g - b_slice
        if np.any(local_idx < 0) or np.any(local_idx >= raw.shape[0]):
            raise RuntimeError("content slice index out of range")
        return raw[local_idx].astype(np.float32), b_slice

    def _extract_f0(self, j0: int) -> np.ndarray:
        import torch

        j = np.arange(j0, j0 + self.emit_frames)
        raw_first = int(np.floor(j0 * F0_RATIO))
        q = max(0, raw_first - self._f0_left_ctx)
        start_in = q * 441  # each 100 Hz raw frame = 441 input samples
        sl = np.zeros(self._f0_input_len, dtype=np.float32)
        avail = max(0, min(self._total_in - start_in, self._f0_input_len))
        if avail > 0:
            real = self._buf[start_in : start_in + avail]
            if avail < self._f0_input_len and self.f0_tail_mode != "zero":
                need = self._f0_input_len - avail
                if self.f0_tail_mode == "repeat":
                    tail = np.full(need, real[-1], dtype=np.float32)
                elif self.f0_tail_mode == "reflect":
                    if avail >= 2:
                        tail = np.pad(real, (0, need), mode="reflect")[avail:]
                    else:
                        tail = np.full(need, real[-1], dtype=np.float32)
                elif self.f0_tail_mode == "symmetric":
                    tail = np.pad(real, (0, need), mode="symmetric")[avail:]
                elif self.f0_tail_mode == "loop":
                    ll = min(int(self.f0_loop_samples), avail)
                    if ll <= 0:
                        tail = np.zeros(need, dtype=np.float32)
                    else:
                        # repeat the last ll samples forward, with a short crossfade at loop edges
                        base = real[avail - ll : avail]
                        idx = np.arange(need, dtype=np.int64) % ll
                        tail = base[idx].copy()
                elif self.f0_tail_mode == "loop":
                    ll = min(int(self.f0_loop_samples), avail)
                    if ll <= 0:
                        tail = np.zeros(need, dtype=np.float32)
                    else:
                        base = real[avail - ll : avail]
                        tail = base[np.arange(need, dtype=np.int64) % ll].copy()
                elif self.f0_tail_mode == "wrap":
                    tail = real[np.arange(need, dtype=np.int64) % avail]
                else:
                    tail = np.zeros(need, dtype=np.float32)
                sl[:avail] = real
                sl[avail:] = tail
            else:
                sl[:avail] = real
        with torch.inference_mode():
            self._rmvpe_audio_buf[0].copy_(torch.from_numpy(sl).to(self.device))
            self._rmvpe_graph.replay()
            raw = self._rmvpe_f0_out[0].detach().cpu().numpy().copy()
        raw = np.asarray(raw, dtype=np.float64).reshape(-1)
        unv = raw == 0
        work = raw.copy()
        if np.any(~unv):
            work[unv] = np.interp(
                np.flatnonzero(unv), np.flatnonzero(~unv), work[~unv]
            )
        xp = 0.01 * (q + np.arange(raw.size, dtype=np.float64))
        c0 = max(0, j0 - 90)
        c1 = j0 + self.emit_frames + 90
        jctx = np.arange(c0, c1, dtype=np.float64)
        tq = jctx * self.hop_samples / self.sample_rate
        vals = np.interp(tq, xp, work)
        uvmask = np.interp(tq, xp, unv.astype(np.float64)) > 0.5
        vals[uvmask] = 0.0
        voiced = vals > 0
        if np.any(voiced):
            if not np.all(voiced):
                vals[~voiced] = np.interp(
                    np.flatnonzero(~voiced),
                    np.flatnonzero(voiced),
                    vals[voiced],
                )
        else:
            vals[:] = 0.0
        out = vals[(j0 - c0) : (j0 - c0 + self.emit_frames)]
        return np.asarray(out, dtype=np.float32)

    def _extract_volume(self, j0: int, count: int | None = None) -> np.ndarray:
        if getattr(self, "fast_finish", False):
            from .fast_finish import extract_volume_fast
            return extract_volume_fast(self, j0, count)
        hop = self.hop_samples
        L = self._total_in
        emit_count = int(self.emit_frames if count is None else count)
        out = np.zeros(emit_count, dtype=np.float32)
        if L <= 0:
            return out
        buf = self._buf
        for r in range(emit_count):
            j = j0 + r
            if j > L // hop:
                out[r] = 0.0
                continue
            start = j * hop - hop // 2
            end = start + hop
            if start >= 0 and end <= L:
                seg = buf[start:end]
                out[r] = math.sqrt(float(np.mean(seg * seg)))
                continue
            idx = np.arange(start, end, dtype=np.int64)
            neg = idx < 0
            idx = np.where(neg, -idx, idx)
            hi = idx >= L
            idx = np.where(hi, 2 * L - 2 - idx, idx)
            idx = np.clip(idx, 0, max(0, L - 1))
            seg = buf[idx]
            out[r] = math.sqrt(float(np.mean(seg * seg)))
        return out

    def _queue_content(self, j0: int) -> tuple[int, np.ndarray]:
        import soxr
        import torch

        eps = float(getattr(self, "content_stretch", 0.0))
        j = np.arange(j0, j0 + self.emit_frames)
        if eps <= 0.0:
            g = np.floor(j * CONTENT_RATIO).astype(np.int64)
            g0 = int(g[0])
            b_slice = max(0, ((g0 - 16) // 4) * 4)
            start_in = (b_slice // 4) * 2205
            sl = self._content_slice_buf[: self._content_in_len]
            avail = max(0, min(self._total_in - start_in, self._content_in_len))
            if avail > 0:
                sl[:avail] = self._buf[start_in : start_in + avail]
            if avail < self._content_in_len:
                need = self._content_in_len - avail
                if self.content_tail_mode == "reflect" and avail >= 2:
                    sl[avail:] = np.pad(sl[:avail], (0, need), mode="reflect")[avail:]
                elif self.content_tail_mode == "repeat" and avail > 0:
                    sl[avail:] = sl[avail - 1]
                else:
                    sl[avail:] = 0.0
            enc = soxr.resample(sl, self.sample_rate, self.encoder_rate, quality="HQ")
            enc = np.asarray(enc, dtype=np.float32)
            if enc.size < self._content_graph_len:
                self._content_pin_np[: enc.size] = enc
                self._content_pin_np[enc.size :] = 0.0
            else:
                self._content_pin_np[:] = enc[: self._content_graph_len]
        else:
            g = np.floor(j * CONTENT_RATIO * (1.0 + eps)).astype(np.int64)
            g0 = int(g[0])
            b_slice = max(0, ((g0 - 16) // 4) * 4)
            orig_start = int(np.floor(200.0 * b_slice * (1.0 - eps)))
            q = orig_start // 160
            start_in = q * 441
            res_len = 67 * 441
            sl = self._content_slice_buf[:res_len]
            avail = max(0, min(self._total_in - start_in, res_len))
            if avail < res_len:
                sl[avail:] = 0.0
            if avail > 0:
                sl[:avail] = self._buf[start_in : start_in + avail]
            xres = np.asarray(
                soxr.resample(sl, self.sample_rate, self.encoder_rate, quality="HQ"),
                dtype=np.float32,
            )
            if xres.size < getattr(self, "_content_res_out_len", 10720):
                xres = np.pad(xres, (0, getattr(self, "_content_res_out_len", 10720) - xres.size))
            t = np.arange(self._content_graph_len, dtype=np.float64)
            orig_idx = np.floor((200.0 * b_slice + t) * (1.0 - eps)).astype(np.int64)
            local_idx = orig_idx - q * 160
            local_idx = np.clip(local_idx, 0, xres.size - 1)
            self._content_pin_np[:] = xres[local_idx]
        with torch.cuda.stream(self._content_stream):
            self._content_in_buf[0, 0].copy_(self._content_pin, non_blocking=True)
            self._content_graph.replay()
            self._content_out_pin.copy_(self._content_out, non_blocking=True)
        return b_slice, g

    def _queue_f0(self, j0: int) -> int:
        import torch

        raw_first = int(np.floor(j0 * F0_RATIO))
        q = max(0, raw_first - self._f0_left_ctx)
        start_in = q * 441
        sl = self._f0_pin_np[0]
        avail = max(0, min(self._total_in - start_in, self._f0_input_len))
        if avail > 0:
            real = self._buf[start_in : start_in + avail]
            if avail < self._f0_input_len and self.f0_tail_mode != "zero":
                need = self._f0_input_len - avail
                if self.f0_tail_mode == "repeat":
                    tail = np.full(need, real[-1], dtype=np.float32)
                elif self.f0_tail_mode == "reflect":
                    if avail >= 2:
                        tail = np.pad(real, (0, need), mode="reflect")[avail:]
                    else:
                        tail = np.full(need, real[-1], dtype=np.float32)
                elif self.f0_tail_mode == "symmetric":
                    tail = np.pad(real, (0, need), mode="symmetric")[avail:]
                elif self.f0_tail_mode == "loop":
                    ll = min(int(self.f0_loop_samples), avail)
                    if ll <= 0:
                        tail = np.zeros(need, dtype=np.float32)
                    else:
                        # repeat the last ll samples forward, with a short crossfade at loop edges
                        base = real[avail - ll : avail]
                        idx = np.arange(need, dtype=np.int64) % ll
                        tail = base[idx].copy()
                elif self.f0_tail_mode == "wrap":
                    tail = real[np.arange(need, dtype=np.int64) % avail]
                else:
                    tail = np.zeros(need, dtype=np.float32)
                sl[:avail] = real
                sl[avail:] = tail
            else:
                sl[:avail] = real
                if avail < self._f0_input_len:
                    sl[avail:] = 0.0
        else:
            sl[:] = 0.0
        with torch.cuda.stream(self._f0_stream):
            self._rmvpe_audio_buf[0].copy_(self._f0_pin[0], non_blocking=True)
            self._rmvpe_graph.replay()
            self._f0_out_pin.copy_(self._rmvpe_f0_out, non_blocking=True)
        return q

    def _fill_f0_pin_row(self, row: int, j0: int, avail_total: int) -> int:
        raw_first = int(np.floor(j0 * F0_RATIO))
        q = max(0, raw_first - self._f0_left_ctx)
        start_in = q * 441
        sl = self._f0_pin_np[row]
        avail = max(0, min(int(avail_total) - start_in, self._f0_input_len))
        if avail > 0:
            real = self._buf[start_in : start_in + avail]
            if avail < self._f0_input_len and self.f0_tail_mode != "zero":
                need = self._f0_input_len - avail
                if self.f0_tail_mode == "repeat":
                    tail = np.full(need, real[-1], dtype=np.float32)
                elif self.f0_tail_mode == "reflect":
                    if avail >= 2:
                        tail = np.pad(real, (0, need), mode="reflect")[avail:]
                    else:
                        tail = np.full(need, real[-1], dtype=np.float32)
                elif self.f0_tail_mode == "symmetric":
                    tail = np.pad(real, (0, need), mode="symmetric")[avail:]
                elif self.f0_tail_mode == "loop":
                    ll = min(int(self.f0_loop_samples), avail)
                    if ll <= 0:
                        tail = np.zeros(need, dtype=np.float32)
                    else:
                        base = real[avail - ll : avail]
                        tail = base[np.arange(need, dtype=np.int64) % ll].copy()
                elif self.f0_tail_mode == "wrap":
                    tail = real[np.arange(need, dtype=np.int64) % avail]
                else:
                    tail = np.zeros(need, dtype=np.float32)
                sl[:avail] = real
                sl[avail:] = tail
            else:
                sl[:avail] = real
                if avail < self._f0_input_len:
                    sl[avail:] = 0.0
        else:
            sl[:] = 0.0
        return q

    def _queue_f0_pair(
        self, j0_a: int, avail_a: int, j0_b: int, avail_b: int, has_second: bool
    ) -> tuple[int, int]:
        import torch

        if self._rmvpe_batch != 2:
            raise RuntimeError("pair f0 requires rmvpe batch 2")
        q_a = self._fill_f0_pin_row(0, j0_a, avail_a)
        if has_second:
            q_b = self._fill_f0_pin_row(1, j0_b, avail_b)
        else:
            q_b = self._fill_f0_pin_row(1, j0_a, avail_a)
        with torch.cuda.stream(self._f0_stream):
            self._rmvpe_audio_buf.copy_(self._f0_pin, non_blocking=True)
            self._rmvpe_graph.replay()
            self._f0_out_pin.copy_(self._rmvpe_f0_out, non_blocking=True)
        return q_a, q_b

    def _spectral_peak_score(self, j: int, freq: float) -> float:
        if not np.isfinite(freq) or freq <= 0:
            return 0.0
        center = int(j * self.hop_samples)
        start = center - self._spec_win_len // 2
        seg = np.zeros(self._spec_win_len, dtype=np.float32)
        lo = max(0, start)
        hi = min(self._total_in, start + self._spec_win_len)
        if hi > lo:
            seg[lo - start : hi - start] = self._buf[lo:hi]
        spec = np.abs(
            np.fft.rfft(seg * self._spec_window, n=self._spec_nfft)
        )
        background = float(np.median(spec[self._spec_bg_mask])) + 1e-6
        lo_f = freq * 0.95
        hi_f = freq * 1.05
        mask = (self._spec_freqs >= lo_f) & (self._spec_freqs <= hi_f)
        if not np.any(mask):
            return 0.0
        return float(spec[mask].max()) / background

    def _repair_f0(self, f0_ext: np.ndarray, voiced_ext: np.ndarray, j0: int, emit_count: int | None = None) -> np.ndarray:
        if getattr(self, "fast_finish", False):
            from .fast_finish import repair_f0_fast
            return repair_f0_fast(self, f0_ext, voiced_ext, j0, emit_count=emit_count)
        f = np.asarray(f0_ext, dtype=np.float32).copy()
        v = np.asarray(voiced_ext, dtype=bool).copy()
        emit = int(self.emit_frames if emit_count is None else emit_count)
        L = int(f.size)
        # 1) isolated single-frame octave spikes between agreeing voiced neighbours
        for i in range(1, L - 1):
            if i >= emit:
                break
            if v[i] and v[i - 1] and v[i + 1]:
                n1, n2 = float(f[i - 1]), float(f[i + 1])
                if abs(n1 - n2) / max(n1, n2, 1.0) < 0.20:
                    nb = 0.5 * (n1 + n2)
                    if abs(float(f[i]) - nb) / max(nb, 1.0) > 0.25:
                        f[i] = nb
        # 2) octave/harmonic outlier prefix at the start of a voiced run
        i = 0
        while i < L:
            if not v[i]:
                i += 1
                continue
            j = i
            while j < L and v[j]:
                j += 1
            vals = f[i:j]
            runlen = j - i
            if runlen >= 4 and i < emit:
                best_k = None
                for k in range(1, min(7, runlen - 2)):
                    suf = vals[k : k + 4]
                    if float(suf.max()) / max(float(suf.min()), 1e-6) > 1.18:
                        continue
                    pre = vals[:k]
                    pmed = float(np.median(pre))
                    smed = float(suf[0])
                    ratio = pmed / max(smed, 1e-6)
                    if ratio > 1.6 or ratio < 0.62:
                        if (
                            abs(float(pre[-1]) - smed) / max(smed, 1.0) > 0.15
                            or abs(pmed - smed) / max(smed, 1.0) > 0.5
                        ):
                            best_k = k
                            break
                if best_k is not None:
                    k = best_k
                    pre = vals[:k]
                    target = float(vals[k])
                    # If a prefix frame already lies near the candidate target
                    # pitch, this is a fast transition/vibrato rather than a
                    # uniform octave-error prefix; leave it unchanged.
                    if np.any(np.abs(pre - target) / max(target, 1e-6) < 0.10):
                        i = j
                        continue
                    cur_price = float(np.median(pre))
                    frames = [j0 + i + t for t in range(k) if (i + t) < emit]
                    if frames:
                        sc_cur = float(
                            np.mean([self._spectral_peak_score(fr, cur_price) for fr in frames])
                        )
                        sc_tgt = float(
                            np.mean([self._spectral_peak_score(fr, target) for fr in frames])
                        )
                        if sc_tgt > sc_cur * 1.3:
                            for t in range(k):
                                if (i + t) < emit:
                                    f[i + t] = target
            i = j
        return f

    def _finish_f0(self, raw_in: np.ndarray, q: int, j0: int, emit_count: int | None = None) -> np.ndarray:
        if getattr(self, "fast_finish", False):
            from .fast_finish import finish_f0_prepared, prepare_f0
            return finish_f0_prepared(
                self, prepare_f0(raw_in), q, j0, emit_count=emit_count,
                xp_cache=getattr(self, "_fast_xp_cache", None),
            )
        emit_count = int(self.emit_frames if emit_count is None else emit_count)
        raw = np.asarray(raw_in, dtype=np.float64).reshape(-1).copy()
        unv = raw == 0
        work = raw.copy()
        if np.any(~unv):
            work[unv] = np.interp(
                np.flatnonzero(unv), np.flatnonzero(~unv), work[~unv]
            )
        xp = 0.01 * (q + np.arange(raw.size, dtype=np.float64))
        n_ext = emit_count + int(getattr(self, "f0_preview_frames", 0))
        c0 = max(0, j0 - 90)
        c1 = j0 + n_ext + 90
        jctx = np.arange(c0, c1, dtype=np.float64)
        tq = jctx * self.hop_samples / self.sample_rate
        vals = np.interp(tq, xp, work)
        uvmask = np.interp(tq, xp, unv.astype(np.float64)) > 0.5
        vals[uvmask] = 0.0
        raw_voiced = ~uvmask
        voiced = vals > 0
        if np.any(voiced):
            if not np.all(voiced):
                vals[~voiced] = np.interp(
                    np.flatnonzero(~voiced),
                    np.flatnonzero(voiced),
                    vals[voiced],
                )
        else:
            vals[:] = 0.0
        start = j0 - c0
        f0_ext = np.asarray(vals[start : start + n_ext], dtype=np.float32)
        v_ext = np.asarray(raw_voiced[start : start + n_ext], dtype=bool)
        self._last_f0_ext = f0_ext
        self._last_f0_voiced_ext = v_ext
        self._last_f0_q = int(q)
        f0_rep = self._repair_f0(f0_ext, v_ext, j0, emit_count=emit_count)
        return f0_rep[:emit_count].copy()

    def _prepare_content_slice(
        self, j0: int, count: int, out_np: np.ndarray, avail_total: int | None = None
    ) -> tuple[int, np.ndarray]:
        import soxr

        j = np.arange(j0, j0 + count)
        g = np.floor(j * CONTENT_RATIO).astype(np.int64)
        g0 = int(g[0])
        b_slice = max(0, ((g0 - 16) // 4) * 4)
        start_in = (b_slice // 4) * 2205
        sl = self._content_slice_buf[: self._content_in_len]
        total_available = self._total_in if avail_total is None else min(self._total_in, int(avail_total))
        avail = max(0, min(total_available - start_in, self._content_in_len))
        if avail > 0:
            sl[:avail] = self._buf[start_in : start_in + avail]
        if avail < self._content_in_len:
            need = self._content_in_len - avail
            if self.content_tail_mode == "reflect" and avail >= 2:
                sl[avail:] = np.pad(sl[:avail], (0, need), mode="reflect")[avail:]
            elif self.content_tail_mode == "repeat" and avail > 0:
                sl[avail:] = sl[avail - 1]
            else:
                sl[avail:] = 0.0
        enc = np.asarray(
            soxr.resample(sl, self.sample_rate, self.encoder_rate, quality="HQ"),
            dtype=np.float32,
        )
        if enc.size < self._content_graph_len:
            out_np[: enc.size] = enc
            out_np[enc.size :] = 0.0
        else:
            out_np[:] = enc[: self._content_graph_len]
        return b_slice, g

    def _launch_content_slot(self, slot: int) -> None:
        import torch

        if self.pair_compute:
            self._content_in_buf[0, 0].copy_(self._pair_content_in_pin[slot], non_blocking=True)
            self._content_graph.replay()
            self._pair_content_out_pin[slot].copy_(self._content_out, non_blocking=True)
            return
        with torch.cuda.stream(self._content_stream):
            self._content_in_buf[0, 0].copy_(self._pair_content_in_pin[slot], non_blocking=True)
            self._content_graph.replay()
            self._pair_content_out_pin[slot].copy_(self._content_out, non_blocking=True)

    def _launch_content_pair(self, active_slots: list[int]) -> None:
        import torch

        if not self.content_batch2:
            for slot in active_slots:
                self._launch_content_slot(slot)
            return
        for slot in (0, 1):
            if slot not in active_slots:
                self._pair_content_in_np[slot].fill(0.0)
            self._content_in_buf[slot, 0].copy_(self._pair_content_in_pin[slot], non_blocking=True)
        self._content_graph.replay()
        self._pair_content_out_pin.copy_(self._content_out, non_blocking=True)

    def _capture_first_block_baseline(self) -> None:
        import torch

        j0 = 0
        q = self._queue_f0(j0)
        b_slice, g = self._prepare_content_slice(j0, 16, self._pair_content_in_np[0])
        with torch.cuda.stream(self._content_stream):
            self._content_in_buf[0, 0].copy_(self._pair_content_in_pin[0], non_blocking=True)
            self._content_graph.replay()
            self._pair_content_out_pin[0].copy_(self._content_out, non_blocking=True)
        volume = self._extract_volume(j0, 16)
        self._f0_stream.synchronize()
        self._content_stream.synchronize()
        raw = self._pair_content_out_np[0]
        local_idx = g - b_slice
        if np.any(local_idx < 0) or np.any(local_idx >= raw.shape[0]):
            raise RuntimeError("content slice index out of range")
        content = raw[local_idx].astype(np.float32, copy=True)
        f0 = self._finish_f0(self._f0_out_np, q, j0, emit_count=16)
        self._pair_first_cache = (content, f0, volume)
        self._pair_first_captured = True

    def _extract_block(self, block: int) -> Any:
        j0 = block * self.emit_frames
        t0 = time.perf_counter()
        if self.pair_compute:
            half = self.emit_frames // 2
            if half * 2 != self.emit_frames or half <= 0:
                raise ValueError("pair_compute requires an even emit_frames")
            inner0 = 2 * block
            inner1 = inner0 + 1
            total_inner = int(math.ceil(self._total_in / (half * self.hop_samples)))
            has_second = inner1 < total_inner
            pair_avail = self._total_in
            avail0 = self._pair_mid_avail if self._pair_mid_avail is not None else pair_avail
            avail1 = pair_avail
            q0, q1 = self._queue_f0_pair(j0, avail0, j0 + half, avail1, has_second)
            t1 = time.perf_counter()
            active = []
            if has_second:
                b0, g0 = self._prepare_content_slice(
                    j0, half, self._pair_content_in_np[0], avail_total=avail0
                )
                b1, g1 = self._prepare_content_slice(
                    j0 + half, half, self._pair_content_in_np[1], avail_total=avail1
                )
                active.append((0, b0, g0, j0))
                active.append((1, b1, g1, j0 + half))
            else:
                b0, g0 = self._prepare_content_slice(
                    j0, half, self._pair_content_in_np[0], avail_total=avail0
                )
                active.append((0, b0, g0, j0))
            t2 = time.perf_counter()
            self._launch_content_pair([slot for slot, _, _, _ in active])
            if has_second:
                volume = self._extract_volume(j0, self.emit_frames)
            else:
                vol0 = self._extract_volume(j0, half)
                volume = np.concatenate([vol0, np.zeros(half, dtype=np.float32)], axis=0).astype(np.float32)
            t3 = time.perf_counter()
            self._f0_stream.synchronize()
            import torch
            torch.cuda.current_stream().synchronize()
            t4 = time.perf_counter()
            parts = []
            for slot, b_slice, g, _ in active:
                raw = self._pair_content_out_np[slot]
                local_idx = g - b_slice
                if np.any(local_idx < 0) or np.any(local_idx >= raw.shape[0]):
                    raise RuntimeError("content slice index out of range")
                parts.append(raw[local_idx].astype(np.float32, copy=True))
            if not has_second:
                parts.append(np.zeros((half, 256), dtype=np.float32))
            content = np.concatenate(parts, axis=0).astype(np.float32)
            f0_first = self._finish_f0(self._f0_out_np[0], q0, j0, emit_count=half)
            if has_second:
                f0_second = self._finish_f0(self._f0_out_np[1], q1, j0 + half, emit_count=half)
            else:
                f0_second = np.zeros(half, dtype=np.float32)
            f0 = np.concatenate([f0_first, f0_second], axis=0).astype(np.float32)
            self._pair_mid_avail = None
            t5 = time.perf_counter()
            self.last_timings = {
                "f0_prepare_launch_ms": (t1 - t0) * 1000.0,
                "content_resample_launch_ms": (t2 - t1) * 1000.0,
                "volume_ms": (t3 - t2) * 1000.0,
                "gpu_sync_ms": (t4 - t3) * 1000.0,
                "finish_ms": (t5 - t4) * 1000.0,
                "content_ms": (t2 - t1) * 1000.0,
                "f0_ms": (t1 - t0) * 1000.0,
                "total_ms": (t5 - t0) * 1000.0,
            }
            return content, f0, volume
        q = self._queue_f0(j0)
        t1 = time.perf_counter()
        b_slice, g = self._queue_content(j0)
        t2 = time.perf_counter()
        volume = self._extract_volume(j0)
        t3 = time.perf_counter()
        self._f0_stream.synchronize()
        self._content_stream.synchronize()
        t4 = time.perf_counter()
        raw = self._content_out_np
        local_idx = g - b_slice
        if np.any(local_idx < 0) or np.any(local_idx >= raw.shape[0]):
            raise RuntimeError("content slice index out of range")
        content = raw[local_idx].astype(np.float32, copy=True)
        f0 = self._finish_f0(self._f0_out_np[0], q, j0)
        t5 = time.perf_counter()
        self.last_timings = {
            "f0_prepare_launch_ms": (t1 - t0) * 1000.0,
            "content_resample_launch_ms": (t2 - t1) * 1000.0,
            "volume_ms": (t3 - t2) * 1000.0,
            "gpu_sync_ms": (t4 - t3) * 1000.0,
            "finish_ms": (t5 - t4) * 1000.0,
            "content_ms": (t2 - t1) * 1000.0,
            "f0_ms": (t1 - t0) * 1000.0,
            "total_ms": (t5 - t0) * 1000.0,
        }
        return content, f0, volume

    def _synthesize_future_to(self, target_total: int) -> dict[str, float]:
        """Temporarily extend real PCM to ``target_total`` for first-block extraction.

        The synthetic extension repeats the last detected pitch period
        (fractional-period interpolation) so content/RMVPE boundary windows see a
        plausible continuation rather than an immediate reflect edge.  The
        logical total is restored by the caller after block extraction; the
        synthetic tail is overwritten as real chunks arrive.
        """
        real_total = int(self._total_in)
        need = int(target_total) - real_total
        if need <= 0:
            return {"extrap_samples": 0, "extrap_mode": 0.0, "extrap_period": 0.0, "extrap_corr": 0.0}
        if target_total > self._buf.size:
            cap = self._buf.size
            while cap < target_total:
                cap *= 2
            new = np.zeros(cap, dtype=np.float32)
            new[:real_total] = self._buf[:real_total]
            self._buf = new
        win = min(int(self.first_block_extrap_window), real_total)
        used_fallback = 1.0
        period = 0.0
        strength = 0.0
        rms = 0.0
        prev_rms = 0.0
        if win >= 512:
            w = self._buf[real_total - win : real_total].astype(np.float64)
            rms = float(np.sqrt(np.mean(w * w)))
            if real_total >= 2 * win:
                wp = self._buf[real_total - 2 * win : real_total - win].astype(np.float64)
                prev_rms = float(np.sqrt(np.mean(wp * wp)))
            else:
                prev_rms = rms
            w = w - w.mean()
            energy = float(np.dot(w, w))
            if energy > 1e-10 and rms > 1e-5:
                n = w.size
                lo, hi = 55, min(800, n - 2)
                nfft = 1 << int(math.ceil(math.log2(2 * n)))
                spec = np.fft.rfft(w, n=nfft)
                ac = np.fft.irfft(spec * np.conj(spec), n=nfft)[: hi + 1]
                ac0 = max(float(ac[0]), 1e-15)
                lags = np.arange(lo, hi + 1)
                vals = ac[lo : hi + 1] / ((n - lags) / float(n) * ac0)
                j = int(np.argmax(vals))
                strength = float(vals[j])
                lag = float(lo + j)
                if 0 < lag < len(ac) - 1:
                    y0, y1, y2 = float(ac[int(lag) - 1]), float(ac[int(lag)]), float(ac[int(lag) + 1])
                    den = y0 - 2.0 * y1 + y2
                    if abs(den) > 1e-12:
                        lag = float(int(lag)) + 0.5 * (y0 - y2) / den
                period = max(20.0, lag)
        ratio = float(rms / prev_rms) if prev_rms > 1e-6 else 999.0
        rlo, rhi = self.first_block_extrap_ratio_range
        ready = bool(
            rms >= float(self.first_block_extrap_min_rms)
            and strength >= float(self.first_block_extrap_min_corr)
            and period < real_total - 2
            and rlo <= ratio <= rhi
        )
        stats = {
            "extrap_ready": 1.0 if ready else 0.0,
            "extrap_samples": int(need),
            "extrap_mode": 1.0,
            "extrap_period": float(period),
            "extrap_corr": float(strength),
            "extrap_rms": float(rms),
            "extrap_prev_rms": float(prev_rms),
            "extrap_rms_ratio": float(ratio),
        }
        if not ready:
            self._first_extrap_stats = stats
            return stats
        if strength >= self.first_block_extrap_min_corr and period < real_total - 2:
            idx = (real_total - period) + (np.arange(need, dtype=np.float64) % period)
            lo_idx = np.floor(idx).astype(np.int64)
            frac = (idx - lo_idx).astype(np.float32)
            lo_idx = np.clip(lo_idx, 0, real_total - 2)
            sample = self._buf[lo_idx] * (1.0 - frac) + self._buf[lo_idx + 1] * frac
            self._buf[real_total:target_total] = sample.astype(np.float32)
            used_fallback = 0.0
        if used_fallback:
            base = self._buf[:real_total]
            if real_total >= 2:
                tail = np.pad(base, (0, need), mode="reflect")[real_total:]
            elif real_total == 1:
                tail = np.full(need, base[0], dtype=np.float32)
            else:
                tail = np.zeros(need, dtype=np.float32)
            self._buf[real_total:target_total] = tail.astype(np.float32)
        stats["extrap_mode"] = float(used_fallback)
        self._first_extrap_stats = stats
        return stats

    # ------------------------------------------------------------------ public
    def push_pcm(self, audio: np.ndarray) -> list[Any]:
        from .feature_block import StreamingFeatureBlock

        value = np.asarray(audio, dtype=np.float32).reshape(-1)
        self._append(value)
        if self.pair_compute and self._pair_mid_avail is None:
            inner0 = 2 * self._next_block
            half = self.emit_frames // 2
            inner0_need = ((inner0 + 1) * half + self.lookahead_frames) * self.hop_samples
            if self._total_in >= inner0_need:
                self._pair_mid_avail = self._total_in
        blocks = []
        while True:
            block = self._next_block
            need = self._need_input_samples(block)
            if (
                self.first_block_extrapolate
                and block == 0
                and self.lookahead_frames > 0
                and self._total_in < need
            ):
                trigger = self.emit_frames * self.hop_samples
                if self._total_in < trigger:
                    break
                real_total = self._total_in
                stats = self._synthesize_future_to(need)
                if not stats.get("extrap_ready"):
                    break
                self._total_in = int(need)
                content, f0, volume = self._extract_block(0)
                self._total_in = real_total
                self._next_block = 1
                blocks.append(
                    StreamingFeatureBlock(
                        content=content,
                        f0=f0,
                        volume=volume,
                        source_speaker=np.zeros((256,), dtype=np.float32),
                    )
                )
                continue
            if self._total_in < need:
                break
            content, f0, volume = self._extract_block(block)
            self._next_block += 1
            blocks.append(
                StreamingFeatureBlock(
                    content=content,
                    f0=f0,
                    volume=volume,
                    source_speaker=np.zeros((256,), dtype=np.float32),
                )
            )
        return blocks

    def flush(self) -> list[Any]:
        from .feature_block import StreamingFeatureBlock

        if self.pair_compute and self._pair_mid_avail is None:
            inner0 = 2 * self._next_block
            half = self.emit_frames // 2
            inner0_need = ((inner0 + 1) * half + self.lookahead_frames) * self.hop_samples
            if self._total_in >= inner0_need:
                self._pair_mid_avail = self._total_in
        total_blocks = int(
            math.ceil(self._total_in / (self.emit_frames * self.hop_samples))
        )
        blocks = []
        while self._next_block < total_blocks:
            block = self._next_block
            content, f0, volume = self._extract_block(block)
            self._next_block += 1
            blocks.append(
                StreamingFeatureBlock(
                    content=content,
                    f0=f0,
                    volume=volume,
                    source_speaker=np.zeros((256,), dtype=np.float32),
                )
            )
        return blocks


def _load_state_compatible(module: Any, state: dict[str, Any]) -> None:
    """Load a state dict strictly, accepting legacy prefixed module names."""
    target = module.state_dict()
    remapped: dict[str, Any] = {}
    for key, value in state.items():
        if key in target:
            remapped[key] = value
            continue
        matches = []
        parts = key.split(".")
        for candidate in target:
            cparts = candidate.split(".")
            if len(parts) != len(cparts):
                continue
            if all(a == b or a.endswith("_" + b) for a, b in zip(parts, cparts)):
                matches.append(candidate)
        if len(matches) == 1:
            remapped[matches[0]] = value
        else:
            remapped[key] = value
    module.load_state_dict(remapped, strict=True)


class FastGraphBlockMelStreamV2:
    """CUDA-graph captured bounded-window block stream for arbitrary emit/history."""

    def __init__(
        self,
        renderer: Any,
        *,
        steps: int | None = None,
        ola_frames: int = 16,
        emit_frames: int | None = None,
        history_frames: int | None = None,
        window_frames: int | None = None,
        denoise_dtype: str = "fp32",
        denoise_impl: str = "baseline",
        half_stitch: bool = False,
        half_stitch_extra_context: int = 0,
        vocoder_fp16: bool = False,
        vocoder_opt: bool = False,
        ddsp_opt: bool = False,
        ddsp_compile: bool = False,
        denoiser_bmm_opt: bool = False,
    ) -> None:
        import torch
        from tidesvc.streaming.model import CarriedSine, constant_power_ramp

        self.torch = torch
        self.renderer = renderer
        self.device = renderer.device
        self.model = renderer.model
        self.model.eval()
        self.emit = int(emit_frames if emit_frames is not None else self.model.emit)
        self.history = int(
            history_frames if history_frames is not None else self.model.history
        )
        self.window = int(
            window_frames if window_frames is not None else self.model.window
        )
        if self.history + self.emit != self.window:
            raise ValueError("history + emit must equal window")
        self.steps = int(renderer.steps if steps is None else steps)
        self.t_max = int(self.model.k_step)
        self.ola_frames = int(ola_frames)
        self.half_stitch = bool(half_stitch)
        self.half_stitch_extra_context = max(0, int(half_stitch_extra_context))
        self.ola = (0 < self.ola_frames <= self.emit) and not self.half_stitch
        self.diffusion = self.model.official.diff_model
        self.history_source = str(getattr(self.model, "history_source", "coarse"))
        self._denoise_radius = _wavenet_radius(self.diffusion.denoise_fn)
        self.denoise_dtype = str(denoise_dtype)
        self.denoise_impl = str(denoise_impl)
        if self.denoise_dtype != "fp32":
            if self._denoise_radius is None:
                raise RuntimeError("Precision override requires the WaveNet denoiser")
            _dt = {"fp16": torch.float16, "bf16": torch.bfloat16}[self.denoise_dtype]
            self.diffusion.denoise_fn.to(device=self.device, dtype=_dt)
        self.voc_context_frames = 16
        self.coeffs = make_dpmpp_coeffs(self.diffusion, self.steps, self.t_max)
        dev = self.device
        self.coeffs["t_inputs"] = [t.to(dev).reshape(1) for t in self.coeffs["t_inputs"]]
        self._precomputed_steps = None
        if self._denoise_radius is not None:
            _layers = self.diffusion.denoise_fn.residual_layers
            _dtype = next(self.diffusion.denoise_fn.parameters()).dtype
            _steps = []
            with torch.no_grad():
                for _idx in range(self.steps):
                    _ds = self.diffusion.denoise_fn.diffusion_embedding(self.coeffs["t_inputs"][_idx])
                    if _ds.dtype != _dtype:
                        _ds = _ds.to(_dtype)
                    _ds = self.diffusion.denoise_fn.mlp(_ds)
                    _steps.append(tuple(
                        _layer.diffusion_projection(_ds).unsqueeze(-1).contiguous()
                        for _layer in _layers
                    ))
            self._precomputed_steps = _steps
        self._fast_denoise = None
        self._fast_steps = None
        if self.denoise_impl != "baseline":
            if self._fast_denoise is None and self._denoise_radius is None:
                raise RuntimeError("GEMM denoise implementation requires WaveNet denoiser")
            self._fast_denoise = FastWaveNetRows(self.diffusion.denoise_fn, dev)
            if self._precomputed_steps is not None:
                self._fast_steps = self._fast_denoise.precompute_steps(self._precomputed_steps)
            if self.denoise_impl in ("gemm_compile", "gemm_compile_max"):
                mode = "max-autotune-no-cudagraphs" if self.denoise_impl.endswith("_max") else "default"
                self._fast_denoise.install_compile(mode=mode, warm_steps=self._fast_steps[0])

        self.speaker_buf = torch.zeros((1, 256), device=dev, dtype=torch.float32)
        self.source_state = torch.zeros((1, self.history, 256), device=dev)
        self.f0_state = torch.zeros((1, self.history), device=dev)
        self.volume_state = torch.zeros((1, self.history), device=dev)
        self.noise_state = torch.zeros((1, self.history * 512), device=dev)
        self.mel_state = torch.full((1, self.history, 128), -12.0, device=dev)
        self.phase_buf = torch.zeros((1, 1), device=dev, dtype=torch.float64)
        self.voc_phase_buf = torch.zeros((1, 1), device=dev, dtype=torch.float64)
        self.source_in_buf = torch.zeros((1, self.emit, 256), device=dev)
        self.f0_in_buf = torch.zeros((1, self.emit), device=dev)
        self.volume_in_buf = torch.zeros((1, self.emit), device=dev)
        self.noise_in_buf = torch.zeros((1, self.emit * 512), device=dev)
        self.initial_noise_buf = torch.zeros((1, 1, 128, self.emit), device=dev)
        self.audio_out_buf = torch.zeros((1, self.emit * 512), device=dev)
        self.ola_pending = torch.zeros((1, self.emit * 512), device=dev)
        self.half_tail_buf = torch.zeros((1, (self.emit // 2) * 512), device=dev)
        self.pending_tail_buf = torch.zeros((1, (self.emit // 2) * 512), device=dev)
        self.half_stitch_ola_scale = 1.0 / 1.28856
        if self.ola:
            rise, fall = constant_power_ramp(self.emit * 512, dev)
            self.ola_rise = rise[None]
            self.ola_fall = fall[None]
        elif self.half_stitch:
            # Match the frozen baseline OLA32 crossfade weights (constant-power
            # sin/cos ramp over one 32-frame emit block), split into the two
            # 16-frame output sub-blocks, with output RMS renormalized to the
            # single-render level (~1/1.2886).
            rise, fall = constant_power_ramp(self.emit * 512, dev)
            half_n = (self.emit // 2) * 512
            sc = float(self.half_stitch_ola_scale)
            self.hs_rise_first = (rise[:half_n].view(1, -1) * sc)
            self.hs_fall_first = (fall[:half_n].view(1, -1) * sc)
            self.hs_first_sum = self.hs_rise_first + self.hs_fall_first
            self.hs_rise_second = (rise[half_n:].view(1, -1) * sc)
            self.hs_fall_second = (fall[half_n:].view(1, -1) * sc)
            self.hs_second_sum = self.hs_rise_second + self.hs_fall_second
            self.ola_rise = None
            self.ola_fall = None
        else:
            self.ola_rise = None
            self.ola_fall = None
            self.hs_rise_first = self.hs_fall_first = self.hs_first_sum = None
            self.hs_rise_second = self.hs_fall_second = self.hs_second_sum = None

        t_idx = self.t_max - 1
        self.sqrt_alpha_q = self.diffusion.sqrt_alphas_cumprod[t_idx].reshape(1)
        self.sqrt_one_minus_alpha_q = self.diffusion.sqrt_one_minus_alphas_cumprod[
            t_idx
        ].reshape(1)

        self.vocoder = self.model.vocoder._get()
        network = self.vocoder.vocoder.model
        self._original_sine = network.m_source.l_sin_gen
        if isinstance(self._original_sine, CarriedSine):
            raise RuntimeError("Model already carries a waveform session exciter")
        gen0 = torch.Generator(device=dev).manual_seed(0)
        sine = CarriedSine(self._original_sine, dev, gen0)
        sine.phase = self.voc_phase_buf
        network.m_source.l_sin_gen = sine
        self.sine = sine
        self.vocoder_fp16 = bool(vocoder_fp16)
        if self.vocoder_fp16:
            sine_offsets_fp32 = sine.offsets.detach().clone()
            network.half()
            sine.offsets = sine_offsets_fp32
            sine.out_dtype = torch.float16
        self.vocoder_opt = bool(vocoder_opt)
        self.ddsp_opt = bool(ddsp_opt)
        self.ddsp_compile = bool(ddsp_compile)
        self.denoiser_bmm_opt = bool(denoiser_bmm_opt)
        if self.vocoder_opt:
            from .accel_kernels import install_vocoder_channels_last
            install_vocoder_channels_last(
                self, compile_opt=True, compile_mode="max-autotune-no-cudagraphs"
            )
        if self.ddsp_opt:
            from .accel_kernels import materialize_unit2ctrl, compile_unit2ctrl
            materialize_unit2ctrl(self)
            if self.ddsp_compile:
                compile_unit2ctrl(self)
        self._fast_sampler = None
        if self.denoiser_bmm_opt and self._fast_denoise is not None:
            from .accel_kernels import build_fast_denoiser_sampler
            self._fast_sampler = build_fast_denoiser_sampler(self)

        stream = torch.cuda.Stream(device=dev)
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream), torch.no_grad():
            # populate lazy STFT caches with normal tensors before capture
            _ = self.vocoder.extract(torch.zeros((1, self.window * 512), device=dev))
            for _ in range(3):
                self._run_push_body()
        torch.cuda.current_stream().wait_stream(stream)
        torch.cuda.synchronize()
        self._reset_state()
        g = torch.cuda.CUDAGraph()
        pool = torch.cuda.graph_pool_handle()
        with torch.no_grad(), torch.cuda.graph(g, pool=pool):
            self._run_push_body()
        torch.cuda.synchronize()
        self._push_graph = g
        self._push_graph_pool = pool
        self._reset_state()
        self._generator = torch.Generator(device=dev).manual_seed(0)
        self._first_push = True
        self._async_pool: list[tuple[Any, np.ndarray, Any]] = []
        self._async_free: list[int] = []

    def _get_async_slot(self) -> int:
        import torch

        if self._async_free:
            return self._async_free.pop()
        idx = len(self._async_pool)
        buf = torch.empty(
            (1, self.emit * 512), dtype=torch.float32, pin_memory=True
        )
        self._async_pool.append((buf, buf.numpy(), torch.cuda.Event()))
        return idx

    def push_async(self, source: np.ndarray, f0: np.ndarray, volume: np.ndarray) -> dict[str, Any]:
        import time
        import torch

        dev = self.device
        t0 = time.perf_counter()
        noise = (
            torch.rand((1, self.emit * 512), device=dev, generator=self._generator)
            * 2
            - 1
        )
        initial_noise = torch.randn(
            (1, 1, 128, self.window), device=dev, generator=self._generator
        )
        with torch.inference_mode():
            self.source_in_buf.copy_(
                torch.as_tensor(source, device=dev, dtype=torch.float32).reshape(
                    1, self.emit, 256
                )
            )
            self.f0_in_buf.copy_(
                torch.as_tensor(f0, device=dev, dtype=torch.float32).reshape(1, self.emit)
            )
            self.volume_in_buf.copy_(
                torch.as_tensor(volume, device=dev, dtype=torch.float32).reshape(
                    1, self.emit
                )
            )
            self.noise_in_buf.copy_(noise)
            self.initial_noise_buf.copy_(initial_noise[..., -self.emit :])
            t_prep = time.perf_counter()
            self._push_graph.replay()
            is_first = bool(self._first_push) if not self.ola else bool(self._first_push)
            if self.half_stitch:
                mode = "half_first" if self._first_push else "half"
                self._first_push = False
            elif self.ola and self._first_push:
                mode = "empty"
                self._first_push = False
            else:
                mode = "full"
                self._first_push = False
            slot = self._get_async_slot()
            buf, buf_np, ev = self._async_pool[slot]
            buf.copy_(self.audio_out_buf, non_blocking=True)
            ev.record()
            t_enqueued = time.perf_counter()
        self.last_push_timings = {
            "prep_rng_copy_ms": (t_prep - t0) * 1000.0,
            "enqueue_ms": (t_enqueued - t_prep) * 1000.0,
            "total_ms": (t_enqueued - t0) * 1000.0,
        }
        return {"slot": slot, "mode": mode, "nfe": self.steps, "event": ev}

    def async_ready(self, handle: dict[str, Any]) -> bool:
        return bool(self._async_pool[handle["slot"]][2].query())

    def take_async(self, handle: dict[str, Any], wait: bool = True) -> list[np.ndarray] | None:
        slot = handle["slot"]
        buf, buf_np, ev = self._async_pool[slot]
        if wait:
            ev.synchronize()
        elif not ev.query():
            return None
        flat = buf_np.reshape(-1)
        mode = handle["mode"]
        out: list[np.ndarray]
        if mode == "half_first":
            half = (self.emit // 2) * 512
            out = [flat[half:].copy()]
        elif mode == "half":
            half = (self.emit // 2) * 512
            out = [flat[:half].copy(), flat[half:].copy()]
        elif mode == "empty":
            out = []
        else:
            out = [flat.copy()]
        self._async_free.append(slot)
        return out

    def _reset_state(self) -> None:
        torch = self.torch
        self.speaker_buf.zero_()
        self.source_state.zero_()
        self.f0_state.zero_()
        self.volume_state.zero_()
        self.noise_state.zero_()
        self.mel_state.fill_(-12.0)
        self.phase_buf.zero_()
        self.voc_phase_buf.zero_()
        self.ola_pending.zero_()
        self.half_tail_buf.zero_()
        self.pending_tail_buf.zero_()
        self.audio_out_buf.zero_()

    def start_session(self, speaker: np.ndarray, seed: int) -> None:
        import torch

        dev = self.device
        sp = torch.as_tensor(np.asarray(speaker, dtype=np.float32), device=dev).reshape(1, 256)
        self._reset_state()
        self.speaker_buf.copy_(sp)
        gen = torch.Generator(device=dev).manual_seed(int(seed) + 1)
        offsets = torch.rand(
            (1, 1, self.sine.offsets.shape[-1]), device=dev, generator=gen
        )
        offsets[..., 0] = 0.0
        self.sine.offsets.copy_(offsets)
        self._generator = torch.Generator(device=dev).manual_seed(int(seed))
        self._first_push = True
        self._closed = False

    def _run_push_body(self) -> None:
        torch = self.torch
        from tidesvc.streaming.model import render_ddsp

        window_source = torch.cat((self.source_state, self.source_in_buf), dim=1)
        window_f0 = torch.cat((self.f0_state, self.f0_in_buf), dim=1)
        window_volume = torch.cat((self.volume_state, self.volume_in_buf), dim=1)
        window_noise = torch.cat((self.noise_state, self.noise_in_buf), dim=1)
        wave, hidden, _ = render_ddsp(
            self.model.official,
            window_source,
            window_f0,
            window_volume,
            self.speaker_buf,
            self.phase_buf,
            window_noise,
        )
        coarse = self.model.vocoder.extract(wave)
        diffusion = self.diffusion
        normalized = diffusion.norm_spec(coarse).transpose(1, 2)[:, None]
        if self.history_source == "self":
            history_mel = diffusion.norm_spec(self.mel_state).transpose(1, 2)[:, None]
        else:
            history_mel = normalized[..., : self.history]
        normalized_last = normalized[..., -self.emit :]
        x_init = (
            self.sqrt_alpha_q * normalized_last
            + self.sqrt_one_minus_alpha_q * self.initial_noise_buf
        )
        cond = hidden.transpose(1, 2)
        if self._fast_sampler is not None:
            generated = self._fast_sampler(
                self._fast_denoise, x_init, history_mel, cond, self.coeffs, self.emit,
                self._denoise_radius, precomputed_steps_rows=self._fast_steps,
            )
        elif self._fast_denoise is not None:
            generated = _graph_sample_block_sliced_fast(
                self._fast_denoise, x_init, history_mel, cond, self.coeffs, self.emit,
                self._denoise_radius, precomputed_steps_rows=self._fast_steps,
            )
        elif self._denoise_radius is not None and self.history >= self._denoise_radius:
            generated = _graph_sample_block_sliced(
                diffusion, x_init, history_mel, cond, self.coeffs, self.emit,
                self._denoise_radius, precomputed_steps=self._precomputed_steps,
            )
        else:
            generated = graph_sample_block(
                diffusion, x_init, history_mel, cond, self.coeffs
            )
        mel = diffusion.denorm_spec(generated.squeeze(1).transpose(1, 2))[
            :, -self.emit :
        ]
        voc_ctx = int(getattr(self, "voc_context_frames", 16))
        mel_full = torch.cat((self.mel_state, mel), dim=1)
        if self.half_stitch:
            # Model block covers emit=2*output_block frames.  We need output
            # window positions [H-E/2, H+E/2) (E frames) with 16-frame context on
            # both sides, i.e. input frames [H-E, H+E) = 2*E frames.
            voc_keep = min(self.window, 2 * self.emit + 2 * self.half_stitch_extra_context)
            voc_start = self.window - voc_keep
            mel_voc = mel_full[:, voc_start:, :]
            f0_voc = window_f0[:, voc_start:]
            if voc_start > 0:
                voc_phase = (
                    self.phase_buf
                    + window_f0[:, :voc_start].double().sum(dim=1, keepdim=True)
                    * 512
                    / 44100
                ).remainder(1)
                self.voc_phase_buf.copy_(voc_phase)
            else:
                self.voc_phase_buf.copy_(self.phase_buf)
            if self.vocoder_fp16:
                audio_window = self.vocoder.infer(mel_voc.half(), f0_voc).float()
            else:
                audio_window = self.vocoder.infer(mel_voc, f0_voc)
            flat_trim = audio_window.reshape(1, -1)
            out_start = self.history - self.emit // 2 - voc_start
            out_end = out_start + self.emit
            tail_end = self.window - voc_start
            half_n = self.emit // 2
            a_ctx = flat_trim[:, out_start * 512 : (out_start + half_n) * 512]
            b_ctx = flat_trim[:, (out_start + half_n) * 512 : out_end * 512]
            edge_tail = flat_trim[:, out_end * 512 : tail_end * 512]
            # A (second half of prior 32-frame block): blend pending edge
            # render with current context render using second-half OLA weights.
            a_ola = self.pending_tail_buf * self.hs_fall_second + a_ctx * self.hs_rise_second
            # B (first half of current 32-frame block): pending/context renders
            # are locally equivalent; apply the first-half constant-power sum.
            b_ola = b_ctx * self.hs_first_sum
            self.audio_out_buf[:, : half_n * 512].copy_(a_ola)
            self.audio_out_buf[:, half_n * 512 :].copy_(b_ola)
            # Store scaled final-half tail for flush; save raw edge render as
            # pending edge for the next push's A blend.
            self.half_tail_buf.copy_(edge_tail * self.hs_second_sum)
            self.pending_tail_buf.copy_(edge_tail)
        else:
            voc_keep = min(self.window, 2 * self.emit + voc_ctx)
            voc_start = self.window - voc_keep
            mel_voc = mel_full[:, voc_start:, :]
            f0_voc = window_f0[:, voc_start:]
            if voc_start > 0:
                voc_phase = (
                    self.phase_buf
                    + window_f0[:, :voc_start].double().sum(dim=1, keepdim=True)
                    * 512
                    / 44100
                ).remainder(1)
                self.voc_phase_buf.copy_(voc_phase)
            else:
                self.voc_phase_buf.copy_(self.phase_buf)
            if self.vocoder_fp16:
                audio_window = self.vocoder.infer(mel_voc.half(), f0_voc).float()
            else:
                audio_window = self.vocoder.infer(mel_voc, f0_voc)
            flat_tail = audio_window.reshape(1, -1)[:, -2 * self.emit * 512 :]
            if self.ola:
                current = flat_tail[:, : self.emit * 512]
                self.audio_out_buf.copy_(
                    self.ola_pending * self.ola_fall + current * self.ola_rise
                )
                self.ola_pending.copy_(flat_tail[:, self.emit * 512 :])
            else:
                self.audio_out_buf.copy_(flat_tail[:, -self.emit * 512 :])
        self.source_state.copy_(window_source[:, -self.history :])
        self.f0_state.copy_(window_f0[:, -self.history :])
        self.volume_state.copy_(window_volume[:, -self.history :])
        self.noise_state.copy_(window_noise[:, -self.history * 512 :])
        self.mel_state.copy_(
            torch.cat((self.mel_state, mel), dim=1)[:, -self.history :]
        )
        phase_next = (
            self.phase_buf
            + window_f0[:, : self.emit].double().sum(dim=1, keepdim=True)
            * 512
            / 44100
        ).remainder(1)
        self.phase_buf.copy_(phase_next)

    def push(self, source: np.ndarray, f0: np.ndarray, volume: np.ndarray) -> dict[str, Any]:
        import time
        import torch

        dev = self.device
        t0 = time.perf_counter()
        noise = (
            torch.rand((1, self.emit * 512), device=dev, generator=self._generator)
            * 2
            - 1
        )
        initial_noise = torch.randn(
            (1, 1, 128, self.window), device=dev, generator=self._generator
        )
        with torch.inference_mode():
            self.source_in_buf.copy_(
                torch.as_tensor(source, device=dev, dtype=torch.float32).reshape(
                    1, self.emit, 256
                )
            )
            self.f0_in_buf.copy_(
                torch.as_tensor(f0, device=dev, dtype=torch.float32).reshape(1, self.emit)
            )
            self.volume_in_buf.copy_(
                torch.as_tensor(volume, device=dev, dtype=torch.float32).reshape(
                    1, self.emit
                )
            )
            self.noise_in_buf.copy_(noise)
            self.initial_noise_buf.copy_(initial_noise[..., -self.emit :])
            t_prep = time.perf_counter()
            self._push_graph.replay()
            out = self.audio_out_buf.detach().cpu().numpy().copy()
            t_end = time.perf_counter()
        self.last_push_timings = {
            "prep_rng_copy_ms": (t_prep - t0) * 1000.0,
            "graph_plus_copy_ms": (t_end - t_prep) * 1000.0,
            "total_ms": (t_end - t0) * 1000.0,
        }
        if self.half_stitch:
            flat = out.reshape(-1)
            half = (self.emit // 2) * 512
            if self._first_push:
                arr = flat[half:].copy()
                self._first_push = False
                return {
                    "audio": arr[None],
                    "audio_blocks": [arr[None]],
                    "nfe": self.steps,
                }
            self._first_push = False
            blocks = [flat[:half].copy()[None], flat[half:].copy()[None]]
            return {"audio": out, "audio_blocks": blocks, "nfe": self.steps}
        if self.ola and self._first_push:
            self._first_push = False
            return {"audio": np.zeros((1, 0), dtype=np.float32), "nfe": self.steps}
        self._first_push = False
        return {"audio": out, "nfe": self.steps}

    def flush(self) -> Any:
        if self.half_stitch:
            if self._first_push:
                return None
            out = self.half_tail_buf.detach().cpu().numpy().copy()
            self.half_tail_buf.zero_()
            return out
        if not self.ola:
            return None
        out = self.ola_pending.detach().cpu().numpy().copy()
        self.ola_pending.zero_()
        return out

    def close(self) -> None:
        try:
            self.vocoder.vocoder.model.m_source.l_sin_gen = self._original_sine
        except Exception:
            pass


class PairedFeatureFrontend:
    """Pair two 16-frame frontend blocks into one 32-frame model block."""

    def __init__(self, inner: FastPCMFrontendV2, emit_frames: int) -> None:
        self.inner = inner
        self.emit_frames = int(emit_frames)
        self.history_frames = inner.history_frames
        self._pending: list[Any] = []
        self.last_timings: dict[str, float] = {}

    def _pair(self, a: Any, b: Any) -> Any:
        from .feature_block import StreamingFeatureBlock
        return StreamingFeatureBlock(
            content=np.concatenate([a.content, b.content], axis=0).astype(np.float32),
            f0=np.concatenate([a.f0, b.f0], axis=0).astype(np.float32),
            volume=np.concatenate([a.volume, b.volume], axis=0).astype(np.float32),
            source_speaker=a.source_speaker,
        )

    def _zero_block(self) -> Any:
        from .feature_block import StreamingFeatureBlock
        e = self.emit_frames
        return StreamingFeatureBlock(
            content=np.zeros((e, 256), dtype=np.float32),
            f0=np.zeros((e,), dtype=np.float32),
            volume=np.zeros((e,), dtype=np.float32),
            source_speaker=np.zeros((256,), dtype=np.float32),
        )

    def _drain(self) -> list[Any]:
        out = []
        while len(self._pending) >= 2:
            a = self._pending.pop(0)
            b = self._pending.pop(0)
            out.append(self._pair(a, b))
        return out

    def push_pcm(self, audio: np.ndarray) -> list[Any]:
        blocks = self.inner.push_pcm(audio)
        if blocks:
            self.last_timings = dict(self.inner.last_timings)
            self._pending.extend(blocks)
        return self._drain()

    def flush(self) -> list[Any]:
        blocks = self.inner.flush()
        if blocks:
            self.last_timings = dict(self.inner.last_timings)
            self._pending.extend(blocks)
        if len(self._pending) % 2 == 1:
            self._pending.append(self._zero_block())
        return self._drain()


class FastPCMStreamingSessionV2:
    def __init__(
        self,
        engine: "FastPCMStreamingEngineV2",
        prompt_audio: Any,
        seed: int,
    ) -> None:
        from pathlib import Path

        self.engine = engine
        self.frontend = engine.new_frontend()
        self.stream = engine.stream
        speaker = engine.speaker_embedding(Path(prompt_audio))
        self.stream.start_session(speaker, seed)
        self.input_samples = 0
        self.output_chunks: list[np.ndarray] = []

    def _push_blocks(self, blocks: Any, f0_factor: float = 1.0) -> list[np.ndarray]:
        factor = float(f0_factor) if f0_factor else 1.0
        out: list[np.ndarray] = []
        for block in blocks:
            f0 = block.f0 * factor if factor != 1.0 else block.f0
            result = self.stream.push(block.content, f0, block.volume)
            arrs = result.get("audio_blocks")
            if arrs is None:
                arrs = [result["audio"]]
            for item in arrs:
                arr = np.asarray(item, dtype=np.float32).reshape(-1)
                if arr.size:
                    out.append(arr.copy())
        return out

    def push_pcm(self, audio: np.ndarray, f0_factor: float = 1.0) -> list[np.ndarray]:
        value = np.asarray(audio, dtype=np.float32).reshape(-1)
        self.input_samples += int(value.size)
        return self._push_blocks(self.frontend.push_pcm(value), f0_factor)

    def flush(self, f0_factor: float = 1.0) -> list[np.ndarray]:
        blocks = self._push_blocks(self.frontend.flush(), f0_factor)
        tail = self.stream.flush()
        if tail is not None:
            arr = np.asarray(tail, dtype=np.float32).reshape(-1)
            if arr.size:
                blocks.append(arr.copy())
        return blocks


class FastPCMStreamingEngineV2:
    """Owns a V2 streaming model/extractor + captured graphs."""

    def __init__(
        self,
        *,
        root: Any,
        recipe_path: Any,
        checkpoint: Any,
        device_name: str = "cuda",
        threads: int = 2,
        base_seed: int = 4090,
        emit_frames: int = 16,
        history_frames: int = 144,
        window_frames: int | None = None,
        ola_frames: int = 16,
        lookahead_frames: int = 8,
        f0_tail_mode: str = "reflect",
        f0_slice_frames: int = 260,
        f0_left_ctx: int = 128,
        content_stretch: float = 0.0,
        content_tail_mode: str = "zero",
        denoise_dtype: str = "fp32",
        denoise_impl: str = "baseline",
        steps: int = 10,
        pair_emit: bool = False,
        half_stitch_extra_context: int = 0,
        frontend_pair_compute: bool = False,
        vocoder_fp16: bool = False,
        rmvpe_fp16: bool = False,
        rmvpe_bn_fuse: bool = False,
        content_batch2: bool = False,
        fast_finish: bool = False,
        rmvpe_channels_last: bool = False,
        content_compile: bool = False,
        first_block_extrapolate: bool = False,
        first_block_extrap_window: int = 4096,
        first_block_extrap_min_corr: float = 0.5,
        vocoder_opt: bool = False,
        ddsp_opt: bool = False,
        ddsp_compile: bool = False,
        denoiser_bmm_opt: bool = False,
    ) -> None:
        import json
        import torch
        from pathlib import Path
        from tidesvc.frontend.feature_extractor import FeatureExtractor
        from tidesvc.streaming.model import _LazyVocoder, build_streaming_model

        if threads > 0:
            torch.set_num_threads(int(threads))
        self.root = Path(root)
        self.recipe = json.loads(Path(recipe_path).read_text())
        self.checkpoint = Path(checkpoint)
        self.device = torch.device(device_name)
        if self.device.type == "cuda":
            if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
                raise RuntimeError("Expose exactly one evaluation GPU per engine")
            torch.cuda.set_device(0)
        from tidesvc.model.vocoder import Vocoder
        if window_frames is None:
            window_frames = history_frames + emit_frames
        self.emit_frames = int(emit_frames)
        self.history_frames = int(history_frames)
        self.window_frames = int(window_frames)
        if self.history_frames + self.emit_frames != self.window_frames:
            raise ValueError("history_frames + emit_frames must equal window_frames")
        self.ola_frames = int(ola_frames)
        self.lookahead_frames = int(lookahead_frames)
        self.f0_tail_mode = str(f0_tail_mode)
        self.f0_slice_frames = int(f0_slice_frames)
        self.f0_left_ctx = int(f0_left_ctx)
        self.content_stretch = float(content_stretch)
        self.content_tail_mode = str(content_tail_mode)
        self.denoise_dtype = str(denoise_dtype)
        self.denoise_impl = str(denoise_impl)
        self.vocoder_fp16 = bool(vocoder_fp16)
        self.rmvpe_fp16 = bool(rmvpe_fp16)
        self.rmvpe_bn_fuse = bool(rmvpe_bn_fuse)
        self.content_batch2 = bool(content_batch2)
        self.fast_finish = bool(fast_finish)
        self.rmvpe_channels_last = bool(rmvpe_channels_last)
        self.content_compile = bool(content_compile)
        self.first_block_extrapolate = bool(first_block_extrapolate)
        self.first_block_extrap_window = int(first_block_extrap_window)
        self.first_block_extrap_min_corr = float(first_block_extrap_min_corr)
        self.vocoder_opt = bool(vocoder_opt)
        self.ddsp_opt = bool(ddsp_opt)
        self.ddsp_compile = bool(ddsp_compile)
        self.denoiser_bmm_opt = bool(denoiser_bmm_opt)
        self.steps = int(steps)
        self.pair_emit = bool(pair_emit)
        self.half_stitch_extra_context = max(0, int(half_stitch_extra_context))
        self.frontend_pair_compute = bool(frontend_pair_compute)
        self.base_seed = int(base_seed)

        self.model_emit_frames = self.emit_frames * 2 if self.pair_emit else self.emit_frames
        self.model_window_frames = (
            self.history_frames + self.model_emit_frames if self.pair_emit else self.window_frames
        )
        if self.pair_emit:
            self.window_frames = self.model_window_frames
        recipe = json.loads(json.dumps(self.recipe))
        recipe["streaming"]["emit_frames"] = self.model_emit_frames
        recipe["streaming"]["window_frames"] = self.model_window_frames
        recipe["streaming"]["history_frames"] = self.history_frames
        recipe["streaming"]["diffusion_steps"] = self.steps
        self.effective_recipe = recipe

        self.model = build_streaming_model(recipe).to(self.device)
        self.model.vocoder = _LazyVocoder(
            lambda: Vocoder(
                "nsf-hifigan",
                str(self.root / recipe["preprocessing"]["vocoder_checkpoint"]),
                device=str(self.device),
            )
        )
        weights = torch.load(self.checkpoint, map_location="cpu", weights_only=True)
        if isinstance(weights, dict) and isinstance(weights.get("model"), dict):
            weights = weights["model"]
        target = (
            self.model
            if any(str(key).startswith("official.") for key in weights)
            else self.model.official
        )
        _load_state_compatible(target, weights)
        del weights
        self.model.eval()
        self.vocoder = self.model.vocoder._get()
        with torch.no_grad():
            self.vocoder.infer(
                torch.full((1, self.window_frames, 128), -12.0, device=self.device),
                torch.zeros((1, self.window_frames), device=self.device),
            )
        self.extractor = FeatureExtractor(self.effective_recipe, self.root, str(self.device))
        self.stream = FastGraphBlockMelStreamV2(
            self,
            steps=self.steps,
            ola_frames=0 if self.pair_emit else self.ola_frames,
            emit_frames=self.model_emit_frames,
            history_frames=self.history_frames,
            window_frames=self.model_window_frames,
            denoise_dtype=self.denoise_dtype,
            denoise_impl=self.denoise_impl,
            half_stitch=self.pair_emit,
            half_stitch_extra_context=self.half_stitch_extra_context,
            vocoder_fp16=self.vocoder_fp16,
            vocoder_opt=self.vocoder_opt,
            ddsp_opt=self.ddsp_opt,
            ddsp_compile=self.ddsp_compile,
            denoiser_bmm_opt=self.denoiser_bmm_opt,
        )
        frontend_emit = (
            self.model_emit_frames
            if (self.pair_emit and self.frontend_pair_compute)
            else self.emit_frames
        )
        self._frontend_proto = FastPCMFrontendV2(
            self.extractor,
            sample_rate=44100,
            encoder_rate=16000,
            hop_samples=512,
            history_frames=self.history_frames,
            emit_frames=frontend_emit,
            lookahead_frames=self.lookahead_frames,
            f0_tail_mode=self.f0_tail_mode,
            content_tail_mode=self.content_tail_mode,
            f0_slice_frames=self.f0_slice_frames,
            f0_left_ctx=self.f0_left_ctx,
            content_stretch=self.content_stretch,
            device=str(self.device),
            pair_compute=bool(self.pair_emit and self.frontend_pair_compute),
            rmvpe_fp16=self.rmvpe_fp16,
            rmvpe_bn_fuse=self.rmvpe_bn_fuse,
            content_batch2=bool(self.content_batch2 and self.pair_emit and self.frontend_pair_compute),
            fast_finish=self.fast_finish,
            rmvpe_channels_last=self.rmvpe_channels_last,
            content_compile=self.content_compile,
            first_block_extrapolate=self.first_block_extrapolate,
            first_block_extrap_window=self.first_block_extrap_window,
            first_block_extrap_min_corr=self.first_block_extrap_min_corr,
        )

    def speaker_embedding(self, path: Any) -> np.ndarray:
        from pathlib import Path

        path = Path(path).resolve()
        try:
            st = path.stat()
            key = (str(path), int(st.st_size), int(st.st_mtime_ns))
        except OSError:
            key = None
        cache = getattr(self, "_prompt_speaker_cache", None)
        if cache is None:
            cache = {}
            self._prompt_speaker_cache = cache
        if key is not None and key in cache:
            return cache[key]
        arr = None
        try:
            import librosa
            import torch
            from tidesvc.frontend import feature_extractor as pre

            audio16, _ = librosa.load(str(path), sr=16000, mono=True)
            with torch.inference_mode():
                x = pre._repeat_pad(
                    torch.from_numpy(np.asarray(audio16, dtype=np.float32)), 200
                )[None, None].to(self.device)
                encoded = self.extractor.encoder(x)
                xt = encoded.transpose(1, 2)
                xt = self.extractor.decoder.timbre_encoder(xt, None, None)
                xt = xt.transpose(1, 2)
                spk = torch.mean(xt, dim=2).squeeze(0).detach().cpu().numpy()
            if spk.size == 256:
                arr = np.asarray(spk, dtype=np.float32)
        except Exception:
            arr = None
        if arr is None:
            arr = np.asarray(
                self.extractor.extract({"audio_path": str(path)})["speaker"],
                dtype=np.float32,
            )
        if key is not None:
            cache[key] = arr
        return arr

    def new_frontend(self):
        fe = object.__new__(FastPCMFrontendV2)
        # Share captured graphs and static GPU buffers; copy scalar config.
        proto = self._frontend_proto
        for key, value in proto.__dict__.items():
            if key in ("_buf", "_total_in", "_next_block", "last_timings",
                       "_pair_first_cache", "_pair_first_captured", "_pair_mid_avail",
                       "_fast_xp_cache"):
                continue
            fe.__dict__[key] = value
        fe._buf = np.zeros(1 << 20, dtype=np.float32)
        fe._total_in = 0
        fe._next_block = 0
        fe.last_timings = {}
        if getattr(fe, "fast_finish", False):
            fe._fast_xp_cache = {}
        if getattr(fe, "pair_compute", False):
            fe._pair_mid_avail = None
        if self.pair_emit and not self.frontend_pair_compute:
            return PairedFeatureFrontend(fe, self.emit_frames)
        return fe

    def start_session(self, prompt_audio: Any, seed: int) -> FastPCMStreamingSessionV2:
        return FastPCMStreamingSessionV2(self, prompt_audio, seed)

    def close(self) -> None:
        self.stream.close()
