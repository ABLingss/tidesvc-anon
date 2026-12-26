"""Optional stream-graph optimization helpers for FastGraphBlockMelStreamV2.

All helpers are opt-in; defaults leave canonical behavior unchanged.
Numerics were validated in experiments/extreme_stream/integration_results.json.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


class Conv1dAs2d(nn.Module):
    def __init__(self, c1d: nn.Conv1d):
        super().__init__()
        self.conv = nn.Conv2d(
            c1d.in_channels, c1d.out_channels,
            (1, c1d.kernel_size[0]),
            stride=(1, c1d.stride[0]),
            padding=(0, c1d.padding[0]),
            dilation=(1, c1d.dilation[0]),
            groups=c1d.groups,
            bias=c1d.bias is not None,
            device=c1d.weight.device,
            dtype=c1d.weight.dtype,
        )
        with torch.no_grad():
            self.conv.weight.copy_(c1d.weight.detach().unsqueeze(2))
            if c1d.bias is not None:
                self.conv.bias.copy_(c1d.bias.detach())
        self.conv = self.conv.to(memory_format=torch.channels_last)
        for p in self.conv.parameters():
            p.requires_grad_(False)

    def forward(self, x):
        return self.conv(x)


class ConvTranspose1dAs2d(nn.Module):
    def __init__(self, ct: nn.ConvTranspose1d):
        super().__init__()
        self.conv = nn.ConvTranspose2d(
            ct.in_channels, ct.out_channels,
            (1, ct.kernel_size[0]),
            stride=(1, ct.stride[0]),
            padding=(0, ct.padding[0]),
            dilation=(1, ct.dilation[0]),
            output_padding=(0, ct.output_padding[0]),
            groups=ct.groups,
            bias=ct.bias is not None,
            device=ct.weight.device,
            dtype=ct.weight.dtype,
        )
        with torch.no_grad():
            self.conv.weight.copy_(ct.weight.detach().unsqueeze(2))
            if ct.bias is not None:
                self.conv.bias.copy_(ct.bias.detach())
        self.conv = self.conv.to(memory_format=torch.channels_last)
        for p in self.conv.parameters():
            p.requires_grad_(False)

    def forward(self, x):
        return self.conv(x)


class ResBlock1As2d(nn.Module):
    def __init__(self, rb):
        super().__init__()
        self.convs1 = nn.ModuleList([Conv1dAs2d(c) for c in rb.convs1])
        self.convs2 = nn.ModuleList([Conv1dAs2d(c) for c in rb.convs2])

    def forward(self, x):
        for c1, c2 in zip(self.convs1, self.convs2):
            xt = F.leaky_relu(x, 0.1)
            xt = c1(xt)
            xt = F.leaky_relu(xt, 0.1)
            xt = c2(xt)
            x = xt + x
        return x


class GeneratorChannelsLastAs2d(nn.Module):
    """Channels-last Conv2d (H=1) rewrite wrapping the existing Generator."""

    def __init__(self, gen: nn.Module):
        super().__init__()
        self.h = gen.h
        self.num_kernels = gen.num_kernels
        self.num_upsamples = gen.num_upsamples
        self.upp = gen.upp
        self.m_source = gen.m_source
        self.conv_pre = Conv1dAs2d(gen.conv_pre)
        self.ups = nn.ModuleList([ConvTranspose1dAs2d(u) for u in gen.ups])
        self.noise_convs = nn.ModuleList([Conv1dAs2d(nc) for nc in gen.noise_convs])
        self.resblocks = nn.ModuleList([ResBlock1As2d(rb) for rb in gen.resblocks])
        self.conv_post = Conv1dAs2d(gen.conv_post)

    def forward(self, x, f0):
        har_source = self.m_source(f0, self.upp).transpose(1, 2)
        x = x[:, :, None, :].to(memory_format=torch.channels_last)
        har_source = har_source[:, :, None, :]
        x = self.conv_pre(x)
        for i in range(self.num_upsamples):
            x = F.leaky_relu(x, 0.1)
            x = self.ups[i](x)
            x_source = self.noise_convs[i](har_source)
            x = x[:, :, :, : x_source.shape[-1]]
            x = x + x_source
            xs = None
            for j in range(self.num_kernels):
                if xs is None:
                    xs = self.resblocks[i * self.num_kernels + j](x)
                else:
                    xs += self.resblocks[i * self.num_kernels + j](x)
            x = xs / self.num_kernels
        x = F.leaky_relu(x)
        x = self.conv_post(x)
        x = torch.tanh(x)
        return x.squeeze(2)


class VocGeneratorWrapper(nn.Module):
    def __init__(self, gen: nn.Module):
        super().__init__()
        self.gen = gen

    def forward(self, x, f0):
        return self.gen(x.contiguous(), f0)


def install_vocoder_channels_last(stream, compile_opt: bool = True, compile_mode: str = "default") -> None:
    """Replace stream.vocoder generator with channels-last (optionally compiled) version."""
    orig_net = stream.vocoder.vocoder.model
    if isinstance(orig_net, VocGeneratorWrapper):
        return
    gen_cl = GeneratorChannelsLastAs2d(orig_net).to(stream.device).eval()
    if compile_opt:
        compiled = torch.compile(gen_cl, mode=str(compile_mode), fullgraph=True, dynamic=False)
        stream.vocoder.vocoder.model = VocGeneratorWrapper(compiled)
        stream._vocoder_compiled = compiled
    else:
        stream.vocoder.vocoder.model = VocGeneratorWrapper(gen_cl)
    stream._vocoder_opt_installed = True


def materialize_unit2ctrl(stream) -> int:
    """Materialize weight_norm and remove dead pre-hooks on DDSP unit2ctrl."""
    from .stream_engine import _materialize_weight_norm

    official = stream.model.official
    u2c = official.ddsp_model.unit2ctrl
    if not getattr(u2c, "_tidesvc_wn_mat", False):
        _materialize_weight_norm(u2c)
        u2c._tidesvc_wn_mat = True
    removed = 0
    for k, h in list(u2c._forward_pre_hooks.items()):
        u2c._forward_pre_hooks.pop(k, None)
        removed += 1
    return removed


def compile_unit2ctrl(stream) -> None:
    official = stream.model.official
    u2c = official.ddsp_model.unit2ctrl
    if getattr(u2c, "_tidesvc_compiled", False):
        return
    orig_fwd = type(u2c).forward.__get__(u2c, type(u2c))

    def call(*args, **kwargs):
        return orig_fwd(*args, **kwargs)

    compiled = torch.compile(call, mode="default", fullgraph=True, dynamic=False)
    dev = stream.device
    win = int(getattr(stream, "window", 176))
    dummy = [
        torch.zeros((1, win, 256), device=dev),
        torch.zeros((1, win, 1), device=dev),
        torch.zeros((1, win, 1), device=dev),
        torch.zeros((1, win, 1), device=dev),
        torch.zeros((1, 256), device=dev),
    ]
    with torch.inference_mode():
        _ = compiled(*dummy, is_infer=True)
        torch.cuda.synchronize()
    u2c.forward = compiled
    u2c._tidesvc_compiled = True


@triton.jit
def _eps_update_kernel(
    x_ptr, eps_ptr, out_ptr, alpha, sigma,
    XC, XT, EC, ET,
    T: tl.constexpr, E: tl.constexpr,
):
    """out = (x - sigma * eps_tail) / alpha in one kernel (fp32 math)."""
    row = tl.program_id(0)
    cols = tl.arange(0, T)
    x = tl.load(x_ptr + row * XC + cols * XT).to(tl.float32)
    eps = tl.load(eps_ptr + row * EC + (E - T + cols) * ET).to(tl.float32)
    out = (x - sigma * eps) / alpha
    tl.store(out_ptr + row * XC + cols * XT, out.to(tl.float32))


@triton.jit
def _cast_copy_spec_kernel(
    x_ptr, spec_ptr, XC, XT, SC, ST,
    T: tl.constexpr, E: tl.constexpr,
):
    """Copy fp32 x[C, T] into the tail of fp16 condition spec[C, E]."""
    row = tl.program_id(0)
    cols = tl.arange(0, T)
    x = tl.load(x_ptr + row * XC + cols * XT).to(tl.float16)
    tl.store(spec_ptr + row * SC + (E - T + cols) * ST, x)


@triton.jit
def _first_update_kernel(
    x_ptr, m0_ptr, out_ptr, cx, cm,
    N: tl.constexpr, BLOCK: tl.constexpr,
):
    off = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = off < N
    x = tl.load(x_ptr + off, mask=mask, other=0.0).to(tl.float32)
    m0 = tl.load(m0_ptr + off, mask=mask, other=0.0).to(tl.float32)
    tl.store(out_ptr + off, (cx * x - cm * m0).to(tl.float32), mask=mask)


@triton.jit
def _solver_update_kernel(
    x_ptr, m0_ptr, m1_ptr, out_ptr, xs, m0s, d1s,
    N: tl.constexpr, BLOCK: tl.constexpr,
):
    off = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = off < N
    x = tl.load(x_ptr + off, mask=mask, other=0.0).to(tl.float32)
    m0 = tl.load(m0_ptr + off, mask=mask, other=0.0).to(tl.float32)
    m1 = tl.load(m1_ptr + off, mask=mask, other=0.0).to(tl.float32)
    out = xs * x - m0s * m0 - d1s * (m0 - m1)
    tl.store(out_ptr + off, out.to(tl.float32), mask=mask)


class ExtremeDenoiserSampler:
    """Fused batched-cond / solver sampler matching _graph_sample_block_sliced_fast.

    Drop-in call signature: ``sampler(fast, x_last, history_last, cond, coeffs,
    emit, radius, precomputed_steps_rows=None) -> x`` (fp32 [B,1,128,emit]).
    Requires ``emit`` to be a power of two (32 in canonical stream; Triton
    constexpr needs power-of-two arange) and static shapes matching warmup.
    """

    def __init__(
        self,
        fast: Any,
        diffusion: Any,
        *,
        emit: int,
        radius: int,
        compile_mode: str = "default",
        compile: bool = True,
        device: Any = None,
    ) -> None:
        self.fast = fast
        self.emit = int(emit)
        self.radius = int(radius)
        self.tail_len = self.radius + self.emit
        if self.emit & (self.emit - 1) != 0:
            raise ValueError("ExtremeDenoiserSampler requires power-of-two emit")
        self.feat_dim = int(fast.W_final.shape[0])  # 128
        self.res_channels = int(fast.W_in.shape[0])  # 512
        self.n_layers = int(fast.n_layers)
        self.inv_sqrt2 = float(fast.inv_sqrt2)
        dev = device if device is not None else fast.W_in.device

        self.W_in = fast.W_in
        self.b_in = fast.b_in
        self.W_conv = list(fast.W_conv)
        self.b_conv = list(fast.b_conv)
        self.W_out = list(fast.W_out)
        self.b_out = list(fast.b_out)
        self.W_skip = fast.W_skip
        self.b_skip = fast.b_skip
        self.W_final = fast.W_final
        self.b_final = fast.b_final

        layers = list(diffusion.denoise_fn.residual_layers)
        if len(layers) != self.n_layers:
            raise ValueError("layer count mismatch between fast and diffusion")
        W_cond = torch.stack(
            [l.conditioner_projection.weight.squeeze(-1) for l in layers]
        ).detach()
        b_cond = torch.stack(
            [l.conditioner_projection.bias for l in layers]
        ).detach()
        self.W_bmm = W_cond.permute(0, 2, 1).contiguous()
        self.b_cond = b_cond

        def fwd_batch_cond(spec: torch.Tensor, step_rows: Any, cond_all: torch.Tensor) -> torch.Tensor:
            x = spec.squeeze(1).transpose(1, 2)
            x = torch.nn.functional.relu(torch.nn.functional.linear(x, self.W_in, self.b_in))
            T = x.shape[1]
            skips = []
            for i in range(self.n_layers):
                y = x + step_rows[i]
                xpad = torch.nn.functional.pad(y, (0, 0, 1, 1))
                xim = torch.cat(
                    (xpad[:, :T], xpad[:, 1:T + 1], xpad[:, 2:T + 2]), dim=-1
                )
                y = torch.nn.functional.linear(xim, self.W_conv[i], self.b_conv[i]) + cond_all[i]
                half = y.shape[-1] // 2
                y = torch.sigmoid(y[..., :half]) * torch.tanh(y[..., half:])
                y = torch.nn.functional.linear(y, self.W_out[i], self.b_out[i])
                x = (x + y[..., :half]) * self.inv_sqrt2
                skips.append(y[..., half:])
            y = torch.stack(skips, dim=0).sum(dim=0) * (self.n_layers ** -0.5)
            y = torch.nn.functional.relu(torch.nn.functional.linear(y, self.W_skip, self.b_skip))
            y = torch.nn.functional.linear(y, self.W_final, self.b_final)
            return y.transpose(1, 2).unsqueeze(1)

        self.fwd_batch_cond = (
            torch.compile(fwd_batch_cond, mode=compile_mode, fullgraph=True, dynamic=False)
            if compile else fwd_batch_cond
        )

        # Static buffers (captured by address into the outer CUDA graph).
        A = self.feat_dim
        E = self.emit
        self.spec_buf = torch.empty((1, 1, A, self.tail_len), device=dev, dtype=torch.float16)
        self.x_bufs = [
            torch.empty((1, 1, A, E), device=dev, dtype=torch.float32) for _ in range(3)
        ]
        self.m_bufs = [
            torch.empty((1, 1, A, E), device=dev, dtype=torch.float32) for _ in range(3)
        ]
        self.N = A * E
        self.block = 1024
        self.grid_vec = (triton.cdiv(self.N, self.block),)

    def warmup(self, step_rows: Any) -> None:
        """Compile/warm Triton kernels and Inductor outside CUDA-graph capture."""
        dev = self.spec_buf.device
        A, E = self.feat_dim, self.emit
        x = torch.zeros((1, 1, A, E), device=dev, dtype=torch.float32)
        hist = torch.zeros((1, 1, A, self.radius), device=dev, dtype=torch.float16)
        cond = torch.zeros((1, 256, self.tail_len + 8), device=dev, dtype=torch.float32)
        # Fake coeffs reproducing the canonical DPM-Solver++ coefficient schema.
        c_half = {"x_scale": 1.0, "m0_scale": 0.1, "d1_scale": 0.05}
        dummy_coeffs = {
            "steps": 10,
            "alpha_sigma": [(0.9, 1.0)] * 10,
            "first": {"c_x": 1.1, "c_m": 0.9},
            "seconds": [dict(c_half) for _ in range(8)],
        }
        with torch.no_grad():
            _ = self._run(x, hist, cond, dummy_coeffs, step_rows)
            torch.cuda.synchronize()

    def _prep_cond(self, cond: torch.Tensor) -> torch.Tensor:
        cond_tail = cond[..., -self.tail_len:].to(torch.float16)
        hidden = cond_tail[0].transpose(0, 1).contiguous()  # [T,256]
        hb = hidden.unsqueeze(0).expand(self.n_layers, self.tail_len, hidden.shape[-1]).contiguous()
        x = torch.bmm(hb, self.W_bmm)
        x.add_(self.b_cond[:, None, :])
        return x

    def _run(
        self,
        x_last: torch.Tensor,
        history_last: torch.Tensor,
        cond: torch.Tensor,
        coeffs: dict[str, Any],
        step_rows: Any,
    ) -> torch.Tensor:
        T_E = self.emit
        E_T = self.tail_len
        r = self.radius
        cond_all = self._prep_cond(cond)
        hist_tail = history_last[..., history_last.shape[-1] - r:].to(torch.float16)
        self.spec_buf[..., :r].copy_(hist_tail)
        xb = self.x_bufs
        mb = self.m_bufs
        xb[0].copy_(x_last)
        _cast_copy_spec_kernel[(self.feat_dim,)](
            xb[0], self.spec_buf,
            xb[0].stride(2), xb[0].stride(3),
            self.spec_buf.stride(2), self.spec_buf.stride(3),
            T=T_E, E=E_T,
        )
        eps = self.fwd_batch_cond(self.spec_buf, step_rows[0], cond_all)
        a0, s0 = coeffs["alpha_sigma"][0]
        _eps_update_kernel[(self.feat_dim,)](
            xb[0], eps, mb[0], a0, s0,
            xb[0].stride(2), xb[0].stride(3), eps.stride(2), eps.stride(3),
            T=T_E, E=E_T,
        )
        first = coeffs["first"]
        _first_update_kernel[self.grid_vec](
            xb[0], mb[0], xb[1], first["c_x"], first["c_m"],
            N=self.N, BLOCK=self.block,
        )
        _cast_copy_spec_kernel[(self.feat_dim,)](
            xb[1], self.spec_buf,
            xb[1].stride(2), xb[1].stride(3),
            self.spec_buf.stride(2), self.spec_buf.stride(3),
            T=T_E, E=E_T,
        )
        eps = self.fwd_batch_cond(self.spec_buf, step_rows[1], cond_all)
        a1, s1 = coeffs["alpha_sigma"][1]
        _eps_update_kernel[(self.feat_dim,)](
            xb[1], eps, mb[1], a1, s1,
            xb[1].stride(2), xb[1].stride(3), eps.stride(2), eps.stride(3),
            T=T_E, E=E_T,
        )
        cur_x, prev0, prev1, nxt_x = 1, 1, 0, 2
        steps_n = int(coeffs["steps"])
        for idx, c in enumerate(coeffs["seconds"], start=2):
            _solver_update_kernel[self.grid_vec](
                xb[cur_x], mb[prev0], mb[prev1], xb[nxt_x],
                c["x_scale"], c["m0_scale"], c["d1_scale"],
                N=self.N, BLOCK=self.block,
            )
            cur_x, nxt_x = nxt_x, cur_x
            prev1, prev0 = prev0, prev1
            if idx < steps_n:
                _cast_copy_spec_kernel[(self.feat_dim,)](
                    xb[cur_x], self.spec_buf,
                    xb[cur_x].stride(2), xb[cur_x].stride(3),
                    self.spec_buf.stride(2), self.spec_buf.stride(3),
                    T=T_E, E=E_T,
                )
                eps = self.fwd_batch_cond(self.spec_buf, step_rows[idx], cond_all)
                aa, ss = coeffs["alpha_sigma"][idx]
                _eps_update_kernel[(self.feat_dim,)](
                    xb[cur_x], eps, mb[prev0], aa, ss,
                    xb[cur_x].stride(2), xb[cur_x].stride(3),
                    eps.stride(2), eps.stride(3),
                    T=T_E, E=E_T,
                )
        return xb[cur_x]

    def __call__(
        self,
        fast_mod: Any,
        x_last: torch.Tensor,
        history_last: torch.Tensor,
        cond: torch.Tensor,
        coeffs: dict[str, Any],
        emit: int,
        radius: int,
        precomputed_steps_rows: Any = None,
    ) -> torch.Tensor:
        if int(emit) != self.emit or int(radius) != self.radius:
            raise ValueError(
                f"ExtremeDenoiserSampler configured for emit={self.emit}, radius={self.radius}; "
                f"got emit={emit}, radius={radius}"
            )
        if precomputed_steps_rows is None:
            raise ValueError("precomputed_steps_rows is required")
        return self._run(x_last, history_last, cond, coeffs, precomputed_steps_rows)


def _build_fast_denoiser_sampler_legacy(stream):
    """Build bmm condition-projection + compiled batch-cond WaveNet sampler."""
    import torch.nn.functional as Fn

    fast = getattr(stream, "_fast_denoise", None)
    if fast is None:
        return None
    diffusion = stream.diffusion
    layers = list(diffusion.denoise_fn.residual_layers)
    W_cond = torch.stack(
        [l.conditioner_projection.weight.squeeze(-1) for l in layers]
    ).detach()
    b_cond = torch.stack([l.conditioner_projection.bias for l in layers]).detach()
    W_bmm = W_cond.permute(0, 2, 1).contiguous()
    n_layers = fast.n_layers
    inv_sqrt2 = fast.inv_sqrt2
    W_in, b_in = fast.W_in, fast.b_in
    W_conv = list(fast.W_conv)
    b_conv = list(fast.b_conv)
    W_out = list(fast.W_out)
    b_out = list(fast.b_out)
    W_skip, b_skip = fast.W_skip, fast.b_skip
    W_final, b_final = fast.W_final, fast.b_final
    radius = int(stream._denoise_radius)
    emit = int(stream.emit)
    tail_len = radius + emit
    hist_keep = radius
    fast_steps = stream._fast_steps

    def fwd_rows_batch_cond(spec, step_rows, cond_all):
        x = spec.squeeze(1).transpose(1, 2)
        x = Fn.relu(Fn.linear(x, W_in, b_in))
        T = x.shape[1]
        skips = []
        for i in range(n_layers):
            y = x + step_rows[i]
            xpad = Fn.pad(y, (0, 0, 1, 1))
            xim = torch.cat((xpad[:, :T], xpad[:, 1 : T + 1], xpad[:, 2 : T + 2]), dim=-1)
            y = Fn.linear(xim, W_conv[i], b_conv[i]) + cond_all[i]
            half = y.shape[-1] // 2
            y = torch.sigmoid(y[..., :half]) * torch.tanh(y[..., half:])
            y = Fn.linear(y, W_out[i], b_out[i])
            x = (x + y[..., :half]) * inv_sqrt2
            skips.append(y[..., half:])
        y = torch.stack(skips, dim=0).sum(dim=0) * (n_layers ** -0.5)
        y = Fn.relu(Fn.linear(y, W_skip, b_skip))
        y = Fn.linear(y, W_final, b_final)
        return y.transpose(1, 2).unsqueeze(1)

    compiled_batch = torch.compile(fwd_rows_batch_cond, mode="default", fullgraph=True, dynamic=False)
    dev = stream.device
    with torch.inference_mode():
        sp = torch.zeros((1, 1, 128, tail_len), device=dev, dtype=torch.float16)
        ca = torch.zeros((n_layers, tail_len, 1024), device=dev, dtype=torch.float16)
        _ = compiled_batch(sp, fast_steps[0], ca)
        torch.cuda.synchronize()

    def prep_bmm_cond_from(cond):
        cond_tail = cond[..., -tail_len:].to(torch.float16)
        hidden = cond_tail[0].transpose(0, 1).contiguous()
        hb = hidden.unsqueeze(0).expand(n_layers, tail_len, 256).contiguous()
        x = torch.bmm(hb, W_bmm)
        x.add_(b_cond[:, None, :])
        return x

    def sampler(
        fast_mod, x_last, history_last, cond, coeffs_u, emit_u, radius_u,
        precomputed_steps_rows=None,
    ):
        hist_tail = history_last[..., history_last.shape[-1] - hist_keep:].to(torch.float16)
        cond_all = prep_bmm_cond_from(cond)

        def me(x_in, idx):
            x_d = x_in if x_in.dtype == torch.float16 else x_in.to(torch.float16)
            sp = torch.cat((hist_tail, x_d), dim=-1)
            eps_tail = compiled_batch(sp, fast_steps[idx], cond_all)
            eps_last = eps_tail[..., -emit_u:]
            if eps_last.dtype != x_in.dtype:
                eps_last = eps_last.to(x_in.dtype)
            a, s = coeffs_u["alpha_sigma"][idx]
            return (x_in - s * eps_last) / a

        x = x_last
        m0 = me(x, 0)
        first = coeffs_u["first"]
        x = first["c_x"] * x - first["c_m"] * m0
        m1 = me(x, 1)
        mp1, mp0 = m0, m1
        for idx, c in enumerate(coeffs_u["seconds"], start=2):
            x = c["x_scale"] * x - c["m0_scale"] * mp0 - c["d1_scale"] * (mp0 - mp1)
            if idx < coeffs_u["steps"]:
                mn = me(x, idx)
                mp1, mp0 = mp0, mn
        return x

    return sampler

def build_fast_denoiser_sampler(stream):
    """Prefer fused-Triton sampler for power-of-two emit (canonical emit=32).

    Falls back to the bmm-conditioner + compiled batch WaveNet sampler for
    non-power-of-two block shapes or if Triton compilation is unavailable.
    """
    fast = getattr(stream, "_fast_denoise", None)
    if fast is None:
        return None
    emit = int(stream.emit)
    radius = int(stream._denoise_radius)
    if emit > 1 and (emit & (emit - 1)) == 0:
        try:
            sampler = ExtremeDenoiserSampler(
                fast,
                stream.diffusion,
                emit=emit,
                radius=radius,
                compile_mode="default",
                compile=True,
                device=stream.device,
            )
            sampler.warmup(stream._fast_steps)
            stream._denoiser_sampler_impl = "extreme_triton"
            stream._denoiser_sampler_error = None
            return sampler
        except Exception as exc:  # pragma: no cover - environment fallback
            stream._denoiser_sampler_impl = "legacy_fallback_after_error"
            stream._denoiser_sampler_error = repr(exc)
    else:
        stream._denoiser_sampler_impl = "legacy_non_power_two"
        stream._denoiser_sampler_error = None
    return _build_fast_denoiser_sampler_legacy(stream)
