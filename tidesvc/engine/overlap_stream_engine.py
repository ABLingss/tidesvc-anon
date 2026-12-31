#!/usr/bin/env python3
"""Overlap-smoothed short-chunk streaming engine for TideSVC.

Drop-in subclass of :class:`tidesvc.engine.accel.AccelPCMStreamingEngineV2`
that implements constant-window short-chunk streaming with right-context
re-rendering and overlap-smoothed seams:

* constant total window (default 176 frames): ``history = window - emit``,
  ``emit = E`` (e.g. 12 frames for the 12-frame low-latency configuration);
* each step diffuses the last E frames and renders the vocoder on the last
  ``voc_left + E`` mel frames (``voc_left`` default 32 frames of left context);
* only the trailing ``O`` frames of each rendered block are withheld as
  ``pending_tail`` (raw, unscaled); the head ``E - O`` frames are emitted
  immediately;
* on the next step the withheld O frames are re-rendered by the new vocoder
  window (which now contains the new E frames on the right, i.e. full left and
  right vocoder context) into ``regen_tail``; they are cross-faded with the old
  ``pending_tail`` using a strictly unit-sum (``w_rise + w_fall == 1.0``)
  Hann/linear/cosine ramp, never constant-power;
* ``flush()`` emits the final withheld O frames so total samples are conserved
  exactly (``N*E`` frames for N pushes, trimmed by the harness to input length);
* optional lookahead F / low-latency gating is handled by the underlying
  ``AccelPCMStreamingEngineV2`` frontend (``lookahead_frames`` / ``low_latency``).

Engine construction temporarily replaces the stream class symbol inside the
loaded ``tidesvc.engine.stream_engine`` module for the duration of
``super().__init__`` and restores it immediately; no file on disk is modified.

Per-seam coherence diagnostics (``corr`` and ``rms_ratio`` between
``pending_tail`` and ``regen_tail``) are kept in ``stream.ov_seam_stats``.
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np

from tidesvc.engine import stream_engine as SE
from tidesvc.engine.accel import AccelPCMStreamingEngineV2


def _render_ddsp_fn():
    from tidesvc.streaming.model import render_ddsp

    return render_ddsp


def _make_fade_windows(count: int, mode: str, device: Any, torch_mod: Any):
    """Return unit-sum (rise, fall) ramps of ``count`` samples.

    Every mode satisfies ``rise + fall == 1`` sample-wise so phase-coherent
    CarriedSine waveform cross-fades preserve constant amplitude.
    """
    i = np.arange(count, dtype=np.float64)
    x = (i + 0.5) / float(count)
    m = str(mode).lower()
    if m in ("hann", "cosine", "raised_cosine"):
        # half-Hann / raised-cosine ramp: 0.5*(1 - cos(pi*x)) = sin^2(pi*x/2)
        rise = 0.5 * (1.0 - np.cos(np.pi * x))
    elif m in ("linear", "triangular"):
        rise = x
    elif m in ("sin", "sine"):
        # sin^2 ramp, still unit-sum
        rise = np.sin(0.5 * np.pi * x) ** 2
    elif m in ("cp_norm", "constant_power_norm"):
        s = np.sin(0.5 * np.pi * x)
        c = np.cos(0.5 * np.pi * x)
        rise = s / np.maximum(s + c, 1e-12)
    else:
        raise ValueError(f"Unknown fade mode: {mode!r}")
    rise = rise.astype(np.float32)
    fall = (1.0 - rise).astype(np.float32)
    t_rise = torch_mod.from_numpy(rise).to(device=device).reshape(1, -1)
    t_fall = torch_mod.from_numpy(fall).to(device=device).reshape(1, -1)
    return t_rise, t_fall, rise, fall


def _install_optimistic_gate() -> None:
    """Optionally let first-block extrapolation proceed when the feature gate rejects.

    The frontend returns ``extrap_ready=0`` on silence/transient first blocks and
    then waits for the full look-ahead, which inflates the median first-block latency on
    clips with leading silence.  When enabled on an overlap streaming engine session (opt-in flag on the
    frontend instance), fill the missing look-ahead with reflect padding and mark ready.
    This only changes the *first* model block; steady-state extraction is untouched.
    """
    cls = getattr(SE, "FastPCMFrontendV2", None)
    if cls is None or getattr(cls, "_ov_optimistic_patched", False):
        return
    orig = getattr(cls, "_synthesize_future_to", None)
    if orig is None:
        return

    def _patched(self, target_total: int):
        stats = orig(self, target_total)
        if stats.get("extrap_ready") or not getattr(self, "ov_optimistic_gate", False):
            return stats
        real_total = int(self._total_in)
        need = int(target_total) - real_total
        if need > 0:
            if target_total > self._buf.size:
                cap = self._buf.size
                while cap < target_total:
                    cap *= 2
                new = np.zeros(cap, dtype=np.float32)
                new[:real_total] = self._buf[:real_total]
                self._buf = new
            base = self._buf[:real_total]
            if real_total >= 2:
                tail = np.pad(base, (0, need), mode="reflect")[real_total:]
            elif real_total == 1:
                tail = np.full(need, base[0], dtype=np.float32)
            else:
                tail = np.zeros(need, dtype=np.float32)
            self._buf[real_total:target_total] = tail.astype(np.float32)
        stats["extrap_ready"] = 1.0
        stats["extrap_mode"] = 2.0
        self._first_extrap_stats = stats
        return stats

    cls._synthesize_future_to = _patched
    cls._ov_optimistic_patched = True


def _make_overlap_stream_class(cfg: dict[str, Any]):
    """Build a FastGraphBlockMelStreamV2 subclass bound to ``cfg``."""

    Base = SE.FastGraphBlockMelStreamV2

    class OverlapGraphStream(Base):
        _OV_CFG = dict(cfg)

        def __init__(self, *args: Any, **kwargs: Any) -> None:
            # Attributes needed by the overridden _run_push_body must exist
            # before super().__init__ captures its CUDA graphs.
            self.ov_overlap = int(self._OV_CFG.get("overlap_frames", 4))
            self.ov_fade = str(self._OV_CFG.get("fade", "hann"))
            self.ov_seam_mode = str(self._OV_CFG.get("seam_mode", "blend"))
            self.ov_rms_match = bool(self._OV_CFG.get("rms_match", False))
            self.voc_left = int(self._OV_CFG.get("voc_left", 32))
            self.ov_collect_stats = bool(self._OV_CFG.get("seam_stats", True))
            self._ov_bufs_ready = False
            self._ov_first_push = True
            self._ov_pending = None
            self.ov_seam_stats: list[dict[str, float]] = []
            self.ov_last_stats: dict[str, float] = {}
            super().__init__(*args, **kwargs)
            if not (0 <= self.ov_overlap < self.emit):
                raise ValueError(
                    f"overlap_frames={self.ov_overlap} must satisfy 0 <= O < emit "
                    f"(emit={self.emit})"
                )
            if self.voc_left < max(1, self.ov_overlap):
                raise ValueError(
                    f"voc_left={self.voc_left} must be >= overlap_frames={self.ov_overlap}"
                )
            if self.voc_left + self.emit > self.window:
                raise ValueError(
                    f"voc_left+emit={self.voc_left + self.emit} exceeds window={self.window}"
                )

        # ------------------------------------------------------------ buffers
        def _ov_ensure_bufs(self) -> None:
            if self._ov_bufs_ready:
                return
            torch = self.torch
            dev = self.device
            o = int(self.ov_overlap)
            n = max(1, o) * 512
            self.ov_regen_tail_buf = torch.zeros((1, n), device=dev, dtype=torch.float32)
            if o > 0:
                self.ov_rise, self.ov_fall, _, _ = _make_fade_windows(
                    o * 512, self.ov_fade, dev, torch
                )
            else:
                self.ov_rise = None
                self.ov_fall = None
            self._ov_bufs_ready = True

        def _reset_state(self) -> None:
            super()._reset_state()
            if getattr(self, "_ov_bufs_ready", False):
                self.ov_regen_tail_buf.zero_()
            self._ov_first_push = True
            self._ov_pending = None

        def start_session(self, speaker: np.ndarray, seed: int) -> None:
            super().start_session(speaker, seed)
            self._ov_first_push = True
            self._ov_pending = None
            self.ov_seam_stats = []
            self.ov_last_stats = {}

        # ------------------------------------------------------ graph body
        def _run_push_body(self) -> None:
            torch = self.torch
            render_ddsp = _render_ddsp_fn()
            self._ov_ensure_bufs()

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
                    self._fast_denoise,
                    x_init,
                    history_mel,
                    cond,
                    self.coeffs,
                    self.emit,
                    self._denoise_radius,
                    precomputed_steps_rows=self._fast_steps,
                )
            elif self._fast_denoise is not None:
                generated = SE._graph_sample_block_sliced_fast(
                    self._fast_denoise,
                    x_init,
                    history_mel,
                    cond,
                    self.coeffs,
                    self.emit,
                    self._denoise_radius,
                    precomputed_steps_rows=self._fast_steps,
                )
            elif self._denoise_radius is not None and self.history >= self._denoise_radius:
                generated = SE._graph_sample_block_sliced(
                    diffusion,
                    x_init,
                    history_mel,
                    cond,
                    self.coeffs,
                    self.emit,
                    self._denoise_radius,
                    precomputed_steps=self._precomputed_steps,
                )
            else:
                generated = SE.graph_sample_block(
                    diffusion, x_init, history_mel, cond, self.coeffs
                )
            mel = diffusion.denorm_spec(generated.squeeze(1).transpose(1, 2))[
                :, -self.emit :
            ]
            mel_full = torch.cat((self.mel_state, mel), dim=1)

            # Vocoder window: left context voc_left + current E frames.
            voc_keep = min(self.window, self.voc_left + self.emit)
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
            flat = audio_window.reshape(1, -1)
            # Current block E frames occupy the last E*512 samples.
            self.audio_out_buf.copy_(flat[:, -self.emit * 512 :])
            # Previous block's last O frames re-rendered with new right context
            # sit immediately before the current block inside this vocoder call.
            if self.ov_overlap > 0:
                self.ov_regen_tail_buf.copy_(
                    flat[:, -(self.emit + self.ov_overlap) * 512 : -self.emit * 512]
                )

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

        # ------------------------------------------------------------ stitch
        def _ov_stitch(self, cur: np.ndarray, regen: np.ndarray):
            e = int(self.emit)
            o = int(self.ov_overlap)
            if o <= 0:
                return [cur.copy()], {}
            n_fresh = (e - o) * 512
            n_pend = o * 512
            fresh = cur[:n_fresh].astype(np.float32, copy=True)
            new_pending = cur[n_fresh : e * 512].astype(np.float32, copy=True)
            stats: dict[str, float] = {}
            if self._ov_first_push or self._ov_pending is None:
                self._ov_first_push = False
                self._ov_pending = new_pending
                return [fresh], stats
            old = self._ov_pending
            reg = regen[-n_pend:].astype(np.float32, copy=False)
            if reg.size != n_pend:
                reg = np.zeros(n_pend, dtype=np.float32)
            if self.ov_collect_stats:
                a = old.astype(np.float64)
                b = reg.astype(np.float64)
                na = float(np.sqrt(np.dot(a, a)))
                nb = float(np.sqrt(np.dot(b, b)))
                corr = float(np.dot(a, b) / max(na * nb, 1e-12))
                rms_ratio = float((nb / math.sqrt(a.size)) / max(na / math.sqrt(a.size), 1e-8))
                stats = {"corr": corr, "rms_ratio": rms_ratio}
                self.ov_last_stats = stats
                if len(self.ov_seam_stats) < 256:
                    self.ov_seam_stats.append(stats)
            rise = self.ov_rise.reshape(-1).detach().cpu().numpy()
            fall = self.ov_fall.reshape(-1).detach().cpu().numpy()
            mode = self.ov_seam_mode
            if self.ov_rms_match:
                na = float(np.sqrt(np.mean(old.astype(np.float64) ** 2)))
                nb = float(np.sqrt(np.mean(reg.astype(np.float64) ** 2)))
                if na > 1e-8 and nb > 1e-8:
                    scale = float(np.clip(nb / na, 0.8, 1.25))
                    old = (old.astype(np.float32) * np.float32(scale)).astype(np.float32)
            if mode == "blend":
                seam = (old * fall + reg * rise).astype(np.float32)
            elif mode == "regen":
                seam = reg.astype(np.float32, copy=True)
            elif mode == "old":
                seam = old.astype(np.float32, copy=True)
            elif mode in ("blend_short", "blend_tail"):
                o = int(self.ov_overlap)
                k = max(1, o // 2) * 512  # crossfade over half of seam (in samples)
                seam = reg.astype(np.float32, copy=True)
                if mode == "blend_short":
                    x = (old[:k] * fall[:k] + reg[:k] * rise[:k]).astype(np.float32)
                    seam[:k] = x
                else:
                    k0 = max(0, o * 512 - k)
                    x = (old[k0 : o * 512] * fall[k0 : o * 512] + reg[k0 : o * 512] * rise[k0 : o * 512]).astype(np.float32)
                    seam[:k0] = old[:k0]
                    seam[k0 : o * 512] = x
            else:
                raise ValueError(f"unknown seam_mode {mode!r}")
            self._ov_pending = new_pending
            return [seam, fresh], stats

        def push(self, source: np.ndarray, f0: np.ndarray, volume: np.ndarray) -> dict[str, Any]:
            import time
            import torch

            dev = self.device
            t0 = time.perf_counter()
            noise = (
                torch.rand((1, self.emit * 512), device=dev, generator=self._generator) * 2 - 1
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
                    torch.as_tensor(volume, device=dev, dtype=torch.float32).reshape(1, self.emit)
                )
                self.noise_in_buf.copy_(noise)
                self.initial_noise_buf.copy_(initial_noise[..., -self.emit :])
                t_prep = time.perf_counter()
                self._push_graph.replay()
                cur = self.audio_out_buf.detach().cpu().numpy().reshape(-1).copy()
                regen = (
                    self.ov_regen_tail_buf.detach().cpu().numpy().reshape(-1).copy()
                    if self.ov_overlap > 0
                    else np.zeros(0, dtype=np.float32)
                )
                t_end = time.perf_counter()
            self.last_push_timings = {
                "prep_rng_copy_ms": (t_prep - t0) * 1000.0,
                "graph_plus_copy_ms": (t_end - t_prep) * 1000.0,
                "total_ms": (t_end - t0) * 1000.0,
            }
            blocks, stats = self._ov_stitch(cur, regen)
            # Emit one contiguous output block per push (first push is E-O frames,
            # steady pushes are O seam + E-O fresh = E frames).  This keeps the
            # formal harness block accounting/steady timing one-to-one with pushes.
            out = np.concatenate(blocks)[None]
            return {
                "audio": out,
                "audio_blocks": [out],
                "nfe": int(self.steps),
                "ov_stats": stats,
            }

        def flush(self) -> Any:
            if self.ov_overlap <= 0:
                return None
            if self._ov_first_push or self._ov_pending is None:
                return None
            out = np.asarray(self._ov_pending, dtype=np.float32).reshape(1, -1).copy()
            self._ov_pending = None
            return out

        def push_async(self, *args: Any, **kwargs: Any) -> dict[str, Any]:
            raise RuntimeError(
                "OverlapGraphStream does not implement the async pipeline; run the synchronous worker"
            )

        def close(self) -> None:
            super().close()

    return OverlapGraphStream


class OverlapStreamingEngine(AccelPCMStreamingEngineV2):
    """AccelPCMStreamingEngineV2 with the unit-sum unit-sum overlap-smoothed output path."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        overlap_frames = int(kwargs.pop("overlap_frames", 4))
        fade = str(kwargs.pop("fade", "hann"))
        seam_mode = str(kwargs.pop("seam_mode", "blend"))
        rms_match = bool(kwargs.pop("rms_match", False))
        optimistic_gate = bool(kwargs.pop("optimistic_gate", False))
        voc_left = int(kwargs.pop("voc_left", 32))
        seam_stats = bool(kwargs.pop("seam_stats", True))
        # Overlap-smoothed streaming is incompatible with pair-emit / legacy ola.
        kwargs["pair_emit"] = False
        kwargs["ola_frames"] = 0
        kwargs.setdefault("accel", True)
        emit_frames = int(kwargs.get("emit_frames", 16))
        if not (0 <= overlap_frames < emit_frames):
            raise ValueError(
                f"overlap_frames={overlap_frames} must satisfy 0 <= O < emit "
                f"(emit={emit_frames})"
            )
        cfg = {
            "overlap_frames": overlap_frames,
            "fade": fade,
            "seam_mode": seam_mode,
            "rms_match": rms_match,
            "optimistic_gate": optimistic_gate,
            "voc_left": voc_left,
            "seam_stats": seam_stats,
        }
        if optimistic_gate:
            _install_optimistic_gate()
        self.ov_cfg = dict(cfg)
        stream_cls = _make_overlap_stream_class(cfg)
        orig_cls = SE.FastGraphBlockMelStreamV2
        SE.FastGraphBlockMelStreamV2 = stream_cls
        try:
            super().__init__(*args, **kwargs)
        finally:
            SE.FastGraphBlockMelStreamV2 = orig_cls

    def new_frontend(self):
        fe = super().new_frontend()
        inner = getattr(fe, "inner", fe)
        opt = bool(self.ov_cfg.get("optimistic_gate", False))
        for obj in (fe, inner):
            try:
                setattr(obj, "ov_optimistic_gate", opt)
            except Exception:
                pass
        return fe

    def validate_async_compatibility(self, use_async: bool = True) -> bool:
        if use_async:
            raise RuntimeError("OverlapStreamingEngine supports the synchronous worker only")
        return True

    def runtime_info(self) -> dict[str, Any]:
        info = super().runtime_info()
        info["overlap_stream"] = dict(self.ov_cfg)
        return info


__all__ = ["OverlapStreamingEngine"]
