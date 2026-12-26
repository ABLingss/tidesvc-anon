"""Unified accel-switch candidate engine for TideSVC streaming V2.

``AccelPCMStreamingEngineV2`` subclasses the frozen production engine
``FastPCMStreamingEngineV2`` without editing it.  It provides one constructor
with a single ``accel`` switch plus every fine-grained acceleration kwarg:

* ``accel=False`` (default) reproduces canonical quality behavior exactly:
  every optimization flag defaults to the parent engine default and no VRAM
  stripping is performed.
* ``accel=True`` enables the validated-in-principle optimization bundle
  (``ACCEL_PRESET`` below) unless the caller overrides individual flags.
* Fine-grained kwargs (``denoise_impl``, ``vocoder_fp16``, ``rmvpe_fp16``,
  ``rmvpe_bn_fuse``, ``rmvpe_channels_last``, ``content_batch2``,
  ``frontend_pair_compute``, ``fast_finish``, ``content_compile``,
  ``vocoder_opt``, ``ddsp_opt``, ``ddsp_compile``, ``denoiser_bmm_opt``,
  ``first_block_extrapolate``, ``vram_strip``, ``cudnn_benchmark``,
  ``tf32_matmul``, ``async_pipeline``, ``low_latency``) work with either
  ``accel`` value.

``low_latency=True`` is a deliberately separate structural mode: it enables
``first_block_extrapolate`` so the first 32-frame model block is extracted as
soon as its own 371.5 ms of audio exists, extrapolating the 92.9 ms lookahead
boundary with a pitch-period continuation.  Steady-state blocks, RNG draw
shapes/order, and the canonical 8-frame lookahead grid are unchanged.  Its
first-frame e2e latency is ~382 ms (vs 474 ms canonical), and it must be
quality-regated independently (SPEC section 6).

``vram_strip=True`` calls :func:`tidesvc.engine.vram_strip.strip_engine_vram`
after construction/graph capture; this is numerically bit-identical and
releases ~0.379 GiB of unused weights.
"""
from __future__ import annotations

import os
from typing import Any

from .stream_engine import FastPCMStreamingEngineV2

# Defaults enabled when ``accel=True`` and the caller did not pass the flag
# explicitly.  These mirror the validated acceleration bundle: exact pair
# frontend compute, fp16 RMVPE (BN-folded + channels_last) and content compile,
# fast CPU finish, row-GEMM fp16 denoiser compile + batched-conditioner Triton
# sampler, channels_last compiled vocoder, optimized DDSP unit2ctrl, bit-identical
# VRAM stripping.  The low-latency first-block extrapolation is opt-in only
# (``low_latency=True`` / ``first_block_extrapolate=True``).
#
# NOTE (measured 2026-12-18): ``denoise_impl`` in {"gemm","gemm_compile",
# "gemm_compile_max"} is unsafe when the optional async pipeline overlaps the
# next frontend graph with the prior stream-push graph: outputs showed NaNs in
# frontend content/f0 and corrupted waveform blocks.  When async pipeline is
# requested (``async_pipeline=True`` or worker env TIDESVC_ASYNC_PIPELINE=1),
# the accel preset therefore resolves ``denoise_impl`` to ``"baseline"`` unless
# the caller explicitly requests a GEMM variant (which raises a clear error).
ACCEL_PRESET: dict[str, Any] = {
    "denoise_impl": "gemm_compile",
    "vocoder_fp16": True,
    "rmvpe_fp16": True,
    "rmvpe_bn_fuse": True,
    "rmvpe_channels_last": True,
    "content_batch2": True,
    "frontend_pair_compute": True,
    "fast_finish": True,
    "content_compile": True,
    "vocoder_opt": True,
    "ddsp_opt": True,
    "ddsp_compile": True,
    "denoiser_bmm_opt": True,
    "first_block_extrapolate": False,
    "first_block_extrap_window": 4096,
    "first_block_extrap_min_corr": 0.5,
    "vram_strip": True,
    "cudnn_benchmark": False,
    "tf32_matmul": False,
}


class AccelPCMStreamingEngineV2(FastPCMStreamingEngineV2):
    """FastPCMStreamingEngineV2 with unified ``accel`` and fine-grained flags."""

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
        steps: int = 10,
        pair_emit: bool = False,
        half_stitch_extra_context: int = 0,
        # ---- accelerated engine flags (None => canonical default / accel preset)
        accel: bool = False,
        low_latency: bool = False,
        denoise_impl: str | None = None,
        frontend_pair_compute: bool | None = None,
        vocoder_fp16: bool | None = None,
        rmvpe_fp16: bool | None = None,
        rmvpe_bn_fuse: bool | None = None,
        content_batch2: bool | None = None,
        fast_finish: bool | None = None,
        rmvpe_channels_last: bool | None = None,
        content_compile: bool | None = None,
        vocoder_opt: bool | None = None,
        ddsp_opt: bool | None = None,
        ddsp_compile: bool | None = None,
        denoiser_bmm_opt: bool | None = None,
        first_block_extrapolate: bool | None = None,
        first_block_extrap_window: int | None = None,
        first_block_extrap_min_corr: float | None = None,
        vram_strip: bool | None = None,
        cudnn_benchmark: bool | None = None,
        tf32_matmul: bool | None = None,
        async_pipeline: bool = False,
        # ---- fine-grained VRAM strip options (applied only when vram_strip=True)
        strip_unused_decoder: bool = True,
        strip_official_heads: bool = True,
        strip_rmvpe_tf: bool = True,
        strip_content_pitch: bool = True,
        strip_encoder_mel_transform: bool = True,
    ) -> None:
        self.accel = bool(accel)
        self.low_latency = bool(low_latency)
        async_requested = bool(async_pipeline or os.environ.get("TIDESVC_ASYNC_PIPELINE") == "1")
        self.async_pipeline = bool(async_requested)

        def pick(value: Any, preset_key: str, canonical_default: Any) -> Any:
            if value is not None:
                return value
            if self.accel:
                return ACCEL_PRESET[preset_key]
            return canonical_default

        pair_compute_value = bool(pick(frontend_pair_compute, "frontend_pair_compute", False))

        if denoise_impl is None:
            if self.accel:
                resolved_denoise_impl = "baseline" if self.async_pipeline else str(ACCEL_PRESET["denoise_impl"])
            else:
                resolved_denoise_impl = "baseline"
        else:
            resolved_denoise_impl = str(denoise_impl)
        if self.async_pipeline and resolved_denoise_impl in {"gemm", "gemm_compile", "gemm_compile_max"}:
            raise ValueError(
                f"denoise_impl={resolved_denoise_impl!r} is unsafe with the async pipeline: "
                "the stream-push graph overlaps the next frontend graph and produced NaN/corrupted "
                "frontend content/f0 under concurrency. Use denoise_impl='baseline' (the default for "
                "accel=True with async pipeline) or disable --async-pipeline."
            )
        resolved_vocoder_fp16 = bool(pick(vocoder_fp16, "vocoder_fp16", False))
        resolved_rmvpe_fp16 = bool(pick(rmvpe_fp16, "rmvpe_fp16", False))
        resolved_rmvpe_bn_fuse = bool(pick(rmvpe_bn_fuse, "rmvpe_bn_fuse", False))
        resolved_content_batch2 = bool(pick(content_batch2, "content_batch2", False))
        resolved_vram_strip = bool(pick(vram_strip, "vram_strip", False))
        resolved_cudnn_benchmark = bool(pick(cudnn_benchmark, "cudnn_benchmark", False))
        resolved_tf32_matmul = bool(pick(tf32_matmul, "tf32_matmul", False))
        resolved_fast_finish = bool(pick(fast_finish, "fast_finish", False))
        resolved_rmvpe_channels_last = bool(pick(rmvpe_channels_last, "rmvpe_channels_last", False))
        resolved_content_compile = bool(pick(content_compile, "content_compile", False))
        resolved_vocoder_opt = bool(pick(vocoder_opt, "vocoder_opt", False))
        resolved_ddsp_opt = bool(pick(ddsp_opt, "ddsp_opt", False))
        resolved_ddsp_compile = bool(pick(ddsp_compile, "ddsp_compile", False))
        resolved_denoiser_bmm_opt = bool(pick(denoiser_bmm_opt, "denoiser_bmm_opt", False))
        resolved_first_extrap = bool(pick(first_block_extrapolate, "first_block_extrapolate", False))
        resolved_extrap_window = int(pick(first_block_extrap_window, "first_block_extrap_window", 4096))
        resolved_extrap_min_corr = float(pick(first_block_extrap_min_corr, "first_block_extrap_min_corr", 0.5))

        if self.low_latency:
            # Quality-safe independent low-latency mode: emit the first 32-frame
            # model block as soon as its own audio is available, using
            # pitch-period extrapolation for the 8-frame lookahead boundary.
            # Steady-state blocks keep the canonical lookahead/RNG/block grid.
            resolved_first_extrap = True
            lookahead_frames = int(lookahead_frames)
            ola_frames = int(ola_frames)

        # Process-global flags must be set before graph warmup/capture inside the
        # parent constructor.  Both default off, preserving canonical behavior.
        if resolved_cudnn_benchmark or resolved_tf32_matmul:
            import torch

            if resolved_cudnn_benchmark:
                torch.backends.cudnn.benchmark = True
            if resolved_tf32_matmul:
                torch.set_float32_matmul_precision("high")

        self.resolved_accel_kwargs = {
            "denoise_impl": resolved_denoise_impl,
            "frontend_pair_compute": bool(pair_compute_value),
            "vocoder_fp16": resolved_vocoder_fp16,
            "rmvpe_fp16": resolved_rmvpe_fp16,
            "rmvpe_bn_fuse": resolved_rmvpe_bn_fuse,
            "content_batch2": resolved_content_batch2,
            "fast_finish": resolved_fast_finish,
            "rmvpe_channels_last": resolved_rmvpe_channels_last,
            "content_compile": resolved_content_compile,
            "vocoder_opt": resolved_vocoder_opt,
            "ddsp_opt": resolved_ddsp_opt,
            "ddsp_compile": resolved_ddsp_compile,
            "denoiser_bmm_opt": resolved_denoiser_bmm_opt,
            "first_block_extrapolate": resolved_first_extrap,
            "first_block_extrap_window": resolved_extrap_window,
            "first_block_extrap_min_corr": resolved_extrap_min_corr,
            "vram_strip": resolved_vram_strip,
            "cudnn_benchmark": resolved_cudnn_benchmark,
            "tf32_matmul": resolved_tf32_matmul,
            "low_latency": self.low_latency,
            "async_pipeline": self.async_pipeline,
            "lookahead_frames": int(lookahead_frames),
            "ola_frames": int(ola_frames),
        }
        constraints = []
        if self.low_latency:
            constraints.append("low_latency")
        if resolved_vram_strip:
            constraints.append("vram_strip")
        if self.accel:
            constraints.append("accel")
        self.engine_mode = "+".join(constraints) if constraints else "quality"

        super().__init__(
            root=root,
            recipe_path=recipe_path,
            checkpoint=checkpoint,
            device_name=device_name,
            threads=threads,
            base_seed=base_seed,
            emit_frames=emit_frames,
            history_frames=history_frames,
            window_frames=window_frames,
            ola_frames=ola_frames,
            lookahead_frames=lookahead_frames,
            f0_tail_mode=f0_tail_mode,
            f0_slice_frames=f0_slice_frames,
            f0_left_ctx=f0_left_ctx,
            content_stretch=content_stretch,
            content_tail_mode=content_tail_mode,
            denoise_dtype=denoise_dtype,
            denoise_impl=resolved_denoise_impl,
            steps=steps,
            pair_emit=pair_emit,
            half_stitch_extra_context=half_stitch_extra_context,
            frontend_pair_compute=bool(pair_compute_value),
            vocoder_fp16=resolved_vocoder_fp16,
            rmvpe_fp16=resolved_rmvpe_fp16,
            rmvpe_bn_fuse=resolved_rmvpe_bn_fuse,
            content_batch2=resolved_content_batch2,
            fast_finish=resolved_fast_finish,
            rmvpe_channels_last=resolved_rmvpe_channels_last,
            content_compile=resolved_content_compile,
            vocoder_opt=resolved_vocoder_opt,
            ddsp_opt=resolved_ddsp_opt,
            ddsp_compile=resolved_ddsp_compile,
            denoiser_bmm_opt=resolved_denoiser_bmm_opt,
            first_block_extrapolate=resolved_first_extrap,
            first_block_extrap_window=resolved_extrap_window,
            first_block_extrap_min_corr=resolved_extrap_min_corr,
        )

        self.vram_strip_report: dict[str, Any] | None = None
        if resolved_vram_strip:
            from .vram_strip import strip_engine_vram

            self.vram_strip_report = strip_engine_vram(
                self,
                strip_unused_decoder=bool(strip_unused_decoder),
                strip_official_heads=bool(strip_official_heads),
                strip_rmvpe_tf=bool(strip_rmvpe_tf),
                strip_content_pitch=bool(strip_content_pitch),
                strip_encoder_mel_transform=bool(strip_encoder_mel_transform),
                release_caches=True,
                empty_cache=True,
                reset_peak_stats=False,
            )

    def validate_async_compatibility(self, use_async: bool = True) -> bool:
        """Raise if the configured engine cannot be replayed with async overlap."""
        den = self.resolved_accel_kwargs.get("denoise_impl")
        if bool(use_async) and den in {"gemm", "gemm_compile", "gemm_compile_max"}:
            raise RuntimeError(
                f"async pipeline is incompatible with denoise_impl={den!r} in this build "
                "(observed frontend-output corruption under stream/frontend overlap); "
                "use denoise_impl='baseline' or run the synchronous worker."
            )
        return True

    def runtime_info(self) -> dict[str, Any]:
        """JSON-serialisable summary for worker_meta / audit receipts."""
        rep = self.vram_strip_report or {}
        return {
            "engine_mode": self.engine_mode,
            "accel": bool(self.accel),
            "low_latency": bool(self.low_latency),
            "async_pipeline": bool(self.async_pipeline),
            "resolved_accel_kwargs": self.resolved_accel_kwargs,
            "vram_strip": {
                "applied": bool(self.vram_strip_report),
                "ok": rep.get("ok"),
                "removed_bytes": rep.get("removed_bytes"),
                "removed_bytes_mib": rep.get("removed_bytes_mib"),
                "removed_params": rep.get("removed_params"),
                "content_pitch": rep.get("content_pitch"),
                "memory_before": (rep.get("memory") or {}).get("before"),
                "memory_after": (rep.get("memory") or {}).get("after"),
            } if self.vram_strip_report else {"applied": False},
        }


# Friendly aliases for harness usage / docs.
CandidateEngine = AccelPCMStreamingEngineV2
UnifiedCandidateEngine = AccelPCMStreamingEngineV2


__all__ = [
    "ACCEL_PRESET",
    "AccelPCMStreamingEngineV2",
    "CandidateEngine",
    "UnifiedCandidateEngine",
]
