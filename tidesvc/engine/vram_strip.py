"""VRAM stripping for the frozen TideSVC streaming V2 engine.

Call :func:`strip_engine_vram` **after** a ``FastPCMStreamingEngineV2`` (or
compatible engine) has been fully constructed, i.e. after checkpoint load and
after all capture-time warmups / CUDA graph captures have finished.  The
function removes parameters/buffers that are never used by the V2 streaming
path (content graph + RMVPE f0 graph + stream push graph + prompt speaker
embedding) and releases them through Python GC / the CUDA caching allocator.

Everything removed here is numerically unused, so the output of the stream and
frontend are bit-identical to the unstripped engine.  The checkpoint and
``state_dict`` on disk are never modified; only this in-memory copy is pruned.

Required modules that are kept intact:

* ``extractor.encoder.block`` (+ optional ``encoder.mel_transform`` if retained)
* ``extractor.decoder.quantizer[1]`` (phone/content quantizer)
* ``extractor.decoder.timbre_encoder``
* ``model.official.diff_model`` / ``model.official.ddsp_model.unit2ctrl``
* ``model.official.target_identity``

Dead-branch guards:

* ``content_pitch`` is only dropped when the stream is guaranteed to
  take the sliced / row-GEMM WaveNet path (``history >= WaveNet radius`` and a
  WaveNet denoiser was detected at stream construction).  On that path the
  ContentPitch hooks are dead compute; on any other path the hooks remain so a
  full ``denoise_fn(...)`` call still behaves exactly as before.
* Deleting the unused FACodec decoder submodules makes the full
  ``FACodecDecoderV2.forward`` unavailable by design (V2 streaming only calls
  ``decoder.quantizer[1]`` and ``decoder.timbre_encoder``).  ``quantizer`` stays
  a length-3 ``nn.ModuleList`` with ``quantizer[1]`` preserved at its original
  index; indices 0/2 are set to ``None``.
"""
from __future__ import annotations

import gc
from typing import Any


# Submodules of FACodecDecoderV2 that are never reached on the V2 streaming path.
# x_timbre_predictor alone is ~0.24 GiB.
DECODER_UNUSED_ATTRS: tuple[str, ...] = (
    "x_timbre_predictor",
    "model",
    "melspec_encoder",
    "phone_predictor",
    "res_phone_predictor",
    "f0_predictor",
    "res_f0_predictor",
    "timbre_linear",
    "melspec_linear",
    "timbre_norm",
)
# Optional heads that only exist for some decoder constructor flags; safe to
# discard whenever they are present.
DECODER_OPTIONAL_HEADS: tuple[str, ...] = (
    "content_f0_predictor",
    "prosody_phone_predictor",
)
# quantizer[1] is the phone/content quantizer used by the content graph; the
# prosody (0) and residual (2) quantizers are unused by V2 streaming.
DECODER_UNUSED_QUANTIZER_INDICES: tuple[int, ...] = (0, 2)

# Unused model heads kept only for legacy checkpoints / training.
OFFICIAL_UNUSED_ATTRS: tuple[str, ...] = (
    "conv_1",
    "speaker_classifier",
    "f0_predictor",
)

# RMVPE DeepUnet0.tf is constructed but never called by DeepUnet0.forward.
RMVPE_UNUSED_ATTRS: tuple[str, str] = ("unet", "tf")

# Required streaming modules that must stay on the GPU.
REQUIRED_PATHS: tuple[str, ...] = (
    "extractor.encoder.block",
    "extractor.decoder.quantizer[1]",
    "extractor.decoder.timbre_encoder",
    "extractor.rmvpe.model",
    "model.official.diff_model",
    "model.official.diff_model.denoise_fn",
    "model.official.ddsp_model.unit2ctrl",
    "model.official.target_identity",
)


def _module_tensor_counts(module: Any) -> tuple[int, int]:
    """Return (num_params, num_buffers) for a module."""
    if module is None:
        return 0, 0
    params = sum(int(p.numel()) for p in module.parameters())
    buffers = sum(int(b.numel()) for b in module.buffers())
    return params, buffers


def _module_tensor_bytes(module: Any) -> int:
    """Return exact bytes held by params+buffers of ``module`` (if a module)."""
    if module is None:
        return 0
    total = 0
    for p in module.parameters(recurse=True):
        total += int(p.numel()) * int(p.element_size())
    for b in module.buffers(recurse=True):
        total += int(b.numel()) * int(b.element_size())
    return total


def _drop_attr(parent: Any, name: str, removed: list[dict[str, Any]], label: str) -> None:
    """Detach a submodule/parameter/buffer from ``parent`` and record its size.

    Setting the attribute to ``None`` removes it from the module tree (it no
    longer appears in ``parameters()``/``state_dict()``) while keeping the
    attribute name present for defensive ``getattr(...) is None`` checks.
    """
    value = getattr(parent, name, None)
    if value is None:
        return
    params, buffers = _module_tensor_counts(value) if hasattr(value, "parameters") else (0, 0)
    nbytes = _module_tensor_bytes(value) if hasattr(value, "parameters") else 0
    setattr(parent, name, None)
    removed.append({
        "path": label,
        "params": int(params),
        "buffers": int(buffers),
        "bytes": int(nbytes),
    })


def _has_attr_path(obj: Any, path: str) -> bool:
    cur = obj
    for part in path.split("."):
        if part.endswith("]"):
            name, idx = part[:-1].split("[")
            cur = getattr(cur, name, None)
            if cur is None:
                return False
            try:
                cur = cur[int(idx)]
            except Exception:
                return False
        else:
            cur = getattr(cur, part, None)
        if cur is None:
            return False
    return True


def _sliced_fast_path_guaranteed(engine: Any) -> tuple[bool, dict[str, Any]]:
    """Check whether the stream always uses the sliced/row-GEMM WaveNet path."""
    info: dict[str, Any] = {}
    stream = getattr(engine, "stream", None)
    if stream is None:
        info["reason"] = "missing engine.stream"
        return False, info
    radius = getattr(stream, "_denoise_radius", None)
    history = getattr(stream, "history", None)
    info["denoise_radius"] = None if radius is None else int(radius)
    info["stream_history"] = None if history is None else int(history)
    info["fast_denoise_installed"] = getattr(stream, "_fast_denoise", None) is not None
    if radius is None:
        info["reason"] = "denoiser is not a standard WaveNet residual stack"
        return False, info
    if history is None:
        info["reason"] = "stream.history unavailable"
        return False, info
    if int(history) < int(radius):
        info["reason"] = f"history {history} < denoise radius {radius}; fallback uses full denoise_fn forward"
        return False, info
    # Both FastGraphBlockMelStreamV2.push (push_async/push) replay the captured
    # _push_graph; the graph body used _graph_sample_block_sliced/fast at
    # capture time.  Also confirm the denoiser weights are eval mode.
    official = getattr(getattr(engine, "model", None), "official", None)
    if official is not None and bool(getattr(official, "training", False)):
        info["reason"] = "official model is still in training mode"
        return False, info
    info["reason"] = "ok"
    return True, info


def strip_engine_vram(
    engine: Any,
    *,
    strip_unused_decoder: bool = True,
    strip_official_heads: bool = True,
    strip_rmvpe_tf: bool = True,
    strip_content_pitch: bool = True,
    strip_encoder_mel_transform: bool = True,
    release_caches: bool = True,
    empty_cache: bool = True,
    reset_peak_stats: bool = False,
) -> dict[str, Any]:
    """Remove unused GPU modules from a constructed streaming V2 engine.

    Parameters are intentionally conservative: every stage can be disabled
    independently.  Returns a JSON-serialisable report with exact parameter /
    buffer counts and byte totals removed.

    The function never edits checkpoints or production source files.  It is safe
    to call once per engine; repeated calls are no-ops for already removed
    modules.
    """
    import torch

    report: dict[str, Any] = {
        "ok": False,
        "removed": [],
        "removed_params": 0,
        "removed_buffers": 0,
        "removed_bytes": 0,
        "removed_bytes_gib": 0.0,
        "kept_required": {},
        "content_pitch": {},
        "cleanup": {},
        "memory": {},
    }
    model = getattr(engine, "model", None)
    extractor = getattr(engine, "extractor", None)
    if model is None or extractor is None:
        raise ValueError("engine must have .model and .extractor attributes")
    official = getattr(model, "official", None)
    if official is None:
        raise ValueError("engine.model has no .official model")

    # Make sure nothing is in training mode before measuring / pruning.
    for mod in (model, official, extractor, getattr(extractor, "encoder", None),
                getattr(extractor, "decoder", None), getattr(extractor, "decoder", None)):
        if mod is not None and hasattr(mod, "eval"):
            mod.eval()

    before_mem = {}
    if torch.cuda.is_available():
        before_mem = {
            "allocated_gib": torch.cuda.memory_allocated() / (1024 ** 3),
            "reserved_gib": torch.cuda.memory_reserved() / (1024 ** 3),
            "max_allocated_gib": torch.cuda.max_memory_allocated() / (1024 ** 3),
            "max_reserved_gib": torch.cuda.max_memory_reserved() / (1024 ** 3),
        }
    report["memory"]["before"] = before_mem
    report["sliced_fast_path"] = _sliced_fast_path_guaranteed(engine)
    sliced_safe, sliced_info = report["sliced_fast_path"]

    removed: list[dict[str, Any]] = report["removed"]

    # ---- FACodecDecoderV2 unused submodules --------------------------------
    decoder = getattr(extractor, "decoder", None)
    if decoder is not None and strip_unused_decoder:
        quantizer = getattr(decoder, "quantizer", None)
        if quantizer is not None and len(quantizer) > 1 and quantizer[1] is not None:
            # Preserve quantizer[1] and the list length/indexing contract.
            for idx in DECODER_UNUSED_QUANTIZER_INDICES:
                if idx < len(quantizer) and quantizer[idx] is not None:
                    value = quantizer[idx]
                    params, buffers = _module_tensor_counts(value)
                    nbytes = _module_tensor_bytes(value)
                    quantizer[idx] = None
                    removed.append({
                        "path": f"extractor.decoder.quantizer[{idx}]",
                        "params": params,
                        "buffers": buffers,
                        "bytes": nbytes,
                    })
        for attr in DECODER_UNUSED_ATTRS + DECODER_OPTIONAL_HEADS:
            _drop_attr(decoder, attr, removed, f"extractor.decoder.{attr}")

    # ---- FACodecEncoderV2 unused mel_transform buffers ----------------------
    encoder = getattr(extractor, "encoder", None)
    if encoder is not None and strip_encoder_mel_transform:
        # mel_transform is only used by get_prosody_feature() in offline
        # extraction; FACodecEncoderV2.forward only calls self.block(x).
        _drop_attr(encoder, "mel_transform", removed, "extractor.encoder.mel_transform")

    # ---- Unused model heads ----------------------------------
    if strip_official_heads:
        for attr in OFFICIAL_UNUSED_ATTRS:
            _drop_attr(official, attr, removed, f"model.official.{attr}")

    # ---- RMVPE unused DeepUnet0.tf -----------------------------------------
    if strip_rmvpe_tf:
        rmvpe = getattr(extractor, "rmvpe", None)
        rmvpe_model = getattr(rmvpe, "model", None) if rmvpe is not None else None
        unet = getattr(rmvpe_model, RMVPE_UNUSED_ATTRS[0], None) if rmvpe_model is not None else None
        if unet is not None:
            _drop_attr(unet, RMVPE_UNUSED_ATTRS[1], removed, "extractor.rmvpe.model.unet.tf")

    # ---- content_pitch dead hook + adapter -------------------------
    cp_info: dict[str, Any] = {"installed": getattr(official, "content_pitch", None) is not None}
    report["content_pitch"] = cp_info
    if strip_content_pitch and sliced_safe:
        adapter = getattr(official, "content_pitch", None)
        handles = list(getattr(official, "_content_pitch_handles", None) or ())
        removed_handles = 0
        for handle in handles:
            try:
                handle.remove()
                removed_handles += 1
            except Exception:
                pass
        # Remove residual hook registries defensively if any handle removal
        # failed (only our own tracked hooks are expected).
        unit2ctrl = getattr(getattr(official, "ddsp_model", None), "unit2ctrl", None)
        cp_info["handles_removed"] = removed_handles
        cp_info["handles_total"] = len(handles)
        if unit2ctrl is not None:
            cp_info["unit2ctrl_hooks_after"] = len(getattr(unit2ctrl, "_forward_pre_hooks", {}))
        # Drop closure-held context tensors and the adapter module itself.
        for attr in ("_content_pitch_handles", "_content_pitch_context"):
            if hasattr(official, attr):
                try:
                    delattr(official, attr)
                except Exception:
                    pass
        if adapter is not None:
            params, buffers = _module_tensor_counts(adapter)
            nbytes = _module_tensor_bytes(adapter)
            official.content_pitch = None
            removed.append({
                "path": "model.official.content_pitch",
                "params": params,
                "buffers": buffers,
                "bytes": nbytes,
            })
        cp_info["stripped"] = True
    else:
        cp_info["stripped"] = False
        if strip_content_pitch and not sliced_safe:
            cp_info["skipped_reason"] = sliced_info.get("reason", "sliced fast path not guaranteed")
        elif not strip_content_pitch:
            cp_info["skipped_reason"] = "disabled by caller"

    # ---- Verify required modules survived ----------------------------------
    kept: dict[str, Any] = {}
    missing_required: list[str] = []
    for path in REQUIRED_PATHS:
        ok = _has_attr_path(engine, path)
        kept[path] = bool(ok)
        if not ok:
            missing_required.append(path)
    report["kept_required"] = kept
    if missing_required:
        raise RuntimeError(f"VRAM strip removed a required streaming module: {missing_required}")
    # Sanity: quantizer[1] is still populated and has weights.
    if decoder is not None:
        q1 = getattr(decoder, "quantizer", [None, None])[1] if len(getattr(decoder, "quantizer", [])) > 1 else None
        if q1 is None or _module_tensor_counts(q1)[0] == 0:
            raise RuntimeError("decoder.quantizer[1] is missing or empty after stripping")
    # Sanity: stream's cached references still point at kept modules.
    stream = getattr(engine, "stream", None)
    if stream is not None:
        diff = getattr(stream, "diffusion", None)
        if diff is not None and getattr(official, "diff_model", None) is not diff:
            raise RuntimeError("stream.diffusion no longer matches official.diff_model")

    # ---- Accounting --------------------------------------------------------
    report["removed_params"] = int(sum(r["params"] for r in removed))
    report["removed_buffers"] = int(sum(r["buffers"] for r in removed))
    report["removed_bytes"] = int(sum(r["bytes"] for r in removed))
    report["removed_bytes_gib"] = report["removed_bytes"] / (1024 ** 3)
    report["removed_bytes_mib"] = report["removed_bytes"] / (1024 ** 2)
    report["ok"] = True

    # ---- Safe cleanup ------------------------------------------------------
    cleanup: dict[str, Any] = {}
    if torch.cuda.is_available():
        try:
            torch.cuda.synchronize()
            cleanup["cuda_synchronized"] = True
        except Exception as exc:
            cleanup["cuda_synchronize_error"] = repr(exc)
    if release_caches:
        collected = gc.collect()
        cleanup["gc_collect_1"] = int(collected)
        cleanup["gc_collect_2"] = int(gc.collect())
    if empty_cache and torch.cuda.is_available():
        torch.cuda.empty_cache()
        cleanup["empty_cache_called"] = True
        # Note: private CUDA-graph capture pools are owned by the captured
        # graphs and must stay alive for replay; empty_cache only returns
        # ordinary caching-allocator blocks that are no longer in use.
        cleanup["graph_pools_retained_note"] = (
            "CUDA graph private pools remain owned by the captured graphs (required for replay)"
        )
    if reset_peak_stats and torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
        cleanup["reset_peak_stats"] = True
    report["cleanup"] = cleanup

    if torch.cuda.is_available():
        report["memory"]["after"] = {
            "allocated_gib": torch.cuda.memory_allocated() / (1024 ** 3),
            "reserved_gib": torch.cuda.memory_reserved() / (1024 ** 3),
            "max_allocated_gib": torch.cuda.max_memory_allocated() / (1024 ** 3),
            "max_reserved_gib": torch.cuda.max_memory_reserved() / (1024 ** 3),
        }
    return report


# Convenience alias used by candidate engine / docs.
apply_vram_strip = strip_engine_vram


__all__ = [
    "strip_engine_vram",
    "apply_vram_strip",
    "DECODER_UNUSED_ATTRS",
    "OFFICIAL_UNUSED_ATTRS",
    "REQUIRED_PATHS",
]
