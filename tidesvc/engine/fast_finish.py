"""Prototype CPU finish optimizations (volume vectorized, shared f0 prep)."""
from __future__ import annotations

import math

import numpy as np


def extract_volume_fast(fe, j0: int, count: int | None = None) -> np.ndarray:
    """Vectorized equivalent of FastPCMFrontendV2._extract_volume for count frames."""
    hop = fe.hop_samples
    L = fe._total_in
    emit_count = int(fe.emit_frames if count is None else count)
    out = np.zeros(emit_count, dtype=np.float32)
    if L <= 0:
        return out
    buf = fe._buf
    j = j0 + np.arange(emit_count, dtype=np.int64)
    valid_j = j <= (L // hop)
    starts = j * hop - hop // 2
    ends = starts + hop
    interior = valid_j & (starts >= 0) & (ends <= L)
    if interior.any():
        # find contiguous interior span (frames adjacent by hop)
        idx = np.flatnonzero(interior)
        i0, i1 = int(idx[0]), int(idx[-1])
        if (idx[-1] - idx[0] + 1) != idx.size:
            # rare non-contiguous; fallback to per-frame loop for interior frames
            for r in idx:
                seg = buf[starts[r] : starts[r] + hop]
                out[r] = math.sqrt(float(np.mean(seg * seg)))
        else:
            seg = buf[starts[i0] : starts[i1] + hop].reshape(idx.size, hop)
            vals = np.sqrt(np.mean(seg * seg, axis=1))
            out[i0 : i1 + 1] = vals.astype(np.float32, copy=False)
    bad = np.flatnonzero(valid_j & ~interior)
    if bad.size:
        r = np.arange(hop, dtype=np.int64)
        for bi in bad:
            if not valid_j[bi]:
                out[bi] = 0.0
                continue
            ix = starts[bi] + r
            ix = np.where(ix < 0, -ix, ix)
            ix = np.where(ix >= L, 2 * L - 2 - ix, ix)
            ix = np.clip(ix, 0, max(0, L - 1))
            seg = buf[ix]
            out[bi] = math.sqrt(float(np.mean(seg * seg)))
    return out


def prepare_f0(raw_in):
    raw = np.asarray(raw_in, dtype=np.float64).reshape(-1)
    unv = raw == 0
    work = raw.copy()
    if np.any(~unv):
        work[unv] = np.interp(np.flatnonzero(unv), np.flatnonzero(~unv), work[~unv])
    return raw, unv, work


def finish_f0_prepared(fe, prep, q, j0, emit_count=None, ctx=90, tq_grid=None,
                       xp_cache=None):
    """Exact equivalent of FastPCMFrontendV2._finish_f0 with prepared raw f0."""
    emit_count = int(fe.emit_frames if emit_count is None else emit_count)
    raw, unv, work = prep
    xp = None
    if xp_cache is not None:
        key = (int(q), int(raw.size))
        xp = xp_cache.get(key)
        if xp is None:
            xp = 0.01 * (int(q) + np.arange(raw.size, dtype=np.float64))
            if len(xp_cache) > 8:
                xp_cache.clear()
            xp_cache[key] = xp
    if xp is None:
        xp = 0.01 * (int(q) + np.arange(raw.size, dtype=np.float64))
    n_ext = emit_count + int(getattr(fe, "f0_preview_frames", 0))
    c0 = max(0, j0 - ctx)
    c1 = j0 + n_ext + ctx
    if tq_grid is not None:
        tq = tq_grid[c0:c1]
    else:
        jctx = np.arange(c0, c1, dtype=np.float64)
        tq = jctx * fe.hop_samples / fe.sample_rate
    vals = np.interp(tq, xp, work)
    uvmask = np.interp(tq, xp, unv.astype(np.float64)) > 0.5
    vals[uvmask] = 0.0
    raw_voiced = ~uvmask
    voiced = vals > 0
    if np.any(voiced):
        if not np.all(voiced):
            vals[~voiced] = np.interp(
                np.flatnonzero(~voiced), np.flatnonzero(voiced), vals[voiced]
            )
    else:
        vals[:] = 0.0
    start = j0 - c0
    f0_ext = np.asarray(vals[start : start + n_ext], dtype=np.float32)
    v_ext = np.asarray(raw_voiced[start : start + n_ext], dtype=bool)
    fe._last_f0_ext = f0_ext
    fe._last_f0_voiced_ext = v_ext
    fe._last_f0_q = int(q)
    f0_rep = fe._repair_f0(f0_ext, v_ext, j0, emit_count=emit_count)
    return f0_rep[:emit_count].copy()


def _median_f32_vals(vals):
    """Exact equivalent of float(np.median(np.asarray(vals, dtype=np.float32)))."""
    s = sorted(vals)
    n = len(s)
    if n & 1:
        return s[n // 2]
    return float(np.float32((s[n // 2 - 1] + s[n // 2]) * 0.5))


def repair_f0_fast(fe, f0_ext, voiced_ext, j0: int, emit_count: int | None = None):
    """Python-fast equivalent of FastPCMFrontendV2._repair_f0.

    Avoids per-loop NumPy small-array overhead (~0.17 ms -> ~0.01 ms) while
    keeping identical float32 rounding / threshold semantics.
    """
    f = np.asarray(f0_ext, dtype=np.float32).copy()
    emit = int(fe.emit_frames if emit_count is None else emit_count)
    L = int(f.size)
    v = np.asarray(voiced_ext, dtype=bool)
    vlist = v.tolist()
    fv = f.tolist()
    # 1) isolated single-frame octave spikes between agreeing voiced neighbours
    for i in range(1, min(emit, L - 1)):
        if vlist[i] and vlist[i - 1] and vlist[i + 1]:
            n1 = fv[i - 1]
            n2 = fv[i + 1]
            if abs(n1 - n2) / max(n1, n2, 1.0) < 0.20:
                nb = 0.5 * (n1 + n2)
                if abs(fv[i] - nb) / max(nb, 1.0) > 0.25:
                    f[i] = nb
                    fv[i] = float(f[i])
    # 2) octave/harmonic outlier prefix at the start of a voiced run
    i = 0
    while i < L:
        if not vlist[i]:
            i += 1
            continue
        j = i
        while j < L and vlist[j]:
            j += 1
        runlen = j - i
        if runlen >= 4 and i < emit:
            vals = fv[i:j]
            best_k = None
            mk = min(7, runlen - 2)
            for k in range(1, mk):
                suf = vals[k : k + 4]
                if max(suf) / max(min(suf), 1e-6) > 1.18:
                    continue
                pre = vals[:k]
                pmed = _median_f32_vals(pre)
                smed = suf[0]
                ratio = pmed / max(smed, 1e-6)
                if ratio > 1.6 or ratio < 0.62:
                    if (
                        abs(pre[-1] - smed) / max(smed, 1.0) > 0.15
                        or abs(pmed - smed) / max(smed, 1.0) > 0.5
                    ):
                        best_k = k
                        break
            if best_k is not None:
                k = best_k
                pre = vals[:k]
                target = vals[k]
                if any(abs(x - target) / max(target, 1e-6) < 0.10 for x in pre):
                    i = j
                    continue
                cur_price = _median_f32_vals(pre)
                frames = [j0 + i + t for t in range(k) if (i + t) < emit]
                if frames:
                    sc_cur = float(
                        np.mean([fe._spectral_peak_score(fr, cur_price) for fr in frames])
                    )
                    sc_tgt = float(
                        np.mean([fe._spectral_peak_score(fr, target) for fr in frames])
                    )
                    if sc_tgt > sc_cur * 1.3:
                        for t in range(k):
                            if (i + t) < emit:
                                f[i + t] = target
        i = j
    return f
