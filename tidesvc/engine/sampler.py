"""DPM-Solver++ block-sampling coefficients for streaming inference."""

from __future__ import annotations

from typing import Any


def make_dpmpp_coeffs(diffusion: Any, steps: int, t_max: int) -> dict[str, Any]:
    import torch
    from tidesvc.model.dpm_solver import NoiseScheduleVP

    betas = diffusion.betas[: int(t_max)]
    ns = NoiseScheduleVP(schedule="discrete", betas=betas)
    total_N = int(ns.total_N)
    t_0 = 1.0 / total_N
    ts = torch.linspace(1.0, t_0, int(steps) + 1, dtype=torch.float32)
    infos = []
    for t in ts:
        tc = t.reshape(1)
        la = ns.marginal_log_mean_coeff(tc).reshape(-1)
        sig = ns.marginal_std(tc).reshape(-1)
        lam = ns.marginal_lambda(tc).reshape(-1)
        infos.append((la, sig, lam))
    t_inputs = [((t - 1.0 / total_N) * total_N).reshape(1) for t in ts]
    alpha_sigma = []
    for la, sig, lam in infos:
        alpha_sigma.append((torch.exp(la).item(), float(sig.item())))
    # first update from t0 -> t1
    la_s, sig_s, lam_s = infos[0]
    la_t, sig_t, lam_t = infos[1]
    h = lam_t - lam_s
    alpha_t = torch.exp(la_t)
    phi_1 = torch.expm1(-h)
    first = {
        "c_x": float((sig_t / sig_s).item()),
        "c_m": float((alpha_t * phi_1).item()),
    }
    seconds = []
    for s in range(2, int(steps) + 1):
        la_p1, sig_p1, lam_p1 = infos[s - 2]
        la_p0, sig_p0, lam_p0 = infos[s - 1]
        la_tt, sig_tt, lam_tt = infos[s]
        h0 = lam_p0 - lam_p1
        hh = lam_tt - lam_p0
        r0 = h0 / hh
        phi1 = torch.expm1(-hh)
        alpha_tt = torch.exp(la_tt)
        seconds.append(
            {
                "x_scale": float((sig_tt / sig_p0).item()),
                "m0_scale": float((alpha_tt * phi1).item()),
                "d1_scale": float((0.5 * alpha_tt * phi1 / r0).item()),
            }
        )
    return {"steps": int(steps), "t_max": int(t_max), "alpha_sigma": alpha_sigma, "t_inputs": t_inputs, "first": first, "seconds": seconds}


def graph_sample_block(diffusion: Any, x_last: Any, history_last: Any, cond: Any, coeffs: dict[str, Any]) -> Any:
    """Graph-capturable exact last-32-frames DPM-Solver++ sample."""
    import torch

    def model_eval(x_in: Any, idx: int) -> Any:
        bounded = torch.cat((history_last, x_in), dim=-1)
        eps = diffusion.denoise_fn(bounded, coeffs["t_inputs"][idx], cond)
        eps_last = eps[..., -x_in.shape[-1]:]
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
        x = c["x_scale"] * x - c["m0_scale"] * m_prev0 - c["d1_scale"] * (m_prev0 - m_prev1)
        if idx < steps:
            m_new = model_eval(x, idx)
            m_prev1, m_prev0 = m_prev0, m_new
    return x
