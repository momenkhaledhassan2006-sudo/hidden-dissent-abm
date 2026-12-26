"""Evaluation metrics and nonlinearity diagnostics for Hidden Dissent ABM."""

from __future__ import annotations

import math
from collections.abc import Sequence
from functools import lru_cache
from typing import TYPE_CHECKING

import numpy as np

from hidden_dissent.network import network_segregation_assortativity

if TYPE_CHECKING:
    from hidden_dissent.model import HiddenDissentModel


def _expit(z: float) -> float:
    """Numerically stable logistic sigmoid ``1 / (1 + exp(-z))``."""
    if z >= 0.0:
        return 1.0 / (1.0 + math.exp(-z))
    ez = math.exp(z)
    return ez / (1.0 + ez)


@lru_cache(maxsize=256)
def slope_matched_logistic_kappa(gamma: float) -> float:
    """Return logistic steepness ``kappa*(gamma)`` matching Hill midpoint slope ``g'(0.5) = gamma``.

    For the boundary-normalised logistic curve
    ``g_Log(m) = (sigma(kappa*(m - 0.5)) - sigma(-0.5*kappa)) / (sigma(0.5*kappa) - sigma(-0.5*kappa))``,
    the derivative at ``m = 0.5`` is ``(kappa / 4) / tanh(kappa / 4)``.
    Setting this equal to the Hill midpoint derivative ``gamma`` gives a unique
    solution ``u* = kappa* / 4`` for every ``gamma > 1.0``, with ``kappa* -> 0+``
    (exact linear limit ``g(m) = m``) as ``gamma -> 1.0+``.
    """
    g = float(gamma)
    if g <= 1.0:
        return 0.0
    if g >= 20.0:
        # tanh(u) == 1.0 in IEEE-754 float64 for u >= 20, so u* == gamma
        return 4.0 * g
    lo = 0.0
    hi = g
    for _ in range(64):
        mid = 0.5 * (lo + hi)
        slope = mid / math.tanh(mid) if mid > 1e-12 else 1.0
        if slope < g:
            lo = mid
        else:
            hi = mid
    return 4.0 * 0.5 * (lo + hi)


def norm_salience(m: float, gamma: float, mode: str = "hill") -> float:
    """Nonlinear norm-salience map ``g_gamma(m)`` mapping ``[0, 1] -> [0, 1]``.

    Both ``"hill"`` and ``"logistic"`` preserve ``g(0) = 0``, ``g(0.5) = 0.5``,
    ``g(1) = 1``, odd symmetry ``g(1 - m) = 1 - g(m)``, exact linear limit
    ``g_1(m) = m``, and matched midpoint slope ``g'(0.5) = gamma``.
    """
    if m <= 0.0:
        return 0.0
    if m >= 1.0:
        return 1.0

    g = float(gamma)
    if g <= 1.0:
        if mode in ("hill", "logistic"):
            return float(m)
        raise ValueError(f"Unknown norm_salience mode: {mode!r}")

    if mode == "hill":
        m_gamma = float(m) ** g
        om_gamma = float(1.0 - m) ** g
        denom = m_gamma + om_gamma
        if denom <= 0.0:
            return 1.0 if m >= 0.5 else 0.0
        return float(m_gamma / denom)

    if mode == "logistic":
        kappa = slope_matched_logistic_kappa(g)
        low = _expit(-0.5 * kappa)
        high = _expit(0.5 * kappa)
        denom = high - low
        if denom <= 0.0:
            return float(m)
        val = (_expit(kappa * (float(m) - 0.5)) - low) / denom
        return float(min(1.0, max(0.0, val)))

    raise ValueError(f"Unknown norm_salience mode: {mode!r}")


def compute_hidden_dissent_at_threshold(
    beliefs: Sequence[float] | np.ndarray,
    expressions: Sequence[float] | np.ndarray,
    threshold: float = 0.50,
) -> float:
    """Compute fraction privately opposing the public majority at ``threshold`` while complying."""
    b_arr = np.asarray(beliefs, dtype=float)
    e_arr = np.asarray(expressions, dtype=float)
    if b_arr.size == 0 or e_arr.size == 0:
        return 0.0
    mean_e = float(np.mean(e_arr))
    maj_sign = 1 if (mean_e - threshold) >= 0.0 else -1
    b_signs = np.where((b_arr - threshold) >= 0.0, 1, -1)
    e_signs = np.where((e_arr - threshold) >= 0.0, 1, -1)
    return float(np.mean((b_signs != maj_sign) & (e_signs == maj_sign)))


def _objective_estimation_active(model: HiddenDissentModel) -> bool:
    """Return True when external signals about ``true_state`` are active."""
    active_rate = float(
        getattr(model, "_active_signal_rate", model.config.signal_rate)
    )
    return active_rate > 0.0 and float(model.config.info_weight) > 0.0


def compute_model_metrics(model: HiddenDissentModel) -> dict[str, float]:
    """Compute all step-level summary metrics from current model/agent state.

    ``belief_mae`` and ``belief_rmse`` are only meaningful when objective-state
    estimation is active (``signal_rate > 0`` and ``info_weight > 0``); in
    subjective-attitude scenarios without active external signals, both are
    reported as ``NaN``.
    """
    est_active = _objective_estimation_active(model)
    agents = list(model.agents)
    if not agents:
        return {
            "mean_private_belief": 0.0,
            "mean_public_expression": 0.0,
            "mean_falsification_gap": 0.0,
            "signed_falsification_bias": 0.0,
            "private_dispersion": 0.0,
            "public_dispersion": 0.0,
            "private_bipolarity": 0.0,
            "public_expression_concentration": 1.0,
            "directional_agreement": 1.0,
            "hidden_dissent_fraction": 0.0,
            "mean_belief_shift": 0.0,
            "belief_mae": 0.0 if est_active else float("nan"),
            "belief_rmse": 0.0 if est_active else float("nan"),
            "community_belief_gap": 0.0,
            "signal_transfer_count": float(len(model.last_signal_transfers)),
            "signal_exposure_fraction": 0.0,
        }

    beliefs = np.array([float(a.private_belief) for a in agents], dtype=float)
    initial_beliefs = np.array([float(a.initial_belief) for a in agents], dtype=float)
    expressions = np.array([float(a.public_expression) for a in agents], dtype=float)
    blocks = np.array([int(a.block) for a in agents], dtype=int)

    mean_b = float(np.mean(beliefs))
    mean_e = float(np.mean(expressions))
    gap = float(np.mean(np.abs(expressions - beliefs)))
    signed_bias = float(mean_e - mean_b)
    priv_disp = float(np.std(beliefs, ddof=0))
    pub_disp = float(np.std(expressions, ddof=0))
    var_e = float(np.var(expressions, ddof=0))
    pub_concentration = float(max(0.0, 1.0 - 4.0 * var_e))

    neg_mask = beliefs < 0.5
    pos_mask = ~neg_mask
    f_neg = float(np.mean(neg_mask))
    f_pos = 1.0 - f_neg
    if f_neg > 0.0 and f_pos > 0.0:
        mu_neg = float(np.mean(beliefs[neg_mask]))
        mu_pos = float(np.mean(beliefs[pos_mask]))
        priv_bipolarity = float(4.0 * f_neg * f_pos * ((mu_pos - mu_neg) ** 2))
    else:
        priv_bipolarity = 0.0

    b_signs = np.where((beliefs - 0.5) >= 0.0, 1, -1)
    e_signs = np.where((expressions - 0.5) >= 0.0, 1, -1)
    dir_agreement = float(np.mean(b_signs == e_signs))
    hidden_dissent = compute_hidden_dissent_at_threshold(beliefs, expressions, 0.50)
    mean_shift = float(np.mean(np.abs(beliefs - initial_beliefs)))
    if est_active:
        ref_errors = beliefs - float(model.config.true_state)
        belief_mae = float(np.mean(np.abs(ref_errors)))
        belief_rmse = float(np.sqrt(np.mean(ref_errors**2)))
    else:
        belief_mae = float("nan")
        belief_rmse = float("nan")

    blk0 = beliefs[blocks == 0]
    blk1 = beliefs[blocks == 1]
    if blk0.size > 0 and blk1.size > 0:
        comm_gap = float(abs(float(np.mean(blk0)) - float(np.mean(blk1))))
    else:
        comm_gap = 0.0

    exposure = float(
        sum(1 for a in agents if a.received_signals) / len(agents)
    )

    return {
        "mean_private_belief": mean_b,
        "mean_public_expression": mean_e,
        "mean_falsification_gap": gap,
        "signed_falsification_bias": signed_bias,
        "private_dispersion": priv_disp,
        "public_dispersion": pub_disp,
        "private_bipolarity": priv_bipolarity,
        "public_expression_concentration": pub_concentration,
        "directional_agreement": dir_agreement,
        "hidden_dissent_fraction": hidden_dissent,
        "mean_belief_shift": mean_shift,
        "belief_mae": belief_mae,
        "belief_rmse": belief_rmse,
        "community_belief_gap": comm_gap,
        "signal_transfer_count": float(len(model.last_signal_transfers)),
        "signal_exposure_fraction": exposure,
    }


def bimodality_coefficient(values: np.ndarray | Sequence[float]) -> float:
    """Compute Sarle's bimodality coefficient using Pearson sample moments (ddof=0)."""
    arr = np.asarray(values, dtype=float)
    if arr.size < 4:
        return 0.0
    m2 = float(np.var(arr, ddof=0))
    if m2 <= 1e-12:
        return 0.0
    centered = arr - float(np.mean(arr))
    m3 = float(np.mean(centered**3))
    m4 = float(np.mean(centered**4))
    g1 = m3 / (m2**1.5)
    g2 = m4 / (m2**2) - 3.0
    denom = g2 + 3.0
    if denom <= 0.0:
        return 0.0
    return float((g1**2 + 1.0) / denom)


def hysteresis_area(
    param_values: Sequence[float],
    high_branch: Sequence[float],
    low_branch: Sequence[float],
) -> float:
    """Integrate ``|high_branch - low_branch|`` over ``param_values`` via trapezoidal rule."""
    x = np.asarray(param_values, dtype=float)
    hi = np.asarray(high_branch, dtype=float)
    lo = np.asarray(low_branch, dtype=float)
    if x.size < 2:
        return 0.0
    order = np.argsort(x)
    diff = np.abs(hi[order] - lo[order])
    trapz_fn = getattr(np, "trapezoid", None) or np.trapz
    return float(trapz_fn(diff, x[order]))


def cascade_jump_stats(series: Sequence[float]) -> dict[str, float]:
    """Compute step-to-step jump velocity and net shift statistics for a trajectory."""
    arr = np.asarray(series, dtype=float)
    if arr.size < 2:
        return {
            "max_cascade_velocity": 0.0,
            "total_net_change": 0.0,
            "peak_step": 0.0,
        }
    diffs = np.abs(np.diff(arr))
    peak_idx = int(np.argmax(diffs))
    return {
        "max_cascade_velocity": float(diffs[peak_idx]),
        "total_net_change": float(arr[-1] - arr[0]),
        "peak_step": float(peak_idx),
    }


__all__ = [
    "slope_matched_logistic_kappa",
    "norm_salience",
    "compute_hidden_dissent_at_threshold",
    "compute_model_metrics",
    "bimodality_coefficient",
    "hysteresis_area",
    "cascade_jump_stats",
    "network_segregation_assortativity",
]
