"""Evaluation metrics and nonlinearity diagnostics for Hidden Dissent ABM."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from hidden_dissent.model import HiddenDissentModel


def norm_salience(m: float, gamma: float) -> float:
    """Nonlinear norm-salience map ``g_gamma(m)`` mapping ``[0, 1] -> [0, 1]``."""
    if m <= 0.0:
        return 0.0
    if m >= 1.0:
        return 1.0
    if gamma == 1.0:
        return float(m)
    m_gamma = float(m) ** float(gamma)
    om_gamma = float(1.0 - m) ** float(gamma)
    denom = m_gamma + om_gamma
    if denom <= 0.0:
        return 1.0 if m >= 0.5 else 0.0
    return float(m_gamma / denom)


def compute_model_metrics(model: HiddenDissentModel) -> dict[str, float]:
    """Compute all step-level summary metrics from current model/agent state."""
    agents = list(model.agents)
    if not agents:
        return {
            "mean_private_belief": 0.0,
            "mean_public_expression": 0.0,
            "mean_falsification_gap": 0.0,
            "signed_falsification_bias": 0.0,
            "private_polarization": 0.0,
            "public_polarization": 0.0,
            "consensus_index": 1.0,
            "hidden_dissent_fraction": 0.0,
            "signal_transfer_count": float(len(model.last_signal_transfers)),
        }

    beliefs = np.array([float(a.private_belief) for a in agents], dtype=float)
    expressions = np.array([float(a.public_expression) for a in agents], dtype=float)

    mean_b = float(np.mean(beliefs))
    mean_e = float(np.mean(expressions))
    gap = float(np.mean(np.abs(expressions - beliefs)))
    signed_bias = float(mean_e - mean_b)
    priv_pol = float(np.std(beliefs, ddof=0))
    pub_pol = float(np.std(expressions, ddof=0))
    var_e = float(np.var(expressions, ddof=0))
    consensus = float(max(0.0, 1.0 - 4.0 * var_e))

    maj_sign = 1 if (mean_e - 0.5) >= 0.0 else -1
    b_signs = np.where((beliefs - 0.5) >= 0.0, 1, -1)
    e_signs = np.where((expressions - 0.5) >= 0.0, 1, -1)
    hidden_dissent = float(np.mean((b_signs != maj_sign) & (e_signs == maj_sign)))

    return {
        "mean_private_belief": mean_b,
        "mean_public_expression": mean_e,
        "mean_falsification_gap": gap,
        "signed_falsification_bias": signed_bias,
        "private_polarization": priv_pol,
        "public_polarization": pub_pol,
        "consensus_index": consensus,
        "hidden_dissent_fraction": hidden_dissent,
        "signal_transfer_count": float(len(model.last_signal_transfers)),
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
