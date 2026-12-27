"""Seed-ensemble summaries, factorial decomposition, and publication figure generation."""

from __future__ import annotations

from itertools import combinations
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

from hidden_dissent.metrics import hysteresis_area


def summarize_across_seeds(
    df: pd.DataFrame,
    group_cols: list[str],
    metric_cols: list[str],
) -> pd.DataFrame:
    """Compute mean, std, median, IQR, 5th/95th percentiles, and 95% t-CI across seeds."""
    if df.empty:
        cols = list(group_cols) + ["n_seeds"]
        for col in metric_cols:
            cols.extend(
                [
                    f"{col}_mean",
                    f"{col}_std",
                    f"{col}_median",
                    f"{col}_iqr",
                    f"{col}_q05",
                    f"{col}_q95",
                    f"{col}_ci95_low",
                    f"{col}_ci95_high",
                ]
            )
        return pd.DataFrame(columns=cols)

    if group_cols:
        groups = df.groupby(group_cols, sort=True, dropna=False)
    else:
        groups = [((), df)]

    rows: list[dict[str, object]] = []
    for key, grp in groups:
        row: dict[str, object] = {}
        if group_cols:
            key_tuple = key if isinstance(key, tuple) else (key,)
            for col_name, col_val in zip(group_cols, key_tuple):
                row[col_name] = col_val

        row["n_seeds"] = int(len(grp))

        for col in metric_cols:
            if col not in grp.columns:
                continue
            vals = grp[col].dropna().to_numpy(dtype=float)
            m = len(vals)
            if m == 0:
                mean_val = np.nan
                std_val = np.nan
                med_val = np.nan
                iqr_val = np.nan
                q05_val = np.nan
                q95_val = np.nan
                ci_low = np.nan
                ci_high = np.nan
            elif m == 1:
                mean_val = float(vals[0])
                std_val = 0.0
                med_val = float(vals[0])
                iqr_val = 0.0
                q05_val = float(vals[0])
                q95_val = float(vals[0])
                ci_low = float(vals[0])
                ci_high = float(vals[0])
            else:
                mean_val = float(np.mean(vals))
                std_val = float(np.std(vals, ddof=1))
                med_val = float(np.median(vals))
                q05_val, q25, q75, q95_val = [
                    float(v) for v in np.percentile(vals, [5.0, 25.0, 75.0, 95.0])
                ]
                iqr_val = float(q75 - q25)
                se = std_val / np.sqrt(float(m))
                t_crit = float(stats.t.ppf(0.975, df=m - 1))
                half_width = t_crit * se
                ci_low = mean_val - half_width
                ci_high = mean_val + half_width

            row[f"{col}_mean"] = mean_val
            row[f"{col}_std"] = std_val
            row[f"{col}_median"] = med_val
            row[f"{col}_iqr"] = iqr_val
            row[f"{col}_q05"] = q05_val
            row[f"{col}_q95"] = q95_val
            row[f"{col}_ci95_low"] = ci_low
            row[f"{col}_ci95_high"] = ci_high

        rows.append(row)

    return pd.DataFrame(rows)


def compare_matched_conditions(
    df: pd.DataFrame,
    condition_col: str,
    baseline_val: object,
    compare_val: object,
    metric_cols: list[str],
    *,
    seed_col: str = "seed",
    group_cols: list[str] | None = None,
) -> pd.DataFrame:
    """Compute matched-seed paired differences, 95% CIs, effect sizes, and quantiles.

    Pairs rows sharing the same ``seed_col`` (and ``group_cols`` if given) between
    ``compare_val`` and ``baseline_val`` and reports ``diff = compare - baseline``:
    mean difference, SD of differences, 95% t-CI, paired Cohen's ``d_z``, pooled
    Cohen's ``d``, median/IQR/5th/95th percentiles, and two-sided paired t-test p-value.
    """
    gcols = list(group_cols) if group_cols else []
    out_cols = gcols + [
        "metric",
        "baseline",
        "compare",
        "n_pairs",
        "baseline_mean",
        "compare_mean",
        "mean_diff",
        "std_diff",
        "ci95_low",
        "ci95_high",
        "cohens_dz",
        "cohens_d",
        "median_diff",
        "iqr_diff",
        "q05_diff",
        "q95_diff",
        "p_value",
    ]
    if df.empty:
        return pd.DataFrame(columns=out_cols)

    sub = df[df[condition_col].isin([baseline_val, compare_val])].copy()
    if sub.empty:
        return pd.DataFrame(columns=out_cols)

    groups = sub.groupby(gcols, sort=True, dropna=False) if gcols else [((), sub)]
    rows: list[dict[str, object]] = []
    for key, grp in groups:
        base_df = grp[grp[condition_col] == baseline_val].set_index(seed_col)
        comp_df = grp[grp[condition_col] == compare_val].set_index(seed_col)
        common_seeds = base_df.index.intersection(comp_df.index)
        if len(common_seeds) == 0:
            continue

        base_df = base_df.loc[common_seeds]
        comp_df = comp_df.loc[common_seeds]

        key_dict: dict[str, object] = {}
        if gcols:
            key_tuple = key if isinstance(key, tuple) else (key,)
            for col_name, col_val in zip(gcols, key_tuple):
                key_dict[col_name] = col_val

        for col in metric_cols:
            if col not in base_df.columns or col not in comp_df.columns:
                continue
            b_vals = base_df[col].to_numpy(dtype=float)
            c_vals = comp_df[col].to_numpy(dtype=float)
            valid = np.isfinite(b_vals) & np.isfinite(c_vals)
            b_vals = b_vals[valid]
            c_vals = c_vals[valid]
            m = len(b_vals)
            if m == 0:
                continue

            diffs = c_vals - b_vals
            mean_diff = float(np.mean(diffs))
            base_mean = float(np.mean(b_vals))
            comp_mean = float(np.mean(c_vals))

            if m == 1:
                std_diff = 0.0
                ci_low = mean_diff
                ci_high = mean_diff
                cohens_dz = 0.0
                cohens_d = 0.0
                med_diff = mean_diff
                iqr_diff = 0.0
                q05_diff = mean_diff
                q95_diff = mean_diff
                p_val = 1.0
            else:
                std_diff = float(np.std(diffs, ddof=1))
                se = std_diff / np.sqrt(float(m))
                t_crit = float(stats.t.ppf(0.975, df=m - 1))
                ci_low = mean_diff - t_crit * se
                ci_high = mean_diff + t_crit * se
                cohens_dz = mean_diff / std_diff if std_diff > 1e-12 else 0.0
                var_b = float(np.var(b_vals, ddof=1))
                var_c = float(np.var(c_vals, ddof=1))
                pooled_sd = float(np.sqrt(0.5 * (var_b + var_c)))
                cohens_d = mean_diff / pooled_sd if pooled_sd > 1e-12 else 0.0
                q05_diff, q25, med_diff, q75, q95_diff = [
                    float(v) for v in np.percentile(diffs, [5.0, 25.0, 50.0, 75.0, 95.0])
                ]
                iqr_diff = float(q75 - q25)
                if std_diff <= 1e-12:
                    p_val = 1.0 if abs(mean_diff) <= 1e-12 else 0.0
                else:
                    t_stat = mean_diff / se
                    p_val = float(2.0 * stats.t.sf(abs(t_stat), df=m - 1))

            rows.append(
                {
                    **key_dict,
                    "metric": col,
                    "baseline": baseline_val,
                    "compare": compare_val,
                    "n_pairs": int(m),
                    "baseline_mean": base_mean,
                    "compare_mean": comp_mean,
                    "mean_diff": mean_diff,
                    "std_diff": std_diff,
                    "ci95_low": ci_low,
                    "ci95_high": ci_high,
                    "cohens_dz": cohens_dz,
                    "cohens_d": cohens_d,
                    "median_diff": med_diff,
                    "iqr_diff": iqr_diff,
                    "q05_diff": q05_diff,
                    "q95_diff": q95_diff,
                    "p_value": p_val,
                }
            )

    return pd.DataFrame(rows, columns=out_cols)


def compute_oat_sensitivity(
    df: pd.DataFrame,
    param_col: str,
    target_col: str,
) -> dict[str, float]:
    """Compute normalized one-at-a-time sensitivity of ``target_col`` to ``param_col``."""
    clean = df[[param_col, target_col]].dropna()
    if clean.empty:
        return {
            "param_low": 0.0,
            "param_baseline": 0.0,
            "param_high": 0.0,
            "target_low": 0.0,
            "target_baseline": 0.0,
            "target_high": 0.0,
            "low_delta": 0.0,
            "high_delta": 0.0,
            "abs_swing": 0.0,
            "normalized_sensitivity": 0.0,
            "abs_normalized_sensitivity": 0.0,
        }

    grouped = (
        clean.groupby(param_col, sort=True)[target_col]
        .mean()
        .reset_index()
        .sort_values(param_col)
        .reset_index(drop=True)
    )

    p_vals = grouped[param_col].to_numpy(dtype=float)
    t_vals = grouped[target_col].to_numpy(dtype=float)

    p_low = float(p_vals[0])
    t_low = float(t_vals[0])
    p_high = float(p_vals[-1])
    t_high = float(t_vals[-1])

    if len(p_vals) >= 3:
        mid_idx = len(p_vals) // 2
        p_base = float(p_vals[mid_idx])
        t_base = float(t_vals[mid_idx])
    elif len(p_vals) == 2:
        p_base = float(0.5 * (p_low + p_high))
        t_base = float(0.5 * (t_low + t_high))
    else:
        p_base = p_low
        t_base = t_low

    low_delta = t_low - t_base
    high_delta = t_high - t_base
    abs_swing = abs(t_high - t_low)

    p_denom = abs(p_base) if abs(p_base) > 1e-12 else 1.0
    t_denom = abs(t_base) if abs(t_base) > 1e-12 else 1.0
    rel_param_span = (p_high - p_low) / p_denom
    rel_target_change = (t_high - t_low) / t_denom

    if abs(rel_param_span) <= 1e-12:
        norm_sens = 0.0
    else:
        norm_sens = rel_target_change / rel_param_span

    return {
        "param_low": p_low,
        "param_baseline": p_base,
        "param_high": p_high,
        "target_low": t_low,
        "target_baseline": t_base,
        "target_high": t_high,
        "low_delta": float(low_delta),
        "high_delta": float(high_delta),
        "abs_swing": float(abs_swing),
        "normalized_sensitivity": float(norm_sens),
        "abs_normalized_sensitivity": float(abs(norm_sens)),
    }


def compute_factorial_effects(
    df: pd.DataFrame,
    factor_cols: list[str],
    target_col: str,
) -> pd.DataFrame:
    """Estimate 2^k main effects and interactions via +/-1 orthogonal contrast OLS."""
    if df.empty:
        return pd.DataFrame(
            columns=["term", "order", "effect", "se", "ci95_low", "ci95_high", "p_value"]
        )

    work = df.dropna(subset=[*factor_cols, target_col]).copy()
    coded: dict[str, np.ndarray] = {}
    for col in factor_cols:
        vals = work[col].to_numpy(dtype=float)
        lo = float(np.min(vals))
        hi = float(np.max(vals))
        if hi <= lo:
            coded[col] = np.zeros_like(vals)
        else:
            coded[col] = np.where(vals >= 0.5 * (lo + hi), 1.0, -1.0)

    term_names: list[str] = []
    term_orders: list[int] = []
    design_cols: list[np.ndarray] = [np.ones(len(work), dtype=float)]
    for order in range(1, len(factor_cols) + 1):
        for combo in combinations(factor_cols, order):
            col_vec = np.ones(len(work), dtype=float)
            for name in combo:
                col_vec = col_vec * coded[name]
            design_cols.append(col_vec)
            term_names.append("*".join(combo))
            term_orders.append(order)

    x_mat = np.column_stack(design_cols)
    y = work[target_col].to_numpy(dtype=float)
    beta, _, _, _ = np.linalg.lstsq(x_mat, y, rcond=None)
    resid = y - x_mat @ beta
    dof = max(1, len(y) - x_mat.shape[1])
    sigma2 = float(np.sum(resid**2) / dof)
    cov = sigma2 * np.linalg.pinv(x_mat.T @ x_mat)
    se_vec = np.sqrt(np.maximum(0.0, np.diag(cov)))
    t_crit = float(stats.t.ppf(0.975, df=dof))

    rows: list[dict[str, object]] = []
    for idx, (term, order) in enumerate(zip(term_names, term_orders), start=1):
        # Standard factorial effect is 2 * regression slope on {-1, +1} contrast
        eff = float(2.0 * beta[idx])
        se_eff = float(2.0 * se_vec[idx])
        t_stat = eff / se_eff if se_eff > 1e-12 else 0.0
        p_val = float(2.0 * stats.t.sf(abs(t_stat), df=dof)) if se_eff > 1e-12 else 1.0
        rows.append(
            {
                "term": term,
                "order": order,
                "effect": eff,
                "se": se_eff,
                "ci95_low": eff - t_crit * se_eff,
                "ci95_high": eff + t_crit * se_eff,
                "p_value": p_val,
            }
        )
    return pd.DataFrame(rows)


def compute_hysteresis_summary(hyst_df: pd.DataFrame) -> pd.DataFrame:
    """Compute hysteresis area across dissent_cost for each salience mode and gamma."""
    if hyst_df.empty:
        return pd.DataFrame(
            columns=["norm_salience_mode", "norm_nonlinearity", "hysteresis_area"]
        )
    grouped = (
        hyst_df.groupby(
            ["norm_salience_mode", "norm_nonlinearity", "dissent_cost", "init_branch"],
            sort=True,
        )["mean_public_expression"]
        .mean()
        .reset_index()
    )
    rows: list[dict[str, float | str]] = []
    for (mode, gamma), sub in grouped.groupby(
        ["norm_salience_mode", "norm_nonlinearity"], sort=True
    ):
        piv = sub.pivot(
            index="dissent_cost", columns="init_branch", values="mean_public_expression"
        ).dropna()
        if piv.empty or "high" not in piv.columns or "low" not in piv.columns:
            area = 0.0
        else:
            area = hysteresis_area(
                piv.index.to_numpy(dtype=float),
                piv["high"].to_numpy(dtype=float),
                piv["low"].to_numpy(dtype=float),
            )
        rows.append(
            {
                "norm_salience_mode": str(mode),
                "norm_nonlinearity": float(gamma),
                "hysteresis_area": float(area),
            }
        )
    return pd.DataFrame(rows)


def _apply_plot_style() -> None:
    plt.rcParams.update(
        {
            "figure.dpi": 150,
            "savefig.dpi": 300,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "grid.linestyle": "--",
            "font.size": 9.2,
            "axes.titlesize": 10.2,
            "axes.labelsize": 9.2,
            "legend.fontsize": 8.0,
        }
    )


def _ci_errs(df: pd.DataFrame, col: str) -> np.ndarray:
    y = df[f"{col}_mean"].to_numpy(dtype=float)
    lo = df[f"{col}_ci95_low"].to_numpy(dtype=float)
    hi = df[f"{col}_ci95_high"].to_numpy(dtype=float)
    return np.vstack([np.maximum(0.0, y - lo), np.maximum(0.0, hi - y)])


# ---------------------------------------------------------------------------
# Figure 1: Family A — Emergence from Aligned States
# ---------------------------------------------------------------------------
def _plot_family_a_emergence(
    em_df: pd.DataFrame, em_ts_df: pd.DataFrame, out_path: Path
) -> Path:
    fig, axes = plt.subplots(2, 3, figsize=(13.8, 7.6))

    ts_sum = summarize_across_seeds(
        em_ts_df[em_ts_df["counter_evidence"] == "localized"],
        group_cols=["belief_distribution", "influence_regime", "step"],
        metric_cols=["mean_private_belief", "mean_public_expression", "mean_falsification_gap"],
    )
    dists = [("symmetric", "Symmetric ($\\mu=0.50$)"), ("skewed", "Skewed ($\\mu=0.35$)"), ("polarized", "Polarized Blocks")]
    for ax, (dist_key, dist_title) in zip(axes[0], dists):
        for reg, ls, color, lbl_prefix in (
            ("equal", "-", "#0072B2", "Equal"),
            ("heterogeneous", "--", "#D55E00", "Heterog."),
        ):
            sub = ts_sum[
                (ts_sum["belief_distribution"] == dist_key)
                & (ts_sum["influence_regime"] == reg)
            ].sort_values("step")
            if sub.empty:
                continue
            x = sub["step"].to_numpy(dtype=float)
            ax.plot(x, sub["mean_private_belief_mean"], color=color, ls=":", lw=1.6, label=f"{lbl_prefix} $\\bar{{b}}$")
            ax.plot(x, sub["mean_public_expression_mean"], color=color, ls=ls, lw=2.0, label=f"{lbl_prefix} $\\bar{{e}}$")
            ax.fill_between(
                x,
                sub["mean_public_expression_ci95_low"],
                sub["mean_public_expression_ci95_high"],
                color=color,
                alpha=0.12,
            )
        ax.axhline(0.5, color="#888888", ls=":", lw=0.8)
        ax.set_title(f"A: {dist_title} ($c=2.5$, localized info)", fontweight="bold")
        ax.set_xlabel("Step $t$")
        ax.set_ylim(-0.02, 1.02)
    axes[0][0].set_ylabel("Mean state")
    axes[0][0].legend(loc="best", frameon=False, fontsize=7.2, ncol=2)

    fin_sum = summarize_across_seeds(
        em_df,
        group_cols=["belief_distribution", "counter_evidence", "influence_regime", "dissent_cost"],
        metric_cols=["mean_falsification_gap", "hidden_dissent_fraction"],
    )
    costs = [0.0, 2.5, 4.0]
    x_pos = np.arange(len(costs))
    w = 0.20
    combos = [
        ("none", "equal", "#999999", "No evidence (Equal)"),
        ("none", "heterogeneous", "#56B4E9", "No evidence (Heterog.)"),
        ("localized", "equal", "#0072B2", "Localized info (Equal)"),
        ("localized", "heterogeneous", "#D55E00", "Localized info (Heterog.)"),
    ]
    for ax, (dist_key, dist_title) in zip(axes[1], dists):
        sub_d = fin_sum[fin_sum["belief_distribution"] == dist_key]
        for idx, (ev, reg, color, lbl) in enumerate(combos):
            sub = (
                sub_d[(sub_d["counter_evidence"] == ev) & (sub_d["influence_regime"] == reg)]
                .set_index("dissent_cost")
                .reindex(costs)
            )
            vals = sub["mean_falsification_gap_mean"].to_numpy(dtype=float)
            errs = _ci_errs(sub, "mean_falsification_gap")
            ax.bar(x_pos + (idx - 1.5) * w, vals, width=w, yerr=errs, capsize=2, color=color, label=lbl)
        ax.set_xticks(x_pos)
        ax.set_xticklabels([f"c={c:.1f}" for c in costs])
        ax.set_title(f"B: Final Falsification Gap ({dist_title})", fontweight="bold")
        ax.set_ylim(0.0, 0.45)
    axes[1][0].set_ylabel("Final falsification gap $G_T$")
    axes[1][0].legend(loc="upper left", frameon=False, fontsize=7.2)

    fig.suptitle(
        "Family A (Emergence, $e_i(0)=b_i(0)$): Can Hidden Dissent Emerge from Aligned States?",
        fontsize=12.0,
        fontweight="bold",
        y=1.01,
    )
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


# ---------------------------------------------------------------------------
# Figure 2: Family B — Persistence Suite
# ---------------------------------------------------------------------------
def _plot_family_b_persistence(
    pers_df: pd.DataFrame, pers_ts_df: pd.DataFrame, out_path: Path
) -> Path:
    fig = plt.figure(figsize=(13.8, 7.6))
    gs = fig.add_gridspec(2, 4, height_ratios=[1.0, 1.0])

    ts_sum = summarize_across_seeds(
        pers_ts_df,
        group_cols=["scenario", "influence_regime", "step"],
        metric_cols=["mean_private_belief", "mean_public_expression", "mean_falsification_gap"],
    )
    scenarios = [
        ("info_only", "1. Info Only"),
        ("social_influence", "2. Social Influence"),
        ("conformity_dissent", "3. Conformity & Dissent"),
        ("combined", "4. Combined Regime"),
    ]
    for col_idx, (scen, title) in enumerate(scenarios):
        ax = fig.add_subplot(gs[0, col_idx])
        for reg, color, ls, lbl in (
            ("equal", "#0072B2", "-", "Equal"),
            ("heterogeneous", "#D55E00", "--", "Heterog."),
        ):
            sub = ts_sum[(ts_sum["scenario"] == scen) & (ts_sum["influence_regime"] == reg)].sort_values("step")
            x = sub["step"].to_numpy(dtype=float)
            ax.plot(x, sub["mean_private_belief_mean"], color=color, ls=":", lw=1.5, label=f"{lbl} $\\bar{{b}}$")
            ax.plot(x, sub["mean_public_expression_mean"], color=color, ls=ls, lw=2.0, label=f"{lbl} $\\bar{{e}}$")
        ax.set_title(title, fontweight="bold")
        ax.set_xlabel("Step $t$")
        ax.set_ylim(-0.02, 1.02)
        if col_idx == 0:
            ax.set_ylabel("Mean state")
            ax.legend(loc="best", frameon=False, fontsize=7.0)

    fin_sum = summarize_across_seeds(
        pers_df,
        group_cols=["scenario", "network_type", "influence_regime"],
        metric_cols=["mean_falsification_gap", "hidden_dissent_fraction"],
    )
    topos = ["watts_strogatz", "barabasi_albert", "homophilic_sbm"]
    x_pos = np.arange(len(topos))
    w = 0.34
    for panel_idx, (scen, title) in enumerate(
        [("conformity_dissent", "Conformity & Dissent: Topology x Influence"), ("combined", "Combined Regime: Topology x Influence")]
    ):
        ax = fig.add_subplot(gs[1, panel_idx * 2 : (panel_idx + 1) * 2])
        for idx, (reg, color) in enumerate([("equal", "#0072B2"), ("heterogeneous", "#D55E00")]):
            sub = (
                fin_sum[(fin_sum["scenario"] == scen) & (fin_sum["influence_regime"] == reg)]
                .set_index("network_type")
                .reindex(topos)
            )
            vals = sub["mean_falsification_gap_mean"].to_numpy(dtype=float)
            errs = _ci_errs(sub, "mean_falsification_gap")
            ax.bar(x_pos + (idx - 0.5) * w, vals, width=w, yerr=errs, capsize=3, color=color, label=f"{reg.title()} influence")
        ax.set_xticks(x_pos)
        ax.set_xticklabels([t.replace("_", " ") for t in topos])
        ax.set_ylim(0.0, 0.72)
        ax.set_ylabel("Final falsification gap $G_T$")
        ax.set_title(title, fontweight="bold")
        ax.legend(loc="best", frameon=False)

    fig.suptitle(
        "Family B (Persistence): Sustaining Pre-Existing Discrepancy Across Influence & Topologies",
        fontsize=12.0,
        fontweight="bold",
        y=1.01,
    )
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


# ---------------------------------------------------------------------------
# Figure 3: Family C — Mid-Run Transitions (Exp 6)
# ---------------------------------------------------------------------------
def _plot_family_c_transitions(
    trans_df: pd.DataFrame, trans_ts_df: pd.DataFrame, out_path: Path
) -> Path:
    fig, axes = plt.subplots(1, 3, figsize=(14.4, 4.5))

    ts_sum = summarize_across_seeds(
        trans_ts_df[trans_ts_df["influence_regime"] == "equal"],
        group_cols=["transition_condition", "step"],
        metric_cols=["mean_public_expression", "mean_private_belief", "community_belief_gap"],
    )
    conds_a = [
        ("no_shock", "No shock (control)", "#666666", ":"),
        ("dissent_cost", "Dissent cost drop ($c\\times 0.25$)", "#D55E00", "-"),
        ("network_rewire", "Observable rewiring (30%)", "#0072B2", "-"),
        ("info_access", "Info access surge", "#009E73", "-"),
        ("credibility_shift", "Credibility drop ($\\times 0.50$)", "#CC79A7", "--"),
    ]
    for key, lbl, color, ls in conds_a:
        sub = ts_sum[ts_sum["transition_condition"] == key].sort_values("step")
        if sub.empty:
            continue
        x = sub["step"].to_numpy(dtype=float)
        axes[0].plot(x, sub["mean_public_expression_mean"], color=color, ls=ls, lw=1.9, label=lbl)
        axes[0].fill_between(
            x,
            sub["mean_public_expression_ci95_low"],
            sub["mean_public_expression_ci95_high"],
            color=color,
            alpha=0.10,
        )
    axes[0].axvline(30, color="#222222", ls="-.", lw=1.1)
    axes[0].set_title("A. Public Expression Trajectories", fontweight="bold")
    axes[0].set_xlabel("Step $t$")
    axes[0].set_ylabel("Mean public expression $\\bar{e}(t)$")
    axes[0].set_ylim(-0.02, 1.02)
    axes[0].legend(loc="lower left", frameon=False, fontsize=7.4)

    # Panel B: Community bridge vs control
    for key, lbl, color, ls in (
        ("community_bridge_control", "SBM control (no bridge)", "#999999", "--"),
        ("community_bridge", "Community bridges (+12)", "#E69F00", "-"),
    ):
        sub = ts_sum[ts_sum["transition_condition"] == key].sort_values("step")
        if sub.empty:
            continue
        x = sub["step"].to_numpy(dtype=float)
        axes[1].plot(x, sub["community_belief_gap_mean"], color=color, ls=ls, lw=2.0, label=f"{lbl}: belief gap")
        axes[1].plot(x, sub["mean_public_expression_mean"], color=color, ls=":", lw=1.7, label=f"{lbl}: $\\bar{{e}}(t)$")
    axes[1].axvline(30, color="#222222", ls="-.", lw=1.1)
    axes[1].set_title("B. Segregated SBM Community Bridges", fontweight="bold")
    axes[1].set_xlabel("Step $t$")
    axes[1].set_ylabel("Gap / Mean expression")
    axes[1].set_ylim(-0.02, 1.02)
    axes[1].legend(loc="best", frameon=False, fontsize=7.3)

    # Panel C: Final hidden dissent & falsification gap across all transition conditions
    fin_sum = summarize_across_seeds(
        trans_df,
        group_cols=["transition_condition", "influence_regime"],
        metric_cols=["mean_falsification_gap", "hidden_dissent_fraction"],
    )
    order = [
        ("no_shock", "equal", "No shock (Eq)"),
        ("no_shock", "heterogeneous", "No shock (Het)"),
        ("dissent_cost", "equal", "Cost drop (Eq)"),
        ("dissent_cost", "heterogeneous", "Cost drop (Het)"),
        ("network_rewire", "equal", "Rewire (Eq)"),
        ("info_access", "equal", "Info surge (Eq)"),
        ("credibility_shift", "equal", "Cred. drop (Eq)"),
        ("community_bridge", "equal", "Bridge (SBM)"),
        ("community_bridge_control", "equal", "SBM control"),
        ("influence_redistribution", "heterogeneous", "Infl. redist. (Het)"),
    ]
    gaps, errs_lo, errs_hi, labels, bar_colors = [], [], [], [], []
    for cond, reg, lbl in order:
        row = fin_sum[(fin_sum["transition_condition"] == cond) & (fin_sum["influence_regime"] == reg)]
        if row.empty:
            continue
        r = row.iloc[0]
        gaps.append(float(r["mean_falsification_gap_mean"]))
        errs_lo.append(max(0.0, float(r["mean_falsification_gap_mean"] - r["mean_falsification_gap_ci95_low"])))
        errs_hi.append(max(0.0, float(r["mean_falsification_gap_ci95_high"] - r["mean_falsification_gap_mean"])))
        labels.append(lbl)
        bar_colors.append("#D55E00" if reg == "heterogeneous" else "#0072B2")
    y_idx = np.arange(len(gaps))
    axes[2].barh(y_idx, gaps, xerr=[errs_lo, errs_hi], capsize=2.5, color=bar_colors, alpha=0.85)
    axes[2].set_yticks(y_idx)
    axes[2].set_yticklabels(labels, fontsize=8.0)
    axes[2].set_xlabel("Final falsification gap $G_T$")
    axes[2].set_title("C. Post-Shock Final Falsification Gap", fontweight="bold")
    axes[2].set_xlim(0.0, 0.72)

    fig.suptitle(
        "Family C (Transitions / Exp 6): Mid-Run Shocks at $T_{\\mathrm{shock}}=30$",
        fontsize=12.0,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


# ---------------------------------------------------------------------------
# Figure 4: Exp 1 — Equal vs. Heterogeneous Influence
# ---------------------------------------------------------------------------
def _plot_exp1_influence_regimes(exp1_df: pd.DataFrame, out_path: Path) -> Path:
    summary = summarize_across_seeds(
        exp1_df,
        group_cols=["context", "signal_seed_mode", "influence_regime"],
        metric_cols=[
            "mean_falsification_gap",
            "hidden_dissent_fraction",
            "mean_belief_shift",
            "influence_gini_ep",
            "influence_gini_norm",
            "signal_exposure_fraction",
        ],
    )
    regimes = ["uniform", "epistemic_only", "normative_only", "heterogeneous"]
    colors = ["#666666", "#009E73", "#E69F00", "#D55E00"]

    fig, axes = plt.subplots(1, 3, figsize=(14.0, 4.4))
    contexts = ["emergence_skewed", "persistence_combined"]
    x = np.arange(len(contexts))
    w = 0.19

    # Panel A: Falsification gap under random seeding
    sub_rand = summary[summary["signal_seed_mode"] == "random"]
    for idx, (reg, color) in enumerate(zip(regimes, colors)):
        s = sub_rand[sub_rand["influence_regime"] == reg].set_index("context").reindex(contexts)
        vals = s["mean_falsification_gap_mean"].to_numpy(dtype=float)
        errs = _ci_errs(s, "mean_falsification_gap")
        axes[0].bar(x + (idx - 1.5) * w, vals, width=w, yerr=errs, capsize=2, color=color, label=reg.replace("_", " "))
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(["Emergence\n(skewed)", "Persistence\n(combined)"])
    axes[0].set_ylabel("Final falsification gap $G_T$")
    axes[0].set_title("A. Falsification Gap (Random Seeds)", fontweight="bold")
    axes[0].legend(loc="upper left", frameon=False, fontsize=7.5)

    # Panel B: Belief shift under random vs fixed seeding (persistence_combined)
    seed_modes = ["random", "fixed"]
    x2 = np.arange(len(seed_modes))
    sub_pers = summary[summary["context"] == "persistence_combined"]
    for idx, (reg, color) in enumerate(zip(regimes, colors)):
        s = sub_pers[sub_pers["influence_regime"] == reg].set_index("signal_seed_mode").reindex(seed_modes)
        vals = s["mean_belief_shift_mean"].to_numpy(dtype=float)
        errs = _ci_errs(s, "mean_belief_shift")
        axes[1].bar(x2 + (idx - 1.5) * w, vals, width=w, yerr=errs, capsize=2, color=color, label=reg.replace("_", " "))
    axes[1].set_xticks(x2)
    axes[1].set_xticklabels(["Random seeding", "Fixed node-0 seed"])
    axes[1].set_ylabel("Mean belief shift $|b_T - b_0|$")
    axes[1].set_title("B. Belief Shift: Seeding Mode (Combined)", fontweight="bold")

    # Panel C: Influence concentration (Gini)
    s_gini = sub_pers[sub_pers["signal_seed_mode"] == "random"].set_index("influence_regime").reindex(regimes)
    xr = np.arange(len(regimes))
    axes[2].bar(xr - 0.18, s_gini["influence_gini_ep_mean"], width=0.35, color="#0072B2", label="Epistemic Gini")
    axes[2].bar(xr + 0.18, s_gini["influence_gini_norm_mean"], width=0.35, color="#CC79A7", label="Normative Gini")
    axes[2].set_xticks(xr)
    axes[2].set_xticklabels([r.replace("_", "\n") for r in regimes], fontsize=8.0)
    axes[2].set_ylabel("Outgoing influence Gini")
    axes[2].set_ylim(0.0, 0.70)
    axes[2].set_title("C. Influence Concentration", fontweight="bold")
    axes[2].legend(loc="upper left", frameon=False)

    fig.suptitle(
        "Experiment 1: Uniform vs. Epistemic-Only vs. Normative-Only vs. Full Heterogeneous Influence",
        fontsize=11.8,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


# ---------------------------------------------------------------------------
# Figure 5: Exp 2 — Age vs. Expertise
# ---------------------------------------------------------------------------
def _plot_exp2_age_vs_expertise(exp2_df: pd.DataFrame, out_path: Path) -> Path:
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 4.6))

    age_col = (
        "beta_age_percentile"
        if "beta_age_percentile" in exp2_df.columns
        else "beta_age"
    )
    exp_col = (
        "beta_topic_experience"
        if "beta_topic_experience" in exp2_df.columns
        else "beta_experience"
    )

    # Panel A: High-age/low-experience vs Low-age/high-experience epistemic share when beta_A=2, beta_X=2
    sub_both = exp2_df[(exp2_df[age_col] == 2.0) & (exp2_df[exp_col] == 2.0)]
    sum_a = summarize_across_seeds(
        sub_both,
        group_cols=["age_effect_mode"],
        metric_cols=["inexp_older_ep_infl", "exp_younger_ep_infl", "older_inexp_dominates_ep"],
    )
    modes = ["zero", "positive", "negative", "inverted_u"]
    sum_a = sum_a.set_index("age_effect_mode").reindex(modes)
    x = np.arange(len(modes))
    w = 0.34
    axes[0].bar(x - w / 2, sum_a["inexp_older_ep_infl_mean"], width=w, yerr=_ci_errs(sum_a, "inexp_older_ep_infl"), capsize=3, color="#D55E00", label="High age_percentile, low topic_exp ($A\\geq 0.65, X\\leq 0.35$)")
    axes[0].bar(x + w / 2, sum_a["exp_younger_ep_infl_mean"], width=w, yerr=_ci_errs(sum_a, "exp_younger_ep_infl"), capsize=3, color="#0072B2", label="Low age_percentile, high topic_exp ($A\\leq 0.35, X\\geq 0.65$)")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(modes)
    axes[0].set_ylabel("Mean outgoing epistemic influence")
    axes[0].set_title("A. Synthetic Age Percentile vs. Topic Experience ($\\beta_A=\\beta_X=2$)", fontweight="bold")
    axes[0].legend(loc="best", frameon=False, fontsize=7.4)

    # Panel B: Belief shift across rho_AX and (beta_A, beta_X) under positive age mode (plus beta_A=0 baselines)
    sub_b = exp2_df[
        (exp2_df["age_effect_mode"] == "positive")
        | ((exp2_df[age_col] == 0.0) & (exp2_df["age_effect_mode"] == "zero"))
    ].copy()
    sub_b["pair"] = sub_b.apply(
        lambda r: f"bA={int(r[age_col])}, bX={int(r[exp_col])} ({r['age_effect_mode']})",
        axis=1,
    )
    sum_b = summarize_across_seeds(
        sub_b,
        group_cols=["pair", "age_experience_corr"],
        metric_cols=["mean_belief_shift", "mean_falsification_gap"],
    )
    rhos = sorted(sum_b["age_experience_corr"].unique())
    xr = np.arange(len(rhos))
    pairs = sorted(sum_b["pair"].unique())
    palette = ["#666666", "#009E73", "#0072B2", "#D55E00"]
    for idx, pair in enumerate(pairs):
        s = sum_b[sum_b["pair"] == pair].set_index("age_experience_corr").reindex(rhos)
        axes[1].plot(
            xr,
            s["mean_belief_shift_mean"],
            marker="o",
            color=palette[idx % len(palette)],
            lw=1.9,
            label=pair,
        )
    axes[1].set_xticks(xr)
    axes[1].set_xticklabels([("$\\rho_{AX}=0.0$" if abs(r) < 1e-9 else f"$\\rho_{{AX}}={r:+.1f}$") for r in rhos])
    axes[1].set_ylabel("Mean belief shift $|b_T - b_0|$")
    axes[1].set_title("B. Collinearity $\\rho_{AX}$ & Weight Configurations", fontweight="bold")
    axes[1].legend(loc="best", frameon=False, fontsize=7.5)

    fig.suptitle(
        "Experiment 2: Synthetic Age Percentile vs. Topic Experience Score",
        fontsize=12.0,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


# ---------------------------------------------------------------------------
# Figure 6: Exp 3 — Mechanism Isolation & Weak-Tie Bridging
# ---------------------------------------------------------------------------
def _plot_exp3_trust_relationship_weakties(exp3_df: pd.DataFrame, out_path: Path) -> Path:
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.6))

    iso = exp3_df[exp3_df["experiment_part"] == "isolation"]
    iso_sum = summarize_across_seeds(
        iso,
        group_cols=["context", "mechanism"],
        metric_cols=["mean_belief_shift", "mean_falsification_gap"],
    )
    mechs = ["uniform", "beta_T_only", "beta_R_only", "beta_C_only", "beta_X_only", "all_combined"]
    x = np.arange(len(mechs))
    w = 0.35
    for idx, (ctx, color, lbl) in enumerate(
        [("emergence_skewed", "#009E73", "Emergence (skewed)"), ("persistence_combined", "#0072B2", "Persistence (combined)")]
    ):
        s = iso_sum[iso_sum["context"] == ctx].set_index("mechanism").reindex(mechs)
        axes[0].bar(
            x + (idx - 0.5) * w,
            s["mean_belief_shift_mean"],
            width=w,
            yerr=_ci_errs(s, "mean_belief_shift"),
            capsize=2.5,
            color=color,
            label=lbl,
        )
    axes[0].set_xticks(x)
    axes[0].set_xticklabels([m.replace("_", "\n") for m in mechs], fontsize=8.0)
    axes[0].set_ylabel("Mean belief shift $|b_T - b_0|$")
    axes[0].set_title("A. Single-Mechanism Isolation", fontweight="bold")
    axes[0].legend(loc="best", frameon=False)

    wt = exp3_df[exp3_df["experiment_part"] == "weak_ties"]
    wt_sum = summarize_across_seeds(
        wt,
        group_cols=["weak_bridge_strength", "beta_relationship_ep", "tx_relationship_weight"],
        metric_cols=["block1_exposure_fraction", "community_belief_gap"],
    )
    thetas = [-0.6, 0.0, 0.6]
    xt = np.arange(len(thetas))
    styles = [
        (0.15, 0.0, "#D55E00", "-", "Weak bridges (R=0.15), bR_ep=0"),
        (0.15, 2.0, "#CC79A7", "--", "Weak bridges (R=0.15), bR_ep=2"),
        (0.85, 0.0, "#0072B2", "-", "Strong bridges (R=0.85), bR_ep=0"),
        (0.85, 2.0, "#009E73", "--", "Strong bridges (R=0.85), bR_ep=2"),
    ]
    for wbs, br, color, ls, lbl in styles:
        s = (
            wt_sum[(wt_sum["weak_bridge_strength"] == wbs) & (wt_sum["beta_relationship_ep"] == br)]
            .set_index("tx_relationship_weight")
            .reindex(thetas)
        )
        axes[1].plot(xt, s["community_belief_gap_mean"], marker="o", color=color, ls=ls, lw=1.9, label=lbl)
    axes[1].set_xticks(xt)
    axes[1].set_xticklabels([f"$\\theta_R={t:+.1f}$" for t in thetas])
    axes[1].set_ylabel("Final community belief gap $|\\bar{b}_0 - \\bar{b}_1|$")
    axes[1].set_title("B. Weak-Tie Bridging in Segregated SBM ($h=0.85$)", fontweight="bold")
    axes[1].legend(loc="best", frameon=False, fontsize=7.4)

    fig.suptitle(
        "Experiment 3: Trust, Relationship Strength, Centrality, Expertise & Weak-Tie Bridging",
        fontsize=12.0,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


# ---------------------------------------------------------------------------
# Figure 7: Exp 4 — Information vs. Social Influence
# ---------------------------------------------------------------------------
def _plot_exp4_info_vs_social(exp4_df: pd.DataFrame, out_path: Path) -> Path:
    summary = summarize_across_seeds(
        exp4_df,
        group_cols=["info_accuracy", "info_trust_weight", "trust_mean", "social_influence"],
        metric_cols=["mean_private_belief", "mean_belief_shift"],
    )
    fig, axes = plt.subplots(1, 2, figsize=(13.0, 4.6), sharey=True)

    for ax, lam_soc, title in (
        (axes[0], 0.0, "A. No Social Influence ($\\lambda_{\\mathrm{soc}}=0.0$)"),
        (axes[1], 0.6, "B. Strong Social Influence ($\\lambda_{\\mathrm{soc}}=0.6$)"),
    ):
        sub = summary[summary["social_influence"] == lam_soc].copy()
        sub["cell"] = sub.apply(
            lambda r: f"omega_T={int(r['info_trust_weight'])}, mu_T={r['trust_mean']:.2f}",
            axis=1,
        )
        cells = ["omega_T=0, mu_T=0.15", "omega_T=0, mu_T=0.85", "omega_T=1, mu_T=0.15", "omega_T=1, mu_T=0.85"]
        x = np.arange(len(cells))
        w = 0.35
        for idx, (acc, color, lbl) in enumerate(
            [(0.15, "#D55E00", "Low accuracy (0.15)"), (0.90, "#0072B2", "High accuracy (0.90)")]
        ):
            s = sub[sub["info_accuracy"] == acc].set_index("cell").reindex(cells)
            ax.bar(
                x + (idx - 0.5) * w,
                s["mean_private_belief_mean"],
                width=w,
                yerr=_ci_errs(s, "mean_private_belief"),
                capsize=2.5,
                color=color,
                label=lbl,
            )
        ax.axhline(0.75, color="#555555", ls=":", lw=1.0, label="Initial belief (0.75)")
        ax.axhline(0.15, color="#009E73", ls="--", lw=1.0, label="True state (0.15)")
        ax.set_xticks(x)
        ax.set_xticklabels(["$\\omega_T=0$\n$\\mu_T=0.15$", "$\\omega_T=0$\n$\\mu_T=0.85$", "$\\omega_T=1$\n$\\mu_T=0.15$", "$\\omega_T=1$\n$\\mu_T=0.85$"], fontsize=8.2)
        ax.set_title(title, fontweight="bold")
        ax.set_ylim(0.0, 0.90)
        ax.legend(loc="best", frameon=False, fontsize=7.4)

    axes[0].set_ylabel("Final mean private belief $\\bar{b}_T$")
    fig.suptitle(
        "Experiment 4: Information Accuracy vs. Interpersonal Trust & Social Conformity",
        fontsize=12.0,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


# ---------------------------------------------------------------------------
# Figure 8: Exp 7 — 2^4 Factorial Main & Interaction Effects
# ---------------------------------------------------------------------------
def _plot_exp7_factorial_interactions(exp7_df: pd.DataFrame, out_path: Path) -> Path:
    factors = ["beta_T", "beta_X", "beta_A", "beta_R"]
    available_ctx = list(exp7_df["context"].unique())
    label_map = {
        "persistence_combined_ws": "A. Persistence (WS): $G_T$",
        "persistence_combined_ba": "B. Persistence (BA): $G_T$",
        "persistence_combined_sbm": "C. Persistence (SBM): $G_T$",
        "emergence_polarized_sbm": "D. Emergence (SBM): $G_T$",
        "persistence_combined": "A. Persistence (Combined): $G_T$",
        "emergence_polarized": "B. Emergence (Polarized): $G_T$",
    }
    panel_specs = [
        (ctx, "mean_falsification_gap", label_map.get(ctx, f"{ctx}: $G_T$"))
        for ctx in available_ctx
    ]

    ncols = min(2, len(panel_specs))
    nrows = (len(panel_specs) + ncols - 1) // ncols
    fig, axes = plt.subplots(nrows, ncols, figsize=(6.8 * ncols, 4.6 * nrows), squeeze=False)
    flat_axes = axes.ravel()
    for ax, (ctx, target, title) in zip(flat_axes, panel_specs):
        sub = exp7_df[exp7_df["context"] == ctx]
        eff_df = compute_factorial_effects(sub, factors, target)
        eff_sub = eff_df[eff_df["order"] <= 2].copy().sort_values("effect")
        y = np.arange(len(eff_sub))
        vals = eff_sub["effect"].to_numpy(dtype=float)
        errs = np.vstack(
            [
                np.maximum(0.0, vals - eff_sub["ci95_low"].to_numpy(dtype=float)),
                np.maximum(0.0, eff_sub["ci95_high"].to_numpy(dtype=float) - vals),
            ]
        )
        colors = ["#0072B2" if o == 1 else "#E69F00" for o in eff_sub["order"]]
        ax.barh(y, vals, xerr=errs, capsize=2.5, color=colors, alpha=0.88)
        ax.axvline(0.0, color="#333333", lw=1.0)
        ax.set_yticks(y)
        ax.set_yticklabels(eff_sub["term"].tolist(), fontsize=8.4)
        ax.set_xlabel("Factorial effect (95% CI)")
        ax.set_title(title, fontweight="bold")

    for ax in flat_axes[len(panel_specs) :]:
        ax.set_visible(False)

    fig.suptitle(
        "Experiment 7: $2^4$ Factorial Main & Two-Way Interactions Across Networks ($\\beta_T, \\beta_X, \\beta_A, \\beta_R \\in \\{0, 1.5\\}$)",
        fontsize=11.8,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


# ---------------------------------------------------------------------------
# Figure 9: Exp 8 — Gamma Nonlinearity & Hysteresis Robustness
# ---------------------------------------------------------------------------
def _plot_exp8_gamma_hysteresis(
    gamma_df: pd.DataFrame, hyst_df: pd.DataFrame, out_path: Path
) -> Path:
    fig, axes = plt.subplots(1, 3, figsize=(14.2, 4.5))

    g_sum = summarize_across_seeds(
        gamma_df[gamma_df["norm_salience_mode"] == "hill"],
        group_cols=["norm_nonlinearity", "dissent_cost"],
        metric_cols=["mean_public_expression"],
    )
    gammas = sorted(g_sum["norm_nonlinearity"].unique())
    cmap = plt.cm.viridis(np.linspace(0.05, 0.92, len(gammas)))
    for color, gamma in zip(cmap, gammas):
        sub = g_sum[g_sum["norm_nonlinearity"] == gamma].sort_values("dissent_cost")
        axes[0].plot(
            sub["dissent_cost"],
            sub["mean_public_expression_mean"],
            marker="o",
            ms=4.0,
            color=color,
            lw=1.8,
            label=f"$\\gamma={gamma:g}$",
        )
    axes[0].set_title("A. Hill Salience Across $\\gamma$", fontweight="bold")
    axes[0].set_xlabel("Dissent cost $c$")
    axes[0].set_ylabel("Final public expression $\\bar{e}_T$")
    axes[0].set_ylim(-0.02, 1.02)
    axes[0].legend(loc="best", frameon=False, fontsize=7.5, ncol=2)

    h_sum = summarize_across_seeds(
        hyst_df[hyst_df["norm_salience_mode"] == "hill"],
        group_cols=["norm_nonlinearity", "init_branch", "dissent_cost"],
        metric_cols=["mean_public_expression"],
    )
    for gamma, color in ((1.0, "#666666"), (4.0, "#0072B2"), (8.0, "#D55E00")):
        sub_g = h_sum[h_sum["norm_nonlinearity"] == gamma]
        if sub_g.empty:
            continue
        hi = sub_g[sub_g["init_branch"] == "high"].sort_values("dissent_cost")
        lo = sub_g[sub_g["init_branch"] == "low"].sort_values("dissent_cost")
        axes[1].plot(hi["dissent_cost"], hi["mean_public_expression_mean"], color=color, ls="-", lw=1.9, marker="o", ms=3.5, label=f"$\\gamma={gamma:g}$ high $e_0$")
        axes[1].plot(lo["dissent_cost"], lo["mean_public_expression_mean"], color=color, ls="--", lw=1.7, marker="s", ms=3.5, label=f"$\\gamma={gamma:g}$ low $e_0$")
    axes[1].set_title("B. Hysteresis Branches (Hill)", fontweight="bold")
    axes[1].set_xlabel("Dissent cost $c$")
    axes[1].set_ylabel("Final public expression $\\bar{e}_T$")
    axes[1].set_ylim(-0.02, 1.02)
    axes[1].legend(loc="best", frameon=False, fontsize=7.0)

    area_df = compute_hysteresis_summary(hyst_df)
    for mode, color, marker, ls, lbl in (
        ("hill", "#0072B2", "o", "-", "Hill $g_\\gamma$ ($g'(0.5)=\\gamma$)"),
        ("logistic", "#D55E00", "s", "--", "Slope-matched Logistic ($g'(0.5)=\\gamma$)"),
    ):
        sub = area_df[area_df["norm_salience_mode"] == mode].sort_values("norm_nonlinearity")
        if sub.empty:
            continue
        axes[2].plot(sub["norm_nonlinearity"], sub["hysteresis_area"], color=color, marker=marker, ls=ls, lw=2.1, label=lbl)
    axes[2].set_title("C. Slope-Matched Hysteresis Area", fontweight="bold")
    axes[2].set_xlabel("Matched midpoint slope $\\gamma = g'(0.5)$")
    axes[2].set_ylabel("Hysteresis area $\\Delta_{\\mathrm{hyst}}$")
    axes[2].legend(loc="best", frameon=False, fontsize=7.4)

    fig.suptitle(
        "Experiment 8a: Slope-Matched Hill vs. Logistic Nonlinearity & Hysteresis Robustness",
        fontsize=12.0,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


# ---------------------------------------------------------------------------
# Figure 10: Exp 8 — Topology, N, Functional Ablations & Threshold Sensitivity
# ---------------------------------------------------------------------------
def _plot_exp8_robustness_thresholds(
    rob_df: pd.DataFrame, thresh_df: pd.DataFrame, out_path: Path
) -> Path:
    fig, axes = plt.subplots(1, 3, figsize=(14.4, 4.6))

    # Panel A: Topology x N (uniform vs heterogeneous)
    ts_sub = rob_df[rob_df["robustness_axis"] == "topology_size"]
    ts_sum = summarize_across_seeds(
        ts_sub,
        group_cols=["network_type", "n_agents", "influence_regime"],
        metric_cols=["mean_falsification_gap"],
    )
    topos = ["erdos_renyi", "watts_strogatz", "barabasi_albert", "homophilic_sbm"]
    n_vals = sorted(ts_sum["n_agents"].unique())
    x = np.arange(len(topos))
    w = 0.8 / max(1, len(n_vals) * 2)
    colors_n = ["#56B4E9", "#0072B2", "#004D7A"]
    offset_idx = 0
    total_bars = len(n_vals) * 2
    for n_i, n_val in enumerate(n_vals):
        for reg, alpha in (("uniform", 0.55), ("heterogeneous", 0.95)):
            s = (
                ts_sum[(ts_sum["n_agents"] == n_val) & (ts_sum["influence_regime"] == reg)]
                .set_index("network_type")
                .reindex(topos)
            )
            pos = x + (offset_idx - 0.5 * (total_bars - 1)) * w
            axes[0].bar(
                pos,
                s["mean_falsification_gap_mean"],
                width=w,
                color=colors_n[n_i % len(colors_n)],
                alpha=alpha,
                label=f"N={int(n_val)} ({reg[:3]})",
            )
            offset_idx += 1
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(["ER", "WS", "BA", "SBM"])
    axes[0].set_ylabel("Final falsification gap $G_T$")
    axes[0].set_ylim(0.0, 0.74)
    axes[0].set_title("A. Topology x Population Size $N$", fontweight="bold")
    axes[0].legend(loc="upper center", frameon=False, fontsize=6.5, ncol=3)

    # Panel B: Functional ablations
    abl_sub = rob_df[rob_df["robustness_axis"] != "topology_size"].copy()
    abl_sub["variant"] = abl_sub.apply(
        lambda r: (
            f"Agg: {r['influence_aggregation']}"
            if r["robustness_axis"] == "influence_aggregation"
            else (
                f"Belief: {r['belief_update_mode']}"
                if r["robustness_axis"] == "belief_update_mode"
                else f"Salience: {r['norm_salience_mode']}"
            )
        ),
        axis=1,
    )
    abl_sum = summarize_across_seeds(
        abl_sub,
        group_cols=["context", "variant"],
        metric_cols=["mean_falsification_gap"],
    )
    variants = sorted(abl_sum["variant"].unique())
    xv = np.arange(len(variants))
    wv = 0.35
    for idx, (ctx, color, lbl) in enumerate(
        [("persistence_combined", "#0072B2", "Persistence"), ("emergence_skewed", "#009E73", "Emergence")]
    ):
        s = abl_sum[abl_sum["context"] == ctx].set_index("variant").reindex(variants)
        axes[1].bar(
            xv + (idx - 0.5) * wv,
            s["mean_falsification_gap_mean"],
            width=wv,
            yerr=_ci_errs(s, "mean_falsification_gap"),
            capsize=2,
            color=color,
            label=lbl,
        )
    axes[1].set_xticks(xv)
    axes[1].set_xticklabels(variants, rotation=28, ha="right", fontsize=7.4)
    axes[1].set_ylabel("Final falsification gap $G_T$")
    axes[1].set_title("B. Functional-Form Ablations", fontweight="bold")
    axes[1].legend(loc="best", frameon=False)

    # Panel C: Hidden dissent threshold sensitivity
    th_sum = summarize_across_seeds(
        thresh_df,
        group_cols=["condition"],
        metric_cols=[
            "hidden_dissent_tau_035",
            "hidden_dissent_tau_050",
            "hidden_dissent_tau_065",
        ],
    )
    conds = th_sum["condition"].tolist()
    xt = np.arange(len(conds))
    wt = 0.25
    for idx, (col, color, lbl) in enumerate(
        [
            ("hidden_dissent_tau_035", "#56B4E9", "$\\tau=0.35$"),
            ("hidden_dissent_tau_050", "#0072B2", "$\\tau=0.50$"),
            ("hidden_dissent_tau_065", "#D55E00", "$\\tau=0.65$"),
        ]
    ):
        axes[2].bar(
            xt + (idx - 1) * wt,
            th_sum[f"{col}_mean"],
            width=wt,
            yerr=_ci_errs(th_sum, col),
            capsize=2,
            color=color,
            label=lbl,
        )
    axes[2].set_xticks(xt)
    axes[2].set_xticklabels([c.replace("_", "\n") for c in conds], fontsize=6.8)
    axes[2].set_ylabel("Hidden dissent fraction")
    axes[2].set_ylim(0.0, 1.18)
    axes[2].set_title("C. Threshold Sensitivity $\\tau$", fontweight="bold")
    axes[2].legend(loc="upper center", frameon=False, ncol=3, fontsize=7.6)

    fig.suptitle(
        "Experiment 8b: Structural, Functional-Form, and Threshold Robustness Checks",
        fontsize=12.0,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


# ---------------------------------------------------------------------------
# Figure 11: Exp 9 — Decoupled 2^4 Trust/Experience Softmax vs. Signal Gating
# ---------------------------------------------------------------------------
def _plot_exp9_decoupled_trust_experience(exp9_df: pd.DataFrame, out_path: Path) -> Path:
    factors = [
        "beta_trust_ep",
        "beta_experience_ep",
        "info_trust_weight",
        "credibility_experience_weight",
    ]
    pretty = {
        "beta_trust_ep": r"$\beta_T^{\mathrm{ep}}$",
        "beta_experience_ep": r"$\beta_X^{\mathrm{ep}}$",
        "info_trust_weight": r"$\omega_T$",
        "credibility_experience_weight": r"$\phi_X$",
    }

    def _fmt_term(term: str) -> str:
        sep = "*" if "*" in term else ":"
        return r" $\times$ ".join(pretty.get(tok.strip(), tok.strip()) for tok in term.split(sep))

    panels = [
        ("mean_falsification_gap", "A. Falsification Gap $G_T$"),
        ("belief_mae", "B. Private Belief Error $\\mathrm{MAE}_T$"),
        ("influence_gini_ep", "C. Epistemic Influence Gini"),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(15.0, 4.8))
    for ax, (target, title) in zip(axes, panels):
        eff_df = compute_factorial_effects(exp9_df, factors, target)
        eff_sub = eff_df[eff_df["order"] <= 2].copy().sort_values("effect")
        y = np.arange(len(eff_sub))
        vals = eff_sub["effect"].to_numpy(dtype=float)
        errs = np.vstack(
            [
                np.maximum(0.0, vals - eff_sub["ci95_low"].to_numpy(dtype=float)),
                np.maximum(0.0, eff_sub["ci95_high"].to_numpy(dtype=float) - vals),
            ]
        )
        colors = ["#0072B2" if o == 1 else "#E69F00" for o in eff_sub["order"]]
        ax.barh(y, vals, xerr=errs, capsize=2.5, color=colors, alpha=0.88)
        ax.axvline(0.0, color="#333333", lw=1.0)
        ax.set_yticks(y)
        ax.set_yticklabels([_fmt_term(t) for t in eff_sub["term"]], fontsize=8.4)
        ax.set_xlabel("Factorial effect (95% CI)")
        ax.set_title(title, fontweight="bold")

    fig.suptitle(
        "Experiment 9: Decoupled $2^4$ Factorial — Dyadic Softmax Weights ($\\beta_T^{\\mathrm{ep}}, \\beta_X^{\\mathrm{ep}}$) vs. Signal Gating ($\\omega_T, \\phi_X$)",
        fontsize=11.6,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


def generate_all_figures(results_dir: Path, figures_dir: Path) -> list[Path]:
    """Generate all publication-quality PNG figures strictly from saved CSV outputs."""
    _apply_plot_style()
    res_dir = Path(results_dir)
    fig_dir = Path(figures_dir)
    fig_dir.mkdir(parents=True, exist_ok=True)

    generated: list[Path] = []

    em_path = res_dir / "exp5_emergence.csv"
    em_ts_path = res_dir / "exp5_emergence_timeseries.csv"
    if em_path.exists() and em_ts_path.exists():
        generated.append(
            _plot_family_a_emergence(
                pd.read_csv(em_path),
                pd.read_csv(em_ts_path),
                fig_dir / "fig1_family_a_emergence.png",
            )
        )

    pers_path = res_dir / "scenarios_persistence.csv"
    pers_ts_path = res_dir / "scenarios_timeseries.csv"
    if pers_path.exists() and pers_ts_path.exists():
        generated.append(
            _plot_family_b_persistence(
                pd.read_csv(pers_path),
                pd.read_csv(pers_ts_path),
                fig_dir / "fig2_family_b_persistence.png",
            )
        )

    trans_path = res_dir / "exp6_transitions_summary.csv"
    trans_ts_path = res_dir / "exp6_transitions_timeseries.csv"
    if trans_path.exists() and trans_ts_path.exists():
        generated.append(
            _plot_family_c_transitions(
                pd.read_csv(trans_path),
                pd.read_csv(trans_ts_path),
                fig_dir / "fig3_family_c_transitions.png",
            )
        )

    exp1_path = res_dir / "exp1_equal_vs_heterogeneous.csv"
    if exp1_path.exists():
        generated.append(
            _plot_exp1_influence_regimes(
                pd.read_csv(exp1_path),
                fig_dir / "fig4_exp1_influence_regimes.png",
            )
        )

    exp2_path = res_dir / "exp2_age_vs_expertise.csv"
    if exp2_path.exists():
        generated.append(
            _plot_exp2_age_vs_expertise(
                pd.read_csv(exp2_path),
                fig_dir / "fig5_exp2_age_vs_expertise.png",
            )
        )

    exp3_path = res_dir / "exp3_trust_relationship_weakties.csv"
    if exp3_path.exists():
        generated.append(
            _plot_exp3_trust_relationship_weakties(
                pd.read_csv(exp3_path),
                fig_dir / "fig6_exp3_trust_relationship_weakties.png",
            )
        )

    exp4_path = res_dir / "exp4_info_vs_social.csv"
    if exp4_path.exists():
        generated.append(
            _plot_exp4_info_vs_social(
                pd.read_csv(exp4_path),
                fig_dir / "fig7_exp4_info_vs_social.png",
            )
        )

    exp7_path = res_dir / "exp7_factorial_interactions.csv"
    if exp7_path.exists():
        generated.append(
            _plot_exp7_factorial_interactions(
                pd.read_csv(exp7_path),
                fig_dir / "fig8_exp7_factorial_interactions.png",
            )
        )

    gamma_path = res_dir / "exp8_gamma_nonlinearity.csv"
    hyst_path = res_dir / "exp8_hysteresis.csv"
    if gamma_path.exists() and hyst_path.exists():
        generated.append(
            _plot_exp8_gamma_hysteresis(
                pd.read_csv(gamma_path),
                pd.read_csv(hyst_path),
                fig_dir / "fig9_exp8_gamma_hysteresis.png",
            )
        )

    rob_path = res_dir / "exp8_robustness_grid.csv"
    thresh_path = res_dir / "exp8_threshold_sensitivity.csv"
    if rob_path.exists() and thresh_path.exists():
        generated.append(
            _plot_exp8_robustness_thresholds(
                pd.read_csv(rob_path),
                pd.read_csv(thresh_path),
                fig_dir / "fig10_exp8_robustness_thresholds.png",
            )
        )

    exp9_path = res_dir / "exp9_decoupled_trust_experience.csv"
    if exp9_path.exists():
        generated.append(
            _plot_exp9_decoupled_trust_experience(
                pd.read_csv(exp9_path),
                fig_dir / "fig11_exp9_decoupled_trust_experience.png",
            )
        )

    return generated
