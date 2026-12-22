"""Seed-ensemble statistical summaries, sensitivity calculations, and figure generation."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats


def summarize_across_seeds(
    df: pd.DataFrame,
    group_cols: list[str],
    metric_cols: list[str],
) -> pd.DataFrame:
    """Compute mean, std, median, IQR, and 95% t-CI across seeds for each group."""
    if df.empty:
        cols = list(group_cols) + ["n_seeds"]
        for col in metric_cols:
            cols.extend(
                [
                    f"{col}_mean",
                    f"{col}_std",
                    f"{col}_median",
                    f"{col}_iqr",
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

        n = len(grp)
        row["n_seeds"] = int(n)

        for col in metric_cols:
            vals = grp[col].dropna().to_numpy(dtype=float)
            m = len(vals)
            if m == 0:
                mean_val = np.nan
                std_val = np.nan
                med_val = np.nan
                iqr_val = np.nan
                ci_low = np.nan
                ci_high = np.nan
            elif m == 1:
                mean_val = float(vals[0])
                std_val = 0.0
                med_val = float(vals[0])
                iqr_val = 0.0
                ci_low = float(vals[0])
                ci_high = float(vals[0])
            else:
                mean_val = float(np.mean(vals))
                std_val = float(np.std(vals, ddof=1))
                med_val = float(np.median(vals))
                q25, q75 = np.percentile(vals, [25.0, 75.0])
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
            row[f"{col}_ci95_low"] = ci_low
            row[f"{col}_ci95_high"] = ci_high

        rows.append(row)

    return pd.DataFrame(rows)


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
            "font.size": 9.5,
            "axes.titlesize": 10.5,
            "axes.labelsize": 9.5,
            "legend.fontsize": 8.2,
        }
    )


def _plot_scenarios(ts_df: pd.DataFrame, out_path: Path) -> Path:
    scenario_order = [
        ("info_only", "1. Information Only"),
        ("social_influence", "2. Social Influence"),
        ("conformity_dissent", "3. Conformity & Dissent"),
        ("combined", "4. Combined Regime"),
        ("institutional_shock", "5a. Shock: Cost Drop"),
        ("institutional_shock_rewire", "5b. Shock: Network Rewire"),
    ]
    metrics = [
        ("mean_private_belief", "Private belief $\\bar{b}(t)$", "#0072B2", "-"),
        ("mean_public_expression", "Public expression $\\bar{e}(t)$", "#D55E00", "-"),
        ("mean_falsification_gap", "Falsification gap $G(t)$", "#009E73", "--"),
        ("hidden_dissent_fraction", "Hidden dissent frac.", "#CC79A7", ":"),
    ]
    summary = summarize_across_seeds(
        ts_df,
        group_cols=["scenario", "step"],
        metric_cols=[m[0] for m in metrics],
    )

    fig, axes = plt.subplots(2, 3, figsize=(13.5, 7.6), sharex=True, sharey=True)
    for ax, (scen_key, scen_title) in zip(axes.flat, scenario_order):
        sub = summary[summary["scenario"] == scen_key].sort_values("step")
        if sub.empty:
            ax.set_visible(False)
            continue
        x = sub["step"].to_numpy(dtype=float)
        for col, label, color, ls in metrics:
            y = sub[f"{col}_mean"].to_numpy(dtype=float)
            lo = sub[f"{col}_ci95_low"].to_numpy(dtype=float)
            hi = sub[f"{col}_ci95_high"].to_numpy(dtype=float)
            ax.plot(x, y, label=label, color=color, linestyle=ls, linewidth=1.8)
            ax.fill_between(x, lo, hi, color=color, alpha=0.14)

        if "shock" in scen_key:
            ax.axvline(30, color="#333333", linestyle="-.", linewidth=1.1, alpha=0.8)
            ax.text(31.5, 0.92, "Shock $T=30$", fontsize=7.8, color="#333333")

        ax.axhline(0.5, color="#888888", linestyle=":", linewidth=0.8, alpha=0.6)
        ax.set_title(scen_title, fontweight="bold")
        ax.set_ylim(-0.03, 1.03)

    for ax in axes[1, :]:
        ax.set_xlabel("Step $t$")
    for ax in axes[:, 0]:
        ax.set_ylabel("Value / Fraction")

    handles, labels = axes.flat[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        ncol=4,
        frameon=False,
        bbox_to_anchor=(0.5, 0.99),
    )
    fig.suptitle(
        "Benchmark Scenario Trajectories (Mean & 95% CI Across Seeds)",
        fontsize=12.5,
        fontweight="bold",
        y=1.03,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


def _plot_dissent_cost_nonlinearity(
    sweep_df: pd.DataFrame,
    diag_df: pd.DataFrame,
    out_path: Path,
) -> Path:
    summary = summarize_across_seeds(
        sweep_df,
        group_cols=["norm_nonlinearity", "dissent_cost"],
        metric_cols=[
            "mean_private_belief",
            "mean_public_expression",
            "mean_falsification_gap",
            "hidden_dissent_fraction",
        ],
    )

    fig, axes = plt.subplots(1, 3, figsize=(14.0, 4.3))
    palette = {4.0: "#D55E00", 1.0: "#0072B2"}
    labels_gamma = {4.0: "$\\gamma = 4.0$ (Nonlinear)", 1.0: "$\\gamma = 1.0$ (Linear)"}

    for gamma in (4.0, 1.0):
        sub = summary[summary["norm_nonlinearity"] == gamma].sort_values("dissent_cost")
        x = sub["dissent_cost"].to_numpy(dtype=float)
        color = palette[gamma]

        # Panel A: Public expression vs Private belief
        axes[0].plot(
            x,
            sub["mean_public_expression_mean"],
            marker="o",
            markersize=4.5,
            color=color,
            linewidth=2.0,
            label=f"Public $\\bar{{e}}_T$ ({labels_gamma[gamma]})",
        )
        axes[0].fill_between(
            x,
            sub["mean_public_expression_ci95_low"],
            sub["mean_public_expression_ci95_high"],
            color=color,
            alpha=0.15,
        )
        axes[0].plot(
            x,
            sub["mean_private_belief_mean"],
            linestyle="--",
            color=color,
            linewidth=1.3,
            alpha=0.85,
            label=f"Private $\\bar{{b}}_T$ ($\\gamma={gamma:.0f}$)",
        )

        # Panel B: Falsification gap & hidden dissent
        axes[1].plot(
            x,
            sub["mean_falsification_gap_mean"],
            marker="s",
            markersize=4.2,
            color=color,
            linewidth=2.0,
            label=f"Falsification gap ({labels_gamma[gamma]})",
        )
        axes[1].fill_between(
            x,
            sub["mean_falsification_gap_ci95_low"],
            sub["mean_falsification_gap_ci95_high"],
            color=color,
            alpha=0.15,
        )
        axes[1].plot(
            x,
            sub["hidden_dissent_fraction_mean"],
            linestyle=":",
            marker="^",
            markersize=4.0,
            color=color,
            linewidth=1.6,
            label=f"Hidden dissent ($\\gamma={gamma:.0f}$)",
        )

        # Panel C: Susceptibility & Bimodality
        dsub = diag_df[diag_df["norm_nonlinearity"] == gamma].sort_values("dissent_cost")
        axes[2].plot(
            dsub["dissent_cost"],
            dsub["bimodality_coefficient"],
            marker="o",
            markersize=4.5,
            color=color,
            linewidth=2.0,
            label=f"Bimodality BC ({labels_gamma[gamma]})",
        )

    axes[2].axhline(5.0 / 9.0, color="#444444", linestyle="--", linewidth=1.1, label="BC = 5/9 threshold")
    ax2_twin = axes[2].twinx()
    for gamma in (4.0, 1.0):
        dsub = diag_df[diag_df["norm_nonlinearity"] == gamma].sort_values("dissent_cost")
        ax2_twin.plot(
            dsub["dissent_cost"],
            dsub["susceptibility"],
            linestyle="-.",
            color=palette[gamma],
            alpha=0.75,
            linewidth=1.5,
            label=f"Susceptibility $\\chi$ ($\\gamma={gamma:.0f}$)",
        )
    ax2_twin.set_ylabel("Susceptibility $\\chi = N\\,\\mathrm{Var}(\\bar{e}_T)$")
    ax2_twin.spines["top"].set_visible(False)

    axes[0].set_title("A. Private vs. Public Alignment")
    axes[0].set_xlabel("Dissent cost $c$")
    axes[0].set_ylabel("Mean state at step $T$")
    axes[0].set_ylim(-0.02, 1.02)
    axes[0].legend(loc="best", frameon=False, fontsize=7.5)

    axes[1].set_title("B. Falsification Gap & Hidden Dissent")
    axes[1].set_xlabel("Dissent cost $c$")
    axes[1].set_ylabel("Gap / Fraction")
    axes[1].set_ylim(-0.02, 1.05)
    axes[1].legend(loc="best", frameon=False, fontsize=7.5)

    axes[2].set_title("C. Nonlinearity Diagnostics")
    axes[2].set_xlabel("Dissent cost $c$")
    axes[2].set_ylabel("Bimodality coefficient ($BC$)")
    axes[2].set_ylim(0.0, 1.32)
    chi_max = float(diag_df["susceptibility"].max()) if not diag_df.empty else 1.0
    ax2_twin.set_ylim(0.0, max(1e-6, chi_max * 1.45))
    h1, l1 = axes[2].get_legend_handles_labels()
    h2, l2 = ax2_twin.get_legend_handles_labels()
    axes[2].legend(h1 + h2, l1 + l2, loc="upper right", ncol=1, frameon=True, framealpha=0.88, edgecolor="none", fontsize=7.0)

    fig.suptitle(
        "Dissent Cost Sweep: Nonlinear S-Curve ($\\gamma=4$) vs. Linear Conformity ($\\gamma=1$)",
        fontsize=12.0,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


def _plot_hysteresis(
    hyst_df: pd.DataFrame,
    diag_df: pd.DataFrame,
    out_path: Path,
) -> Path:
    summary = summarize_across_seeds(
        hyst_df,
        group_cols=["norm_nonlinearity", "init_branch", "dissent_cost"],
        metric_cols=["mean_public_expression"],
    )

    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.4), sharey=True)
    panels = [(4.0, "A. Nonlinear Conformity ($\\gamma = 4.0$)"), (1.0, "B. Linear Conformity ($\\gamma = 1.0$)")]

    for ax, (gamma, title) in zip(axes, panels):
        sub_g = summary[summary["norm_nonlinearity"] == gamma]
        hi = sub_g[sub_g["init_branch"] == "high"].sort_values("dissent_cost")
        lo = sub_g[sub_g["init_branch"] == "low"].sort_values("dissent_cost")
        x = hi["dissent_cost"].to_numpy(dtype=float)

        y_hi = hi["mean_public_expression_mean"].to_numpy(dtype=float)
        y_lo = lo["mean_public_expression_mean"].to_numpy(dtype=float)

        ax.plot(x, y_hi, marker="o", color="#D55E00", linewidth=2.1, label="High initial $e_0 = 0.90$")
        ax.fill_between(
            x,
            hi["mean_public_expression_ci95_low"],
            hi["mean_public_expression_ci95_high"],
            color="#D55E00",
            alpha=0.15,
        )
        ax.plot(x, y_lo, marker="s", color="#0072B2", linewidth=2.1, label="Low initial $e_0 = 0.10$")
        ax.fill_between(
            x,
            lo["mean_public_expression_ci95_low"],
            lo["mean_public_expression_ci95_high"],
            color="#0072B2",
            alpha=0.15,
        )
        ax.fill_between(x, y_lo, y_hi, color="#999999", alpha=0.18, label="Hysteresis gap")

        area_vals = diag_df.loc[diag_df["norm_nonlinearity"] == gamma, "hysteresis_area"]
        area = float(area_vals.iloc[0]) if not area_vals.empty else 0.0
        ax.text(
            0.05,
            0.90,
            f"$\\Delta_{{\\mathrm{{hyst}}}} = {area:.3f}$",
            transform=ax.transAxes,
            fontsize=9.5,
            bbox={"boxstyle": "round,pad=0.3", "facecolor": "white", "alpha": 0.85, "edgecolor": "#cccccc"},
        )
        ax.set_title(title, fontweight="bold")
        ax.set_xlabel("Dissent cost $c$")
        ax.set_ylim(-0.03, 1.03)
        ax.legend(loc="center left", frameon=False)

    axes[0].set_ylabel("Final mean public expression $\\bar{e}_T$")
    fig.suptitle(
        "Path-Dependent Hysteresis Under Private Dissent ($\\bar{b}_0 = 0.32$)",
        fontsize=12.0,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


def _plot_sensitivity_2d(sens_df: pd.DataFrame, out_path: Path) -> Path:
    summary = summarize_across_seeds(
        sens_df,
        group_cols=["dissent_cost", "signal_quality"],
        metric_cols=["mean_public_expression", "hidden_dissent_fraction"],
    )

    piv_pub = summary.pivot(
        index="dissent_cost",
        columns="signal_quality",
        values="mean_public_expression_mean",
    ).sort_index(ascending=False)
    piv_hid = summary.pivot(
        index="dissent_cost",
        columns="signal_quality",
        values="hidden_dissent_fraction_mean",
    ).sort_index(ascending=False)

    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.8))
    specs = [
        (axes[0], piv_pub, "Mean Public Expression $\\bar{e}_T$", "coolwarm"),
        (axes[1], piv_hid, "Hidden Dissent Fraction", "YlOrRd"),
    ]

    for ax, piv, title, cmap in specs:
        data = piv.to_numpy(dtype=float)
        im = ax.imshow(data, cmap=cmap, vmin=0.0, vmax=1.0, aspect="auto")
        ax.set_xticks(np.arange(len(piv.columns)))
        ax.set_xticklabels([f"{v:.2f}" for v in piv.columns])
        ax.set_yticks(np.arange(len(piv.index)))
        ax.set_yticklabels([f"{v:.2f}" for v in piv.index])
        ax.set_xlabel("Signal quality $q$")
        ax.set_ylabel("Dissent cost $c$")
        ax.set_title(title, fontweight="bold")
        ax.grid(False)

        for i in range(data.shape[0]):
            for j in range(data.shape[1]):
                val = data[i, j]
                txt_color = "white" if (cmap == "YlOrRd" and val > 0.55) or (cmap == "coolwarm" and (val < 0.22 or val > 0.80)) else "black"
                ax.text(j, i, f"{val:.2f}", ha="center", va="center", fontsize=7.5, color=txt_color)

        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    fig.suptitle(
        "Joint Sensitivity Grid: Dissent Cost $c$ vs. Signal Quality $q$",
        fontsize=12.0,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


def _plot_network_and_influence(
    net_df: pd.DataFrame,
    infl_df: pd.DataFrame,
    out_path: Path,
) -> Path:
    net_sum = summarize_across_seeds(
        net_df,
        group_cols=["label"],
        metric_cols=["mean_public_expression", "mean_falsification_gap", "hidden_dissent_fraction"],
    )
    order = [
        "erdos_renyi",
        "watts_strogatz",
        "barabasi_albert",
        "homophilic_sbm (h=0.0)",
        "homophilic_sbm (h=0.3)",
        "homophilic_sbm (h=0.6)",
        "homophilic_sbm (h=0.9)",
    ]
    net_sum["label"] = pd.Categorical(net_sum["label"], categories=order, ordered=True)
    net_sum = net_sum.sort_values("label")

    infl_sum = summarize_across_seeds(
        infl_df,
        group_cols=["network_type", "influence_mode"],
        metric_cols=["mean_falsification_gap", "hidden_dissent_fraction"],
    )

    fig, axes = plt.subplots(1, 2, figsize=(13.2, 4.8))

    # Left panel: Topology & Homophily
    x = np.arange(len(net_sum))
    w = 0.36
    gap_y = net_sum["mean_falsification_gap_mean"].to_numpy(dtype=float)
    gap_err = np.vstack(
        [
            gap_y - net_sum["mean_falsification_gap_ci95_low"].to_numpy(dtype=float),
            net_sum["mean_falsification_gap_ci95_high"].to_numpy(dtype=float) - gap_y,
        ]
    )
    hid_y = net_sum["hidden_dissent_fraction_mean"].to_numpy(dtype=float)
    hid_err = np.vstack(
        [
            hid_y - net_sum["hidden_dissent_fraction_ci95_low"].to_numpy(dtype=float),
            net_sum["hidden_dissent_fraction_ci95_high"].to_numpy(dtype=float) - hid_y,
        ]
    )
    axes[0].bar(x - w / 2, gap_y, width=w, yerr=gap_err, capsize=3, color="#009E73", label="Falsification gap $G_T$")
    axes[0].bar(x + w / 2, hid_y, width=w, yerr=hid_err, capsize=3, color="#CC79A7", label="Hidden dissent frac.")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels([str(lbl).replace("_", "\n") for lbl in net_sum["label"]], fontsize=7.8)
    axes[0].set_ylim(0.0, 1.12)
    axes[0].set_ylabel("Final metric (mean & 95% CI)")
    axes[0].set_title("A. Network Topology & SBM Homophily $h$", fontweight="bold")
    axes[0].legend(loc="upper left", frameon=False)

    # Right panel: Unequal influence modes across topologies
    nets = ["watts_strogatz", "barabasi_albert", "homophilic_sbm"]
    modes = [("uniform", "#0072B2"), ("degree", "#E69F00"), ("lognormal", "#D55E00")]
    x2 = np.arange(len(nets))
    w2 = 0.25
    for idx, (mode, color) in enumerate(modes):
        sub = infl_sum[infl_sum["influence_mode"] == mode].set_index("network_type").reindex(nets)
        vals = sub["mean_falsification_gap_mean"].to_numpy(dtype=float)
        errs = np.vstack(
            [
                vals - sub["mean_falsification_gap_ci95_low"].to_numpy(dtype=float),
                sub["mean_falsification_gap_ci95_high"].to_numpy(dtype=float) - vals,
            ]
        )
        axes[1].bar(
            x2 + (idx - 1) * w2,
            vals,
            width=w2,
            yerr=errs,
            capsize=3,
            color=color,
            label=f"{mode} weights",
        )
    axes[1].set_xticks(x2)
    axes[1].set_xticklabels([n.replace("_", "\n") for n in nets])
    axes[1].set_ylim(0.0, 0.85)
    axes[1].set_ylabel("Final falsification gap $G_T$ (95% CI)")
    axes[1].set_title("B. Unequal Influence Weighting Across Topologies", fontweight="bold")
    axes[1].legend(loc="best", frameon=False)

    fig.suptitle(
        "Structural Effects: Network Topology, Homophily, and Influence Inequality",
        fontsize=12.0,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


def _plot_oat_tornado(oat_df: pd.DataFrame, out_path: Path) -> Path:
    base_df = oat_df[oat_df["parameter"] == "baseline"]
    params = [p for p in oat_df["parameter"].unique() if p != "baseline"]
    targets = [
        ("mean_falsification_gap", "Falsification Gap $G_T$"),
        ("mean_public_expression", "Public Expression $\\bar{e}_T$"),
    ]

    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.4), sharey=True)
    for ax, (target_col, title) in zip(axes, targets):
        base_mean = float(base_df[target_col].mean())
        records: list[tuple[str, float, float, float]] = []
        for param in params:
            sub = oat_df[oat_df["parameter"] == param]
            low_rows = sub[sub["perturbation"] == "low"]
            high_rows = sub[sub["perturbation"] == "high"]
            low_val = float(low_rows[target_col].mean()) - base_mean
            high_val = float(high_rows[target_col].mean()) - base_mean
            span = max(abs(low_val), abs(high_val), abs(high_val - low_val))
            records.append((param, low_val, high_val, span))

        records.sort(key=lambda r: r[3])
        y_pos = np.arange(len(records))
        labels = [r[0].replace("_", " ") for r in records]
        lows = [r[1] for r in records]
        highs = [r[2] for r in records]

        ax.barh(y_pos - 0.17, lows, height=0.34, color="#0072B2", label="-20% perturbation")
        ax.barh(y_pos + 0.17, highs, height=0.34, color="#D55E00", label="+20% perturbation")
        ax.axvline(0.0, color="#333333", linewidth=1.0)
        ax.set_yticks(y_pos)
        ax.set_yticklabels(labels)
        ax.set_xlabel(f"Change from baseline ({base_mean:.3f})")
        ax.set_title(title, fontweight="bold")
        ax.legend(loc="best", frameon=False)

    fig.suptitle(
        "One-at-a-Time ($\\pm 20\\%$) Sensitivity Tornado Around Combined Baseline",
        fontsize=12.0,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


def _plot_institutional_shock(ts_df: pd.DataFrame, out_path: Path) -> Path:
    sub_ts = ts_df[
        ts_df["scenario"].isin(["institutional_shock", "institutional_shock_rewire"])
    ]
    summary = summarize_across_seeds(
        sub_ts,
        group_cols=["scenario", "step"],
        metric_cols=["mean_private_belief", "mean_public_expression", "hidden_dissent_fraction"],
    )

    fig, axes = plt.subplots(1, 2, figsize=(11.8, 4.3), sharex=True, sharey=True)
    panels = [
        ("institutional_shock", "A. Institutional Cost Drop ($c_i \\times 0.25$ at $T=30$)"),
        ("institutional_shock_rewire", "B. Observable Network Rewiring (30% edges at $T=30$)"),
    ]
    lines = [
        ("mean_private_belief", "Private belief $\\bar{b}(t)$", "#0072B2", "-"),
        ("mean_public_expression", "Public expression $\\bar{e}(t)$", "#D55E00", "-"),
        ("hidden_dissent_fraction", "Hidden dissent fraction", "#CC79A7", "--"),
    ]

    for ax, (scen, title) in zip(axes, panels):
        sub = summary[summary["scenario"] == scen].sort_values("step")
        x = sub["step"].to_numpy(dtype=float)
        for col, label, color, ls in lines:
            y = sub[f"{col}_mean"].to_numpy(dtype=float)
            lo = sub[f"{col}_ci95_low"].to_numpy(dtype=float)
            hi = sub[f"{col}_ci95_high"].to_numpy(dtype=float)
            ax.plot(x, y, label=label, color=color, linestyle=ls, linewidth=2.0)
            ax.fill_between(x, lo, hi, color=color, alpha=0.15)
        ax.axvline(30, color="#222222", linestyle="-.", linewidth=1.2)
        ax.text(31.5, 0.54, "Shock\n$T=30$", fontsize=8.5, color="#222222")
        ax.set_title(title, fontweight="bold")
        ax.set_xlabel("Step $t$")
        ax.set_ylim(-0.03, 1.03)
        ax.legend(loc="center right", frameon=False)

    axes[0].set_ylabel("Mean state / fraction")
    fig.suptitle(
        "Institutional vs. Structural Shocks Under Pluralistic Ignorance",
        fontsize=12.0,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


def _plot_belief_update_ablation(abl_df: pd.DataFrame, out_path: Path) -> Path:
    sub = abl_df[abl_df["ablation_group"] == "belief_update_mode"]
    summary = summarize_across_seeds(
        sub,
        group_cols=["scenario", "belief_update_mode"],
        metric_cols=["mean_private_belief", "mean_public_expression", "mean_falsification_gap"],
    )

    scenarios = ["info_only", "social_influence", "combined"]
    metrics = [
        ("mean_private_belief", "Final Private Belief $\\bar{b}_T$"),
        ("mean_public_expression", "Final Public Expression $\\bar{e}_T$"),
        ("mean_falsification_gap", "Final Falsification Gap $G_T$"),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(13.0, 4.1), sharey=True)
    x = np.arange(len(scenarios))
    w = 0.34

    for ax, (col, title) in zip(axes, metrics):
        for idx, (mode, label, color) in enumerate(
            [("convex_fj", "Convex FJ", "#0072B2"), ("bayesian_log_odds", "Bayesian Log-Odds", "#E69F00")]
        ):
            s = summary[summary["belief_update_mode"] == mode].set_index("scenario").reindex(scenarios)
            vals = s[f"{col}_mean"].to_numpy(dtype=float)
            errs = np.vstack(
                [
                    vals - s[f"{col}_ci95_low"].to_numpy(dtype=float),
                    s[f"{col}_ci95_high"].to_numpy(dtype=float) - vals,
                ]
            )
            ax.bar(x + (idx - 0.5) * w, vals, width=w, yerr=errs, capsize=3, color=color, label=label)

        ax.set_xticks(x)
        ax.set_xticklabels([sc.replace("_", "\n") for sc in scenarios])
        ax.set_title(title, fontweight="bold")
        ax.set_ylim(0.0, 0.95)
        ax.legend(loc="best", frameon=False)

    axes[0].set_ylabel("Final value (mean & 95% CI)")
    fig.suptitle(
        "Belief Update Baseline Comparison: Convex FJ vs. Bayesian Log-Odds",
        fontsize=12.0,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


def generate_all_figures(results_dir: Path, figures_dir: Path) -> list[Path]:
    """Generate publication-quality PNG figures from experiment CSV outputs."""
    _apply_plot_style()
    res_dir = Path(results_dir)
    fig_dir = Path(figures_dir)
    fig_dir.mkdir(parents=True, exist_ok=True)

    generated: list[Path] = []

    ts_path = res_dir / "scenarios_timeseries.csv"
    if ts_path.exists():
        ts_df = pd.read_csv(ts_path)
        generated.append(_plot_scenarios(ts_df, fig_dir / "fig1_scenarios_trajectories.png"))
        generated.append(_plot_institutional_shock(ts_df, fig_dir / "fig7_institutional_shock.png"))

    cost_path = res_dir / "sweep_dissent_cost.csv"
    diag_path = res_dir / "nonlinearity_diagnostics.csv"
    if cost_path.exists() and diag_path.exists():
        cost_df = pd.read_csv(cost_path)
        diag_df = pd.read_csv(diag_path)
        generated.append(
            _plot_dissent_cost_nonlinearity(
                cost_df,
                diag_df,
                fig_dir / "fig2_dissent_cost_nonlinearity.png",
            )
        )

    hyst_path = res_dir / "hysteresis.csv"
    if hyst_path.exists() and diag_path.exists():
        hyst_df = pd.read_csv(hyst_path)
        diag_df = pd.read_csv(diag_path)
        generated.append(_plot_hysteresis(hyst_df, diag_df, fig_dir / "fig3_hysteresis_loop.png"))

    s2d_path = res_dir / "sensitivity_2d.csv"
    if s2d_path.exists():
        s2d_df = pd.read_csv(s2d_path)
        generated.append(_plot_sensitivity_2d(s2d_df, fig_dir / "fig4_sensitivity_2d_heatmap.png"))

    net_path = res_dir / "sweep_network_homophily.csv"
    infl_path = res_dir / "sweep_influence_mode.csv"
    if net_path.exists() and infl_path.exists():
        net_df = pd.read_csv(net_path)
        infl_df = pd.read_csv(infl_path)
        generated.append(
            _plot_network_and_influence(
                net_df,
                infl_df,
                fig_dir / "fig5_network_homophily_influence.png",
            )
        )

    oat_path = res_dir / "sensitivity_oat.csv"
    if oat_path.exists():
        oat_df = pd.read_csv(oat_path)
        generated.append(_plot_oat_tornado(oat_df, fig_dir / "fig6_oat_sensitivity_tornado.png"))

    abl_path = res_dir / "ablations_summary.csv"
    if abl_path.exists():
        abl_df = pd.read_csv(abl_path)
        generated.append(_plot_belief_update_ablation(abl_df, fig_dir / "fig8_belief_update_ablation.png"))

    return generated
