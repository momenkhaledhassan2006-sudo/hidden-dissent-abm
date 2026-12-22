"""Controlled simulation experiments, parameter sweeps, ablations, and batch runners."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any

import mesa
import numpy as np
import pandas as pd

from hidden_dissent.config import SCENARIO_NAMES, SimulationConfig, get_scenario_config
from hidden_dissent.metrics import (
    bimodality_coefficient,
    cascade_jump_stats,
    hysteresis_area,
)
from hidden_dissent.model import MODEL_METRIC_NAMES, HiddenDissentModel


def run_single_experiment(config: SimulationConfig, seed: int) -> pd.DataFrame:
    """Run one simulation from step 0 through ``config.steps`` with a fixed seed."""
    model = HiddenDissentModel.from_config(config, rng=int(seed))
    for _ in range(config.steps):
        model.step()

    df = model.datacollector.get_model_vars_dataframe().copy()
    df.insert(0, "step", np.arange(len(df), dtype=int))
    df.insert(0, "seed", int(seed))
    return df.reset_index(drop=True)


def run_mesa_batch(
    base_config: SimulationConfig,
    param_grid: dict[str, Sequence[Any]],
    seeds: Sequence[int],
    data_collection_period: int = -1,
) -> pd.DataFrame:
    """Execute a parameter grid via ``mesa.batch_run`` using explicit ``rng`` seeds."""
    parameters: dict[str, Any] = dict(base_config.to_model_kwargs())
    for key, values in param_grid.items():
        parameters[key] = list(values)

    results = mesa.batch_run(
        HiddenDissentModel,
        parameters=parameters,
        number_processes=1,
        data_collection_period=data_collection_period,
        max_steps=base_config.steps,
        display_progress=False,
        rng=[int(s) for s in seeds],
    )
    return pd.DataFrame(results)


def _run_condition_seeds(
    config: SimulationConfig,
    seeds: Sequence[int],
    metadata: dict[str, Any],
) -> tuple[list[dict[str, Any]], list[pd.DataFrame]]:
    """Run ``config`` across ``seeds`` and return final-step records plus trajectories."""
    final_rows: list[dict[str, Any]] = []
    trajectories: list[pd.DataFrame] = []

    for seed in seeds:
        traj = run_single_experiment(config, seed=int(seed))
        for k, v in metadata.items():
            traj[k] = v
        trajectories.append(traj)

        final_row = dict(metadata)
        final_row["seed"] = int(seed)
        final_row["steps"] = int(config.steps)
        final_row["n_agents"] = int(config.n_agents)

        last = traj.iloc[-1]
        for metric in MODEL_METRIC_NAMES:
            final_row[metric] = float(last[metric])

        jump_stats = cascade_jump_stats(traj["mean_public_expression"].to_numpy(dtype=float))
        final_row["max_cascade_velocity"] = float(jump_stats["max_cascade_velocity"])
        final_row["total_net_change"] = float(jump_stats["total_net_change"])
        final_row["peak_step"] = float(jump_stats["peak_step"])
        final_rows.append(final_row)

    return final_rows, trajectories


def _run_scenarios_suite(
    seeds: Sequence[int],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Run all five canonical scenarios plus the network-rewiring shock variant."""
    scenario_configs: list[tuple[str, SimulationConfig]] = [
        (name, get_scenario_config(name)) for name in SCENARIO_NAMES
    ]
    rewire_cfg = replace(
        get_scenario_config("institutional_shock"),
        shock_type="network_rewire",
        shock_rewire_fraction=0.30,
        shock_homophily=0.80,
    )
    scenario_configs.append(("institutional_shock_rewire", rewire_cfg))

    all_final: list[dict[str, Any]] = []
    all_traj: list[pd.DataFrame] = []

    for scenario_name, cfg in scenario_configs:
        finals, trajs = _run_condition_seeds(
            cfg,
            seeds=seeds,
            metadata={
                "scenario": scenario_name,
                "shock_step": cfg.shock_step if cfg.shock_step is not None else -1,
                "shock_type": cfg.shock_type,
            },
        )
        all_final.extend(finals)
        all_traj.extend(trajs)

    return pd.concat(all_traj, ignore_index=True), pd.DataFrame(all_final)


def _run_dissent_cost_sweep(
    seeds: Sequence[int],
) -> pd.DataFrame:
    """Sweep dissent cost ``c`` in [0, 4] for both nonlinear (gamma=4) and linear (gamma=1)."""
    base = get_scenario_config("combined")
    cost_grid = [0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0]
    rows: list[dict[str, Any]] = []

    for gamma in (4.0, 1.0):
        for cost in cost_grid:
            cfg = replace(base, dissent_cost=float(cost), norm_nonlinearity=float(gamma))
            finals, _ = _run_condition_seeds(
                cfg,
                seeds=seeds,
                metadata={
                    "dissent_cost": float(cost),
                    "norm_nonlinearity": float(gamma),
                },
            )
            rows.extend(finals)

    return pd.DataFrame(rows)


def _run_signal_quality_sweep(seeds: Sequence[int]) -> pd.DataFrame:
    """Sweep signal quality ``q`` under the ``combined`` baseline."""
    base = get_scenario_config("combined")
    q_grid = [0.10, 0.25, 0.40, 0.55, 0.70, 0.85, 0.95]
    rows: list[dict[str, Any]] = []

    for q in q_grid:
        cfg = replace(base, signal_quality=float(q))
        finals, _ = _run_condition_seeds(
            cfg,
            seeds=seeds,
            metadata={"signal_quality": float(q)},
        )
        rows.extend(finals)

    return pd.DataFrame(rows)


def _run_social_influence_sweep(seeds: Sequence[int]) -> pd.DataFrame:
    """Sweep social influence ``lambda_soc`` across bounded-confidence thresholds."""
    base = get_scenario_config("combined")
    lambda_grid = [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]
    eps_grid = [0.20, 0.40, 1.00]
    rows: list[dict[str, Any]] = []

    for eps in eps_grid:
        for lam in lambda_grid:
            cfg = replace(
                base,
                social_influence=float(lam),
                confidence_bound=float(eps),
            )
            finals, _ = _run_condition_seeds(
                cfg,
                seeds=seeds,
                metadata={
                    "social_influence": float(lam),
                    "confidence_bound": float(eps),
                },
            )
            rows.extend(finals)

    return pd.DataFrame(rows)


def _run_network_and_influence_sweeps(
    seeds: Sequence[int],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Sweep network topologies/homophily and unequal influence-weight modes."""
    base = get_scenario_config("combined")

    topo_rows: list[dict[str, Any]] = []
    for net_type in ("erdos_renyi", "watts_strogatz", "barabasi_albert"):
        cfg = replace(base, network_type=net_type)
        finals, _ = _run_condition_seeds(
            cfg,
            seeds=seeds,
            metadata={
                "network_type": net_type,
                "homophily": float(base.homophily),
                "label": net_type,
            },
        )
        topo_rows.extend(finals)

    for h in (0.0, 0.3, 0.6, 0.9):
        cfg = replace(base, network_type="homophilic_sbm", homophily=float(h))
        finals, _ = _run_condition_seeds(
            cfg,
            seeds=seeds,
            metadata={
                "network_type": "homophilic_sbm",
                "homophily": float(h),
                "label": f"homophilic_sbm (h={h:.1f})",
            },
        )
        topo_rows.extend(finals)

    infl_rows: list[dict[str, Any]] = []
    for net_type in ("watts_strogatz", "barabasi_albert", "homophilic_sbm"):
        for infl_mode in ("uniform", "degree", "lognormal"):
            cfg = replace(
                base,
                network_type=net_type,
                influence_mode=infl_mode,
                homophily=0.7 if net_type == "homophilic_sbm" else base.homophily,
            )
            finals, _ = _run_condition_seeds(
                cfg,
                seeds=seeds,
                metadata={
                    "network_type": net_type,
                    "influence_mode": infl_mode,
                },
            )
            infl_rows.extend(finals)

    return pd.DataFrame(topo_rows), pd.DataFrame(infl_rows)


def _run_sensitivity_2d(seeds: Sequence[int]) -> pd.DataFrame:
    """Run a 7x7 grid over ``dissent_cost`` x ``signal_quality``."""
    base = get_scenario_config("combined")
    cost_vals = np.round(np.linspace(0.0, 4.0, 7), 4)
    qual_vals = np.round(np.linspace(0.10, 0.95, 7), 4)
    rows: list[dict[str, Any]] = []

    for cost in cost_vals:
        for qual in qual_vals:
            cfg = replace(
                base,
                dissent_cost=float(cost),
                signal_quality=float(qual),
            )
            finals, _ = _run_condition_seeds(
                cfg,
                seeds=seeds,
                metadata={
                    "dissent_cost": float(cost),
                    "signal_quality": float(qual),
                },
            )
            rows.extend(finals)

    return pd.DataFrame(rows)


def _run_sensitivity_oat(seeds: Sequence[int]) -> pd.DataFrame:
    """Run +/-20% one-at-a-time perturbations around the ``combined`` baseline."""
    base = get_scenario_config("combined")
    oat_specs: list[tuple[str, float, float]] = [
        ("dissent_cost", 0.0, 10.0),
        ("signal_quality", 0.0, 1.0),
        ("social_influence", 0.0, 10.0),
        ("stubbornness", 0.0, 1.0),
        ("confidence_bound", 0.05, 1.0),
        ("norm_nonlinearity", 1.0, 10.0),
        ("signal_rate", 0.0, 1.0),
    ]

    rows: list[dict[str, Any]] = []
    base_finals, _ = _run_condition_seeds(
        base,
        seeds=seeds,
        metadata={
            "parameter": "baseline",
            "perturbation": "baseline",
            "param_value": np.nan,
            "baseline_value": np.nan,
        },
    )
    rows.extend(base_finals)

    for param_name, low_bound, high_bound in oat_specs:
        base_val = float(getattr(base, param_name))
        low_val = float(np.clip(base_val * 0.80, low_bound, high_bound))
        high_val = float(np.clip(base_val * 1.20, low_bound, high_bound))

        for label, val in (("low", low_val), ("high", high_val)):
            cfg = replace(base, **{param_name: val})
            finals, _ = _run_condition_seeds(
                cfg,
                seeds=seeds,
                metadata={
                    "parameter": param_name,
                    "perturbation": label,
                    "param_value": val,
                    "baseline_value": base_val,
                },
            )
            rows.extend(finals)

    return pd.DataFrame(rows)


def _run_ablations_suite(seeds: Sequence[int]) -> pd.DataFrame:
    """Compare belief update modes and linear vs. nonlinear norm enforcement."""
    rows: list[dict[str, Any]] = []

    for scenario_name in ("info_only", "social_influence", "combined"):
        base = get_scenario_config(scenario_name)
        for mode in ("convex_fj", "bayesian_log_odds"):
            cfg = replace(base, belief_update_mode=mode)
            finals, _ = _run_condition_seeds(
                cfg,
                seeds=seeds,
                metadata={
                    "ablation_group": "belief_update_mode",
                    "scenario": scenario_name,
                    "belief_update_mode": mode,
                    "norm_nonlinearity": float(cfg.norm_nonlinearity),
                },
            )
            rows.extend(finals)

    for scenario_name in ("conformity_dissent", "combined", "institutional_shock"):
        base = get_scenario_config(scenario_name)
        for gamma in (1.0, 4.0):
            cfg = replace(base, norm_nonlinearity=float(gamma))
            finals, _ = _run_condition_seeds(
                cfg,
                seeds=seeds,
                metadata={
                    "ablation_group": "norm_nonlinearity",
                    "scenario": scenario_name,
                    "belief_update_mode": cfg.belief_update_mode,
                    "norm_nonlinearity": float(gamma),
                },
            )
            rows.extend(finals)

    return pd.DataFrame(rows)


def _run_hysteresis_suite(
    seeds: Sequence[int],
) -> tuple[pd.DataFrame, dict[float, float]]:
    """Compare independent high-e0=0.90 vs low-e0=0.10 branches across dissent cost."""
    base = get_scenario_config("conformity_dissent")
    cost_grid = [0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0]
    rows: list[dict[str, Any]] = []
    areas: dict[float, float] = {}

    for gamma in (4.0, 1.0):
        high_means: list[float] = []
        low_means: list[float] = []
        for cost in cost_grid:
            branch_means: dict[str, list[float]] = {"high": [], "low": []}
            for branch, e0_mean in (("high", 0.90), ("low", 0.10)):
                cfg = replace(
                    base,
                    dissent_cost=float(cost),
                    norm_nonlinearity=float(gamma),
                    init_belief_mean=0.32,
                    init_expression_mean=float(e0_mean),
                )
                finals, _ = _run_condition_seeds(
                    cfg,
                    seeds=seeds,
                    metadata={
                        "norm_nonlinearity": float(gamma),
                        "dissent_cost": float(cost),
                        "init_branch": branch,
                        "init_expression_mean": float(e0_mean),
                    },
                )
                rows.extend(finals)
                branch_means[branch] = [
                    float(r["mean_public_expression"]) for r in finals
                ]

            high_means.append(float(np.mean(branch_means["high"])))
            low_means.append(float(np.mean(branch_means["low"])))

        areas[float(gamma)] = hysteresis_area(cost_grid, high_means, low_means)

    return pd.DataFrame(rows), areas


def _compute_nonlinearity_diagnostics(
    sweep_cost_df: pd.DataFrame,
    hysteresis_areas: dict[float, float],
) -> pd.DataFrame:
    """Compute bimodality, susceptibility, cascade velocity, and hysteresis diagnostics."""
    diag_rows: list[dict[str, Any]] = []
    grouped = sweep_cost_df.groupby(["norm_nonlinearity", "dissent_cost"], sort=True)

    for (gamma, cost), grp in grouped:
        final_e = grp["mean_public_expression"].to_numpy(dtype=float)
        n_agents = int(grp["n_agents"].iloc[0])
        bc = bimodality_coefficient(final_e)
        chi = float(n_agents) * float(np.var(final_e, ddof=0))
        mean_vel = float(grp["max_cascade_velocity"].mean())
        mean_gap = float(grp["mean_falsification_gap"].mean())
        mean_hidden = float(grp["hidden_dissent_fraction"].mean())

        diag_rows.append(
            {
                "norm_nonlinearity": float(gamma),
                "dissent_cost": float(cost),
                "n_seeds": int(len(grp)),
                "mean_public_expression": float(np.mean(final_e)),
                "std_public_expression": float(np.std(final_e, ddof=0)),
                "mean_falsification_gap": mean_gap,
                "hidden_dissent_fraction": mean_hidden,
                "bimodality_coefficient": float(bc),
                "susceptibility": float(chi),
                "mean_max_cascade_velocity": mean_vel,
                "hysteresis_area": float(hysteresis_areas.get(float(gamma), 0.0)),
            }
        )

    return pd.DataFrame(diag_rows)


def run_all_experiments(
    output_dir: Path,
    quick: bool = False,
) -> dict[str, pd.DataFrame]:
    """Run all benchmark scenarios, sweeps, ablations, and hysteresis diagnostics."""
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    n_seeds = 5 if quick else 20
    seeds = list(range(100, 100 + n_seeds))

    scenarios_ts_df, scenarios_summary_df = _run_scenarios_suite(seeds)
    sweep_cost_df = _run_dissent_cost_sweep(seeds)
    sweep_quality_df = _run_signal_quality_sweep(seeds)
    sweep_social_df = _run_social_influence_sweep(seeds)
    sweep_net_df, sweep_infl_df = _run_network_and_influence_sweeps(seeds)
    sens_2d_df = _run_sensitivity_2d(seeds)
    sens_oat_df = _run_sensitivity_oat(seeds)
    ablations_df = _run_ablations_suite(seeds)
    hysteresis_df, hyst_areas = _run_hysteresis_suite(seeds)
    nonlin_df = _compute_nonlinearity_diagnostics(sweep_cost_df, hyst_areas)

    outputs: dict[str, pd.DataFrame] = {
        "scenarios_timeseries": scenarios_ts_df,
        "scenarios_summary": scenarios_summary_df,
        "sweep_dissent_cost": sweep_cost_df,
        "sweep_signal_quality": sweep_quality_df,
        "sweep_social_influence": sweep_social_df,
        "sweep_network_homophily": sweep_net_df,
        "sweep_influence_mode": sweep_infl_df,
        "sensitivity_2d": sens_2d_df,
        "sensitivity_oat": sens_oat_df,
        "ablations_summary": ablations_df,
        "hysteresis": hysteresis_df,
        "nonlinearity_diagnostics": nonlin_df,
    }

    for name, df in outputs.items():
        df.to_csv(output_path / f"{name}.csv", index=False)

    return outputs
