"""Controlled simulation experiments, factorial designs, ablations, and batch runners."""

from __future__ import annotations

from collections.abc import Sequence
from contextlib import nullcontext
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
import os
from pathlib import Path
import time
from typing import Any

import mesa
import numpy as np
import pandas as pd

from hidden_dissent.agent import compute_directed_potentials
from hidden_dissent.config import SimulationConfig, get_scenario_config
from hidden_dissent.metrics import (
    cascade_jump_stats,
    compute_hidden_dissent_at_threshold,
    network_segregation_assortativity,
)
from hidden_dissent.model import MODEL_METRIC_NAMES, HiddenDissentModel

HETEROGENEOUS_PRESET: dict[str, Any] = {
    "influence_mode": "heterogeneous",
    "age_effect_mode": "positive",
    "beta_age_ep": 0.5,
    "beta_experience_ep": 1.5,
    "beta_trust_ep": 1.5,
    "beta_relationship_ep": 0.5,
    "beta_centrality_ep": 0.5,
    "beta_age_norm": 0.5,
    "beta_experience_norm": 0.5,
    "beta_trust_norm": 0.5,
    "beta_relationship_norm": 1.5,
    "beta_centrality_norm": 1.0,
    "credibility_experience_weight": 0.5,
    "info_trust_weight": 0.5,
}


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


def _gini(values: np.ndarray) -> float:
    arr = np.asarray(values, dtype=float)
    if arr.size == 0:
        return 0.0
    total = float(np.sum(arr))
    if total <= 0.0:
        return 0.0
    sorted_arr = np.sort(arr)
    n = arr.size
    index = np.arange(1, n + 1, dtype=float)
    return float((2.0 * np.sum(index * sorted_arr)) / (n * total) - (n + 1.0) / n)


def _compute_outgoing_influence_shares(
    model: HiddenDissentModel,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute per-node total outgoing epistemic and normative influence shares."""
    n = model.config.n_agents
    ep_out = np.zeros(n, dtype=float)
    norm_out = np.zeros(n, dtype=float)
    rel_graph = model.relationship_graph
    age_mode = model._active_age_effect_mode

    for i in range(n):
        receiver = model._node_to_agent[i]
        nbr_ids = sorted(int(nb) for nb in model.graph.neighbors(i))
        if not nbr_ids:
            continue
        v_eps = []
        v_norms = []
        for j in nbr_ids:
            v_ep, v_norm = compute_directed_potentials(
                receiver,
                model._node_to_agent[j],
                rel_graph,
                model.config,
                age_effect_mode=age_mode,
            )
            v_eps.append(v_ep)
            v_norms.append(v_norm)
        sum_ep = float(sum(v_eps))
        sum_norm = float(sum(v_norms))
        for j, v_ep, v_norm in zip(nbr_ids, v_eps, v_norms):
            if sum_ep > 0.0:
                ep_out[j] += v_ep / sum_ep
            if sum_norm > 0.0:
                norm_out[j] += v_norm / sum_norm
    return ep_out, norm_out


def _safe_spearman(x: np.ndarray, y: np.ndarray) -> float:
    if x.size < 3 or np.std(x) <= 1e-12 or np.std(y) <= 1e-12:
        return 0.0
    rx = pd.Series(x).rank().to_numpy(dtype=float)
    ry = pd.Series(y).rank().to_numpy(dtype=float)
    corr = np.corrcoef(rx, ry)[0, 1]
    return 0.0 if np.isnan(corr) else float(corr)


def _execute_task(
    task: tuple[SimulationConfig, int, dict[str, Any], bool, str | None],
) -> tuple[dict[str, Any], pd.DataFrame | None]:
    """Top-level picklable worker executing one simulation and extracting summaries."""
    config, seed, metadata, keep_timeseries, extra_mode = task
    run_cfg = replace(config, collect_agent_data=False)
    model = HiddenDissentModel.from_config(run_cfg, rng=int(seed))
    for _ in range(run_cfg.steps):
        model.step()

    traj = model.datacollector.get_model_vars_dataframe().copy()
    traj.insert(0, "step", np.arange(len(traj), dtype=int))
    traj.insert(0, "seed", int(seed))

    final_row = dict(metadata)
    final_row["seed"] = int(seed)
    final_row["steps"] = int(run_cfg.steps)
    final_row["n_agents"] = int(run_cfg.n_agents)

    last = traj.iloc[-1]
    for metric in MODEL_METRIC_NAMES:
        final_row[metric] = float(last[metric])

    jump_stats = cascade_jump_stats(
        traj["mean_public_expression"].to_numpy(dtype=float)
    )
    final_row["max_cascade_velocity"] = float(jump_stats["max_cascade_velocity"])
    final_row["total_net_change"] = float(jump_stats["total_net_change"])
    final_row["peak_step"] = float(jump_stats["peak_step"])
    final_row["network_assortativity"] = float(
        network_segregation_assortativity(model.graph)
    )

    if extra_mode == "influence_stats":
        ep_out, norm_out = _compute_outgoing_influence_shares(model)
        final_row["influence_gini_ep"] = _gini(ep_out)
        final_row["influence_gini_norm"] = _gini(norm_out)
        k_top = max(1, round(0.10 * len(ep_out)))
        final_row["top10_share_ep"] = float(
            np.sum(np.sort(ep_out)[-k_top:]) / max(1e-12, float(np.sum(ep_out)))
        )
        final_row["top10_share_norm"] = float(
            np.sum(np.sort(norm_out)[-k_top:]) / max(1e-12, float(np.sum(norm_out)))
        )
        exp_series = traj["signal_exposure_fraction"].to_numpy(dtype=float)
        hit = np.flatnonzero(exp_series >= 0.50)
        final_row["first_50pct_exposure_step"] = (
            float(hit[0]) if hit.size > 0 else float(run_cfg.steps + 1)
        )
        final_row["mean_exposure_all_steps"] = float(np.mean(exp_series))

    elif extra_mode == "age_exp_groups":
        ep_out, norm_out = _compute_outgoing_influence_shares(model)
        ages = np.array(
            [model._node_to_agent[i].age_percentile for i in range(run_cfg.n_agents)]
        )
        exps = np.array(
            [
                model._node_to_agent[i].topic_experience_score
                for i in range(run_cfg.n_agents)
            ]
        )
        inexp_older = (ages >= 0.65) & (exps <= 0.35)
        exp_younger = (ages <= 0.35) & (exps >= 0.65)

        io_ep = float(np.mean(ep_out[inexp_older])) if np.any(inexp_older) else np.nan
        ey_ep = float(np.mean(ep_out[exp_younger])) if np.any(exp_younger) else np.nan
        io_norm = (
            float(np.mean(norm_out[inexp_older])) if np.any(inexp_older) else np.nan
        )
        ey_norm = (
            float(np.mean(norm_out[exp_younger])) if np.any(exp_younger) else np.nan
        )
        final_row["inexp_older_count"] = int(np.sum(inexp_older))
        final_row["exp_younger_count"] = int(np.sum(exp_younger))
        final_row["inexp_older_ep_infl"] = io_ep
        final_row["exp_younger_ep_infl"] = ey_ep
        final_row["inexp_older_norm_infl"] = io_norm
        final_row["exp_younger_norm_infl"] = ey_norm
        final_row["older_inexp_dominates_ep"] = (
            float(io_ep > ey_ep)
            if not (np.isnan(io_ep) or np.isnan(ey_ep))
            else np.nan
        )
        final_row["older_inexp_dominates_norm"] = (
            float(io_norm > ey_norm)
            if not (np.isnan(io_norm) or np.isnan(ey_norm))
            else np.nan
        )
        final_row["corr_age_percentile_ep_infl"] = _safe_spearman(ages, ep_out)
        final_row["corr_topic_experience_ep_infl"] = _safe_spearman(exps, ep_out)
        final_row["corr_age_percentile_norm_infl"] = _safe_spearman(ages, norm_out)
        final_row["corr_topic_experience_norm_infl"] = _safe_spearman(exps, norm_out)

    elif extra_mode == "block_stats":
        agents = [model._node_to_agent[i] for i in range(run_cfg.n_agents)]
        b0 = [a for a in agents if a.block == 0]
        b1 = [a for a in agents if a.block == 1]
        final_row["block0_mean_belief"] = (
            float(np.mean([a.private_belief for a in b0])) if b0 else np.nan
        )
        final_row["block1_mean_belief"] = (
            float(np.mean([a.private_belief for a in b1])) if b1 else np.nan
        )
        final_row["block1_belief_shift"] = (
            float(np.mean([abs(a.private_belief - a.initial_belief) for a in b1]))
            if b1
            else np.nan
        )
        final_row["block1_exposure_fraction"] = (
            float(np.mean([1.0 if a.received_signals else 0.0 for a in b1]))
            if b1
            else np.nan
        )

    elif extra_mode == "threshold_sensitivity":
        agents = [model._node_to_agent[i] for i in range(run_cfg.n_agents)]
        beliefs = np.array([a.private_belief for a in agents], dtype=float)
        expressions = np.array([a.public_expression for a in agents], dtype=float)
        final_row["hidden_dissent_tau_035"] = compute_hidden_dissent_at_threshold(
            beliefs, expressions, 0.35
        )
        final_row["hidden_dissent_tau_050"] = compute_hidden_dissent_at_threshold(
            beliefs, expressions, 0.50
        )
        final_row["hidden_dissent_tau_065"] = compute_hidden_dissent_at_threshold(
            beliefs, expressions, 0.65
        )

    if keep_timeseries:
        for k, v in metadata.items():
            traj[k] = v
        return final_row, traj
    return final_row, None


def _run_tasks(
    tasks: list[tuple[SimulationConfig, int, dict[str, Any], bool, str | None]],
    max_workers: int | None = None,
    executor: ProcessPoolExecutor | None = None,
) -> tuple[list[dict[str, Any]], list[pd.DataFrame]]:
    """Run simulation tasks sequentially or via a shared/temporary ``ProcessPoolExecutor``."""
    if not tasks:
        return [], []
    if executor is not None:
        chunk = max(1, min(16, len(tasks) // 16))
        results = list(executor.map(_execute_task, tasks, chunksize=chunk))
    else:
        if max_workers is None:
            max_workers = min(16, os.cpu_count() or 1)
        workers = max(1, int(max_workers))

        if workers == 1 or len(tasks) < 4:
            results = [_execute_task(t) for t in tasks]
        else:
            chunk = max(1, min(16, len(tasks) // workers))
            try:
                with ProcessPoolExecutor(max_workers=workers) as pool:
                    results = list(pool.map(_execute_task, tasks, chunksize=chunk))
            except RuntimeError:
                results = [_execute_task(t) for t in tasks]

    finals = [r[0] for r in results]
    trajs = [r[1] for r in results if r[1] is not None]
    return finals, trajs


def _build_tasks(
    specs: list[tuple[SimulationConfig, dict[str, Any], bool, str | None]],
    seeds: Sequence[int],
) -> list[tuple[SimulationConfig, int, dict[str, Any], bool, str | None]]:
    tasks = []
    for cfg, meta, keep_ts, extra_mode in specs:
        for seed in seeds:
            tasks.append((cfg, int(seed), meta, keep_ts, extra_mode))
    return tasks


def _heterogeneous_cfg(base: SimulationConfig) -> SimulationConfig:
    return replace(base, **HETEROGENEOUS_PRESET)


# ---------------------------------------------------------------------------
# Family A (Emergence / Exp 5)
# ---------------------------------------------------------------------------
def run_family_a_emergence(
    seeds: Sequence[int],
    max_workers: int | None = None,
    executor: ProcessPoolExecutor | None = None,
    *,
    quick: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Run Family A Emergence suite with strictly aligned initial states e_i(0)=b_i(0)."""
    dist_bases = {
        "symmetric": get_scenario_config("emergence_symmetric"),
        "skewed": get_scenario_config("emergence_skewed"),
        "polarized": get_scenario_config("emergence_polarized"),
    }
    costs = (0.0, 2.5) if quick else (0.0, 2.5, 4.0)
    specs: list[tuple[SimulationConfig, dict[str, Any], bool, str | None]] = []

    for dist_name, base_cfg in dist_bases.items():
        assert base_cfg.init_expression_mean is None
        for infl_regime in ("equal", "heterogeneous"):
            cfg_infl = (
                base_cfg
                if infl_regime == "equal"
                else _heterogeneous_cfg(base_cfg)
            )
            for cost in costs:
                cfg = replace(cfg_infl, dissent_cost=float(cost), signal_rate=0.20)
                keep_ts = cost == 2.5
                specs.append(
                    (
                        cfg,
                        {
                            "belief_distribution": dist_name,
                            "influence_regime": infl_regime,
                            "dissent_cost": float(cost),
                            "counter_evidence": "localized",
                            "signal_rate": 0.20,
                            "init_expression_mean": "aligned",
                        },
                        keep_ts,
                        None,
                    )
                )
            # Counter-evidence = none control at c=2.5 (and c=4.0 for full equal)
            none_costs = (2.5,) if (quick or infl_regime == "heterogeneous") else (2.5, 4.0)
            for cost in none_costs:
                cfg = replace(cfg_infl, dissent_cost=float(cost), signal_rate=0.0)
                keep_ts = cost == 2.5 and infl_regime == "equal"
                specs.append(
                    (
                        cfg,
                        {
                            "belief_distribution": dist_name,
                            "influence_regime": infl_regime,
                            "dissent_cost": float(cost),
                            "counter_evidence": "none",
                            "signal_rate": 0.0,
                            "init_expression_mean": "aligned",
                        },
                        keep_ts,
                        None,
                    )
                )

    finals, trajs = _run_tasks(_build_tasks(specs, seeds), max_workers=max_workers, executor=executor)
    return pd.DataFrame(finals), pd.concat(trajs, ignore_index=True)


# ---------------------------------------------------------------------------
# Family B (Persistence)
# ---------------------------------------------------------------------------
def run_family_b_persistence(
    seeds: Sequence[int],
    max_workers: int | None = None,
    executor: ProcessPoolExecutor | None = None,
    *,
    quick: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Run Family B Persistence suite across scenarios, influence regimes, and topologies."""
    scenarios = ("info_only", "social_influence", "conformity_dissent", "combined")
    specs: list[tuple[SimulationConfig, dict[str, Any], bool, str | None]] = []

    for scen in scenarios:
        base_cfg = get_scenario_config(scen)
        topologies = (
            (("watts_strogatz", 0.50),)
            if (scen in ("info_only", "social_influence") or (quick and scen == "conformity_dissent"))
            else (
                ("watts_strogatz", 0.50),
                ("barabasi_albert", 0.50),
                ("homophilic_sbm", 0.70),
            )
        )
        for infl_regime in ("equal", "heterogeneous"):
            cfg_infl = (
                base_cfg
                if infl_regime == "equal"
                else _heterogeneous_cfg(base_cfg)
            )
            for net_type, hom in topologies:
                cfg = replace(cfg_infl, network_type=net_type, homophily=float(hom))
                keep_ts = net_type == "watts_strogatz"
                meta = {
                    "scenario": scen,
                    "influence_regime": infl_regime,
                    "network_type": net_type,
                    "homophily": float(hom),
                }
                specs.append((cfg, meta, keep_ts, None))

    finals, trajs = _run_tasks(_build_tasks(specs, seeds), max_workers=max_workers, executor=executor)
    return pd.DataFrame(finals), pd.concat(trajs, ignore_index=True)


# ---------------------------------------------------------------------------
# Family C (Transitions / Exp 6)
# ---------------------------------------------------------------------------
def run_family_c_transitions(
    seeds: Sequence[int],
    max_workers: int | None = None,
    executor: ProcessPoolExecutor | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Run Family C mid-run transition shocks at shock_step=30."""
    specs: list[tuple[SimulationConfig, dict[str, Any], bool, str | None]] = []

    base_inst = get_scenario_config("institutional_shock")
    core_shocks = [
        ("no_shock", replace(base_inst, shock_step=None)),
        ("dissent_cost", base_inst),
        ("network_rewire", get_scenario_config("transition_network_rewire")),
        ("info_access", get_scenario_config("transition_info_access")),
        ("credibility_shift", get_scenario_config("transition_credibility_shift")),
    ]
    for shock_label, base_cfg in core_shocks:
        for infl_regime in ("equal", "heterogeneous"):
            cfg = (
                base_cfg
                if infl_regime == "equal"
                else _heterogeneous_cfg(base_cfg)
            )
            meta = {
                "transition_condition": shock_label,
                "influence_regime": infl_regime,
                "shock_step": cfg.shock_step if cfg.shock_step is not None else -1,
                "shock_type": cfg.shock_type if cfg.shock_step is not None else "none",
            }
            specs.append((cfg, meta, True, None))

    # Community bridge in segregated SBM + its no-shock SBM control
    bridge_cfg = get_scenario_config("transition_community_bridge")
    for shock_label, cfg in (
        ("community_bridge_control", replace(bridge_cfg, shock_step=None)),
        ("community_bridge", bridge_cfg),
    ):
        meta = {
            "transition_condition": shock_label,
            "influence_regime": "equal",
            "shock_step": cfg.shock_step if cfg.shock_step is not None else -1,
            "shock_type": cfg.shock_type if cfg.shock_step is not None else "none",
        }
        specs.append((cfg, meta, True, None))

    # Influence redistribution shock on heterogeneous influence
    redist_cfg = replace(
        _heterogeneous_cfg(base_inst),
        signal_rate=0.20,
        shock_step=30,
        shock_type="influence_redistribution",
    )
    specs.append(
        (
            redist_cfg,
            {
                "transition_condition": "influence_redistribution",
                "influence_regime": "heterogeneous",
                "shock_step": 30,
                "shock_type": "influence_redistribution",
            },
            True,
            None,
        )
    )

    finals, trajs = _run_tasks(_build_tasks(specs, seeds), max_workers=max_workers, executor=executor)
    return pd.DataFrame(finals), pd.concat(trajs, ignore_index=True)


# ---------------------------------------------------------------------------
# Experiment 1: Equal vs. Heterogeneous Influence
# ---------------------------------------------------------------------------
def run_exp1_equal_vs_heterogeneous(
    seeds: Sequence[int],
    max_workers: int | None = None,
    executor: ProcessPoolExecutor | None = None,
    *,
    quick: bool = False,
) -> pd.DataFrame:
    """Compare uniform, epistemic-only, normative-only, and full heterogeneous influence."""
    contexts = {
        "emergence_skewed": get_scenario_config("emergence_skewed"),
        "persistence_combined": get_scenario_config("combined"),
    }
    regimes = {
        "uniform": {},
        "epistemic_only": {
            "influence_mode": "heterogeneous",
            "age_effect_mode": "positive",
            "beta_age_ep": 0.5,
            "beta_experience_ep": 1.5,
            "beta_trust_ep": 1.5,
            "beta_relationship_ep": 0.5,
            "beta_centrality_ep": 0.5,
            "credibility_experience_weight": 0.5,
            "info_trust_weight": 0.5,
        },
        "normative_only": {
            "influence_mode": "heterogeneous",
            "age_effect_mode": "positive",
            "beta_age_norm": 0.5,
            "beta_experience_norm": 0.5,
            "beta_trust_norm": 0.5,
            "beta_relationship_norm": 1.5,
            "beta_centrality_norm": 1.0,
        },
        "heterogeneous": HETEROGENEOUS_PRESET,
    }
    specs: list[tuple[SimulationConfig, dict[str, Any], bool, str | None]] = []

    for ctx_name, base_cfg in contexts.items():
        for reg_name, reg_kwargs in regimes.items():
            seed_modes = (
                ("random", "fixed")
                if (not quick and reg_name in ("uniform", "heterogeneous"))
                or (quick and ctx_name == "persistence_combined" and reg_name in ("uniform", "heterogeneous"))
                else ("random",)
            )
            for seed_mode in seed_modes:
                cfg = replace(base_cfg, signal_seed_mode=seed_mode, **reg_kwargs)
                meta = {
                    "context": ctx_name,
                    "influence_regime": reg_name,
                    "signal_seed_mode": seed_mode,
                }
                specs.append((cfg, meta, False, "influence_stats"))

    finals, _ = _run_tasks(_build_tasks(specs, seeds), max_workers=max_workers, executor=executor)
    return pd.DataFrame(finals)


# ---------------------------------------------------------------------------
# Experiment 2: Age vs. Expertise
# ---------------------------------------------------------------------------
def run_exp2_age_vs_expertise(
    seeds: Sequence[int],
    max_workers: int | None = None,
    executor: ProcessPoolExecutor | None = None,
    *,
    quick: bool = False,
) -> pd.DataFrame:
    """Test age authority vs. topic-specific experience across age curves and correlations."""
    base = get_scenario_config("combined")
    specs: list[tuple[SimulationConfig, dict[str, Any], bool, str | None]] = []

    rhos_zero = (-0.7, 0.7) if quick else (-0.7, 0.0, 0.7)
    for beta_a, beta_x in ((0.0, 0.0), (0.0, 2.0)):
        for rho_ax in rhos_zero:
            cfg = replace(
                base,
                influence_mode="heterogeneous",
                age_effect_mode="zero",
                age_experience_corr=float(rho_ax),
                beta_age_ep=0.0,
                beta_age_norm=0.0,
                beta_experience_ep=float(beta_x),
                beta_experience_norm=float(beta_x),
                credibility_experience_weight=0.5 if beta_x > 0.0 else 0.0,
            )
            specs.append(
                (
                    cfg,
                    {
                        "beta_age_percentile": 0.0,
                        "beta_topic_experience": float(beta_x),
                        "age_effect_mode": "zero",
                        "age_experience_corr": float(rho_ax),
                    },
                    False,
                    "age_exp_groups",
                )
            )

    for beta_a, beta_x in ((2.0, 0.0), (2.0, 2.0)):
        for age_mode in ("zero", "positive", "negative", "inverted_u"):
            rhos = (
                (-0.7, 0.0, 0.7)
                if (age_mode == "positive" and not quick)
                else ((-0.7, 0.7) if age_mode == "positive" else (0.0,))
            )
            for rho_ax in rhos:
                cfg = replace(
                    base,
                    influence_mode="heterogeneous",
                    age_effect_mode=age_mode,
                    age_experience_corr=float(rho_ax),
                    beta_age_ep=float(beta_a),
                    beta_age_norm=float(beta_a),
                    beta_experience_ep=float(beta_x),
                    beta_experience_norm=float(beta_x),
                    credibility_experience_weight=0.5 if beta_x > 0.0 else 0.0,
                )
                specs.append(
                    (
                        cfg,
                        {
                            "beta_age_percentile": float(beta_a),
                            "beta_topic_experience": float(beta_x),
                            "age_effect_mode": age_mode,
                            "age_experience_corr": float(rho_ax),
                        },
                        False,
                        "age_exp_groups",
                    )
                )

    finals, _ = _run_tasks(_build_tasks(specs, seeds), max_workers=max_workers, executor=executor)
    return pd.DataFrame(finals)


# ---------------------------------------------------------------------------
# Experiment 3: Trust, Relationship Strength, Centrality & Weak Ties
# ---------------------------------------------------------------------------
def run_exp3_trust_relationship_weakties(
    seeds: Sequence[int],
    max_workers: int | None = None,
    executor: ProcessPoolExecutor | None = None,
) -> pd.DataFrame:
    """Isolate single influence mechanisms and test weak-tie bridging in segregated SBM."""
    specs: list[tuple[SimulationConfig, dict[str, Any], bool, str | None]] = []

    # Part 3A: Single-mechanism isolation
    contexts = {
        "emergence_skewed": get_scenario_config("emergence_skewed"),
        "persistence_combined": get_scenario_config("combined"),
    }
    mechanisms = {
        "uniform": {},
        "beta_T_only": {
            "influence_mode": "heterogeneous",
            "beta_trust_ep": 2.0,
            "beta_trust_norm": 2.0,
            "info_trust_weight": 0.5,
        },
        "beta_R_only": {
            "influence_mode": "heterogeneous",
            "beta_relationship_ep": 2.0,
            "beta_relationship_norm": 2.0,
        },
        "beta_C_only": {
            "influence_mode": "heterogeneous",
            "beta_centrality_ep": 2.0,
            "beta_centrality_norm": 2.0,
        },
        "beta_X_only": {
            "influence_mode": "heterogeneous",
            "beta_experience_ep": 2.0,
            "beta_experience_norm": 2.0,
            "credibility_experience_weight": 0.5,
        },
        "all_combined": HETEROGENEOUS_PRESET,
    }
    for ctx_name, base_cfg in contexts.items():
        for mech_name, mech_kwargs in mechanisms.items():
            cfg = replace(base_cfg, **mech_kwargs)
            meta = {
                "experiment_part": "isolation",
                "context": ctx_name,
                "mechanism": mech_name,
                "weak_bridge_strength": np.nan,
                "tx_relationship_weight": 0.0,
                "beta_relationship_ep": float(cfg.beta_relationship_ep),
            }
            specs.append((cfg, meta, False, "block_stats"))

    # Part 3B: Weak-Tie Bridging in segregated SBM (h=0.85, fixed seed in block 0)
    bridge_base = SimulationConfig(
        network_type="homophilic_sbm",
        homophily=0.85,
        influence_mode="heterogeneous",
        init_belief_mean=0.20,
        init_belief_block1_mean=0.80,
        init_belief_std=0.08,
        init_expression_mean=None,
        true_state=0.15,
        signal_seed_mode="fixed",
        signal_rate=1.0,
        signal_ttl=4,
        p_tx=0.70,
        social_influence=0.35,
        info_weight=0.60,
        confidence_bound=0.50,
        dissent_cost=1.5,
    )
    for weak_strength in (0.15, 0.85):
        for theta_r in (-0.6, 0.0, 0.6):
            for beta_r_ep in (0.0, 2.0):
                cfg = replace(
                    bridge_base,
                    weak_bridge_strength=float(weak_strength),
                    tx_relationship_weight=float(theta_r),
                    beta_relationship_ep=float(beta_r_ep),
                )
                meta = {
                    "experiment_part": "weak_ties",
                    "context": "segregated_sbm_h085",
                    "mechanism": f"bridge={weak_strength:.2f}_theta={theta_r:+.1f}_betaR={beta_r_ep:.0f}",
                    "weak_bridge_strength": float(weak_strength),
                    "tx_relationship_weight": float(theta_r),
                    "beta_relationship_ep": float(beta_r_ep),
                }
                specs.append((cfg, meta, False, "block_stats"))

    finals, _ = _run_tasks(_build_tasks(specs, seeds), max_workers=max_workers, executor=executor)
    return pd.DataFrame(finals)


# ---------------------------------------------------------------------------
# Experiment 4: Information vs. Social Influence
# ---------------------------------------------------------------------------
def run_exp4_info_vs_social(
    seeds: Sequence[int],
    max_workers: int | None = None,
    executor: ProcessPoolExecutor | None = None,
) -> pd.DataFrame:
    """Cross info_accuracy, info_trust_weight, trust_mean, and social_influence."""
    base = SimulationConfig(
        init_belief_mean=0.75,
        init_belief_std=0.10,
        init_expression_mean=None,
        true_state=0.15,
        signal_rate=0.25,
        info_weight=0.60,
        stubbornness=0.20,
        confidence_bound=0.50,
        dissent_cost=1.5,
    )
    specs: list[tuple[SimulationConfig, dict[str, Any], bool, str | None]] = []

    for acc in (0.15, 0.90):
        for omega_t in (0.0, 1.0):
            for mu_t in (0.15, 0.85):
                for lam_soc in (0.0, 0.6):
                    cfg = replace(
                        base,
                        info_accuracy=float(acc),
                        info_trust_weight=float(omega_t),
                        trust_mean=float(mu_t),
                        social_influence=float(lam_soc),
                    )
                    meta = {
                        "info_accuracy": float(acc),
                        "info_trust_weight": float(omega_t),
                        "trust_mean": float(mu_t),
                        "social_influence": float(lam_soc),
                    }
                    specs.append((cfg, meta, False, None))

    finals, _ = _run_tasks(_build_tasks(specs, seeds), max_workers=max_workers, executor=executor)
    return pd.DataFrame(finals)


# ---------------------------------------------------------------------------
# Experiment 7: 2^4 Factorial Interactions
# ---------------------------------------------------------------------------
def run_exp7_factorial_interactions(
    seeds: Sequence[int],
    max_workers: int | None = None,
    executor: ProcessPoolExecutor | None = None,
    *,
    quick: bool = False,
) -> pd.DataFrame:
    """Run 2^4 factorial over (beta_T, beta_X, beta_A, beta_R) across network configurations."""
    comb_base = get_scenario_config("combined")
    contexts = (
        {"persistence_combined_ws": comb_base}
        if quick
        else {
            "persistence_combined_ws": comb_base,
            "persistence_combined_ba": replace(comb_base, network_type="barabasi_albert"),
            "persistence_combined_sbm": replace(
                comb_base, network_type="homophilic_sbm", homophily=0.70
            ),
            "emergence_polarized_sbm": get_scenario_config("emergence_polarized"),
        }
    )
    specs: list[tuple[SimulationConfig, dict[str, Any], bool, str | None]] = []

    for ctx_name, base_cfg in contexts.items():
        for b_t in (0.0, 1.5):
            for b_x in (0.0, 1.5):
                for b_a in (0.0, 1.5):
                    for b_r in (0.0, 1.5):
                        cfg = replace(
                            base_cfg,
                            influence_mode="heterogeneous",
                            age_effect_mode="positive",
                            age_experience_corr=0.0,
                            beta_trust_ep=float(b_t),
                            beta_trust_norm=float(b_t),
                            beta_experience_ep=float(b_x),
                            beta_experience_norm=float(b_x),
                            beta_age_ep=float(b_a),
                            beta_age_norm=float(b_a),
                            beta_relationship_ep=float(b_r),
                            beta_relationship_norm=float(b_r),
                            credibility_experience_weight=0.5 if b_x > 0 else 0.0,
                            info_trust_weight=0.5 if b_t > 0 else 0.0,
                        )
                        meta = {
                            "context": ctx_name,
                            "beta_T": float(b_t),
                            "beta_X": float(b_x),
                            "beta_A": float(b_a),
                            "beta_R": float(b_r),
                        }
                        specs.append((cfg, meta, False, None))

    finals, _ = _run_tasks(_build_tasks(specs, seeds), max_workers=max_workers, executor=executor)
    return pd.DataFrame(finals)


# ---------------------------------------------------------------------------
# Experiment 8: Nonlinearity, Hysteresis, Robustness & Threshold Sensitivity
# ---------------------------------------------------------------------------
def run_exp8_gamma_nonlinearity(
    seeds: Sequence[int],
    max_workers: int | None = None,
    executor: ProcessPoolExecutor | None = None,
    *,
    quick: bool = False,
) -> pd.DataFrame:
    """Sweep matched midpoint slope gamma in {1..8} across dissent_cost for Hill vs. slope-matched logistic."""
    base = get_scenario_config("combined")
    cost_grid = (0.0, 1.5, 2.5, 4.0) if not quick else (0.0, 2.0, 4.0)
    gammas = (
        (1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 8.0)
        if not quick
        else (1.0, 2.0, 4.0, 8.0)
    )

    specs: list[tuple[SimulationConfig, dict[str, Any], bool, str | None]] = []
    for mode in ("hill", "logistic"):
        for gamma in gammas:
            for cost in cost_grid:
                cfg = replace(
                    base,
                    norm_salience_mode=mode,
                    norm_nonlinearity=float(gamma),
                    dissent_cost=float(cost),
                )
                meta = {
                    "norm_salience_mode": mode,
                    "norm_nonlinearity": float(gamma),
                    "dissent_cost": float(cost),
                }
                specs.append((cfg, meta, False, None))

    finals, _ = _run_tasks(_build_tasks(specs, seeds), max_workers=max_workers, executor=executor)
    return pd.DataFrame(finals)


def run_exp8_hysteresis(
    seeds: Sequence[int],
    max_workers: int | None = None,
    executor: ProcessPoolExecutor | None = None,
    *,
    quick: bool = False,
) -> pd.DataFrame:
    """Test hysteresis branches (e0=0.90 vs 0.10) across slope-matched gamma for Hill vs. logistic."""
    base = get_scenario_config("conformity_dissent")
    cost_grid = (0.0, 1.0, 2.0, 3.0, 4.0) if not quick else (0.0, 2.0, 4.0)
    gammas = (
        (1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 8.0)
        if not quick
        else (1.0, 2.0, 4.0, 8.0)
    )

    specs: list[tuple[SimulationConfig, dict[str, Any], bool, str | None]] = []
    for mode in ("hill", "logistic"):
        for gamma in gammas:
            for cost in cost_grid:
                for branch, e0_mean in (("high", 0.90), ("low", 0.10)):
                    cfg = replace(
                        base,
                        norm_salience_mode=mode,
                        norm_nonlinearity=float(gamma),
                        dissent_cost=float(cost),
                        init_belief_mean=0.32,
                        init_expression_mean=float(e0_mean),
                    )
                    meta = {
                        "norm_salience_mode": mode,
                        "norm_nonlinearity": float(gamma),
                        "dissent_cost": float(cost),
                        "init_branch": branch,
                        "init_expression_mean": float(e0_mean),
                    }
                    specs.append((cfg, meta, False, None))

    finals, _ = _run_tasks(_build_tasks(specs, seeds), max_workers=max_workers, executor=executor)
    return pd.DataFrame(finals)


def run_exp8_robustness_grid(
    seeds: Sequence[int],
    max_workers: int | None = None,
    executor: ProcessPoolExecutor | None = None,
    *,
    quick: bool = False,
) -> pd.DataFrame:
    """Test robustness across topologies, population sizes N, and functional-form ablations."""
    specs: list[tuple[SimulationConfig, dict[str, Any], bool, str | None]] = []

    # 1. Topology x N x Influence mode on combined persistence
    base_comb = get_scenario_config("combined")
    for net_type in (
        "erdos_renyi",
        "watts_strogatz",
        "barabasi_albert",
        "homophilic_sbm",
    ):
        hom = 0.70 if net_type == "homophilic_sbm" else 0.50
        if quick:
            n_grid = (40, 80) if net_type in ("watts_strogatz", "homophilic_sbm") else (80,)
        else:
            n_grid = (40, 80, 160)
        for n_agents in n_grid:
            for infl_regime in ("uniform", "heterogeneous"):
                cfg = replace(
                    base_comb,
                    network_type=net_type,
                    homophily=float(hom),
                    n_agents=int(n_agents),
                    **(HETEROGENEOUS_PRESET if infl_regime == "heterogeneous" else {}),
                )
                meta = {
                    "robustness_axis": "topology_size",
                    "context": "persistence_combined",
                    "network_type": net_type,
                    "n_agents": int(n_agents),
                    "influence_regime": infl_regime,
                    "influence_aggregation": cfg.influence_aggregation,
                    "belief_update_mode": cfg.belief_update_mode,
                    "norm_salience_mode": cfg.norm_salience_mode,
                }
                specs.append((cfg, meta, False, None))

    # 2. Functional-form ablations across combined and emergence_skewed
    contexts = {
        "persistence_combined": get_scenario_config("combined"),
        "emergence_skewed": get_scenario_config("emergence_skewed"),
    }
    for ctx_name, base_cfg in contexts.items():
        # exponential vs additive influence
        for agg in ("exponential", "additive"):
            cfg = replace(
                _heterogeneous_cfg(base_cfg),
                influence_aggregation=agg,
            )
            specs.append(
                (
                    cfg,
                    {
                        "robustness_axis": "influence_aggregation",
                        "context": ctx_name,
                        "network_type": cfg.network_type,
                        "n_agents": cfg.n_agents,
                        "influence_regime": "heterogeneous",
                        "influence_aggregation": agg,
                        "belief_update_mode": cfg.belief_update_mode,
                        "norm_salience_mode": cfg.norm_salience_mode,
                    },
                    False,
                    None,
                )
            )

        # convex_fj vs weighted_logit_pooling
        for b_mode in ("convex_fj", "weighted_logit_pooling"):
            cfg = replace(base_cfg, belief_update_mode=b_mode)
            specs.append(
                (
                    cfg,
                    {
                        "robustness_axis": "belief_update_mode",
                        "context": ctx_name,
                        "network_type": cfg.network_type,
                        "n_agents": cfg.n_agents,
                        "influence_regime": "uniform",
                        "influence_aggregation": cfg.influence_aggregation,
                        "belief_update_mode": b_mode,
                        "norm_salience_mode": cfg.norm_salience_mode,
                    },
                    False,
                    None,
                )
            )

        # hill vs slope-matched logistic salience (including collective transition shock)
        for s_mode in ("hill", "logistic"):
            cfg = replace(base_cfg, norm_salience_mode=s_mode)
            specs.append(
                (
                    cfg,
                    {
                        "robustness_axis": "norm_salience_mode",
                        "context": ctx_name,
                        "network_type": cfg.network_type,
                        "n_agents": cfg.n_agents,
                        "influence_regime": "uniform",
                        "influence_aggregation": cfg.influence_aggregation,
                        "belief_update_mode": cfg.belief_update_mode,
                        "norm_salience_mode": s_mode,
                    },
                    False,
                    None,
                )
            )

    # Collective transition (institutional_shock) under Hill vs. slope-matched Logistic
    shock_base = get_scenario_config("institutional_shock")
    for s_mode in ("hill", "logistic"):
        cfg = replace(shock_base, norm_salience_mode=s_mode)
        specs.append(
            (
                cfg,
                {
                    "robustness_axis": "norm_salience_mode",
                    "context": "transition_institutional_shock",
                    "network_type": cfg.network_type,
                    "n_agents": cfg.n_agents,
                    "influence_regime": "uniform",
                    "influence_aggregation": cfg.influence_aggregation,
                    "belief_update_mode": cfg.belief_update_mode,
                    "norm_salience_mode": s_mode,
                },
                False,
                None,
            )
        )

    finals, _ = _run_tasks(_build_tasks(specs, seeds), max_workers=max_workers, executor=executor)
    return pd.DataFrame(finals)


def run_exp8_threshold_sensitivity(
    seeds: Sequence[int],
    max_workers: int | None = None,
    executor: ProcessPoolExecutor | None = None,
) -> pd.DataFrame:
    """Evaluate hidden dissent threshold sensitivity at tau in {0.35, 0.50, 0.65}."""
    conditions = [
        ("emergence_symmetric", get_scenario_config("emergence_symmetric")),
        ("emergence_skewed", get_scenario_config("emergence_skewed")),
        ("emergence_polarized", get_scenario_config("emergence_polarized")),
        ("conformity_dissent", get_scenario_config("conformity_dissent")),
        ("combined_uniform", get_scenario_config("combined")),
        ("combined_heterogeneous", _heterogeneous_cfg(get_scenario_config("combined"))),
        ("institutional_shock", get_scenario_config("institutional_shock")),
        ("transition_info_access", get_scenario_config("transition_info_access")),
    ]
    specs = [
        (cfg, {"condition": name}, False, "threshold_sensitivity")
        for name, cfg in conditions
    ]
    finals, _ = _run_tasks(_build_tasks(specs, seeds), max_workers=max_workers, executor=executor)
    return pd.DataFrame(finals)


# ---------------------------------------------------------------------------
# Experiment 9: Decoupled 2^4 Sensitivity Over Epistemic Weights vs. Signal Gating
# ---------------------------------------------------------------------------
def run_exp9_decoupled_trust_experience(
    seeds: Sequence[int],
    max_workers: int | None = None,
    executor: ProcessPoolExecutor | None = None,
) -> pd.DataFrame:
    """Independently cross dyadic softmax weights and signal-acceptance/credibility weights.

    Unlike Experiment 7 (which coupled ``beta_T`` with ``info_trust_weight`` and
    ``beta_X`` with ``credibility_experience_weight``), this 2^4 factorial design
    varies all four parameters orthogonally on the ``combined`` persistence baseline:
    ``beta_trust_ep`` in {0.0, 1.5}, ``beta_experience_ep`` in {0.0, 1.5},
    ``info_trust_weight`` in {0.0, 0.5}, and ``credibility_experience_weight`` in {0.0, 0.5}.
    """
    base_cfg = get_scenario_config("combined")
    specs: list[tuple[SimulationConfig, dict[str, Any], bool, str | None]] = []

    for b_t in (0.0, 1.5):
        for b_x in (0.0, 1.5):
            for w_t in (0.0, 0.5):
                for w_x in (0.0, 0.5):
                    cfg = replace(
                        base_cfg,
                        influence_mode="heterogeneous",
                        age_effect_mode="zero",
                        age_experience_corr=0.0,
                        beta_age_ep=0.0,
                        beta_age_norm=0.0,
                        beta_experience_ep=float(b_x),
                        beta_experience_norm=0.0,
                        beta_trust_ep=float(b_t),
                        beta_trust_norm=0.0,
                        beta_relationship_ep=0.0,
                        beta_relationship_norm=0.0,
                        beta_centrality_ep=0.0,
                        beta_centrality_norm=0.0,
                        info_trust_weight=float(w_t),
                        credibility_experience_weight=float(w_x),
                    )
                    meta = {
                        "context": "persistence_combined_ws",
                        "beta_trust_ep": float(b_t),
                        "beta_experience_ep": float(b_x),
                        "info_trust_weight": float(w_t),
                        "credibility_experience_weight": float(w_x),
                    }
                    specs.append((cfg, meta, False, "influence_stats"))

    finals, _ = _run_tasks(_build_tasks(specs, seeds), max_workers=max_workers, executor=executor)
    return pd.DataFrame(finals)


# ---------------------------------------------------------------------------
# Master Suites
# ---------------------------------------------------------------------------
def _run_suite(
    output_dir: Path,
    *,
    quick: bool,
    max_workers: int | None = None,
) -> dict[str, pd.DataFrame]:
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    n_core = 5 if quick else 100
    n_high_power = 5 if quick else 200
    seeds_core = list(range(100, 100 + n_core))
    seeds_high_power = list(range(100, 100 + n_high_power))

    workers = max(1, int(max_workers if max_workers is not None else min(16, os.cpu_count() or 1)))
    ctx_mgr = (
        ProcessPoolExecutor(max_workers=workers)
        if workers > 1
        else nullcontext(None)
    )
    with ctx_mgr as pool:
        def _timed(label: str, fn, *args, **kwargs):
            t0 = time.perf_counter()
            res = fn(*args, **kwargs)
            print(f"  [{label}] {time.perf_counter() - t0:.1f}s", flush=True)
            return res

        em_df, em_ts_df = _timed("Family A", run_family_a_emergence, seeds_core, executor=pool, quick=quick)
        pers_df, pers_ts_df = _timed("Family B", run_family_b_persistence, seeds_core, executor=pool, quick=quick)
        trans_df, trans_ts_df = _timed("Family C", run_family_c_transitions, seeds_core, executor=pool)
        exp1_df = _timed("Exp 1 (200 seeds)", run_exp1_equal_vs_heterogeneous, seeds_high_power, executor=pool, quick=quick)
        exp2_df = _timed("Exp 2", run_exp2_age_vs_expertise, seeds_core, executor=pool, quick=quick)
        exp3_df = _timed("Exp 3", run_exp3_trust_relationship_weakties, seeds_core, executor=pool)
        exp4_df = _timed("Exp 4", run_exp4_info_vs_social, seeds_core, executor=pool)
        exp7_df = _timed("Exp 7", run_exp7_factorial_interactions, seeds_core, executor=pool, quick=quick)
        exp8_gamma_df = _timed("Exp 8 gamma", run_exp8_gamma_nonlinearity, seeds_core, executor=pool, quick=quick)
        exp8_hyst_df = _timed("Exp 8 hyst", run_exp8_hysteresis, seeds_core, executor=pool, quick=quick)
        exp8_rob_df = _timed("Exp 8 rob", run_exp8_robustness_grid, seeds_core, executor=pool, quick=quick)
        exp8_thresh_df = _timed("Exp 8 thresh", run_exp8_threshold_sensitivity, seeds_core, executor=pool)

    outputs: dict[str, pd.DataFrame] = {
        "exp5_emergence": em_df,
        "exp5_emergence_timeseries": em_ts_df,
        "scenarios_persistence": pers_df,
        "scenarios_timeseries": pers_ts_df,
        "exp6_transitions_summary": trans_df,
        "exp6_transitions_timeseries": trans_ts_df,
        "exp1_equal_vs_heterogeneous": exp1_df,
        "exp2_age_vs_expertise": exp2_df,
        "exp3_trust_relationship_weakties": exp3_df,
        "exp4_info_vs_social": exp4_df,
        "exp7_factorial_interactions": exp7_df,
        "exp8_gamma_nonlinearity": exp8_gamma_df,
        "exp8_hysteresis": exp8_hyst_df,
        "exp8_robustness_grid": exp8_rob_df,
        "exp8_threshold_sensitivity": exp8_thresh_df,
    }

    for name, df in outputs.items():
        df.to_csv(output_path / f"{name}.csv", index=False)

    return outputs


def run_quick_suite(
    output_dir: Path,
    max_workers: int | None = None,
) -> dict[str, pd.DataFrame]:
    """Run the fast 5-seed verification suite."""
    return _run_suite(output_dir, quick=True, max_workers=max_workers)


def run_full_suite(
    output_dir: Path,
    max_workers: int | None = None,
) -> dict[str, pd.DataFrame]:
    """Run the full controlled experimental programme (100/200 matched seeds)."""
    return _run_suite(output_dir, quick=False, max_workers=max_workers)


def run_all_experiments(
    output_dir: Path,
    quick: bool = False,
    max_workers: int | None = None,
) -> dict[str, pd.DataFrame]:
    """Run either the quick or full experimental suite."""
    return _run_suite(output_dir, quick=quick, max_workers=max_workers)
