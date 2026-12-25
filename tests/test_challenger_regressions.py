"""Permanent regression tests added by Gate 2 Challenger probes."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from hidden_dissent.config import SCENARIO_NAMES, get_scenario_config
from hidden_dissent.experiments import run_mesa_batch, run_single_experiment
from hidden_dissent.model import MODEL_METRIC_NAMES, HiddenDissentModel


@pytest.mark.parametrize("scenario", SCENARIO_NAMES)
def test_to_model_kwargs_roundtrip_matches_from_config(scenario: str) -> None:
    """Unpacking ``cfg.to_model_kwargs()`` into ``HiddenDissentModel`` must preserve ``None`` fields."""
    cfg = get_scenario_config(scenario)
    m_from_cfg = HiddenDissentModel.from_config(cfg, rng=42)
    m_from_kwargs = HiddenDissentModel(**cfg.to_model_kwargs(), rng=42)
    assert m_from_kwargs.config == m_from_cfg.config


def test_explicit_none_overrides_are_not_silently_dropped() -> None:
    """Explicit ``None`` overrides on nullable fields must override base defaults/scenarios."""
    m_expr = HiddenDissentModel(init_expression_mean=None, rng=42)
    assert m_expr.config.init_expression_mean is None

    m_shock = HiddenDissentModel(scenario="institutional_shock", shock_step=None, rng=42)
    assert m_shock.config.shock_step is None

    m_blk1 = HiddenDissentModel(scenario="emergence_polarized", init_belief_block1_mean=None, rng=42)
    assert m_blk1.config.init_belief_block1_mean is None

    m_bridge = HiddenDissentModel(weak_bridge_strength=0.15, rng=42)
    assert m_bridge.config.weak_bridge_strength == 0.15
    m_bridge_none = HiddenDissentModel.from_config(
        replace(m_bridge.config, weak_bridge_strength=None), rng=42
    )
    assert m_bridge_none.config.weak_bridge_strength is None


def test_collect_agent_data_false_preserves_exact_model_metrics() -> None:
    """Disabling agent-table collection must produce bit-for-bit identical model metrics."""
    m_on = HiddenDissentModel(scenario="combined", n_agents=20, collect_agent_data=True, rng=77)
    m_off = HiddenDissentModel(scenario="combined", n_agents=20, collect_agent_data=False, rng=77)

    for _ in range(12):
        m_on.step()
        m_off.step()

    df_on = m_on.datacollector.get_model_vars_dataframe()
    df_off = m_off.datacollector.get_model_vars_dataframe()
    np.testing.assert_allclose(
        df_on.to_numpy(dtype=float),
        df_off.to_numpy(dtype=float),
        rtol=0.0,
        atol=0.0,
    )
    assert not m_off.datacollector.agent_reporters


@pytest.mark.parametrize(
    "scenario",
    ["emergence_polarized", "info_only", "social_influence", "institutional_shock"],
)
def test_run_mesa_batch_matches_run_single_experiment(scenario: str) -> None:
    """``run_mesa_batch`` must match ``run_single_experiment`` bit-for-bit across scenarios."""
    base_cfg = replace(get_scenario_config(scenario), n_agents=15, steps=10)
    if scenario == "institutional_shock":
        base_cfg = replace(base_cfg, shock_step=5)

    seeds = [100]
    batch_df = run_mesa_batch(
        base_cfg,
        param_grid={"dissent_cost": [1.0]},
        seeds=seeds,
        data_collection_period=1,
    )
    single_df = run_single_experiment(replace(base_cfg, dissent_cost=1.0), seed=100)

    sub_steps = (
        batch_df[batch_df["rng"] == 100]
        .drop_duplicates(subset=["Step"])
        .sort_values("Step")
        .reset_index(drop=True)
    )
    assert len(sub_steps) == len(single_df)
    for col in MODEL_METRIC_NAMES:
        np.testing.assert_allclose(
            sub_steps[col].to_numpy(dtype=float),
            single_df[col].to_numpy(dtype=float),
            rtol=0.0,
            atol=0.0,
        )
