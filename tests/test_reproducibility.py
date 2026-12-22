"""Fixed-seed reproducibility and Mesa 3.5 batch_run verification."""

from __future__ import annotations

import mesa
import pandas as pd
import pytest

from hidden_dissent.model import HiddenDissentModel


@pytest.mark.parametrize(
    "kwargs",
    [
        {"scenario": "combined", "n_agents": 30},
        {
            "scenario": "combined",
            "n_agents": 30,
            "belief_update_mode": "bayesian_log_odds",
            "belief_noise_std": 0.03,
            "dissent_cost_std": 0.30,
            "influence_mode": "lognormal",
        },
        {
            "scenario": "institutional_shock",
            "n_agents": 30,
            "shock_step": 10,
            "shock_type": "network_rewire",
            "shock_rewire_fraction": 0.40,
            "shock_homophily": 0.80,
        },
    ],
)
def test_fixed_seed_reproducibility_exact(kwargs: dict[str, object]) -> None:
    """Identical rng=42 produces bit-for-bit identical model/agent DataFrames and graphs."""
    m1 = HiddenDissentModel(rng=42, **kwargs)
    m2 = HiddenDissentModel(rng=42, **kwargs)

    for _ in range(20):
        m1.step()
        m2.step()

    pd.testing.assert_frame_equal(
        m1.datacollector.get_model_vars_dataframe(),
        m2.datacollector.get_model_vars_dataframe(),
        check_exact=True,
    )
    pd.testing.assert_frame_equal(
        m1.datacollector.get_agent_vars_dataframe(),
        m2.datacollector.get_agent_vars_dataframe(),
        check_exact=True,
    )
    assert sorted(m1.graph.edges()) == sorted(m2.graph.edges())


def test_different_seeds_produce_distinct_trajectories() -> None:
    """Distinct rng seeds (42 vs 43) diverge under stochastic initialization and diffusion."""
    m42 = HiddenDissentModel(scenario="combined", n_agents=30, belief_noise_std=0.02, rng=42)
    m43 = HiddenDissentModel(scenario="combined", n_agents=30, belief_noise_std=0.02, rng=43)

    for _ in range(15):
        m42.step()
        m43.step()

    df42 = m42.datacollector.get_model_vars_dataframe()
    df43 = m43.datacollector.get_model_vars_dataframe()
    assert not df42.equals(df43)


def test_mesa_batch_run_matches_standalone_runs() -> None:
    """mesa.batch_run with rng=[10, 11] matches independent standalone runs bit-for-bit."""
    seeds = [10, 11]
    max_steps = 8
    records = mesa.batch_run(
        HiddenDissentModel,
        parameters={"scenario": "combined", "n_agents": 15},
        rng=seeds,
        max_steps=max_steps,
        data_collection_period=1,
        number_processes=1,
        display_progress=False,
    )
    batch_df = pd.DataFrame(records)
    assert set(batch_df["rng"].unique()) == set(seeds)
    assert int(batch_df["Step"].max()) == max_steps

    for seed in seeds:
        standalone = HiddenDissentModel(scenario="combined", n_agents=15, rng=seed)
        for _ in range(max_steps):
            standalone.step()

        sub = batch_df[batch_df["rng"] == seed]
        # Compare final step model metrics
        sub_final = sub[sub["Step"] == max_steps].sort_values("node_id")
        standalone_model_df = standalone.datacollector.get_model_vars_dataframe()
        standalone_agent_df = (
            standalone.datacollector.get_agent_vars_dataframe()
            .xs(max_steps, level="Step")
            .sort_values("node_id")
        )

        assert float(sub_final["mean_private_belief"].iloc[0]) == pytest.approx(
            float(standalone_model_df["mean_private_belief"].iloc[-1]), abs=0.0
        )
        assert float(sub_final["mean_public_expression"].iloc[0]) == pytest.approx(
            float(standalone_model_df["mean_public_expression"].iloc[-1]), abs=0.0
        )
        assert sub_final["private_belief"].tolist() == pytest.approx(
            standalone_agent_df["private_belief"].tolist(), abs=0.0
        )
        assert sub_final["public_expression"].tolist() == pytest.approx(
            standalone_agent_df["public_expression"].tolist(), abs=0.0
        )
