"""Network topologies, influence modes, benchmark scenarios, and nonlinear hysteresis checks."""

from __future__ import annotations

import networkx as nx
import numpy as np
import pytest

from hidden_dissent.config import SCENARIO_NAMES
from hidden_dissent.metrics import compute_model_metrics
from hidden_dissent.model import HiddenDissentModel
from hidden_dissent.network import assign_influence_weights, build_network


@pytest.mark.parametrize(
    "network_type",
    ["erdos_renyi", "watts_strogatz", "barabasi_albert", "homophilic_sbm"],
)
def test_all_network_topologies_construct_valid_simple_graphs(network_type: str) -> None:
    """All 4 network topologies produce simple undirected graphs with balanced blocks."""
    rng = np.random.default_rng(42)
    g = build_network(
        network_type=network_type,
        n_agents=40,
        avg_degree=6,
        rewire_prob=0.15,
        homophily=0.5,
        rng=rng,
    )
    assert g.number_of_nodes() == 40
    assert not g.is_directed()
    assert nx.number_of_selfloops(g) == 0
    assert g.number_of_edges() > 0
    blocks = [g.nodes[n]["block"] for n in g.nodes()]
    assert set(blocks) == {0, 1}
    assert blocks.count(0) == 20
    assert blocks.count(1) == 20


def test_homophilic_sbm_homophily_separation() -> None:
    """homophilic_sbm transitions from random inter-block mixing (h=0) to high modularity (h=0.9)."""
    g_mix = build_network("homophilic_sbm", 80, 8, 0.15, 0.0, np.random.default_rng(10))
    g_seg = build_network("homophilic_sbm", 80, 8, 0.15, 0.9, np.random.default_rng(10))

    def intra_fraction(g: nx.Graph) -> float:
        intra = sum(1 for u, v in g.edges() if g.nodes[u]["block"] == g.nodes[v]["block"])
        return intra / max(1, g.number_of_edges())

    frac_mix = intra_fraction(g_mix)
    frac_seg = intra_fraction(g_seg)
    assert 0.35 < frac_mix < 0.65
    assert frac_seg > 0.85

    # Expected average degree remains comparable around target ~8
    avg_deg_mix = 2.0 * g_mix.number_of_edges() / 80.0
    avg_deg_seg = 2.0 * g_seg.number_of_edges() / 80.0
    assert 5.0 <= avg_deg_mix <= 11.0
    assert 5.0 <= avg_deg_seg <= 11.0


@pytest.mark.parametrize("mode", ["uniform", "degree", "lognormal"])
def test_all_influence_modes(mode: str) -> None:
    """All 3 influence modes produce strictly positive weights matching specification."""
    g = build_network("barabasi_albert", 40, 6, 0.15, 0.5, np.random.default_rng(5))
    weights = assign_influence_weights(g, mode=mode, rng=np.random.default_rng(5))
    assert len(weights) == 40
    assert all(w > 0.0 for w in weights.values())
    if mode == "uniform":
        assert all(w == 1.0 for w in weights.values())
    elif mode == "degree":
        for node, w in weights.items():
            assert w == float(max(1.0, g.degree(node)))
    elif mode == "lognormal":
        assert float(np.std(list(weights.values()))) > 0.1


def test_all_five_benchmark_scenarios_qualitative_signatures() -> None:
    """Verify qualitative dynamics of all 5 canonical benchmark scenarios."""
    assert set(SCENARIO_NAMES) == {
        "info_only",
        "social_influence",
        "conformity_dissent",
        "combined",
        "institutional_shock",
    }

    # 1. info_only: zero falsification gap, private beliefs move toward true_state=0.20
    m_info = HiddenDissentModel(scenario="info_only", rng=42)
    b0_info = compute_model_metrics(m_info)["mean_private_belief"]
    for _ in range(40):
        m_info.step()
    met_info = compute_model_metrics(m_info)
    assert met_info["mean_falsification_gap"] == 0.0
    assert met_info["mean_private_belief"] < b0_info - 0.15

    # 2. social_influence: zero falsification gap, zero signals, polarization drops
    m_soc = HiddenDissentModel(scenario="social_influence", rng=42)
    pol0_soc = compute_model_metrics(m_soc)["private_polarization"]
    for _ in range(40):
        m_soc.step()
    met_soc = compute_model_metrics(m_soc)
    assert met_soc["mean_falsification_gap"] == 0.0
    assert met_soc["signal_transfer_count"] == 0.0
    assert met_soc["private_polarization"] < pol0_soc

    # 3. conformity_dissent: persistent hidden dissent & large falsification gap
    m_conf = HiddenDissentModel(scenario="conformity_dissent", rng=42)
    for _ in range(40):
        m_conf.step()
    met_conf = compute_model_metrics(m_conf)
    assert met_conf["mean_falsification_gap"] > 0.20
    assert met_conf["hidden_dissent_fraction"] > 0.30

    # 4. combined: active signal diffusion + observable falsification metrics
    m_comb = HiddenDissentModel(scenario="combined", rng=42)
    total_transfers = 0.0
    for _ in range(40):
        m_comb.step()
        total_transfers += compute_model_metrics(m_comb)["signal_transfer_count"]
    assert total_transfers > 0.0

    # 5. institutional_shock: pluralistic ignorance before step 30, cascade collapse after
    m_shock = HiddenDissentModel(scenario="institutional_shock", rng=42)
    for _ in range(29):
        m_shock.step()
    pre_shock = compute_model_metrics(m_shock)
    assert pre_shock["mean_falsification_gap"] > 0.20
    assert pre_shock["hidden_dissent_fraction"] > 0.30

    for _ in range(31):
        m_shock.step()
    post_shock = compute_model_metrics(m_shock)
    assert post_shock["mean_falsification_gap"] < pre_shock["mean_falsification_gap"] * 0.5
    assert post_shock["mean_public_expression"] < pre_shock["mean_public_expression"] - 0.20


def test_network_rewire_shock_preserves_state_and_is_privacy_invariant() -> None:
    """network_rewire shock modifies edges without changing agent states or reading private_belief."""
    m1 = HiddenDissentModel(
        scenario="conformity_dissent",
        n_agents=30,
        shock_step=5,
        shock_type="network_rewire",
        shock_rewire_fraction=0.40,
        shock_homophily=0.80,
        rng=77,
    )
    m2 = HiddenDissentModel(
        scenario="conformity_dissent",
        n_agents=30,
        shock_step=5,
        shock_type="network_rewire",
        shock_rewire_fraction=0.40,
        shock_homophily=0.80,
        rng=77,
    )

    for _ in range(4):
        m1.step()
        m2.step()

    edges_before = set(tuple(sorted(e)) for e in m1.graph.edges())
    snapshot_before = {
        a.node_id: (
            a.private_belief,
            a.initial_belief,
            a.public_expression,
            a.dissent_cost,
            a.influence_weight,
            a.block,
        )
        for a in m1.agents
    }

    # Adversarially scramble private_belief in m2 before shock-only rewiring check
    for a in m2.agents:
        a.private_belief = 1.0 - a.private_belief

    # Trigger _apply_shock directly on both to isolate rewiring from compute_next_state
    m1._apply_shock()
    m2._apply_shock()

    edges_after_1 = set(tuple(sorted(e)) for e in m1.graph.edges())
    edges_after_2 = set(tuple(sorted(e)) for e in m2.graph.edges())
    assert edges_after_1 != edges_before
    assert edges_after_1 == edges_after_2

    assert len(list(m1.agents)) == 30
    for a in m1.agents:
        assert (
            a.private_belief,
            a.initial_belief,
            a.public_expression,
            a.dissent_cost,
            a.influence_weight,
            a.block,
        ) == snapshot_before[a.node_id]
        # Grid cells updated to match rewired graph
        assert a.cell is m1.grid[a.node_id]


def test_linear_vs_nonlinear_hysteresis_divergence() -> None:
    """gamma=1.0 collapses high/low expression branches; gamma=4.0 sustains hysteresis gap."""
    common = dict(
        n_agents=40,
        signal_rate=0.0,
        info_weight=0.0,
        social_influence=0.0,
        stubbornness=1.0,
        dissent_cost=3.0,
        init_belief_mean=0.32,
        init_belief_std=0.05,
        init_expression_std=0.02,
    )

    def final_mean_expression(gamma: float, init_e: float) -> float:
        m = HiddenDissentModel(
            norm_nonlinearity=gamma,
            init_expression_mean=init_e,
            rng=12,
            **common,
        )
        for _ in range(30):
            m.step()
        return compute_model_metrics(m)["mean_public_expression"]

    lin_high = final_mean_expression(1.0, 0.90)
    lin_low = final_mean_expression(1.0, 0.10)
    assert abs(lin_high - lin_low) < 0.05

    nonlin_high = final_mean_expression(4.0, 0.90)
    nonlin_low = final_mean_expression(4.0, 0.10)
    assert (nonlin_high - nonlin_low) > 0.30
