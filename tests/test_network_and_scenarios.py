"""Network topologies, attributes, influence modes, scenarios, shocks, and hysteresis checks."""

from __future__ import annotations

import networkx as nx
import numpy as np
import pytest

from hidden_dissent.agent import compute_age_effect, compute_directed_potentials
from hidden_dissent.config import SCENARIO_NAMES, SimulationConfig
from hidden_dissent.metrics import compute_model_metrics
from hidden_dissent.model import HiddenDissentModel
from hidden_dissent.network import (
    assign_influence_weights,
    build_network,
    build_relationship_graph,
    generate_agent_attributes,
    network_segregation_assortativity,
)
from tests.conftest import build_custom_graph_model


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
    assert network_segregation_assortativity(g_seg) > 0.70

    # Expected average degree remains comparable around target ~8
    avg_deg_mix = 2.0 * g_mix.number_of_edges() / 80.0
    avg_deg_seg = 2.0 * g_seg.number_of_edges() / 80.0
    assert 5.0 <= avg_deg_mix <= 11.0
    assert 5.0 <= avg_deg_seg <= 11.0


@pytest.mark.parametrize("mode", ["uniform", "degree", "lognormal", "heterogeneous"])
def test_all_influence_modes(mode: str) -> None:
    """All 4 influence modes produce strictly positive baseline weights matching specification."""
    g = build_network("barabasi_albert", 40, 6, 0.15, 0.5, np.random.default_rng(5))
    weights = assign_influence_weights(g, mode=mode, rng=np.random.default_rng(5))
    assert len(weights) == 40
    assert all(w > 0.0 for w in weights.values())
    if mode in ("uniform", "heterogeneous"):
        assert all(w == 1.0 for w in weights.values())
    elif mode == "degree":
        for node, w in weights.items():
            assert w == float(max(1.0, g.degree(node)))
    elif mode == "lognormal":
        assert float(np.std(list(weights.values()))) > 0.1


def test_age_effect_modes_and_gaussian_copula_correlation() -> None:
    """Verify all 4 age_effect_mode transforms and Gaussian copula correlation control."""
    assert compute_age_effect(0.8, "zero") == 0.0
    assert compute_age_effect(0.8, "positive") == pytest.approx(0.8, abs=1e-12)
    assert compute_age_effect(0.8, "negative") == pytest.approx(-0.8, abs=1e-12)
    assert compute_age_effect(0.5, "inverted_u") == pytest.approx(1.0, abs=1e-12)
    assert compute_age_effect(0.1, "inverted_u") == pytest.approx(0.36, abs=1e-12)
    assert compute_age_effect(0.5, "inverted_u") > compute_age_effect(0.9, "inverted_u")

    # Verify Gaussian copula empirical correlation across {-0.8, 0.0, +0.8}
    corrs: dict[float, float] = {}
    for target_rho in (-0.8, 0.0, 0.8):
        ages, exps, _ = generate_agent_attributes(
            500,
            heterogeneous_attributes=True,
            age_experience_corr=target_rho,
            susceptibility_std=0.0,
            rng=np.random.default_rng(42),
        )
        a_arr = np.array([ages[i] for i in range(500)])
        x_arr = np.array([exps[i] for i in range(500)])
        assert np.all((a_arr > 0.0) & (a_arr < 1.0))
        assert np.all((x_arr > 0.0) & (x_arr < 1.0))
        corrs[target_rho] = float(np.corrcoef(a_arr, x_arr)[0, 1])

    assert corrs[-0.8] < -0.65
    assert abs(corrs[0.0]) < 0.15
    assert corrs[0.8] > 0.65


def test_relationship_graph_asymmetry_and_weak_bridge_override() -> None:
    """Directed trust is asymmetric across (u, v) vs (v, u) and weak_bridge_strength sets cross-block R."""
    g = build_network("homophilic_sbm", 40, 6, 0.15, 0.6, np.random.default_rng(12))
    blocks = {int(n): int(g.nodes[n]["block"]) for n in g.nodes()}
    rel = build_relationship_graph(
        g,
        blocks,
        heterogeneous_attributes=True,
        trust_mean=0.5,
        trust_std=0.25,
        relationship_std=0.20,
        weak_bridge_strength=0.12,
        rng=np.random.default_rng(12),
    )

    asymmetric_count = 0
    cross_block_checked = 0
    for u, v in g.edges():
        assert rel.has_edge(u, v) and rel.has_edge(v, u)
        assert rel[u][v]["relationship_strength"] == rel[v][u]["relationship_strength"]
        if rel[u][v]["trust"] != rel[v][u]["trust"]:
            asymmetric_count += 1
        if blocks[u] != blocks[v]:
            cross_block_checked += 1
            assert rel[u][v]["relationship_strength"] == pytest.approx(0.12, abs=1e-12)

    assert asymmetric_count > 0
    assert cross_block_checked > 0


def test_emergence_initial_alignment_vs_persistence_initialization() -> None:
    """Emergence scenarios strictly satisfy e_i(0) == b_i(0); persistence sets e_i(0) != b_i(0)."""
    for name in ("emergence_symmetric", "emergence_skewed", "emergence_polarized"):
        m = HiddenDissentModel(scenario=name, rng=42)
        for a in m.agents:
            assert a.public_expression == pytest.approx(a.private_belief, abs=0.0)
        met0 = compute_model_metrics(m)
        assert met0["mean_falsification_gap"] == 0.0

    # emergence_polarized has distinct block initial means (0.25 vs 0.75)
    m_pol = HiddenDissentModel(scenario="emergence_polarized", rng=42)
    met_pol = compute_model_metrics(m_pol)
    assert met_pol["community_belief_gap"] > 0.35
    assert met_pol["private_bipolarity"] > 0.15

    # Persistence scenarios initialize gap at t=0
    for name in ("conformity_dissent", "combined"):
        m_pers = HiddenDissentModel(scenario=name, rng=42)
        met_pers = compute_model_metrics(m_pers)
        assert met_pers["mean_falsification_gap"] > 0.40


def test_all_twelve_benchmark_scenarios_qualitative_signatures() -> None:
    """Verify qualitative dynamics of all 12 canonical benchmark scenarios across Families A, B, C."""
    assert set(SCENARIO_NAMES) == {
        "emergence_symmetric",
        "emergence_skewed",
        "emergence_polarized",
        "info_only",
        "social_influence",
        "conformity_dissent",
        "combined",
        "institutional_shock",
        "transition_network_rewire",
        "transition_info_access",
        "transition_community_bridge",
        "transition_credibility_shift",
    }

    # Family A: Emergence runs complete cleanly with aligned start
    for name in ("emergence_symmetric", "emergence_skewed", "emergence_polarized"):
        m = HiddenDissentModel(scenario=name, rng=42)
        for _ in range(30):
            m.step()
        met = compute_model_metrics(m)
        assert 0.0 <= met["mean_private_belief"] <= 1.0
        assert 0.0 <= met["mean_public_expression"] <= 1.0

    # Family B: Persistence
    # 1. info_only: zero falsification gap, private beliefs move toward true_state=0.20
    m_info = HiddenDissentModel(scenario="info_only", rng=42)
    b0_info = compute_model_metrics(m_info)["mean_private_belief"]
    for _ in range(40):
        m_info.step()
    met_info = compute_model_metrics(m_info)
    assert met_info["mean_falsification_gap"] == 0.0
    assert met_info["mean_private_belief"] < b0_info - 0.15

    # 2. social_influence: zero falsification gap, zero signals, dispersion drops
    m_soc = HiddenDissentModel(scenario="social_influence", rng=42)
    pol0_soc = compute_model_metrics(m_soc)["private_dispersion"]
    for _ in range(40):
        m_soc.step()
    met_soc = compute_model_metrics(m_soc)
    assert met_soc["mean_falsification_gap"] == 0.0
    assert met_soc["signal_transfer_count"] == 0.0
    assert met_soc["private_dispersion"] < pol0_soc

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

    # Family C: Transitions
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

    # 6-9. Remaining transition scenarios run through shock_step=30 cleanly
    for trans_name in (
        "transition_network_rewire",
        "transition_info_access",
        "transition_community_bridge",
        "transition_credibility_shift",
    ):
        m_tr = HiddenDissentModel(scenario=trans_name, rng=42)
        for _ in range(40):
            m_tr.step()
        met_tr = compute_model_metrics(m_tr)
        assert 0.0 <= met_tr["mean_private_belief"] <= 1.0
        assert 0.0 <= met_tr["mean_public_expression"] <= 1.0


def test_all_six_shock_types_and_live_centrality_refresh() -> None:
    """Verify all 6 shock_types mutate runtime/network/attributes cleanly and refresh centrality."""
    # 1. dissent_cost
    m_cost = HiddenDissentModel(
        scenario="institutional_shock", n_agents=20, shock_step=3, shock_cost_multiplier=0.2, rng=11
    )
    c_before = [a.dissent_cost for a in m_cost.agents]
    for _ in range(3):
        m_cost.step()
    for a, cb in zip(m_cost.agents, c_before):
        assert a.dissent_cost == pytest.approx(cb * 0.2, abs=1e-12)

    # 2. info_access
    m_info = HiddenDissentModel(
        scenario="transition_info_access",
        n_agents=20,
        shock_step=3,
        shock_signal_rate=0.65,
        shock_info_accuracy=0.95,
        rng=11,
    )
    for _ in range(3):
        m_info.step()
    assert m_info._active_signal_rate == pytest.approx(0.65, abs=1e-12)
    assert m_info._active_info_accuracy == pytest.approx(0.95, abs=1e-12)

    # 3. community_bridge -> adds cross-block edges, syncs relationship_graph, refreshes centrality
    m_br = HiddenDissentModel(
        scenario="transition_community_bridge",
        n_agents=24,
        shock_step=3,
        shock_bridge_count=8,
        rng=11,
    )
    cross_before = sum(
        1
        for u, v in m_br.graph.edges()
        if m_br.graph.nodes[u]["block"] != m_br.graph.nodes[v]["block"]
    )
    for _ in range(3):
        m_br.step()
    cross_after = sum(
        1
        for u, v in m_br.graph.edges()
        if m_br.graph.nodes[u]["block"] != m_br.graph.nodes[v]["block"]
    )
    assert cross_after > cross_before
    max_deg = max(int(m_br.graph.degree(n)) for n in m_br.graph.nodes())
    for n, a in m_br._node_to_agent.items():
        assert a.centrality == pytest.approx(m_br.graph.degree(n) / max(1, max_deg), abs=1e-12)
        assert m_br.relationship_graph.degree(n) == 2 * m_br.graph.degree(n)

    # 4. credibility_shift
    m_cred = HiddenDissentModel(
        scenario="transition_credibility_shift",
        n_agents=20,
        base_source_credibility=0.80,
        shock_step=3,
        shock_credibility_multiplier=0.25,
        rng=11,
    )
    for _ in range(3):
        m_cred.step()
    assert m_cred._active_base_credibility == pytest.approx(0.20, abs=1e-12)

    # 5. influence_redistribution -> flips positive<->negative age_effect_mode, permutes experience,
    #    and live potential calculation picks up the change immediately on the next step
    m_red = HiddenDissentModel(
        n_agents=20,
        influence_mode="heterogeneous",
        age_effect_mode="positive",
        beta_age_ep=1.0,
        beta_experience_ep=1.5,
        shock_step=3,
        shock_type="influence_redistribution",
        rng=11,
    )
    exp_before = {a.node_id: a.topic_experience_score for a in m_red.agents}
    for _ in range(3):
        m_red.step()
    assert m_red._active_age_effect_mode == "negative"
    exp_after = {a.node_id: a.topic_experience_score for a in m_red.agents}
    assert sorted(exp_after.values()) == pytest.approx(sorted(exp_before.values()), abs=1e-12)
    assert exp_after != exp_before
    # Check live potential helper respects _active_age_effect_mode
    u = next(iter(m_red.graph.nodes()))
    v = next(iter(m_red.graph.neighbors(u)))
    v_live = compute_directed_potentials(
        m_red._node_to_agent[u],
        m_red._node_to_agent[v],
        m_red.relationship_graph,
        m_red.config,
        age_effect_mode=m_red._active_age_effect_mode,
    )
    v_static = compute_directed_potentials(
        m_red._node_to_agent[u],
        m_red._node_to_agent[v],
        m_red.relationship_graph,
        m_red.config,
        age_effect_mode="positive",
    )
    assert v_live[0] < v_static[0]


def test_network_rewire_shock_preserves_state_syncs_rel_and_is_privacy_invariant() -> None:
    """network_rewire shock modifies edges, syncs relationship_graph & centrality, and never reads private_belief."""
    m1 = HiddenDissentModel(
        scenario="conformity_dissent",
        n_agents=30,
        influence_mode="heterogeneous",
        beta_trust_ep=1.0,
        beta_centrality_norm=1.0,
        shock_step=5,
        shock_type="network_rewire",
        shock_rewire_fraction=0.40,
        shock_homophily=0.80,
        rng=77,
    )
    m2 = HiddenDissentModel(
        scenario="conformity_dissent",
        n_agents=30,
        influence_mode="heterogeneous",
        beta_trust_ep=1.0,
        beta_centrality_norm=1.0,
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
    rel_before = {
        (u, v): dict(m1.relationship_graph[u][v])
        for u, v in m1.relationship_graph.edges()
    }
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

    # Relationship graph synchronized and surviving edge attributes preserved
    assert m1.relationship_graph.number_of_edges() == 2 * m1.graph.number_of_edges()
    for u, v in m1.graph.edges():
        assert m1.relationship_graph.has_edge(u, v) and m1.relationship_graph.has_edge(v, u)
        if (u, v) in rel_before:
            assert m1.relationship_graph[u][v] == rel_before[(u, v)]

    max_deg = max(int(m1.graph.degree(n)) for n in m1.graph.nodes())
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
        assert a.centrality == pytest.approx(m1.graph.degree(a.node_id) / max(1, max_deg), abs=1e-12)
        # Grid cells updated to match rewired graph
        assert a.cell is m1.grid[a.node_id]


@pytest.mark.parametrize("salience_mode", ["hill", "logistic"])
def test_linear_vs_nonlinear_hysteresis_divergence(salience_mode: str) -> None:
    """gamma=1.0 collapses high/low expression branches; gamma=4.0 sustains hysteresis gap."""
    common = dict(
        n_agents=40,
        norm_salience_mode=salience_mode,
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
