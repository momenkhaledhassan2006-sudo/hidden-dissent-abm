"""Limiting-behavior tests, equal-influence reductions, and boundary/validation edge cases."""

from __future__ import annotations

import math

import networkx as nx
import pandas as pd
import pytest

from hidden_dissent.config import SimulationConfig
from hidden_dissent.metrics import bimodality_coefficient, compute_model_metrics
from hidden_dissent.model import HiddenDissentModel
from tests.conftest import build_custom_graph_model


def test_zero_dissent_cost_limit() -> None:
    """When dissent_cost=0.0, public expression equals private belief identically."""
    model = HiddenDissentModel(
        n_agents=30,
        dissent_cost=0.0,
        dissent_cost_std=0.0,
        norm_nonlinearity=4.0,
        social_influence=0.40,
        signal_rate=0.30,
        init_belief_mean=0.25,
        init_expression_mean=0.95,
        rng=11,
    )
    for _ in range(5):
        model.step()
        for agent in model.agents:
            assert agent.public_expression == pytest.approx(agent.private_belief, abs=0.0)
        metrics = compute_model_metrics(model)
        assert metrics["mean_falsification_gap"] == 0.0
        assert metrics["hidden_dissent_fraction"] == 0.0


@pytest.mark.parametrize("belief_mode", ["convex_fj", "weighted_logit_pooling"])
def test_disabled_social_influence_limit(belief_mode: str) -> None:
    """When social_influence=0.0, neighbor public expressions do not alter private beliefs."""
    graph = nx.complete_graph(5)
    cfg = SimulationConfig(
        n_agents=5,
        belief_update_mode=belief_mode,
        stubbornness=0.25,
        social_influence=0.0,
        info_weight=0.50,
        confidence_bound=1.0,
        dissent_cost=3.0,
        norm_nonlinearity=4.0,
        signal_rate=0.0,
        belief_noise_std=0.0,
    )
    priv = {0: 0.30, 1: 0.40, 2: 0.50, 3: 0.60, 4: 0.70}
    m_low = build_custom_graph_model(
        graph,
        config=cfg,
        rng=7,
        private_beliefs=priv,
        public_expressions={i: 0.05 for i in range(5)},
    )
    m_high = build_custom_graph_model(
        graph,
        config=cfg,
        rng=7,
        private_beliefs=priv,
        public_expressions={i: 0.95 for i in range(5)},
    )

    for _ in range(4):
        m_low.step()
        m_high.step()

    for i in range(5):
        assert m_low._node_to_agent[i].private_belief == pytest.approx(
            m_high._node_to_agent[i].private_belief, abs=0.0
        )


@pytest.mark.parametrize(
    ("signal_rate", "info_weight"),
    [(0.0, 0.80), (0.50, 0.0)],
)
def test_no_new_information_limit(signal_rate: float, info_weight: float) -> None:
    """When signal_rate=0 or info_weight=0, no signals transfer and true_state has zero effect."""
    cfg_a = SimulationConfig(
        n_agents=20,
        signal_rate=signal_rate,
        info_weight=info_weight,
        true_state=0.05,
        social_influence=0.35,
        dissent_cost=2.0,
        belief_noise_std=0.0,
    )
    cfg_b = SimulationConfig(
        n_agents=20,
        signal_rate=signal_rate,
        info_weight=info_weight,
        true_state=0.95,
        social_influence=0.35,
        dissent_cost=2.0,
        belief_noise_std=0.0,
    )
    m_a = HiddenDissentModel.from_config(cfg_a, rng=21)
    m_b = HiddenDissentModel.from_config(cfg_b, rng=21)

    for _ in range(6):
        m_a.step()
        m_b.step()
        assert m_a.last_signal_transfers == []
        assert m_b.last_signal_transfers == []
        assert compute_model_metrics(m_a)["signal_transfer_count"] == 0.0
        for agent in m_a.agents:
            assert agent.received_signals == []

    for node_id in range(20):
        assert m_a._node_to_agent[node_id].private_belief == pytest.approx(
            m_b._node_to_agent[node_id].private_belief, abs=0.0
        )
        assert m_a._node_to_agent[node_id].public_expression == pytest.approx(
            m_b._node_to_agent[node_id].public_expression, abs=0.0
        )


@pytest.mark.parametrize("belief_mode", ["convex_fj", "weighted_logit_pooling"])
def test_pure_anchoring_limit(belief_mode: str) -> None:
    """With stubbornness=1.0, social_influence=0.0, info_weight=0.0, belief equals initial_belief."""
    cfg = SimulationConfig(
        n_agents=15,
        belief_update_mode=belief_mode,
        stubbornness=1.0,
        social_influence=0.0,
        info_weight=0.0,
        dissent_cost=2.5,
        signal_rate=0.5,
        belief_noise_std=0.0,
        init_belief_mean=0.40,
        init_belief_std=0.20,
    )
    model = HiddenDissentModel.from_config(cfg, rng=5)
    initial = {a.node_id: a.initial_belief for a in model.agents}
    if belief_mode == "weighted_logit_pooling":
        # Avoid exact 0/1 clamping distortion in logit test by keeping interior values
        for a in model.agents:
            clamped = min(0.99, max(0.01, a.initial_belief))
            a.initial_belief = clamped
            a.private_belief = clamped
            initial[a.node_id] = clamped

    for _ in range(10):
        model.step()

    for node_id, b0 in initial.items():
        assert model._node_to_agent[node_id].private_belief == pytest.approx(b0, abs=1e-12)


@pytest.mark.parametrize("agg", ["exponential", "additive"])
def test_heterogeneous_with_zero_betas_matches_uniform_bit_for_bit(agg: str) -> None:
    """influence_mode='heterogeneous' with all beta_*=0 matches 'uniform' bit-for-bit."""
    common = dict(
        n_agents=30,
        network_type="barabasi_albert",
        avg_degree=4,
        influence_aggregation=agg,
        age_effect_mode="inverted_u",
        age_experience_corr=0.6,
        trust_mean=0.5,
        trust_std=0.25,
        relationship_std=0.25,
        signal_rate=0.25,
        info_accuracy=0.80,
        base_source_credibility=0.85,
        belief_noise_std=0.02,
        dissent_cost_std=0.2,
    )
    m_uni = HiddenDissentModel(influence_mode="uniform", rng=123, **common)
    m_het = HiddenDissentModel(influence_mode="heterogeneous", rng=123, **common)

    for _ in range(15):
        m_uni.step()
        m_het.step()

    pd.testing.assert_frame_equal(
        m_uni.datacollector.get_model_vars_dataframe(),
        m_het.datacollector.get_model_vars_dataframe(),
        check_exact=True,
    )
    pd.testing.assert_frame_equal(
        m_uni.datacollector.get_agent_vars_dataframe(),
        m_het.datacollector.get_agent_vars_dataframe(),
        check_exact=True,
    )
    assert sorted(m_uni.graph.edges()) == sorted(m_het.graph.edges())


@pytest.mark.parametrize("agg", ["exponential", "additive"])
def test_uniform_attributes_recover_equal_influence_even_with_nonzero_betas(agg: str) -> None:
    """When agent and edge attributes are uniform, nonzero betas still give equal influence."""
    graph = nx.cycle_graph(6)  # regular graph -> equal centrality C_j = 1.0 for all j
    cfg_zero = SimulationConfig(
        n_agents=6,
        influence_mode="uniform",
        influence_aggregation=agg,
        heterogeneous_attributes=False,
        social_influence=0.45,
        dissent_cost=2.5,
        signal_rate=0.0,
        belief_noise_std=0.0,
    )
    cfg_nonzero = SimulationConfig(
        n_agents=6,
        influence_mode="heterogeneous",
        influence_aggregation=agg,
        heterogeneous_attributes=False,
        age_effect_mode="positive",
        beta_age_ep=1.5,
        beta_experience_ep=2.0,
        beta_trust_ep=1.2,
        beta_relationship_ep=0.8,
        beta_centrality_ep=1.1,
        beta_age_norm=1.4,
        beta_experience_norm=0.9,
        beta_trust_norm=1.3,
        beta_relationship_norm=1.7,
        beta_centrality_norm=0.6,
        social_influence=0.45,
        dissent_cost=2.5,
        signal_rate=0.0,
        belief_noise_std=0.0,
    )
    priv = {0: 0.1, 1: 0.2, 2: 0.4, 3: 0.6, 4: 0.8, 5: 0.9}
    pub = {0: 0.2, 1: 0.9, 2: 0.3, 3: 0.8, 4: 0.5, 5: 0.7}

    m_zero = build_custom_graph_model(
        graph, config=cfg_zero, rng=17, private_beliefs=priv, public_expressions=pub
    )
    m_nonzero = build_custom_graph_model(
        graph, config=cfg_nonzero, rng=17, private_beliefs=priv, public_expressions=pub
    )

    for _ in range(5):
        m_zero.step()
        m_nonzero.step()

    for i in range(6):
        assert m_nonzero._node_to_agent[i].private_belief == pytest.approx(
            m_zero._node_to_agent[i].private_belief, abs=1e-12
        )
        assert m_nonzero._node_to_agent[i].public_expression == pytest.approx(
            m_zero._node_to_agent[i].public_expression, abs=1e-12
        )


def test_zero_effect_limits_for_age_experience_trust_relationship_and_susceptibility() -> None:
    """Verify exact invariance when individual attribute weights or susceptibility are zero."""
    graph = nx.star_graph(3)
    priv = {0: 0.40, 1: 0.45, 2: 0.50, 3: 0.55}
    pub = {0: 0.60, 1: 0.30, 2: 0.55, 3: 0.85}

    # 1. Zero age effect: age_effect_mode="zero" vs nonzero beta_age_* or beta_age_*=0
    for age_cfg in (
        SimulationConfig(
            n_agents=4,
            influence_mode="heterogeneous",
            age_effect_mode="zero",
            beta_age_ep=2.5,
            beta_age_norm=2.5,
            signal_rate=0.0,
        ),
        SimulationConfig(
            n_agents=4,
            influence_mode="heterogeneous",
            age_effect_mode="positive",
            beta_age_ep=0.0,
            beta_age_norm=0.0,
            signal_rate=0.0,
        ),
    ):
        m_a = build_custom_graph_model(
            graph,
            config=age_cfg,
            private_beliefs=priv,
            public_expressions=pub,
            ages={0: 0.1, 1: 0.1, 2: 0.5, 3: 0.9},
        )
        m_b = build_custom_graph_model(
            graph,
            config=age_cfg,
            private_beliefs=priv,
            public_expressions=pub,
            ages={0: 0.9, 1: 0.95, 2: 0.05, 3: 0.1},
        )
        m_a.step()
        m_b.step()
        for i in range(4):
            assert m_a._node_to_agent[i].private_belief == pytest.approx(
                m_b._node_to_agent[i].private_belief, abs=0.0
            )
            assert m_a._node_to_agent[i].public_expression == pytest.approx(
                m_b._node_to_agent[i].public_expression, abs=0.0
            )

    # 2. Zero experience effect (beta_experience_*=0, credibility_experience_weight=0)
    cfg_exp0 = SimulationConfig(
        n_agents=4,
        influence_mode="heterogeneous",
        beta_experience_ep=0.0,
        beta_experience_norm=0.0,
        credibility_experience_weight=0.0,
        signal_rate=1.0,
        signal_seed_mode="fixed",
        signal_noise_scale=0.0,
    )
    m_exp_a = build_custom_graph_model(
        graph, config=cfg_exp0, private_beliefs=priv, public_expressions=pub,
        experiences={0: 0.0, 1: 0.1, 2: 0.2, 3: 0.3},
    )
    m_exp_b = build_custom_graph_model(
        graph, config=cfg_exp0, private_beliefs=priv, public_expressions=pub,
        experiences={0: 1.0, 1: 0.9, 2: 0.8, 3: 0.7},
    )
    m_exp_a.step()
    m_exp_b.step()
    for i in range(4):
        assert m_exp_a._node_to_agent[i].private_belief == pytest.approx(
            m_exp_b._node_to_agent[i].private_belief, abs=0.0
        )

    # 3. Zero trust effect (beta_trust_*=0, info_trust_weight=0)
    cfg_t0 = SimulationConfig(
        n_agents=4,
        influence_mode="heterogeneous",
        beta_trust_ep=0.0,
        beta_trust_norm=0.0,
        info_trust_weight=0.0,
        signal_rate=1.0,
        signal_seed_mode="fixed",
        signal_noise_scale=0.0,
    )
    m_t_a = build_custom_graph_model(
        graph, config=cfg_t0, private_beliefs=priv, public_expressions=pub,
        trusts={(1, 0): 0.0, (2, 0): 0.0, (3, 0): 0.0, (0, 1): 0.0, (0, 2): 0.0, (0, 3): 0.0},
    )
    m_t_b = build_custom_graph_model(
        graph, config=cfg_t0, private_beliefs=priv, public_expressions=pub,
        trusts={(1, 0): 1.0, (2, 0): 1.0, (3, 0): 1.0, (0, 1): 1.0, (0, 2): 1.0, (0, 3): 1.0},
    )
    m_t_a.step()
    m_t_b.step()
    for i in range(4):
        assert m_t_a._node_to_agent[i].private_belief == pytest.approx(
            m_t_b._node_to_agent[i].private_belief, abs=0.0
        )

    # 4. Zero relationship effect (beta_relationship_*=0, tx_relationship_weight=0)
    cfg_r0 = SimulationConfig(
        n_agents=4,
        influence_mode="heterogeneous",
        beta_relationship_ep=0.0,
        beta_relationship_norm=0.0,
        tx_relationship_weight=0.0,
        signal_rate=1.0,
        signal_seed_mode="fixed",
        signal_noise_scale=0.0,
    )
    m_r_a = build_custom_graph_model(
        graph, config=cfg_r0, private_beliefs=priv, public_expressions=pub,
        relationship_strengths={(1, 0): 0.0, (0, 1): 0.0, (2, 0): 0.0, (0, 2): 0.0, (3, 0): 0.0, (0, 3): 0.0},
    )
    m_r_b = build_custom_graph_model(
        graph, config=cfg_r0, private_beliefs=priv, public_expressions=pub,
        relationship_strengths={(1, 0): 1.0, (0, 1): 1.0, (2, 0): 1.0, (0, 2): 1.0, (3, 0): 1.0, (0, 3): 1.0},
    )
    m_r_a.step()
    m_r_b.step()
    for i in range(4):
        assert m_r_a._node_to_agent[i].private_belief == pytest.approx(
            m_r_b._node_to_agent[i].private_belief, abs=0.0
        )

    # 5. Susceptibility=0.0 ignores social peers in belief update while keeping info + anchor + norm
    cfg_susc = SimulationConfig(
        n_agents=2,
        stubbornness=0.25,
        social_influence=0.60,
        info_weight=0.50,
        confidence_bound=1.0,
        dissent_cost=2.0,
        norm_nonlinearity=1.0,
        signal_rate=1.0,
        signal_seed_mode="fixed",
        info_accuracy=1.0,
        signal_noise_scale=0.0,
        true_state=0.10,
        base_source_credibility=0.80,
        signal_ttl=0,
    )
    m_s0 = build_custom_graph_model(
        nx.path_graph(2),
        config=cfg_susc,
        initial_beliefs={0: 0.20, 1: 0.90},
        private_beliefs={0: 0.40, 1: 0.90},
        public_expressions={0: 0.50, 1: 0.95},
        susceptibilities={0: 0.0, 1: 1.0},
    )
    m_s0.step()
    # Agent 0 ignores peer 1's e=0.95 in belief update, updating solely from anchor, self, and signal
    w_info = 0.50 * 0.80
    expected_b0 = (0.25 * 0.20 + 0.75 * 0.40 + w_info * 0.10) / (1.0 + w_info)
    assert m_s0._node_to_agent[0].private_belief == pytest.approx(expected_b0, abs=1e-12)
    # Normative expression still responds to neighbor 1's expression 0.95
    expected_e0 = (expected_b0 + 2.0 * 0.95) / 3.0
    assert m_s0._node_to_agent[0].public_expression == pytest.approx(expected_e0, abs=1e-12)

    # Susceptibility=1.0 reproduces standard social_influence update
    m_s1_explicit = build_custom_graph_model(
        nx.path_graph(2),
        config=cfg_susc,
        initial_beliefs={0: 0.20, 1: 0.90},
        private_beliefs={0: 0.40, 1: 0.90},
        public_expressions={0: 0.50, 1: 0.95},
        susceptibilities={0: 1.0, 1: 1.0},
    )
    m_s1_default = build_custom_graph_model(
        nx.path_graph(2),
        config=cfg_susc,
        initial_beliefs={0: 0.20, 1: 0.90},
        private_beliefs={0: 0.40, 1: 0.90},
        public_expressions={0: 0.50, 1: 0.95},
    )
    m_s1_explicit.step()
    m_s1_default.step()
    assert m_s1_explicit._node_to_agent[0].private_belief == pytest.approx(
        m_s1_default._node_to_agent[0].private_belief, abs=0.0
    )


def test_isolated_nodes_express_private_belief() -> None:
    """Isolated nodes (avg_degree=0 or singleton in a mixed graph) express private_belief."""
    # Case 1: completely edgeless graph (avg_degree=0)
    edgeless = HiddenDissentModel(
        n_agents=10,
        avg_degree=0,
        dissent_cost=4.0,
        norm_nonlinearity=4.0,
        init_belief_mean=0.20,
        init_expression_mean=0.95,
        signal_rate=0.0,
        rng=9,
    )
    edgeless.step()
    for agent in edgeless.agents:
        assert agent.public_expression == pytest.approx(agent.private_belief, abs=0.0)

    # Case 2: connected triangle {0, 1, 2} plus isolated singleton {3}
    graph = nx.Graph()
    graph.add_edges_from([(0, 1), (1, 2), (0, 2)])
    graph.add_node(3)
    cfg = SimulationConfig(
        n_agents=4,
        dissent_cost=5.0,
        norm_nonlinearity=4.0,
        social_influence=0.3,
        signal_rate=0.0,
        belief_noise_std=0.0,
    )
    mixed = build_custom_graph_model(
        graph,
        config=cfg,
        private_beliefs={0: 0.2, 1: 0.2, 2: 0.2, 3: 0.15},
        public_expressions={0: 0.9, 1: 0.9, 2: 0.9, 3: 0.95},
    )
    mixed.step()
    singleton = mixed._node_to_agent[3]
    assert singleton.public_expression == pytest.approx(singleton.private_belief, abs=0.0)
    # Connected nodes still experience conformity pull toward 0.9
    assert mixed._node_to_agent[0].public_expression > mixed._node_to_agent[0].private_belief


def test_single_agent_and_zero_signal_edge_cases() -> None:
    """Verify n_agents=1, base_source_credibility=0.0, delta_hop=0.0, signal_ttl=0, and BC edge cases."""
    # n_agents=1
    m_one = HiddenDissentModel(
        n_agents=1,
        avg_degree=4,
        dissent_cost=3.0,
        signal_rate=1.0,
        info_accuracy=0.9,
        base_source_credibility=0.9,
        true_state=0.1,
        init_belief_mean=0.8,
        init_belief_std=0.0,
        init_expression_mean=0.9,
        init_expression_std=0.0,
        rng=3,
    )
    m_one.step()
    metrics = compute_model_metrics(m_one)
    assert metrics["private_dispersion"] == 0.0
    assert metrics["public_dispersion"] == 0.0
    assert metrics["public_expression_concentration"] == 1.0
    assert m_one._node_to_agent[0].public_expression == pytest.approx(
        m_one._node_to_agent[0].private_belief, abs=0.0
    )

    # base_source_credibility=0.0 (with phi_X=0, omega_T=0) -> no forwarding and no belief pull
    m_q0 = HiddenDissentModel(
        n_agents=10,
        signal_rate=1.0,
        info_accuracy=0.9,
        base_source_credibility=0.0,
        info_weight=0.8,
        social_influence=0.0,
        stubbornness=0.5,
        init_belief_mean=0.6,
        init_belief_std=0.0,
        rng=4,
    )
    m_q0.step()
    assert m_q0.last_signal_transfers == []
    for a in m_q0.agents:
        assert a.private_belief == pytest.approx(0.6, abs=1e-12)

    # delta_hop=0.0 -> forwarded packets carry r=0.0 so hop-1 neighbors ignore them and stop BFS
    graph = nx.path_graph(3)  # 0 - 1 - 2
    cfg_dh0 = SimulationConfig(
        n_agents=3,
        signal_rate=1.0,
        info_accuracy=0.9,
        base_source_credibility=0.9,
        delta_hop=0.0,
        p_tx=1.0,
        signal_ttl=3,
        signal_seed_mode="fixed",
        signal_noise_scale=0.0,
        true_state=0.1,
        info_weight=1.0,
        social_influence=0.0,
        stubbornness=0.0,
    )
    m_dh0 = build_custom_graph_model(
        graph,
        config=cfg_dh0,
        private_beliefs={0: 0.7, 1: 0.7, 2: 0.7},
    )
    m_dh0.step()
    # Node 0 updates from seed signal; nodes 1 and 2 remain at 0.7 because forwarded r_next == 0.0
    assert m_dh0._node_to_agent[0].private_belief < 0.7
    assert m_dh0._node_to_agent[1].private_belief == pytest.approx(0.7, abs=1e-12)
    assert m_dh0._node_to_agent[2].private_belief == pytest.approx(0.7, abs=1e-12)
    assert m_dh0.last_signal_transfers == []

    # signal_ttl=0 -> seed node receives packet, zero edge transfers
    cfg_ttl0 = SimulationConfig(
        n_agents=3,
        signal_rate=1.0,
        info_accuracy=0.9,
        base_source_credibility=0.9,
        signal_ttl=0,
        signal_seed_mode="fixed",
    )
    m_ttl0 = build_custom_graph_model(graph, config=cfg_ttl0)
    m_ttl0.step()
    assert m_ttl0.last_signal_transfers == []
    assert len(m_ttl0._node_to_agent[0].received_signals) == 1

    # bimodality_coefficient on small / constant arrays
    assert bimodality_coefficient([]) == 0.0
    assert bimodality_coefficient([0.1, 0.5, 0.9]) == 0.0
    assert bimodality_coefficient([0.5, 0.5, 0.5, 0.5, 0.5]) == 0.0


def test_identical_agent_limiting_behaviour() -> None:
    """Identical agents on a regular graph with zero noise remain identical at every step."""
    graph = nx.cycle_graph(8)
    cfg = SimulationConfig(
        n_agents=8,
        heterogeneous_attributes=False,
        influence_mode="heterogeneous",
        beta_age_ep=1.0,
        beta_experience_ep=1.0,
        beta_trust_ep=1.0,
        beta_relationship_norm=1.0,
        stubbornness=0.25,
        social_influence=0.40,
        info_weight=0.0,
        signal_rate=0.0,
        dissent_cost=2.5,
        dissent_cost_std=0.0,
        norm_nonlinearity=4.0,
        belief_noise_std=0.0,
        init_belief_std=0.0,
        init_expression_std=0.0,
    )
    model = build_custom_graph_model(
        graph,
        config=cfg,
        private_beliefs={i: 0.30 for i in range(8)},
        public_expressions={i: 0.85 for i in range(8)},
    )
    for _ in range(15):
        model.step()
        beliefs = [a.private_belief for a in model.agents]
        expressions = [a.public_expression for a in model.agents]
        assert max(beliefs) - min(beliefs) <= 1e-12
        assert max(expressions) - min(expressions) <= 1e-12
        met = compute_model_metrics(model)
        assert met["private_dispersion"] == pytest.approx(0.0, abs=1e-12)
        assert met["public_dispersion"] == pytest.approx(0.0, abs=1e-12)


@pytest.mark.parametrize(
    ("network_type", "n_agents", "avg_degree"),
    [
        ("erdos_renyi", 1, 4),
        ("watts_strogatz", 1, 4),
        ("barabasi_albert", 1, 4),
        ("homophilic_sbm", 1, 4),
        ("erdos_renyi", 2, 10),
        ("watts_strogatz", 2, 10),
        ("barabasi_albert", 2, 10),
        ("homophilic_sbm", 2, 10),
        ("watts_strogatz", 5, 3),
        ("homophilic_sbm", 3, 2),
        ("erdos_renyi", 6, 0),
    ],
)
def test_network_and_population_size_edge_cases(
    network_type: str, n_agents: int, avg_degree: int
) -> None:
    """Small N (1, 2, 3), odd WS degree, avg_degree > N-1, and avg_degree=0 run cleanly."""
    m = HiddenDissentModel(
        n_agents=n_agents,
        network_type=network_type,
        avg_degree=avg_degree,
        signal_rate=0.5,
        rng=19,
    )
    assert m.graph.number_of_nodes() == n_agents
    assert m.relationship_graph.number_of_nodes() == n_agents
    assert m.relationship_graph.number_of_edges() == 2 * m.graph.number_of_edges()
    for _ in range(3):
        m.step()
    met = compute_model_metrics(m)
    assert all(math.isfinite(v) for v in met.values())


@pytest.mark.parametrize(
    "bad_kwargs",
    [
        {"n_agents": 0},
        {"steps": 0},
        {"network_type": "invalid_graph"},
        {"avg_degree": -1},
        {"rewire_prob": 1.2},
        {"homophily": -0.05},
        {"influence_mode": "invalid_mode"},
        {"influence_aggregation": "multiplicative"},
        {"age_effect_mode": "quadratic"},
        {"age_experience_corr": -1.1},
        {"age_experience_corr": 1.1},
        {"trust_mean": -0.1},
        {"trust_mean": 1.1},
        {"trust_std": -0.1},
        {"relationship_std": -0.1},
        {"weak_bridge_strength": -0.1},
        {"weak_bridge_strength": 1.1},
        {"susceptibility_std": -0.1},
        {"susceptibility_std": math.nan},
        {"beta_age_ep": math.inf},
        {"beta_experience_ep": math.nan},
        {"beta_trust_ep": -math.inf},
        {"beta_relationship_ep": math.nan},
        {"beta_centrality_ep": math.inf},
        {"beta_age_norm": math.nan},
        {"beta_experience_norm": math.inf},
        {"beta_trust_norm": math.nan},
        {"beta_relationship_norm": -math.inf},
        {"beta_centrality_norm": math.nan},
        {"belief_update_mode": "bayesian_log_odds"},
        {"stubbornness": -0.1},
        {"stubbornness": 1.1},
        {"social_influence": -0.1},
        {"info_weight": -0.1},
        {"confidence_bound": 0.0},
        {"confidence_bound": 1.1},
        {"dissent_cost": -0.5},
        {"dissent_cost_std": -0.1},
        {"norm_nonlinearity": 0.9},
        {"norm_salience_mode": "tanh"},
        {"signal_rate": -0.1},
        {"signal_rate": 1.1},
        {"info_accuracy": -0.1},
        {"info_accuracy": 1.2},
        {"base_source_credibility": -0.1},
        {"base_source_credibility": 1.1},
        {"credibility_experience_weight": -0.1},
        {"credibility_experience_weight": 1.1},
        {"info_trust_weight": -0.1},
        {"info_trust_weight": 1.1},
        {"tx_relationship_weight": -1.1},
        {"tx_relationship_weight": 1.1},
        {"true_state": -0.2},
        {"signal_noise_scale": -0.1},
        {"belief_noise_std": -0.1},
        {"p_tx": 1.5},
        {"delta_hop": -0.1},
        {"signal_ttl": -1},
        {"signal_seed_mode": "invalid_seed"},
        {"init_belief_mean": 1.2},
        {"init_belief_std": -0.1},
        {"init_belief_block1_mean": -0.1},
        {"init_belief_block1_mean": 1.1},
        {"init_expression_mean": -0.1},
        {"init_expression_std": -0.1},
        {"shock_step": 0},
        {"shock_type": "unknown_shock"},
        {"shock_cost_multiplier": -0.1},
        {"shock_rewire_fraction": 1.5},
        {"shock_homophily": -0.1},
        {"shock_signal_rate": 1.1},
        {"shock_info_accuracy": -0.1},
        {"shock_bridge_count": -1},
        {"shock_credibility_multiplier": -0.1},
        {"trust_std": float("nan")},
        {"social_influence": float("inf")},
        {"dissent_cost": float("nan")},
        {"norm_nonlinearity": float("inf")},
        {"belief_noise_std": float("nan")},
        {"shock_cost_multiplier": float("inf")},
    ],
)
def test_simulation_config_validation_rejects_invalid_bounds(bad_kwargs: dict[str, object]) -> None:
    """SimulationConfig raises ValueError on out-of-range or invalid parameter values."""
    with pytest.raises(ValueError):
        SimulationConfig(**bad_kwargs)


def test_extreme_beta_does_not_overflow_and_degree_weight_refreshes_on_shock() -> None:
    """Large beta values stay finite via clamping, and degree weights refresh after topology shocks."""
    cfg = SimulationConfig(
        n_agents=10,
        influence_mode="heterogeneous",
        beta_experience_ep=1000.0,
        beta_trust_norm=1000.0,
        signal_rate=0.0,
        info_weight=0.0,
    )
    model = HiddenDissentModel(**cfg.to_model_kwargs(), rng=7)
    model.step()
    for a in model.agents:
        assert math.isfinite(a.private_belief)
        assert math.isfinite(a.public_expression)

    cfg_deg = SimulationConfig(
        n_agents=20,
        network_type="homophilic_sbm",
        homophily=0.8,
        influence_mode="degree",
        shock_step=2,
        shock_type="community_bridge",
        shock_bridge_count=8,
    )
    m_deg = HiddenDissentModel(**cfg_deg.to_model_kwargs(), rng=11)
    for _ in range(3):
        m_deg.step()
    for node_id, agent in m_deg._node_to_agent.items():
        assert agent.influence_weight == pytest.approx(float(max(1.0, m_deg.graph.degree(node_id))))
