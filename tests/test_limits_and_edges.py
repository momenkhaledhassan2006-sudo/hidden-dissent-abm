"""Limiting-behavior tests and boundary/validation edge cases."""

from __future__ import annotations

import networkx as nx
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


@pytest.mark.parametrize("belief_mode", ["convex_fj", "bayesian_log_odds"])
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


@pytest.mark.parametrize("belief_mode", ["convex_fj", "bayesian_log_odds"])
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
    if belief_mode == "bayesian_log_odds":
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
    """Verify n_agents=1, signal_quality=0.0, delta_hop=0.0, signal_ttl=0, and BC edge cases."""
    # n_agents=1
    m_one = HiddenDissentModel(
        n_agents=1,
        avg_degree=4,
        dissent_cost=3.0,
        signal_rate=1.0,
        signal_quality=0.9,
        true_state=0.1,
        init_belief_mean=0.8,
        init_belief_std=0.0,
        init_expression_mean=0.9,
        init_expression_std=0.0,
        rng=3,
    )
    m_one.step()
    metrics = compute_model_metrics(m_one)
    assert metrics["private_polarization"] == 0.0
    assert metrics["public_polarization"] == 0.0
    assert metrics["consensus_index"] == 1.0
    assert m_one._node_to_agent[0].public_expression == pytest.approx(
        m_one._node_to_agent[0].private_belief, abs=0.0
    )

    # signal_quality=0.0 -> no forwarding and no belief pull from zero-quality signals
    m_q0 = HiddenDissentModel(
        n_agents=10,
        signal_rate=1.0,
        signal_quality=0.0,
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

    # delta_hop=0.0 -> forwarded packets carry q=0.0 so hop-1 neighbors ignore them and stop BFS
    graph = nx.path_graph(3)  # 0 - 1 - 2
    cfg_dh0 = SimulationConfig(
        n_agents=3,
        signal_rate=1.0,
        signal_quality=0.9,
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
    # Node 0 updates from seed signal; nodes 1 and 2 remain at 0.7 because forwarded q_next == 0.0
    assert m_dh0._node_to_agent[0].private_belief < 0.7
    assert m_dh0._node_to_agent[1].private_belief == pytest.approx(0.7, abs=1e-12)
    assert m_dh0._node_to_agent[2].private_belief == pytest.approx(0.7, abs=1e-12)
    assert all(q == 0.0 for _, _, _, q in m_dh0.last_signal_transfers)

    # signal_ttl=0 -> seed node receives packet, zero edge transfers
    cfg_ttl0 = SimulationConfig(
        n_agents=3,
        signal_rate=1.0,
        signal_quality=0.9,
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
        {"belief_update_mode": "invalid_update"},
        {"stubbornness": -0.1},
        {"stubbornness": 1.1},
        {"social_influence": -0.1},
        {"info_weight": -0.1},
        {"confidence_bound": 0.0},
        {"confidence_bound": 1.1},
        {"dissent_cost": -0.5},
        {"dissent_cost_std": -0.1},
        {"norm_nonlinearity": 0.9},
        {"signal_rate": -0.1},
        {"signal_rate": 1.1},
        {"signal_quality": 1.2},
        {"true_state": -0.2},
        {"signal_noise_scale": -0.1},
        {"belief_noise_std": -0.1},
        {"p_tx": 1.5},
        {"delta_hop": -0.1},
        {"signal_ttl": -1},
        {"signal_seed_mode": "invalid_seed"},
        {"init_belief_mean": 1.2},
        {"init_belief_std": -0.1},
        {"init_expression_mean": -0.1},
        {"init_expression_std": -0.1},
        {"shock_step": 0},
        {"shock_type": "unknown_shock"},
        {"shock_cost_multiplier": -0.1},
        {"shock_rewire_fraction": 1.5},
        {"shock_homophily": -0.1},
    ],
)
def test_simulation_config_validation_rejects_invalid_bounds(bad_kwargs: dict[str, object]) -> None:
    """SimulationConfig raises ValueError on out-of-range or invalid parameter values."""
    with pytest.raises(ValueError):
        SimulationConfig(**bad_kwargs)
