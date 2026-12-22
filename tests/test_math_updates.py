"""Analytical verification of update equations, privacy invariance, and metrics."""

from __future__ import annotations

import math

import networkx as nx
import numpy as np
import pytest

from hidden_dissent.config import SimulationConfig
from hidden_dissent.metrics import (
    bimodality_coefficient,
    cascade_jump_stats,
    compute_model_metrics,
    hysteresis_area,
    norm_salience,
)
from tests.conftest import build_custom_graph_model


def _logit_delta(p: float, delta: float = 1e-4) -> float:
    p_c = min(1.0 - delta, max(delta, p))
    return math.log(p_c / (1.0 - p_c))


def _expit(z: float) -> float:
    return 1.0 / (1.0 + math.exp(-z))


@pytest.mark.parametrize("gamma", [1.0, 4.0])
def test_exact_convex_fj_and_kuran_expression_step(gamma: float) -> None:
    """Verify exact hand-computed convex_fj belief and Kuran expression updates."""
    graph = nx.star_graph(3)  # Hub 0 connected to leaves 1, 2, 3
    cfg = SimulationConfig(
        n_agents=4,
        belief_update_mode="convex_fj",
        stubbornness=0.25,
        social_influence=0.50,
        info_weight=0.80,
        confidence_bound=0.30,
        dissent_cost=2.0,
        dissent_cost_std=0.0,
        norm_nonlinearity=gamma,
        signal_rate=0.0,
        belief_noise_std=0.0,
    )
    # Agent 1: private=0.95 (outside eps), public=0.55 (inside eps from 0.40)
    # Agent 2: private=0.42 (inside eps), public=0.90 (outside eps from 0.40)
    # Agent 3: private=0.10 (outside eps), public=0.65 (inside eps from 0.40)
    model = build_custom_graph_model(
        graph,
        config=cfg,
        initial_beliefs={0: 0.20, 1: 0.95, 2: 0.42, 3: 0.10},
        private_beliefs={0: 0.40, 1: 0.95, 2: 0.42, 3: 0.10},
        public_expressions={0: 0.80, 1: 0.55, 2: 0.90, 3: 0.65},
        influence_weights={0: 1.0, 1: 2.0, 2: 5.0, 3: 1.0},
        dissent_costs={0: 2.0, 1: 2.0, 2: 2.0, 3: 2.0},
        received_signals={0: [(0.10, 0.80), (0.30, 0.40), (0.99, 0.0)]},
    )

    model.agents.do("compute_next_state")
    model.agents.do("commit_next_state")

    # Attention set A_0(t) = {1, 3} based ONLY on public_expression
    e_att = (2.0 * 0.55 + 1.0 * 0.65) / (2.0 + 1.0)
    q_bar = 0.80
    s_bar = (0.80 * 0.10 + 0.40 * 0.30) / (0.80 + 0.40)
    w_anchor, w_self, w_soc, w_info = 0.25, 0.75, 0.50, 0.80 * q_bar
    w_total = w_anchor + w_self + w_soc + w_info
    expected_b = (
        w_anchor * 0.20 + w_self * 0.40 + w_soc * e_att + w_info * s_bar
    ) / w_total

    # Reputational norm averages ALL neighbors {1, 2, 3}
    e_norm = (2.0 * 0.55 + 5.0 * 0.90 + 1.0 * 0.65) / (2.0 + 5.0 + 1.0)
    expected_g = (e_norm**gamma) / (e_norm**gamma + (1.0 - e_norm) ** gamma)
    expected_e = (expected_b + 2.0 * expected_g) / (1.0 + 2.0)

    focal = model._node_to_agent[0]
    assert focal.private_belief == pytest.approx(expected_b, abs=1e-12)
    assert focal.public_expression == pytest.approx(expected_e, abs=1e-12)


def test_exact_step_end_to_end_with_fixed_signal_injection() -> None:
    """Verify full model.step() with deterministic fixed-node signal injection."""
    graph = nx.star_graph(2)  # 0 connected to 1, 2
    cfg = SimulationConfig(
        n_agents=3,
        belief_update_mode="convex_fj",
        stubbornness=0.20,
        social_influence=0.40,
        info_weight=0.50,
        confidence_bound=0.50,
        dissent_cost=1.5,
        norm_nonlinearity=4.0,
        signal_rate=1.0,
        signal_quality=0.80,
        true_state=0.10,
        signal_noise_scale=0.0,
        signal_ttl=0,
        signal_seed_mode="fixed",
        belief_noise_std=0.0,
    )
    model = build_custom_graph_model(
        graph,
        config=cfg,
        initial_beliefs={0: 0.60, 1: 0.50, 2: 0.50},
        private_beliefs={0: 0.60, 1: 0.50, 2: 0.50},
        public_expressions={0: 0.80, 1: 0.70, 2: 0.90},
        influence_weights={0: 1.0, 1: 1.0, 2: 3.0},
    )

    model.step()
    focal = model._node_to_agent[0]

    # Node 0 receives exact signal (0.10, 0.80); both neighbors within eps=0.50 of 0.60
    e_att = (1.0 * 0.70 + 3.0 * 0.90) / 4.0
    w_info = 0.50 * 0.80
    expected_b = (0.20 * 0.60 + 0.80 * 0.60 + 0.40 * e_att + w_info * 0.10) / (
        0.20 + 0.80 + 0.40 + w_info
    )
    expected_e = (expected_b + 1.5 * norm_salience(e_att, 4.0)) / 2.5

    assert focal.private_belief == pytest.approx(expected_b, abs=1e-12)
    assert focal.public_expression == pytest.approx(expected_e, abs=1e-12)
    assert model.last_signal_transfers == []


def test_exact_bayesian_log_odds_step_and_short_circuit() -> None:
    """Verify hand-computed bayesian_log_odds update and zero-weight short-circuiting."""
    graph = nx.star_graph(2)
    cfg = SimulationConfig(
        n_agents=3,
        belief_update_mode="bayesian_log_odds",
        stubbornness=0.25,
        social_influence=0.50,
        info_weight=0.75,
        confidence_bound=0.25,
        dissent_cost=1.0,
        norm_nonlinearity=1.0,
        signal_rate=0.0,
        belief_noise_std=0.0,
    )
    model = build_custom_graph_model(
        graph,
        config=cfg,
        initial_beliefs={0: 0.20, 1: 0.90, 2: 0.10},
        private_beliefs={0: 0.40, 1: 0.90, 2: 0.10},
        public_expressions={0: 0.50, 1: 0.60, 2: 0.95},
        influence_weights={0: 1.0, 1: 2.0, 2: 4.0},
        received_signals={0: [(0.15, 0.80)]},
    )

    model.agents.do("compute_next_state")
    model.agents.do("commit_next_state")

    # Agent 1 (e=0.60) is inside eps=0.25 of b_0=0.40; Agent 2 (e=0.95) is outside
    w_anchor, w_self, w_soc, w_info = 0.25, 0.75, 0.50, 0.75 * 0.80
    z_num = (
        w_anchor * _logit_delta(0.20)
        + w_self * _logit_delta(0.40)
        + w_soc * _logit_delta(0.60)
        + w_info * _logit_delta(0.15)
    )
    expected_b = _expit(z_num / (w_anchor + w_self + w_soc + w_info))
    assert model._node_to_agent[0].private_belief == pytest.approx(expected_b, abs=1e-12)

    # Empty A_i(t) and empty signals with boundary beliefs (0.0 and 1.0) must short-circuit cleanly
    cfg_empty = SimulationConfig(
        n_agents=2,
        belief_update_mode="bayesian_log_odds",
        stubbornness=0.50,
        social_influence=0.50,
        info_weight=0.50,
        confidence_bound=0.10,
        dissent_cost=0.0,
        signal_rate=0.0,
        belief_noise_std=0.0,
    )
    m_empty = build_custom_graph_model(
        nx.path_graph(2),
        config=cfg_empty,
        initial_beliefs={0: 0.0, 1: 1.0},
        private_beliefs={0: 1.0, 1: 0.0},
        public_expressions={0: 0.5, 1: 0.0},
    )
    m_empty.step()
    expected_zero_term = _expit(0.5 * _logit_delta(0.0) + 0.5 * _logit_delta(1.0))
    assert m_empty._node_to_agent[0].private_belief == pytest.approx(
        expected_zero_term, abs=1e-12
    )


def test_norm_salience_analytical_properties() -> None:
    """Verify fixed points, clamping, linearity at gamma=1, and S-shape at gamma>1."""
    for gamma in (1.0, 2.0, 4.0, 10.0):
        assert norm_salience(0.0, gamma) == 0.0
        assert norm_salience(-0.3, gamma) == 0.0
        assert norm_salience(0.5, gamma) == pytest.approx(0.5, abs=1e-15)
        assert norm_salience(1.0, gamma) == 1.0
        assert norm_salience(1.4, gamma) == 1.0

    for m in (0.1, 0.25, 0.4, 0.7, 0.9):
        assert norm_salience(m, 1.0) == pytest.approx(m, abs=1e-15)

    # S-shaped amplification for gamma = 4.0
    assert norm_salience(0.25, 4.0) < 0.25
    assert norm_salience(0.75, 4.0) > 0.75
    assert norm_salience(0.25, 4.0) + norm_salience(0.75, 4.0) == pytest.approx(1.0, abs=1e-15)


@pytest.mark.parametrize("belief_mode", ["convex_fj", "bayesian_log_odds"])
@pytest.mark.parametrize("signal_rate", [0.0, 0.6])
def test_adversarial_privacy_invariance(belief_mode: str, signal_rate: float) -> None:
    """Replacing/permuting neighbors' private beliefs must not alter focal agent's step."""
    graph = nx.complete_graph(5)
    cfg = SimulationConfig(
        n_agents=5,
        belief_update_mode=belief_mode,
        stubbornness=0.25,
        social_influence=0.45,
        info_weight=0.60,
        confidence_bound=0.40,
        dissent_cost=2.5,
        norm_nonlinearity=4.0,
        signal_rate=signal_rate,
        signal_quality=0.80,
        true_state=0.15,
        signal_noise_scale=0.20,
        belief_noise_std=0.0,
    )
    init_b_a = {0: 0.35, 1: 0.10, 2: 0.25, 3: 0.80, 4: 0.95}
    priv_b_a = {0: 0.40, 1: 0.15, 2: 0.30, 3: 0.75, 4: 0.90}
    pub_e = {0: 0.85, 1: 0.20, 2: 0.45, 3: 0.70, 4: 0.95}
    weights = {0: 1.0, 1: 1.5, 2: 2.0, 3: 0.5, 4: 3.0}

    # Adversarially scramble all neighbors' private and initial beliefs in model B
    init_b_b = {0: 0.35, 1: 0.99, 2: 0.01, 3: 0.05, 4: 0.45}
    priv_b_b = {0: 0.40, 1: 0.98, 2: 0.02, 3: 0.00, 4: 0.41}

    model_a = build_custom_graph_model(
        graph,
        config=cfg,
        rng=123,
        initial_beliefs=init_b_a,
        private_beliefs=priv_b_a,
        public_expressions=pub_e,
        influence_weights=weights,
    )
    model_b = build_custom_graph_model(
        graph,
        config=cfg,
        rng=123,
        initial_beliefs=init_b_b,
        private_beliefs=priv_b_b,
        public_expressions=pub_e,
        influence_weights=weights,
    )

    model_a.step()
    model_b.step()

    focal_a = model_a._node_to_agent[0]
    focal_b = model_b._node_to_agent[0]
    assert focal_a.private_belief == pytest.approx(focal_b.private_belief, abs=0.0)
    assert focal_a.public_expression == pytest.approx(focal_b.public_expression, abs=0.0)


def test_synchronous_two_phase_agent_order_invariance() -> None:
    """Two-phase compute/commit execution is invariant to agent iteration order."""
    graph = nx.erdos_renyi_graph(12, 0.4, seed=7)
    cfg = SimulationConfig(
        n_agents=12,
        stubbornness=0.20,
        social_influence=0.50,
        info_weight=0.50,
        confidence_bound=0.50,
        dissent_cost=2.0,
        norm_nonlinearity=4.0,
        signal_rate=0.0,
        belief_noise_std=0.0,
    )
    rng = np.random.default_rng(99)
    priv = {i: float(rng.uniform(0.0, 1.0)) for i in range(12)}
    pub = {i: float(rng.uniform(0.0, 1.0)) for i in range(12)}
    wts = {i: float(rng.uniform(0.5, 3.0)) for i in range(12)}

    model_fwd = build_custom_graph_model(
        graph,
        config=cfg,
        private_beliefs=priv,
        public_expressions=pub,
        influence_weights=wts,
    )
    model_rev = build_custom_graph_model(
        graph,
        config=cfg,
        private_beliefs=priv,
        public_expressions=pub,
        influence_weights=wts,
    )

    # Forward order via model.step()
    model_fwd.step()

    # Reverse order for both compute and commit phases
    rev_agents = list(reversed(list(model_rev.agents)))
    for agent in rev_agents:
        agent.compute_next_state()
    for agent in rev_agents:
        agent.commit_next_state()

    for node_id in range(12):
        a_fwd = model_fwd._node_to_agent[node_id]
        a_rev = model_rev._node_to_agent[node_id]
        assert a_fwd.private_belief == pytest.approx(a_rev.private_belief, abs=0.0)
        assert a_fwd.public_expression == pytest.approx(a_rev.public_expression, abs=0.0)


def test_metrics_unit_calculations() -> None:
    """Verify compute_model_metrics, bimodality_coefficient, hysteresis_area, cascade_jump_stats."""
    graph = nx.complete_graph(4)
    model = build_custom_graph_model(
        graph,
        # Majority public mean = (0.8 + 0.8 + 0.5 + 0.1)/4 = 0.55 >= 0.5 -> maj_sign = +1
        # Hidden dissenters (b < 0.5 and e >= 0.5): node 0 (b=0.2, e=0.8) and node 2 (b=0.4, e=0.5)
        # Note node 1 has b=0.5 -> sgn0(0.0) = +1 (not dissenting), node 3 has e=0.1 < 0.5
        private_beliefs={0: 0.2, 1: 0.5, 2: 0.4, 3: 0.9},
        public_expressions={0: 0.8, 1: 0.8, 2: 0.5, 3: 0.1},
    )
    model.last_signal_transfers = [(0, 1, 0.2, 0.8), (1, 2, 0.2, 0.68)]

    metrics = compute_model_metrics(model)
    b = np.array([0.2, 0.5, 0.4, 0.9])
    e = np.array([0.8, 0.8, 0.5, 0.1])

    assert metrics["mean_private_belief"] == pytest.approx(float(np.mean(b)), abs=1e-12)
    assert metrics["mean_public_expression"] == pytest.approx(float(np.mean(e)), abs=1e-12)
    assert metrics["mean_falsification_gap"] == pytest.approx(float(np.mean(np.abs(e - b))), abs=1e-12)
    assert metrics["signed_falsification_bias"] == pytest.approx(float(np.mean(e) - np.mean(b)), abs=1e-12)
    assert metrics["private_polarization"] == pytest.approx(float(np.std(b, ddof=0)), abs=1e-12)
    assert metrics["public_polarization"] == pytest.approx(float(np.std(e, ddof=0)), abs=1e-12)
    assert metrics["consensus_index"] == pytest.approx(
        max(0.0, 1.0 - 4.0 * float(np.var(e, ddof=0))), abs=1e-12
    )
    assert metrics["hidden_dissent_fraction"] == pytest.approx(0.5, abs=1e-12)
    assert metrics["signal_transfer_count"] == 2.0

    # Bimodality coefficient: symmetric two-point distribution has g1=0, g2=-2 -> BC = 1.0
    assert bimodality_coefficient([0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0]) == pytest.approx(
        1.0, abs=1e-12
    )
    # Normal-like unimodal distribution has BC < 5/9
    unimodal = np.linspace(-1.0, 1.0, 100)
    # Uniform has g2 = -1.2 -> BC = 1 / 1.8 = 5/9; peaked unimodal has BC < 5/9
    peaked = np.array([0.0] * 10 + [-0.1, 0.1] * 5 + [-1.0, 1.0])
    assert bimodality_coefficient(peaked) < 5.0 / 9.0
    assert bimodality_coefficient(unimodal) == pytest.approx(5.0 / 9.0, abs=0.02)

    # Hysteresis area (unsorted x values should be sorted internally)
    area = hysteresis_area([2.0, 0.0, 1.0], [0.8, 0.2, 0.8], [0.2, 0.2, 0.2])
    # x=0 -> diff=0.0, x=1 -> diff=0.6, x=2 -> diff=0.6 => 0.5*(0+0.6)*1 + 0.5*(0.6+0.6)*1 = 0.9
    assert area == pytest.approx(0.9, abs=1e-12)
    assert hysteresis_area([1.0], [0.5], [0.2]) == 0.0

    # Cascade jump stats
    stats = cascade_jump_stats([0.85, 0.80, 0.30, 0.25])
    assert stats["max_cascade_velocity"] == pytest.approx(0.50, abs=1e-12)
    assert stats["total_net_change"] == pytest.approx(-0.60, abs=1e-12)
    assert stats["peak_step"] == 1.0
    assert cascade_jump_stats([0.5]) == {
        "max_cascade_velocity": 0.0,
        "total_net_change": 0.0,
        "peak_step": 0.0,
    }
