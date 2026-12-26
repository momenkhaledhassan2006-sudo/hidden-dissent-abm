"""Analytical verification of update equations, heterogeneous influence, diffusion, privacy, and metrics."""

from __future__ import annotations

import math

import networkx as nx
import numpy as np
import pytest

from hidden_dissent.agent import compute_directed_potentials
from hidden_dissent.config import SimulationConfig
from hidden_dissent.metrics import (
    bimodality_coefficient,
    cascade_jump_stats,
    compute_hidden_dissent_at_threshold,
    compute_model_metrics,
    hysteresis_area,
    network_segregation_assortativity,
    norm_salience,
    slope_matched_logistic_kappa,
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


@pytest.mark.parametrize("agg", ["exponential", "additive"])
def test_exact_heterogeneous_epistemic_normative_potentials_and_asymmetric_trust(
    agg: str,
) -> None:
    """Verify hand-calculated alpha_ep, alpha_norm, asymmetric trust, and ep/norm split."""
    graph = nx.star_graph(3)  # Hub 0 connected to leaves 1, 2, 3
    cfg = SimulationConfig(
        n_agents=4,
        influence_mode="heterogeneous",
        influence_aggregation=agg,
        age_effect_mode="positive",
        beta_age_ep=0.4,
        beta_experience_ep=1.2,
        beta_trust_ep=1.5,
        beta_relationship_ep=0.2,
        beta_centrality_ep=0.3,
        beta_age_norm=1.1,
        beta_experience_norm=0.1,
        beta_trust_norm=0.2,
        beta_relationship_norm=1.4,
        beta_centrality_norm=0.8,
        stubbornness=0.20,
        social_influence=0.50,
        info_weight=0.0,
        confidence_bound=0.40,
        dissent_cost=2.0,
        norm_nonlinearity=1.0,
        norm_salience_mode="hill",
        signal_rate=0.0,
        belief_noise_std=0.0,
    )
    ages = {0: 0.3, 1: 0.2, 2: 0.8, 3: 0.6}
    experiences = {0: 0.5, 1: 0.9, 2: 0.1, 3: 0.7}
    centralities = {0: 1.0, 1: 0.3, 2: 0.9, 3: 0.5}
    susceptibilities = {0: 1.2, 1: 1.0, 2: 1.0, 3: 1.0}
    # Asymmetric directed trust: T_{0,1} = 0.9 (edge 1->0) vs T_{1,0} = 0.1 (edge 0->1)
    trusts = {
        (1, 0): 0.9,
        (0, 1): 0.1,
        (2, 0): 0.2,
        (0, 2): 0.8,
        (3, 0): 0.4,
        (0, 3): 0.6,
    }
    rel_strengths = {
        (1, 0): 0.2,
        (0, 1): 0.2,
        (2, 0): 0.9,
        (0, 2): 0.9,
        (3, 0): 0.5,
        (0, 3): 0.5,
    }

    model = build_custom_graph_model(
        graph,
        config=cfg,
        initial_beliefs={0: 0.30, 1: 0.50, 2: 0.50, 3: 0.50},
        private_beliefs={0: 0.40, 1: 0.50, 2: 0.50, 3: 0.50},
        public_expressions={0: 0.70, 1: 0.30, 2: 0.90, 3: 0.75},
        ages=ages,
        experiences=experiences,
        centralities=centralities,
        susceptibilities=susceptibilities,
        trusts=trusts,
        relationship_strengths=rel_strengths,
    )

    a0 = model._node_to_agent[0]
    a1 = model._node_to_agent[1]
    # Directed trust asymmetry must yield distinct potentials for 1->0 vs 0->1
    v_1_to_0 = compute_directed_potentials(a0, a1, model.relationship_graph, cfg)
    v_0_to_1 = compute_directed_potentials(a1, a0, model.relationship_graph, cfg)
    assert v_1_to_0 != v_0_to_1

    # Hand-compute potentials v_ep and v_norm for j in {1, 2, 3} -> receiver 0
    v_ep: dict[int, float] = {}
    v_norm: dict[int, float] = {}
    for j in (1, 2, 3):
        s_ep = (
            0.4 * ages[j]
            + 1.2 * experiences[j]
            + 1.5 * trusts[(j, 0)]
            + 0.2 * rel_strengths[(j, 0)]
            + 0.3 * centralities[j]
        )
        s_norm = (
            1.1 * ages[j]
            + 0.1 * experiences[j]
            + 0.2 * trusts[(j, 0)]
            + 1.4 * rel_strengths[(j, 0)]
            + 0.8 * centralities[j]
        )
        if agg == "exponential":
            v_ep[j] = math.exp(s_ep)
            v_norm[j] = math.exp(s_norm)
        else:
            v_ep[j] = max(1e-6, 1.0 + s_ep)
            v_norm[j] = max(1e-6, 1.0 + s_norm)
        assert compute_directed_potentials(a0, model._node_to_agent[j], model.relationship_graph, cfg) == pytest.approx(
            (v_ep[j], v_norm[j]), abs=1e-12
        )

    model.step()

    # Attention set for agent 0 (b_0=0.40, eps=0.40):
    # j=1: |0.30 - 0.40| = 0.10 <= 0.40 (in)
    # j=2: |0.90 - 0.40| = 0.50 >  0.40 (out)
    # j=3: |0.75 - 0.40| = 0.35 <= 0.40 (in)
    alpha_ep_1 = v_ep[1] / (v_ep[1] + v_ep[3])
    alpha_ep_3 = v_ep[3] / (v_ep[1] + v_ep[3])
    assert alpha_ep_1 + alpha_ep_3 == pytest.approx(1.0, abs=1e-12)
    e_att = alpha_ep_1 * 0.30 + alpha_ep_3 * 0.75

    w_soc = susceptibilities[0] * 0.50
    expected_b = (0.20 * 0.30 + 0.80 * 0.40 + w_soc * e_att) / (1.0 + w_soc)

    # Normative set is all neighbors {1, 2, 3}
    norm_sum = v_norm[1] + v_norm[2] + v_norm[3]
    alpha_norm = {j: v_norm[j] / norm_sum for j in (1, 2, 3)}
    assert sum(alpha_norm.values()) == pytest.approx(1.0, abs=1e-12)
    e_norm = alpha_norm[1] * 0.30 + alpha_norm[2] * 0.90 + alpha_norm[3] * 0.75
    expected_e = (expected_b + 2.0 * e_norm) / 3.0

    assert a0.private_belief == pytest.approx(expected_b, abs=1e-12)
    assert a0.public_expression == pytest.approx(expected_e, abs=1e-12)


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
        info_accuracy=0.80,
        base_source_credibility=0.80,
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

    # Node 0 receives exact signal (0.10, 0.80) using base_source_credibility
    e_att = (1.0 * 0.70 + 3.0 * 0.90) / 4.0
    w_info = 0.50 * 0.80
    expected_b = (0.20 * 0.60 + 0.80 * 0.60 + 0.40 * e_att + w_info * 0.10) / (
        0.20 + 0.80 + 0.40 + w_info
    )
    expected_e = (expected_b + 1.5 * norm_salience(e_att, 4.0)) / 2.5

    assert focal.private_belief == pytest.approx(expected_b, abs=1e-12)
    assert focal.public_expression == pytest.approx(expected_e, abs=1e-12)
    assert model.last_signal_transfers == []


def test_decoupled_information_diffusion_trust_credibility_ties_and_relaxation() -> None:
    """Verify decoupled diffusion: seed kappa_0, untrusted accurate vs trusted inaccurate,
    weak/strong tie transmission, and best-weight relaxation BFS."""
    # 1. Seed uses base_source_credibility (kappa_0), not kappa_u(X_u);
    #    hop-1 uses (1-omega_T)*kappa_curr + omega_T*T_{nbr, curr}
    path = nx.path_graph(2)  # 0 - 1
    cfg_seed = SimulationConfig(
        n_agents=2,
        signal_rate=1.0,
        signal_seed_mode="fixed",  # seeds node 0
        info_accuracy=1.0,
        signal_noise_scale=0.0,
        true_state=0.10,
        base_source_credibility=0.60,
        credibility_experience_weight=1.0,  # kappa_j = X_j on relay
        info_trust_weight=0.25,
        p_tx=1.0,
        delta_hop=0.80,
        signal_ttl=1,
        info_weight=1.0,
        social_influence=0.0,
        stubbornness=0.0,
    )
    m_seed = build_custom_graph_model(
        path,
        config=cfg_seed,
        private_beliefs={0: 0.90, 1: 0.90},
        experiences={0: 0.20, 1: 0.95},
        trusts={(0, 1): 0.80, (1, 0): 0.10},
    )
    m_seed.step()
    # Seed 0 packet weight = kappa_0 = 0.60 (even though X_0 = 0.20 and phi_X = 1.0)
    assert len(m_seed._node_to_agent[0].received_signals) == 1
    assert m_seed._node_to_agent[0].received_signals[0] == pytest.approx(
        (0.10, 0.60), abs=1e-12
    )
    # Relay 0 -> 1: delta_hop * ((1 - 0.25) * kappa_0_agent + 0.25 * T_{1,0})
    # where kappa_0_agent = 0.20 and T_{1,0} = trusts[(0, 1)] = 0.80
    expected_r_01 = 0.80 * (0.75 * 0.20 + 0.25 * 0.80)
    assert len(m_seed._node_to_agent[1].received_signals) == 1
    assert m_seed._node_to_agent[1].received_signals[0] == pytest.approx(
        (0.10, expected_r_01), abs=1e-12
    )

    # 2. Accurate signal from untrusted source (omega_T=1, T=0) vs inaccurate from trusted source
    cfg_untrusted_acc = SimulationConfig(
        n_agents=2,
        signal_rate=1.0,
        signal_seed_mode="fixed",
        info_accuracy=1.0,
        signal_noise_scale=0.35,
        true_state=0.10,
        info_trust_weight=1.0,
        p_tx=1.0,
        delta_hop=0.90,
        signal_ttl=1,
        info_weight=1.0,
        social_influence=0.0,
        stubbornness=0.0,
    )
    m_untrusted = build_custom_graph_model(
        path,
        config=cfg_untrusted_acc,
        private_beliefs={0: 0.80, 1: 0.80},
        trusts={(0, 1): 0.0, (1, 0): 1.0},
    )
    m_untrusted.step()
    # Node 1 receives signal with weight 0.0 -> ignores accurate signal completely
    assert m_untrusted._node_to_agent[1].received_signals == []
    assert m_untrusted._node_to_agent[1].private_belief == pytest.approx(0.80, abs=1e-12)

    cfg_trusted_inacc = SimulationConfig(
        n_agents=2,
        signal_rate=1.0,
        signal_seed_mode="fixed",
        info_accuracy=0.0,
        signal_noise_scale=0.40,
        true_state=0.10,
        info_trust_weight=1.0,
        p_tx=1.0,
        delta_hop=0.90,
        signal_ttl=1,
        info_weight=1.0,
        social_influence=0.0,
        stubbornness=0.0,
    )
    m_trusted = build_custom_graph_model(
        path,
        config=cfg_trusted_inacc,
        rng=7,
        private_beliefs={0: 0.80, 1: 0.80},
        trusts={(0, 1): 1.0, (1, 0): 0.0},
    )
    m_trusted.step()
    # Node 1 receives noisy signal with r=0.90 and shifts belief toward noisy packet
    assert len(m_trusted._node_to_agent[1].received_signals) == 1
    sig_val, sig_w = m_trusted._node_to_agent[1].received_signals[0]
    assert sig_w == pytest.approx(0.90, abs=1e-12)
    expected_b1 = (0.80 + 0.90 * sig_val) / (1.0 + 0.90)
    assert m_trusted._node_to_agent[1].private_belief == pytest.approx(expected_b1, abs=1e-12)

    # 3. Weak vs strong tie transmission (tx_relationship_weight theta_R)
    # With p_tx=0.5, theta_R=1.0: R=0 -> p=0.0 (never transmits), R=1 -> p=1.0 (always transmits)
    cfg_tie = SimulationConfig(
        n_agents=3,
        signal_rate=1.0,
        signal_seed_mode="fixed",
        p_tx=0.5,
        tx_relationship_weight=1.0,
        signal_ttl=1,
        info_weight=1.0,
    )
    star2 = nx.star_graph(2)  # 0-1, 0-2
    m_tie = build_custom_graph_model(
        star2,
        config=cfg_tie,
        relationship_strengths={(0, 1): 0.0, (1, 0): 0.0, (0, 2): 1.0, (2, 0): 1.0},
    )
    m_tie.step()
    assert m_tie._node_to_agent[1].received_signals == []
    assert len(m_tie._node_to_agent[2].received_signals) == 1

    # 4. Best-weight relaxation BFS: trusted 2-hop path (0 -> 2 -> 3) beats untrusted lower-ID 1-hop path (0 -> 3)
    diamond = nx.Graph()
    diamond.add_edges_from([(0, 1), (0, 2), (1, 3), (2, 3)])
    cfg_bfs = SimulationConfig(
        n_agents=4,
        signal_rate=1.0,
        signal_seed_mode="fixed",
        info_accuracy=1.0,
        signal_noise_scale=0.0,
        true_state=0.20,
        info_trust_weight=1.0,
        p_tx=1.0,
        delta_hop=0.80,
        signal_ttl=2,
        info_weight=1.0,
    )
    # Path 0 -> 1 -> 3: T_{3,0} = 0.05 via direct? Make direct edge (0, 3) vs (0 -> 2 -> 3)!
    g_relax = nx.Graph()
    g_relax.add_edges_from([(0, 3), (0, 2), (2, 3), (0, 1)])
    m_relax = build_custom_graph_model(
        g_relax,
        config=cfg_bfs,
        trusts={
            (0, 1): 0.01,
            (0, 2): 0.90,
            (0, 3): 0.10,  # 1-hop weight: 0.80 * 0.10 = 0.08
            (2, 3): 0.95,  # 2-hop weight: 0.80^2 * 0.95 = 0.608 > 0.08
        },
    )
    m_relax.step()
    # Node 3 must retain the higher-weight 2-hop packet (0.608) rather than 1-hop (0.08)
    assert len(m_relax._node_to_agent[3].received_signals) == 1
    assert m_relax._node_to_agent[3].received_signals[0] == pytest.approx(
        (0.20, 0.80 * 0.80 * 0.95), abs=1e-12
    )


def test_exact_weighted_logit_pooling_step_and_short_circuit() -> None:
    """Verify hand-computed weighted_logit_pooling update and zero-weight short-circuiting."""
    graph = nx.star_graph(2)
    cfg = SimulationConfig(
        n_agents=3,
        belief_update_mode="weighted_logit_pooling",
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
        belief_update_mode="weighted_logit_pooling",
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


def test_norm_salience_hill_and_logistic_properties() -> None:
    """Verify fixed points, clamping, exact linear limit at gamma=1, and slope-matched midpoint derivative."""
    for mode in ("hill", "logistic"):
        for gamma in (1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 8.0, 10.0):
            assert norm_salience(0.0, gamma, mode=mode) == pytest.approx(0.0, abs=1e-15)
            assert norm_salience(-0.3, gamma, mode=mode) == pytest.approx(0.0, abs=1e-15)
            assert norm_salience(0.5, gamma, mode=mode) == pytest.approx(0.5, abs=1e-15)
            assert norm_salience(1.0, gamma, mode=mode) == pytest.approx(1.0, abs=1e-15)
            assert norm_salience(1.4, gamma, mode=mode) == pytest.approx(1.0, abs=1e-15)
            # Odd symmetry around (0.5, 0.5)
            assert norm_salience(0.25, gamma, mode=mode) + norm_salience(
                0.75, gamma, mode=mode
            ) == pytest.approx(1.0, abs=1e-15)

        # Exact linear identity g_1(m) = m for both Hill and slope-matched Logistic
        for m in (0.1, 0.25, 0.4, 0.7, 0.9):
            assert norm_salience(m, 1.0, mode=mode) == pytest.approx(m, abs=1e-15)

        # S-shaped amplification for gamma = 4.0 in both modes
        assert norm_salience(0.25, 4.0, mode=mode) < 0.25
        assert norm_salience(0.75, 4.0, mode=mode) > 0.75

    # Exact slope-matching verification at m = 0.5 via central finite difference
    h = 1e-6
    assert slope_matched_logistic_kappa(1.0) == 0.0
    for gamma in (1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 8.0):
        hill_slope = (
            norm_salience(0.5 + h, gamma, mode="hill")
            - norm_salience(0.5 - h, gamma, mode="hill")
        ) / (2.0 * h)
        log_slope = (
            norm_salience(0.5 + h, gamma, mode="logistic")
            - norm_salience(0.5 - h, gamma, mode="logistic")
        ) / (2.0 * h)
        assert hill_slope == pytest.approx(gamma, rel=1e-6)
        assert log_slope == pytest.approx(gamma, rel=1e-6)
        assert log_slope == pytest.approx(hill_slope, rel=1e-6)
        if gamma > 1.0:
            kappa = slope_matched_logistic_kappa(gamma)
            u = 0.25 * kappa
            assert (u / math.tanh(u)) == pytest.approx(gamma, abs=1e-12)


def test_relationship_weight_normalisation_and_scale_invariance() -> None:
    """Epistemic and normative weights sum to 1 and are invariant to uniform potential scaling."""
    graph = nx.star_graph(3)
    cfg = SimulationConfig(
        n_agents=4,
        influence_mode="heterogeneous",
        beta_trust_ep=1.2,
        beta_relationship_ep=0.8,
        beta_trust_norm=0.6,
        beta_relationship_norm=1.4,
        confidence_bound=1.0,
        dissent_cost=2.0,
        norm_nonlinearity=1.0,
        signal_rate=0.0,
    )
    m_base = build_custom_graph_model(
        graph,
        config=cfg,
        private_beliefs={0: 0.3, 1: 0.4, 2: 0.5, 3: 0.6},
        public_expressions={0: 0.5, 1: 0.2, 2: 0.6, 3: 0.9},
        influence_weights={0: 1.0, 1: 1.0, 2: 1.0, 3: 1.0},
        trusts={(1, 0): 0.9, (2, 0): 0.4, (3, 0): 0.1, (0, 1): 0.2, (0, 2): 0.7, (0, 3): 0.8},
        relationship_strengths={
            (1, 0): 0.2, (0, 1): 0.2,
            (2, 0): 0.8, (0, 2): 0.8,
            (3, 0): 0.5, (0, 3): 0.5,
        },
    )
    m_scaled = build_custom_graph_model(
        graph,
        config=cfg,
        private_beliefs={0: 0.3, 1: 0.4, 2: 0.5, 3: 0.6},
        public_expressions={0: 0.5, 1: 0.2, 2: 0.6, 3: 0.9},
        influence_weights={0: 7.5, 1: 7.5, 2: 7.5, 3: 7.5},
        trusts={(1, 0): 0.9, (2, 0): 0.4, (3, 0): 0.1, (0, 1): 0.2, (0, 2): 0.7, (0, 3): 0.8},
        relationship_strengths={
            (1, 0): 0.2, (0, 1): 0.2,
            (2, 0): 0.8, (0, 2): 0.8,
            (3, 0): 0.5, (0, 3): 0.5,
        },
    )
    # Verify normalized shares sum to 1.0
    a0 = m_base._node_to_agent[0]
    pots = [
        compute_directed_potentials(a0, m_base._node_to_agent[j], m_base.relationship_graph, cfg)
        for j in (1, 2, 3)
    ]
    ep_sum = sum(p[0] for p in pots)
    norm_sum = sum(p[1] for p in pots)
    assert sum(p[0] / ep_sum for p in pots) == pytest.approx(1.0, abs=1e-12)
    assert sum(p[1] / norm_sum for p in pots) == pytest.approx(1.0, abs=1e-12)

    # Uniform multiplicative scaling of baseline weights leaves updates invariant
    m_base.step()
    m_scaled.step()
    assert m_base._node_to_agent[0].private_belief == pytest.approx(
        m_scaled._node_to_agent[0].private_belief, abs=1e-12
    )
    assert m_base._node_to_agent[0].public_expression == pytest.approx(
        m_scaled._node_to_agent[0].public_expression, abs=1e-12
    )


def test_belief_estimation_error_mae_and_rmse() -> None:
    """Verify exact belief_mae and belief_rmse against true_state and RMSE >= MAE."""
    graph = nx.complete_graph(4)
    cfg = SimulationConfig(
        n_agents=4,
        true_state=0.20,
        signal_rate=1.0,
        info_accuracy=1.0,
        signal_noise_scale=0.0,
        info_weight=0.80,
        social_influence=0.0,
        stubbornness=0.0,
        dissent_cost=0.0,
    )
    model = build_custom_graph_model(
        graph,
        config=cfg,
        private_beliefs={0: 0.20, 1: 0.40, 2: 0.60, 3: 1.00},
        public_expressions={0: 0.20, 1: 0.40, 2: 0.60, 3: 1.00},
    )
    m0 = compute_model_metrics(model)
    errs = np.array([0.0, 0.2, 0.4, 0.8])
    assert m0["belief_mae"] == pytest.approx(float(np.mean(errs)), abs=1e-12)
    assert m0["belief_rmse"] == pytest.approx(float(np.sqrt(np.mean(errs**2))), abs=1e-12)
    assert m0["belief_rmse"] > m0["belief_mae"]

    # After noiseless accurate signals around true_state=0.20, both MAE and RMSE strictly decrease
    for _ in range(5):
        model.step()
    m5 = compute_model_metrics(model)
    assert m5["belief_mae"] < m0["belief_mae"]
    assert m5["belief_rmse"] < m0["belief_rmse"]
    assert m5["belief_rmse"] >= m5["belief_mae"] - 1e-12


def test_subjective_attitude_scenarios_return_nan_for_estimation_error_and_downstream_handles_nan() -> None:
    """When signal_rate == 0 or info_weight == 0, belief_mae/belief_rmse are NaN and downstream summaries stay NaN."""
    import pandas as pd

    from hidden_dissent.analysis import compare_matched_conditions, summarize_across_seeds
    from hidden_dissent.model import HiddenDissentModel

    # 1. Canonical subjective-attitude scenarios (signal_rate=0, info_weight=0)
    for scen in ("social_influence", "conformity_dissent"):
        m = HiddenDissentModel(scenario=scen, n_agents=20, rng=42)
        met0 = compute_model_metrics(m)
        assert math.isnan(met0["belief_mae"])
        assert math.isnan(met0["belief_rmse"])
        m.step()
        met1 = compute_model_metrics(m)
        assert math.isnan(met1["belief_mae"])
        assert math.isnan(met1["belief_rmse"])

    # 2. Only one of signal_rate or info_weight active -> still subjective-attitude (NaN)
    for sr, iw in ((0.0, 0.6), (0.3, 0.0)):
        m = HiddenDissentModel(n_agents=10, signal_rate=sr, info_weight=iw, rng=7)
        met = compute_model_metrics(m)
        assert math.isnan(met["belief_mae"])
        assert math.isnan(met["belief_rmse"])

    # 3. Mid-run info_access shock activating estimation transitions NaN -> finite
    m_shock = HiddenDissentModel(
        n_agents=12,
        signal_rate=0.0,
        info_weight=0.6,
        shock_step=2,
        shock_type="info_access",
        shock_signal_rate=0.5,
        shock_info_accuracy=0.9,
        rng=9,
    )
    assert math.isnan(compute_model_metrics(m_shock)["belief_mae"])
    m_shock.step()
    assert math.isnan(compute_model_metrics(m_shock)["belief_mae"])
    m_shock.step()  # shock fires at step 2 -> _active_signal_rate becomes 0.5
    met_post = compute_model_metrics(m_shock)
    assert math.isfinite(met_post["belief_mae"])
    assert math.isfinite(met_post["belief_rmse"])

    # 4. Downstream analyses do not manufacture estimation errors from NaNs
    rows = []
    for cond in ("equal", "heterogeneous"):
        for seed in (10, 11, 12):
            m = HiddenDissentModel(
                scenario="conformity_dissent",
                n_agents=15,
                influence_mode="uniform" if cond == "equal" else "heterogeneous",
                beta_trust_ep=0.0 if cond == "equal" else 1.0,
                rng=seed,
            )
            m.step()
            met = compute_model_metrics(m)
            rows.append({"condition": cond, "seed": seed, **met})
    df = pd.DataFrame(rows)

    summary = summarize_across_seeds(
        df,
        group_cols=["condition"],
        metric_cols=["mean_falsification_gap", "belief_mae", "belief_rmse"],
    )
    assert summary["belief_mae_mean"].isna().all()
    assert summary["belief_rmse_mean"].isna().all()
    assert summary["mean_falsification_gap_mean"].notna().all()

    matched = compare_matched_conditions(
        df,
        condition_col="condition",
        baseline_val="equal",
        compare_val="heterogeneous",
        metric_cols=["mean_falsification_gap", "belief_mae", "belief_rmse"],
    )
    assert list(matched["metric"]) == ["mean_falsification_gap"]


@pytest.mark.parametrize("belief_mode", ["convex_fj", "weighted_logit_pooling"])
@pytest.mark.parametrize("signal_rate", [0.0, 0.6])
@pytest.mark.parametrize("influence_mode", ["uniform", "heterogeneous"])
def test_adversarial_privacy_invariance(
    belief_mode: str, signal_rate: float, influence_mode: str
) -> None:
    """Replacing/permuting neighbors' private beliefs must not alter focal agent's step."""
    graph = nx.complete_graph(5)
    cfg = SimulationConfig(
        n_agents=5,
        influence_mode=influence_mode,
        age_effect_mode="positive",
        beta_age_ep=0.8,
        beta_experience_ep=1.0,
        beta_trust_ep=1.2,
        beta_relationship_norm=1.1,
        beta_centrality_norm=0.7,
        belief_update_mode=belief_mode,
        stubbornness=0.25,
        social_influence=0.45,
        info_weight=0.60,
        confidence_bound=0.40,
        dissent_cost=2.5,
        norm_nonlinearity=4.0,
        signal_rate=signal_rate,
        info_accuracy=0.80,
        base_source_credibility=0.80,
        credibility_experience_weight=0.5,
        info_trust_weight=0.5,
        tx_relationship_weight=0.4,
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


@pytest.mark.parametrize("influence_mode", ["uniform", "heterogeneous"])
def test_synchronous_two_phase_agent_order_invariance(influence_mode: str) -> None:
    """Two-phase compute/commit execution is invariant to agent iteration order."""
    graph = nx.erdos_renyi_graph(12, 0.4, seed=7)
    cfg = SimulationConfig(
        n_agents=12,
        influence_mode=influence_mode,
        age_effect_mode="inverted_u",
        beta_age_ep=0.7,
        beta_experience_ep=1.0,
        beta_trust_ep=0.9,
        beta_relationship_norm=1.1,
        beta_centrality_norm=0.5,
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
        rng=55,
        private_beliefs=priv,
        public_expressions=pub,
        influence_weights=wts,
    )
    model_rev = build_custom_graph_model(
        graph,
        config=cfg,
        rng=55,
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


def test_metrics_unit_calculations_and_v2_distinctions() -> None:
    """Verify v2 metrics: concentration at 0.5, bipolarity vs spread, directional agreement,
    threshold sensitivity, belief shift, community gap, exposure, and assortativity."""
    graph = nx.complete_graph(4)
    model = build_custom_graph_model(
        graph,
        initial_beliefs={0: 0.1, 1: 0.6, 2: 0.3, 3: 0.8},
        private_beliefs={0: 0.2, 1: 0.5, 2: 0.4, 3: 0.9},
        public_expressions={0: 0.8, 1: 0.8, 2: 0.5, 3: 0.1},
        blocks={0: 0, 1: 0, 2: 1, 3: 1},
        received_signals={0: [(0.2, 0.8)], 1: [(0.2, 0.6)]},
    )
    model.last_signal_transfers = [(0, 1, 0.2, 0.8), (1, 2, 0.2, 0.68)]

    metrics = compute_model_metrics(model)
    b0 = np.array([0.1, 0.6, 0.3, 0.8])
    b = np.array([0.2, 0.5, 0.4, 0.9])
    e = np.array([0.8, 0.8, 0.5, 0.1])

    assert metrics["mean_private_belief"] == pytest.approx(float(np.mean(b)), abs=1e-12)
    assert metrics["mean_public_expression"] == pytest.approx(float(np.mean(e)), abs=1e-12)
    assert metrics["mean_falsification_gap"] == pytest.approx(float(np.mean(np.abs(e - b))), abs=1e-12)
    assert metrics["signed_falsification_bias"] == pytest.approx(float(np.mean(e) - np.mean(b)), abs=1e-12)
    assert metrics["private_dispersion"] == pytest.approx(float(np.std(b, ddof=0)), abs=1e-12)
    assert metrics["public_dispersion"] == pytest.approx(float(np.std(e, ddof=0)), abs=1e-12)
    assert metrics["public_expression_concentration"] == pytest.approx(
        max(0.0, 1.0 - 4.0 * float(np.var(e, ddof=0))), abs=1e-12
    )
    # Two-camp bipolarity: neg={0.2, 0.4} (f=0.5, mean=0.3), pos={0.5, 0.9} (f=0.5, mean=0.7)
    assert metrics["private_bipolarity"] == pytest.approx(
        4.0 * 0.5 * 0.5 * ((0.7 - 0.3) ** 2), abs=1e-12
    )
    # Directional agreement: node 0 (-,+), node 1 (+,+), node 2 (-,+), node 3 (+,-) -> 1/4 = 0.25
    assert metrics["directional_agreement"] == pytest.approx(0.25, abs=1e-12)
    assert metrics["hidden_dissent_fraction"] == pytest.approx(0.5, abs=1e-12)
    assert metrics["mean_belief_shift"] == pytest.approx(float(np.mean(np.abs(b - b0))), abs=1e-12)
    # Block 0 mean = (0.2 + 0.5)/2 = 0.35; Block 1 mean = (0.4 + 0.9)/2 = 0.65 -> gap = 0.30
    assert metrics["community_belief_gap"] == pytest.approx(0.30, abs=1e-12)
    assert metrics["signal_transfer_count"] == 2.0
    assert metrics["signal_exposure_fraction"] == pytest.approx(0.5, abs=1e-12)

    # public_expression_concentration equals 1.0 even when e_i === 0.5 (uncertainty concentration)
    m_uncertain = build_custom_graph_model(
        graph,
        private_beliefs={0: 0.1, 1: 0.2, 2: 0.8, 3: 0.9},
        public_expressions={0: 0.5, 1: 0.5, 2: 0.5, 3: 0.5},
    )
    assert compute_model_metrics(m_uncertain)["public_expression_concentration"] == pytest.approx(
        1.0, abs=1e-12
    )

    # private_bipolarity distinguishes two extreme camps (=1.0) vs single-side (=0.0) vs spread (<1.0)
    m_two_camps = build_custom_graph_model(
        graph,
        private_beliefs={0: 0.0, 1: 0.0, 2: 1.0, 3: 1.0},
    )
    m_one_side = build_custom_graph_model(
        graph,
        private_beliefs={0: 0.6, 1: 0.7, 2: 0.8, 3: 0.9},
    )
    m_spread = build_custom_graph_model(
        graph,
        private_beliefs={0: 0.2, 1: 0.4, 2: 0.6, 3: 0.8},
    )
    bip_two = compute_model_metrics(m_two_camps)["private_bipolarity"]
    bip_one = compute_model_metrics(m_one_side)["private_bipolarity"]
    bip_spread = compute_model_metrics(m_spread)["private_bipolarity"]
    assert bip_two == pytest.approx(1.0, abs=1e-12)
    assert bip_one == 0.0
    assert 0.0 < bip_spread < 0.5 < bip_two

    # Threshold sensitivity of compute_hidden_dissent_at_threshold
    b_sens = [0.20, 0.42, 0.58, 0.80]
    e_sens = [0.75, 0.75, 0.75, 0.75]
    assert compute_hidden_dissent_at_threshold(b_sens, e_sens, 0.35) == pytest.approx(0.25, abs=1e-12)
    assert compute_hidden_dissent_at_threshold(b_sens, e_sens, 0.50) == pytest.approx(0.50, abs=1e-12)
    assert compute_hidden_dissent_at_threshold(b_sens, e_sens, 0.65) == pytest.approx(0.75, abs=1e-12)

    # network_segregation_assortativity: disconnected 2-block graph has r = 1.0
    g_seg = nx.Graph()
    g_seg.add_edges_from([(0, 1), (2, 3)])
    for n in (0, 1):
        g_seg.nodes[n]["block"] = 0
    for n in (2, 3):
        g_seg.nodes[n]["block"] = 1
    assert network_segregation_assortativity(g_seg) == pytest.approx(1.0, abs=1e-12)
    assert network_segregation_assortativity(nx.empty_graph(4)) == 0.0

    # Bimodality coefficient: symmetric two-point distribution has g1=0, g2=-2 -> BC = 1.0
    assert bimodality_coefficient([0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0]) == pytest.approx(
        1.0, abs=1e-12
    )
    unimodal = np.linspace(-1.0, 1.0, 100)
    peaked = np.array([0.0] * 10 + [-0.1, 0.1] * 5 + [-1.0, 1.0])
    assert bimodality_coefficient(peaked) < 5.0 / 9.0
    assert bimodality_coefficient(unimodal) == pytest.approx(5.0 / 9.0, abs=0.02)

    # Hysteresis area (unsorted x values should be sorted internally)
    area = hysteresis_area([2.0, 0.0, 1.0], [0.8, 0.2, 0.8], [0.2, 0.2, 0.2])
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
