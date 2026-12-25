"""Shared deterministic fixtures and helpers for Hidden Dissent test suite."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import replace

import mesa
import networkx as nx
import pytest

from hidden_dissent.config import SCENARIO_NAMES, SimulationConfig, get_scenario_config
from hidden_dissent.metrics import compute_model_metrics
from hidden_dissent.model import MODEL_METRIC_NAMES, HiddenDissentModel
from hidden_dissent.network import build_relationship_graph, compute_node_centralities


def build_custom_graph_model(
    graph: nx.Graph,
    *,
    config: SimulationConfig | None = None,
    rng: int = 42,
    initial_beliefs: Mapping[int, float] | None = None,
    private_beliefs: Mapping[int, float] | None = None,
    public_expressions: Mapping[int, float] | None = None,
    influence_weights: Mapping[int, float] | None = None,
    dissent_costs: Mapping[int, float] | None = None,
    stubbornness: Mapping[int, float] | None = None,
    ages: Mapping[int, float] | None = None,
    experiences: Mapping[int, float] | None = None,
    age_percentiles: Mapping[int, float] | None = None,
    topic_experience_scores: Mapping[int, float] | None = None,
    centralities: Mapping[int, float] | None = None,
    susceptibilities: Mapping[int, float] | None = None,
    trusts: Mapping[tuple[int, int], float] | None = None,
    relationship_strengths: Mapping[tuple[int, int], float] | None = None,
    blocks: Mapping[int, int] | None = None,
    received_signals: Mapping[int, list[tuple[float, float]]] | None = None,
) -> HiddenDissentModel:
    """Create a deterministic ``HiddenDissentModel`` over an explicit ``nx.Graph``."""
    n_agents = graph.number_of_nodes()
    base_cfg = config or SimulationConfig(
        n_agents=n_agents,
        avg_degree=min(2, max(0, n_agents - 1)),
        signal_rate=0.0,
        info_weight=0.0,
        dissent_cost=1.0,
        dissent_cost_std=0.0,
        belief_noise_std=0.0,
        init_belief_std=0.0,
        init_expression_std=0.0,
    )
    if base_cfg.n_agents != n_agents:
        base_cfg = replace(base_cfg, n_agents=n_agents)

    model = HiddenDissentModel.from_config(base_cfg, rng=rng)
    model.graph = graph.copy()
    for node_id in sorted(int(n) for n in model.graph.nodes()):
        if blocks is not None and node_id in blocks:
            model.graph.nodes[node_id]["block"] = int(blocks[node_id])
        elif "block" not in model.graph.nodes[node_id]:
            model.graph.nodes[node_id]["block"] = 0 if node_id < n_agents // 2 else 1

    model._layout_pos = nx.circular_layout(model.graph)
    model.grid = mesa.discrete_space.Network(
        model.graph,
        random=model.random,
        layout=model._layout_pos,
    )
    model.space = model.grid

    computed_centralities = compute_node_centralities(model.graph)
    block_by_node = {
        int(n): int(model.graph.nodes[n].get("block", 0))
        for n in model.graph.nodes()
    }
    model.relationship_graph = build_relationship_graph(
        model.graph,
        block_by_node,
        heterogeneous_attributes=base_cfg.heterogeneous_attributes,
        trust_mean=base_cfg.trust_mean,
        trust_std=base_cfg.trust_std,
        relationship_std=base_cfg.relationship_std,
        weak_bridge_strength=base_cfg.weak_bridge_strength,
        rng=model._attr_rng,
    )
    if trusts is not None:
        for (src, dst), t_val in trusts.items():
            if model.relationship_graph.has_edge(src, dst):
                model.relationship_graph[src][dst]["trust"] = float(t_val)
    if relationship_strengths is not None:
        for (src, dst), r_val in relationship_strengths.items():
            if model.relationship_graph.has_edge(src, dst):
                model.relationship_graph[src][dst]["relationship_strength"] = float(r_val)

    for node_id, agent in model._node_to_agent.items():
        agent.cell = model.grid[node_id]
        agent.block = block_by_node[node_id]
        agent.centrality = (
            float(centralities[node_id])
            if centralities is not None and node_id in centralities
            else computed_centralities[node_id]
        )
        if initial_beliefs is not None and node_id in initial_beliefs:
            agent.initial_belief = float(initial_beliefs[node_id])
        if private_beliefs is not None and node_id in private_beliefs:
            val = float(private_beliefs[node_id])
            agent.private_belief = val
            if initial_beliefs is None:
                agent.initial_belief = val
        if public_expressions is not None and node_id in public_expressions:
            agent.public_expression = float(public_expressions[node_id])
        if influence_weights is not None and node_id in influence_weights:
            agent.influence_weight = float(influence_weights[node_id])
        if dissent_costs is not None and node_id in dissent_costs:
            agent.dissent_cost = float(dissent_costs[node_id])
        if stubbornness is not None and node_id in stubbornness:
            agent.stubbornness = float(stubbornness[node_id])
        age_map = age_percentiles if age_percentiles is not None else ages
        exp_map = (
            topic_experience_scores
            if topic_experience_scores is not None
            else experiences
        )
        if age_map is not None and node_id in age_map:
            agent.age_percentile = float(age_map[node_id])
        if exp_map is not None and node_id in exp_map:
            agent.topic_experience_score = float(exp_map[node_id])
        if susceptibilities is not None and node_id in susceptibilities:
            agent.susceptibility = float(susceptibilities[node_id])
        if received_signals is not None and node_id in received_signals:
            agent.received_signals = [(float(s), float(q)) for s, q in received_signals[node_id]]

    model_reporters = {
        name: (lambda m, metric=name: compute_model_metrics(m)[metric])
        for name in MODEL_METRIC_NAMES
    }
    agent_reporters = (
        {
            "node_id": "node_id",
            "private_belief": "private_belief",
            "public_expression": "public_expression",
            "dissent_cost": "dissent_cost",
            "influence_weight": "influence_weight",
            "age_percentile": "age_percentile",
            "topic_experience_score": "topic_experience_score",
            "centrality": "centrality",
            "susceptibility": "susceptibility",
        }
        if base_cfg.collect_agent_data
        else None
    )
    model.datacollector = mesa.DataCollector(
        model_reporters=model_reporters,
        agent_reporters=agent_reporters,
    )
    model.datacollector.collect(model)
    return model


@pytest.fixture
def star_model() -> HiddenDissentModel:
    """Four-node star graph (hub 0 connected to leaves 1, 2, 3)."""
    graph = nx.star_graph(3)
    return build_custom_graph_model(
        graph,
        private_beliefs={0: 0.25, 1: 0.30, 2: 0.70, 3: 0.90},
        public_expressions={0: 0.80, 1: 0.40, 2: 0.60, 3: 0.90},
        influence_weights={0: 1.0, 1: 2.0, 2: 1.0, 3: 3.0},
    )


@pytest.fixture
def ring_model() -> HiddenDissentModel:
    """Four-node ring graph (0-1-2-3-0)."""
    graph = nx.cycle_graph(4)
    return build_custom_graph_model(
        graph,
        private_beliefs={0: 0.20, 1: 0.40, 2: 0.60, 3: 0.80},
        public_expressions={0: 0.85, 1: 0.85, 2: 0.85, 3: 0.85},
    )


@pytest.fixture
def complete_model() -> HiddenDissentModel:
    """Four-node complete graph."""
    graph = nx.complete_graph(4)
    return build_custom_graph_model(
        graph,
        private_beliefs={0: 0.20, 1: 0.30, 2: 0.40, 3: 0.80},
        public_expressions={0: 0.90, 1: 0.90, 2: 0.90, 3: 0.90},
    )


@pytest.fixture
def scenario_configs() -> dict[str, SimulationConfig]:
    """Mapping from all canonical scenario names to their ``SimulationConfig``."""
    return {name: get_scenario_config(name) for name in SCENARIO_NAMES}
