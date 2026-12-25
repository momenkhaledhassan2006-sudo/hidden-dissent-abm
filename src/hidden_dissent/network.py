"""Network construction, attribute generation, relationship graphs, and observable-only rewiring."""

from __future__ import annotations

import math
from collections.abc import Mapping

import networkx as nx
import numpy as np


def _assign_blocks(graph: nx.Graph, n_agents: int) -> None:
    """Assign balanced binary block membership {0, 1} to all nodes."""
    cutoff = n_agents // 2
    for node in graph.nodes():
        if n_agents == 1:
            graph.nodes[node]["block"] = 0
        else:
            graph.nodes[node]["block"] = 0 if int(node) < cutoff else 1


def _norm_cdf(z: float) -> float:
    """Standard normal cumulative distribution function ``Phi(z)``."""
    return 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))


def build_network(
    network_type: str,
    n_agents: int,
    avg_degree: int,
    rewire_prob: float,
    homophily: float,
    rng: np.random.Generator,
) -> nx.Graph:
    """Build an undirected simple graph over nodes ``0 .. n_agents - 1``."""
    if n_agents < 1:
        raise ValueError(f"n_agents must be >= 1, got {n_agents}")
    if avg_degree < 0:
        raise ValueError(f"avg_degree must be >= 0, got {avg_degree}")

    if n_agents == 1 or avg_degree == 0:
        graph = nx.empty_graph(n_agents)
        _assign_blocks(graph, n_agents)
        return graph

    if network_type == "erdos_renyi":
        p = min(1.0, avg_degree / max(1, n_agents - 1))
        graph = nx.erdos_renyi_graph(n_agents, p, seed=rng)
    elif network_type == "watts_strogatz":
        if n_agents == 2:
            graph = nx.complete_graph(2)
        else:
            k = min(avg_degree, n_agents - 1)
            if k % 2 == 1:
                k = k - 1 if k > 1 else min(2, n_agents - 1)
            if k <= 0:
                graph = nx.empty_graph(n_agents)
            else:
                graph = nx.watts_strogatz_graph(n_agents, k, rewire_prob, seed=rng)
    elif network_type == "barabasi_albert":
        m = max(1, round(avg_degree / 2))
        m = min(m, n_agents - 1)
        graph = nx.barabasi_albert_graph(n_agents, m, seed=rng)
    elif network_type == "homophilic_sbm":
        n0 = n_agents // 2
        n1 = n_agents - n0
        p_avg = min(1.0, avg_degree / max(1, n_agents - 1))
        p_out = p_avg * (1.0 - homophily)
        p_in = min(1.0, p_avg * (1.0 + homophily))
        graph = nx.stochastic_block_model(
            [n0, n1],
            [[p_in, p_out], [p_out, p_in]],
            seed=rng,
        )
    else:
        raise ValueError(f"Unknown network_type: {network_type!r}")

    graph.remove_edges_from(nx.selfloop_edges(graph))
    _assign_blocks(graph, n_agents)
    return graph


def assign_influence_weights(
    graph: nx.Graph,
    mode: str,
    rng: np.random.Generator,
) -> dict[int, float]:
    """Assign strictly positive baseline influence weights ``w_i`` to each node."""
    nodes = sorted(int(n) for n in graph.nodes())
    if mode in ("uniform", "heterogeneous"):
        return {node: 1.0 for node in nodes}
    if mode == "degree":
        return {node: float(max(1.0, graph.degree(node))) for node in nodes}
    if mode == "lognormal":
        draws = rng.lognormal(mean=0.0, sigma=0.75, size=len(nodes))
        return {node: float(max(1e-3, val)) for node, val in zip(nodes, draws)}
    raise ValueError(f"Unknown influence_mode: {mode!r}")


def compute_node_centralities(graph: nx.Graph) -> dict[int, float]:
    """Compute normalized structural degree centrality ``C_i in [0, 1]``."""
    nodes = sorted(int(n) for n in graph.nodes())
    if not nodes:
        return {}
    max_deg = max(int(graph.degree(n)) for n in nodes)
    if max_deg <= 0:
        return {n: 0.0 for n in nodes}
    return {n: float(graph.degree(n) / max_deg) for n in nodes}


def generate_agent_attributes(
    n_agents: int,
    *,
    heterogeneous_attributes: bool,
    age_experience_corr: float,
    susceptibility_std: float,
    rng: np.random.Generator,
) -> tuple[dict[int, float], dict[int, float], dict[int, float]]:
    """Generate synthetic normalised ``(age_percentiles, topic_experience_scores, susceptibilities)``.

    Both ``age_percentile`` and ``topic_experience_score`` are synthetic normalised
    characteristics on ``(0, 1)`` generated via a Gaussian copula with controllable
    correlation ``age_experience_corr``—not empirical demographic measurements.
    """
    nodes = list(range(n_agents))
    if not heterogeneous_attributes:
        return (
            {i: 0.5 for i in nodes},
            {i: 0.5 for i in nodes},
            {i: 1.0 for i in nodes},
        )

    rho = float(np.clip(age_experience_corr, -1.0, 1.0))
    ortho = math.sqrt(max(0.0, 1.0 - rho * rho))

    age_percentiles: dict[int, float] = {}
    topic_experience_scores: dict[int, float] = {}
    susceptibilities: dict[int, float] = {}

    for i in nodes:
        z1 = float(rng.normal(0.0, 1.0))
        z2 = float(rng.normal(0.0, 1.0))
        z_x = rho * z1 + ortho * z2
        age_percentiles[i] = float(_norm_cdf(z1))
        topic_experience_scores[i] = float(_norm_cdf(z_x))
        if susceptibility_std > 0.0:
            susceptibilities[i] = float(
                np.clip(1.0 + rng.normal(0.0, susceptibility_std), 0.0, 3.0)
            )
        else:
            susceptibilities[i] = 1.0

    return age_percentiles, topic_experience_scores, susceptibilities


def _draw_edge_attributes(
    u: int,
    v: int,
    block_by_node: Mapping[int, int],
    *,
    heterogeneous_attributes: bool,
    trust_mean: float,
    trust_std: float,
    relationship_std: float,
    weak_bridge_strength: float | None,
    rng: np.random.Generator,
) -> tuple[float, float, float]:
    """Draw ``(r_uv, trust_u_to_v, trust_v_to_u)`` for undirected edge ``{u, v}``."""
    if not heterogeneous_attributes:
        return 0.5, 0.5, 0.5

    if weak_bridge_strength is not None and int(block_by_node.get(u, 0)) != int(
        block_by_node.get(v, 0)
    ):
        r_uv = float(weak_bridge_strength)
    elif relationship_std > 0.0:
        r_uv = float(np.clip(rng.normal(0.5, relationship_std), 0.0, 1.0))
    else:
        r_uv = 0.5

    if trust_std > 0.0:
        t_uv = float(np.clip(rng.normal(trust_mean, trust_std), 0.0, 1.0))
        t_vu = float(np.clip(rng.normal(trust_mean, trust_std), 0.0, 1.0))
    else:
        t_uv = float(trust_mean)
        t_vu = float(trust_mean)

    return r_uv, t_uv, t_vu


def build_relationship_graph(
    graph: nx.Graph,
    block_by_node: Mapping[int, int],
    *,
    heterogeneous_attributes: bool,
    trust_mean: float,
    trust_std: float,
    relationship_std: float,
    weak_bridge_strength: float | None,
    rng: np.random.Generator,
) -> nx.DiGraph:
    """Build synchronized directed relationship graph storing ``trust`` and ``relationship_strength``.

    Directed edge ``(j, i)`` represents source ``j`` -> receiver ``i``:
    ``trust`` is ``T_{ij}`` (receiver ``i``'s directional trust in source ``j``,
    asymmetric in general, ``T_{ij} != T_{ji}``) and ``relationship_strength``
    is ``R_{ij} = R_{ji}`` (symmetric dyadic tie strength following Granovetter 1973,
    representing a shared structural/interactional property of tie ``{i, j}``).
    """
    rel = nx.DiGraph()
    for node in sorted(int(n) for n in graph.nodes()):
        rel.add_node(node, block=int(block_by_node.get(node, graph.nodes[node].get("block", 0))))

    sorted_edges = sorted(
        (min(int(a), int(b)), max(int(a), int(b))) for a, b in graph.edges()
    )
    for u, v in sorted_edges:
        r_uv, t_uv, t_vu = _draw_edge_attributes(
            u,
            v,
            block_by_node,
            heterogeneous_attributes=heterogeneous_attributes,
            trust_mean=trust_mean,
            trust_std=trust_std,
            relationship_std=relationship_std,
            weak_bridge_strength=weak_bridge_strength,
            rng=rng,
        )
        # (u -> v) stores receiver v's trust in source u; (v -> u) stores receiver u's trust in v
        rel.add_edge(u, v, trust=t_uv, relationship_strength=r_uv)
        rel.add_edge(v, u, trust=t_vu, relationship_strength=r_uv)

    return rel


def sync_relationship_graph(
    graph: nx.Graph,
    existing_rel_graph: nx.DiGraph | None,
    block_by_node: Mapping[int, int],
    *,
    heterogeneous_attributes: bool,
    trust_mean: float,
    trust_std: float,
    relationship_std: float,
    weak_bridge_strength: float | None,
    rng: np.random.Generator,
) -> nx.DiGraph:
    """Synchronize ``relationship_graph`` after topology edits, preserving surviving edges."""
    rel = nx.DiGraph()
    for node in sorted(int(n) for n in graph.nodes()):
        rel.add_node(node, block=int(block_by_node.get(node, graph.nodes[node].get("block", 0))))

    sorted_edges = sorted(
        (min(int(a), int(b)), max(int(a), int(b))) for a, b in graph.edges()
    )
    for u, v in sorted_edges:
        if (
            existing_rel_graph is not None
            and existing_rel_graph.has_edge(u, v)
            and existing_rel_graph.has_edge(v, u)
        ):
            data_uv = existing_rel_graph[u][v]
            data_vu = existing_rel_graph[v][u]
            rel.add_edge(
                u,
                v,
                trust=float(data_uv.get("trust", trust_mean)),
                relationship_strength=float(data_uv.get("relationship_strength", 0.5)),
            )
            rel.add_edge(
                v,
                u,
                trust=float(data_vu.get("trust", trust_mean)),
                relationship_strength=float(data_vu.get("relationship_strength", 0.5)),
            )
        else:
            r_uv, t_uv, t_vu = _draw_edge_attributes(
                u,
                v,
                block_by_node,
                heterogeneous_attributes=heterogeneous_attributes,
                trust_mean=trust_mean,
                trust_std=trust_std,
                relationship_std=relationship_std,
                weak_bridge_strength=weak_bridge_strength,
                rng=rng,
            )
            rel.add_edge(u, v, trust=t_uv, relationship_strength=r_uv)
            rel.add_edge(v, u, trust=t_vu, relationship_strength=r_uv)

    return rel


def add_community_bridges(
    graph: nx.Graph,
    relationship_graph: nx.DiGraph,
    bridge_count: int,
    *,
    rng: np.random.Generator,
    heterogeneous_attributes: bool = True,
    trust_mean: float = 0.5,
    trust_std: float = 0.20,
    relationship_std: float = 0.20,
    weak_bridge_strength: float | None = None,
) -> int:
    """Add up to ``bridge_count`` cross-block edges to ``graph`` and ``relationship_graph``."""
    if bridge_count <= 0 or graph.number_of_nodes() < 2:
        return 0

    nodes = sorted(int(n) for n in graph.nodes())
    block_by_node = {n: int(graph.nodes[n].get("block", 0)) for n in nodes}
    candidates: list[tuple[int, int]] = []
    for idx, u in enumerate(nodes):
        bu = block_by_node[u]
        for v in nodes[idx + 1 :]:
            if block_by_node[v] != bu and not graph.has_edge(u, v):
                candidates.append((u, v))

    if not candidates:
        return 0

    n_add = min(int(bridge_count), len(candidates))
    chosen = rng.choice(len(candidates), size=n_add, replace=False)
    for idx in sorted(int(i) for i in chosen):
        u, v = candidates[idx]
        graph.add_edge(u, v)
        r_uv, t_uv, t_vu = _draw_edge_attributes(
            u,
            v,
            block_by_node,
            heterogeneous_attributes=heterogeneous_attributes,
            trust_mean=trust_mean,
            trust_std=trust_std,
            relationship_std=relationship_std,
            weak_bridge_strength=weak_bridge_strength,
            rng=rng,
        )
        relationship_graph.add_edge(u, v, trust=t_uv, relationship_strength=r_uv)
        relationship_graph.add_edge(v, u, trust=t_vu, relationship_strength=r_uv)

    return n_add


def rewire_network_step(
    graph: nx.Graph,
    public_expressions: Mapping[int, float],
    rewire_fraction: float,
    homophily: float,
    rng: np.random.Generator,
) -> nx.Graph:
    """Rewire a fraction of edges using ONLY observable ``public_expressions``."""
    rewired = graph.copy()
    edges = sorted((min(int(u), int(v)), max(int(u), int(v))) for u, v in rewired.edges())
    n_edges = len(edges)
    n_rewire = round(rewire_fraction * n_edges)
    if n_rewire <= 0 or n_edges == 0 or rewired.number_of_nodes() < 3:
        return rewired

    selected_indices = rng.choice(
        n_edges,
        size=min(n_rewire, n_edges),
        replace=False,
    )
    nodes = sorted(int(n) for n in rewired.nodes())

    for idx in selected_indices:
        u, v = edges[int(idx)]
        if not rewired.has_edge(u, v):
            continue

        anchor, other = (u, v) if rng.random() < 0.5 else (v, u)
        candidates = [
            w for w in nodes if w != anchor and not rewired.has_edge(anchor, w)
        ]
        if not candidates:
            anchor, other = other, anchor
            candidates = [
                w for w in nodes if w != anchor and not rewired.has_edge(anchor, w)
            ]
        if not candidates:
            continue

        if rng.random() < homophily:
            e_anchor = float(public_expressions[anchor])
            distances = np.array(
                [abs(e_anchor - float(public_expressions[w])) for w in candidates],
                dtype=float,
            )
            min_dist = float(np.min(distances))
            best_indices = np.flatnonzero(distances <= min_dist + 1e-12)
            target = candidates[int(best_indices[int(rng.integers(0, len(best_indices)))])]
        else:
            target = candidates[int(rng.integers(0, len(candidates)))]

        rewired.remove_edge(u, v)
        rewired.add_edge(anchor, target)

    return rewired


def network_segregation_assortativity(graph: nx.Graph) -> float:
    """Compute Newman block assortativity ``r_block`` over the ``block`` node attribute."""
    if graph.number_of_edges() == 0 or graph.number_of_nodes() < 2:
        return 0.0
    blocks = {int(graph.nodes[n].get("block", 0)) for n in graph.nodes()}
    if len(blocks) < 2:
        return 0.0
    coeff = float(nx.attribute_assortativity_coefficient(graph, "block"))
    if math.isnan(coeff):
        return 0.0
    return coeff
