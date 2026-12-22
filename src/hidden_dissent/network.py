"""Network construction, influence weighting, and observable-only rewiring."""

from __future__ import annotations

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
    """Assign strictly positive influence weights ``w_i`` to each node."""
    nodes = sorted(int(n) for n in graph.nodes())
    if mode == "uniform":
        return {node: 1.0 for node in nodes}
    if mode == "degree":
        return {node: float(max(1.0, graph.degree(node))) for node in nodes}
    if mode == "lognormal":
        draws = rng.lognormal(mean=0.0, sigma=0.75, size=len(nodes))
        return {node: float(max(1e-3, val)) for node, val in zip(nodes, draws)}
    raise ValueError(f"Unknown influence_mode: {mode!r}")


def rewire_network_step(
    graph: nx.Graph,
    public_expressions: dict[int, float],
    rewire_fraction: float,
    homophily: float,
    rng: np.random.Generator,
) -> nx.Graph:
    """Rewire a fraction of edges using ONLY observable ``public_expressions``."""
    rewired = graph.copy()
    edges = list(rewired.edges())
    n_edges = len(edges)
    n_rewire = round(rewire_fraction * n_edges)
    if n_rewire <= 0 or n_edges == 0 or rewired.number_of_nodes() < 3:
        return rewired

    selected_indices = rng.choice(
        n_edges,
        size=min(n_rewire, n_edges),
        replace=False,
    )
    nodes = list(rewired.nodes())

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
