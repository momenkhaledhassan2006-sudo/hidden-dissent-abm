"""Mesa 3.5 model orchestrating network diffusion, opinion updates, shocks, and collection."""

from __future__ import annotations

from collections import deque
from dataclasses import replace
from typing import Any

import mesa
import networkx as nx
import numpy as np

from hidden_dissent.agent import OpinionAgent
from hidden_dissent.config import SimulationConfig, get_scenario_config
from hidden_dissent.metrics import compute_model_metrics
from hidden_dissent.network import (
    add_community_bridges,
    assign_influence_weights,
    build_network,
    build_relationship_graph,
    compute_node_centralities,
    generate_agent_attributes,
    rewire_network_step,
    sync_relationship_graph,
)

MODEL_METRIC_NAMES: tuple[str, ...] = (
    "mean_private_belief",
    "mean_public_expression",
    "mean_falsification_gap",
    "signed_falsification_bias",
    "private_dispersion",
    "public_dispersion",
    "private_bipolarity",
    "public_expression_concentration",
    "directional_agreement",
    "hidden_dissent_fraction",
    "mean_belief_shift",
    "belief_mae",
    "belief_rmse",
    "community_belief_gap",
    "signal_transfer_count",
    "signal_exposure_fraction",
)


class _UnsetType:
    """Sentinel type distinguishing omitted kwargs from explicit ``None``."""

    def __repr__(self) -> str:
        return "<UNSET>"


_UNSET: Any = _UnsetType()


class HiddenDissentModel(mesa.Model):
    """Mesa 3.5 ABM of private beliefs, public expression, signal diffusion, and shocks."""

    def __init__(
        self,
        *,
        scenario: str | None = None,
        rng: int | np.random.Generator | None = None,
        n_agents: int | _UnsetType = _UNSET,
        network_type: str | _UnsetType = _UNSET,
        avg_degree: int | _UnsetType = _UNSET,
        rewire_prob: float | _UnsetType = _UNSET,
        homophily: float | _UnsetType = _UNSET,
        influence_mode: str | _UnsetType = _UNSET,
        influence_aggregation: str | _UnsetType = _UNSET,
        heterogeneous_attributes: bool | _UnsetType = _UNSET,
        age_effect_mode: str | _UnsetType = _UNSET,
        age_experience_corr: float | _UnsetType = _UNSET,
        trust_mean: float | _UnsetType = _UNSET,
        trust_std: float | _UnsetType = _UNSET,
        relationship_std: float | _UnsetType = _UNSET,
        weak_bridge_strength: float | None | _UnsetType = _UNSET,
        susceptibility_std: float | _UnsetType = _UNSET,
        beta_age_ep: float | _UnsetType = _UNSET,
        beta_experience_ep: float | _UnsetType = _UNSET,
        beta_trust_ep: float | _UnsetType = _UNSET,
        beta_relationship_ep: float | _UnsetType = _UNSET,
        beta_centrality_ep: float | _UnsetType = _UNSET,
        beta_age_norm: float | _UnsetType = _UNSET,
        beta_experience_norm: float | _UnsetType = _UNSET,
        beta_trust_norm: float | _UnsetType = _UNSET,
        beta_relationship_norm: float | _UnsetType = _UNSET,
        beta_centrality_norm: float | _UnsetType = _UNSET,
        belief_update_mode: str | _UnsetType = _UNSET,
        stubbornness: float | _UnsetType = _UNSET,
        social_influence: float | _UnsetType = _UNSET,
        info_weight: float | _UnsetType = _UNSET,
        confidence_bound: float | _UnsetType = _UNSET,
        dissent_cost: float | _UnsetType = _UNSET,
        dissent_cost_std: float | _UnsetType = _UNSET,
        norm_nonlinearity: float | _UnsetType = _UNSET,
        norm_salience_mode: str | _UnsetType = _UNSET,
        signal_rate: float | _UnsetType = _UNSET,
        info_accuracy: float | _UnsetType = _UNSET,
        base_source_credibility: float | _UnsetType = _UNSET,
        credibility_experience_weight: float | _UnsetType = _UNSET,
        info_trust_weight: float | _UnsetType = _UNSET,
        tx_relationship_weight: float | _UnsetType = _UNSET,
        true_state: float | _UnsetType = _UNSET,
        signal_noise_scale: float | _UnsetType = _UNSET,
        belief_noise_std: float | _UnsetType = _UNSET,
        p_tx: float | _UnsetType = _UNSET,
        delta_hop: float | _UnsetType = _UNSET,
        signal_ttl: int | _UnsetType = _UNSET,
        signal_seed_mode: str | _UnsetType = _UNSET,
        init_belief_mean: float | _UnsetType = _UNSET,
        init_belief_std: float | _UnsetType = _UNSET,
        init_belief_block1_mean: float | None | _UnsetType = _UNSET,
        init_expression_mean: float | None | _UnsetType = _UNSET,
        init_expression_std: float | _UnsetType = _UNSET,
        shock_step: int | None | _UnsetType = _UNSET,
        shock_type: str | _UnsetType = _UNSET,
        shock_cost_multiplier: float | _UnsetType = _UNSET,
        shock_rewire_fraction: float | _UnsetType = _UNSET,
        shock_homophily: float | _UnsetType = _UNSET,
        shock_signal_rate: float | _UnsetType = _UNSET,
        shock_info_accuracy: float | _UnsetType = _UNSET,
        shock_bridge_count: int | _UnsetType = _UNSET,
        shock_credibility_multiplier: float | _UnsetType = _UNSET,
        collect_agent_data: bool | _UnsetType = _UNSET,
    ) -> None:
        base_config = (
            get_scenario_config(scenario)
            if scenario not in (None, "custom")
            else SimulationConfig()
        )
        raw_overrides = {
            "n_agents": n_agents,
            "network_type": network_type,
            "avg_degree": avg_degree,
            "rewire_prob": rewire_prob,
            "homophily": homophily,
            "influence_mode": influence_mode,
            "influence_aggregation": influence_aggregation,
            "heterogeneous_attributes": heterogeneous_attributes,
            "age_effect_mode": age_effect_mode,
            "age_experience_corr": age_experience_corr,
            "trust_mean": trust_mean,
            "trust_std": trust_std,
            "relationship_std": relationship_std,
            "weak_bridge_strength": weak_bridge_strength,
            "susceptibility_std": susceptibility_std,
            "beta_age_ep": beta_age_ep,
            "beta_experience_ep": beta_experience_ep,
            "beta_trust_ep": beta_trust_ep,
            "beta_relationship_ep": beta_relationship_ep,
            "beta_centrality_ep": beta_centrality_ep,
            "beta_age_norm": beta_age_norm,
            "beta_experience_norm": beta_experience_norm,
            "beta_trust_norm": beta_trust_norm,
            "beta_relationship_norm": beta_relationship_norm,
            "beta_centrality_norm": beta_centrality_norm,
            "belief_update_mode": belief_update_mode,
            "stubbornness": stubbornness,
            "social_influence": social_influence,
            "info_weight": info_weight,
            "confidence_bound": confidence_bound,
            "dissent_cost": dissent_cost,
            "dissent_cost_std": dissent_cost_std,
            "norm_nonlinearity": norm_nonlinearity,
            "norm_salience_mode": norm_salience_mode,
            "signal_rate": signal_rate,
            "info_accuracy": info_accuracy,
            "base_source_credibility": base_source_credibility,
            "credibility_experience_weight": credibility_experience_weight,
            "info_trust_weight": info_trust_weight,
            "tx_relationship_weight": tx_relationship_weight,
            "true_state": true_state,
            "signal_noise_scale": signal_noise_scale,
            "belief_noise_std": belief_noise_std,
            "p_tx": p_tx,
            "delta_hop": delta_hop,
            "signal_ttl": signal_ttl,
            "signal_seed_mode": signal_seed_mode,
            "init_belief_mean": init_belief_mean,
            "init_belief_std": init_belief_std,
            "init_belief_block1_mean": init_belief_block1_mean,
            "init_expression_mean": init_expression_mean,
            "init_expression_std": init_expression_std,
            "shock_step": shock_step,
            "shock_type": shock_type,
            "shock_cost_multiplier": shock_cost_multiplier,
            "shock_rewire_fraction": shock_rewire_fraction,
            "shock_homophily": shock_homophily,
            "shock_signal_rate": shock_signal_rate,
            "shock_info_accuracy": shock_info_accuracy,
            "shock_bridge_count": shock_bridge_count,
            "shock_credibility_multiplier": shock_credibility_multiplier,
            "collect_agent_data": collect_agent_data,
        }
        overrides = {k: v for k, v in raw_overrides.items() if v is not _UNSET}
        resolved_config = replace(base_config, **overrides) if overrides else base_config
        self._initialize(config=resolved_config, rng=rng, scenario_name=scenario)

    @classmethod
    def from_config(
        cls,
        config: SimulationConfig,
        rng: int | np.random.Generator | None = None,
    ) -> HiddenDissentModel:
        """Construct a ``HiddenDissentModel`` directly from a ``SimulationConfig``."""
        instance = cls.__new__(cls)
        instance._initialize(config=config, rng=rng, scenario_name="custom")
        return instance

    @property
    def layout_pos(self) -> dict[Any, Any]:
        """Lazily compute and cache spring-layout positions for visualization."""
        if self._layout_pos_cache is None:
            self._layout_pos_cache = nx.spring_layout(
                self.graph, seed=self._layout_seed
            )
        return self._layout_pos_cache

    @layout_pos.setter
    def layout_pos(self, value: dict[Any, Any] | None) -> None:
        self._layout_pos_cache = value

    @property
    def _layout_pos(self) -> dict[Any, Any]:
        return self.layout_pos

    @_layout_pos.setter
    def _layout_pos(self, value: dict[Any, Any] | None) -> None:
        self._layout_pos_cache = value

    def _initialize(
        self,
        *,
        config: SimulationConfig,
        rng: int | np.random.Generator | None,
        scenario_name: str | None,
    ) -> None:
        super().__init__(rng=rng)
        self.config: SimulationConfig = config
        self.scenario_name: str = scenario_name or "custom"
        self.step_count: int = 0
        self.last_signal_transfers: list[tuple[int, int, float, float]] = []

        # Active mutable runtime parameters (preserving frozen config)
        self._active_signal_rate: float = float(config.signal_rate)
        self._active_info_accuracy: float = float(config.info_accuracy)
        self._active_base_credibility: float = float(config.base_source_credibility)
        self._active_age_effect_mode: str = str(config.age_effect_mode)

        self.graph: nx.Graph = build_network(
            network_type=config.network_type,
            n_agents=config.n_agents,
            avg_degree=config.avg_degree,
            rewire_prob=config.rewire_prob,
            homophily=config.homophily,
            rng=self.rng,
        )
        self._layout_seed: int = int(self.rng.integers(0, 2**31 - 1))
        self._layout_pos_cache: dict[Any, Any] | None = None
        self.grid = mesa.discrete_space.Network(
            self.graph,
            random=self.random,
            layout=None,
        )
        self.space = self.grid

        weights = assign_influence_weights(
            self.graph,
            mode=config.influence_mode,
            rng=self.rng,
        )

        self._node_to_agent: dict[int, OpinionAgent] = {}
        block_by_node: dict[int, int] = {}
        for node_id in sorted(int(n) for n in self.graph.nodes()):
            block = int(self.graph.nodes[node_id].get("block", 0))
            block_by_node[node_id] = block

            b_mean = (
                float(config.init_belief_block1_mean)
                if block == 1 and config.init_belief_block1_mean is not None
                else float(config.init_belief_mean)
            )
            if config.init_belief_std > 0.0:
                b0 = float(
                    np.clip(
                        self.rng.normal(b_mean, config.init_belief_std),
                        0.0,
                        1.0,
                    )
                )
            else:
                b0 = float(np.clip(b_mean, 0.0, 1.0))

            if config.init_expression_mean is None:
                e0 = b0
            elif config.init_expression_std > 0.0:
                e0 = float(
                    np.clip(
                        self.rng.normal(
                            config.init_expression_mean, config.init_expression_std
                        ),
                        0.0,
                        1.0,
                    )
                )
            else:
                e0 = float(np.clip(config.init_expression_mean, 0.0, 1.0))

            if config.dissent_cost_std > 0.0:
                c0 = float(
                    max(
                        0.0,
                        config.dissent_cost
                        + self.rng.normal(0.0, config.dissent_cost_std),
                    )
                )
            else:
                c0 = float(config.dissent_cost)

            agent = OpinionAgent(
                self,
                node_id=node_id,
                private_belief=b0,
                public_expression=e0,
                dissent_cost=c0,
                influence_weight=weights[node_id],
                stubbornness=config.stubbornness,
                block=block,
            )
            agent.cell = self.grid[node_id]
            self._node_to_agent[node_id] = agent

        # Unconditional child RNG so uniform and heterogeneous (beta=0) stay bit-for-bit identical
        self._attr_rng: np.random.Generator = np.random.default_rng(
            int(self.rng.integers(0, 2**31 - 1))
        )
        age_percentiles, topic_experience_scores, susceptibilities = generate_agent_attributes(
            config.n_agents,
            heterogeneous_attributes=config.heterogeneous_attributes,
            age_experience_corr=config.age_experience_corr,
            susceptibility_std=config.susceptibility_std,
            rng=self._attr_rng,
        )
        centralities = compute_node_centralities(self.graph)
        for node_id, agent in self._node_to_agent.items():
            agent.age_percentile = age_percentiles[node_id]
            agent.topic_experience_score = topic_experience_scores[node_id]
            agent.centrality = centralities[node_id]
            agent.susceptibility = susceptibilities[node_id]

        self.relationship_graph: nx.DiGraph = build_relationship_graph(
            self.graph,
            block_by_node,
            heterogeneous_attributes=config.heterogeneous_attributes,
            trust_mean=config.trust_mean,
            trust_std=config.trust_std,
            relationship_std=config.relationship_std,
            weak_bridge_strength=config.weak_bridge_strength,
            rng=self._attr_rng,
        )

        self._step_metrics_cache: dict[str, float] | None = None
        model_reporters = {
            name: (
                lambda m, metric=name: (
                    m._step_metrics_cache[metric]
                    if getattr(m, "_step_metrics_cache", None) is not None
                    else compute_model_metrics(m)[metric]
                )
            )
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
            if config.collect_agent_data
            else None
        )
        self.datacollector = mesa.DataCollector(
            model_reporters=model_reporters,
            agent_reporters=agent_reporters,
        )
        self._collect_step_data()

    def _collect_step_data(self) -> None:
        self._step_metrics_cache = compute_model_metrics(self)
        try:
            self.datacollector.collect(self)
        finally:
            self._step_metrics_cache = None

    def _refresh_centralities(self) -> None:
        centralities = compute_node_centralities(self.graph)
        refresh_degree_weight = self.config.influence_mode == "degree"
        for node_id, agent in self._node_to_agent.items():
            agent.centrality = centralities.get(node_id, 0.0)
            if refresh_degree_weight:
                agent.influence_weight = float(max(1.0, self.graph.degree(node_id)))

    def _select_seed_nodes(self) -> list[int]:
        nodes = sorted(self._node_to_agent.keys())
        if not nodes:
            return []
        mode = self.config.signal_seed_mode
        rate = float(self._active_signal_rate)
        if mode == "random":
            return [n for n in nodes if self.rng.random() < rate]
        if mode == "hubs":
            count = max(1, round(rate * len(nodes)))
            ranked = sorted(nodes, key=lambda n: (-self.graph.degree(n), n))
            return ranked[:count]
        if mode == "fixed":
            if rate >= 1.0 or self.rng.random() < rate:
                return [nodes[0]]
            return []
        raise ValueError(f"Unknown signal_seed_mode: {mode!r}")

    def _diffuse_signals(self) -> None:
        for agent in self.agents:
            agent.received_signals.clear()
        self.last_signal_transfers = []

        if self._active_signal_rate == 0.0 or self.config.info_weight == 0.0:
            return

        a_info = float(self._active_info_accuracy)
        noise_std = float(self.config.signal_noise_scale) * (1.0 - a_info)
        r_seed = float(self._active_base_credibility)
        phi_x = float(self.config.credibility_experience_weight)
        omega_t = float(self.config.info_trust_weight)
        theta_r = float(self.config.tx_relationship_weight)
        ttl = int(self.config.signal_ttl)
        p_tx_base = float(self.config.p_tx)
        delta_hop = float(self.config.delta_hop)

        seed_nodes = self._select_seed_nodes()
        true_state = float(self.config.true_state)
        trust_mean_default = float(self.config.trust_mean)
        rel_adj = self.relationship_graph.adj
        for seed_node in seed_nodes:
            xi = float(self.rng.normal(0.0, noise_std)) if noise_std > 0.0 else 0.0
            raw_sig = true_state + xi
            signal_val = 0.0 if raw_sig < 0.0 else (1.0 if raw_sig > 1.0 else raw_sig)

            best_weight: dict[int, float] = {seed_node: r_seed}
            seed_packet: dict[int, tuple[float, float]] = {
                seed_node: (signal_val, r_seed)
            }

            if ttl > 0 and r_seed > 0.0:
                edge_open: dict[tuple[int, int], bool] = {}
                queue: deque[tuple[int, int, float]] = deque([(seed_node, 0, r_seed)])
                while queue:
                    curr, hop, r_curr = queue.popleft()
                    if r_curr < best_weight[curr] or hop >= ttl or r_curr <= 0.0:
                        continue
                    x_curr = float(self._node_to_agent[curr].topic_experience_score)
                    kappa_curr = (1.0 - phi_x) * r_seed + phi_x * x_curr
                    curr_rel = rel_adj.get(curr)

                    for nbr in sorted(int(x) for x in self.graph.neighbors(curr)):
                        if nbr == seed_node:
                            continue
                        edge_data = curr_rel.get(nbr) if curr_rel is not None else None
                        if (curr, nbr) not in edge_open:
                            r_ij = (
                                float(edge_data.get("relationship_strength", 0.5))
                                if edge_data is not None
                                else 0.5
                            )
                            raw_p = p_tx_base * (1.0 + theta_r * (2.0 * r_ij - 1.0))
                            p_edge = 0.0 if raw_p < 0.0 else (1.0 if raw_p > 1.0 else raw_p)
                            edge_open[(curr, nbr)] = bool(self.rng.random() < p_edge)
                        if not edge_open[(curr, nbr)]:
                            continue

                        t_ij = (
                            float(edge_data.get("trust", trust_mean_default))
                            if edge_data is not None
                            else trust_mean_default
                        )
                        r_next = (delta_hop ** (hop + 1)) * (
                            (1.0 - omega_t) * kappa_curr + omega_t * t_ij
                        )
                        if r_next > best_weight.get(nbr, 0.0):
                            best_weight[nbr] = r_next
                            seed_packet[nbr] = (signal_val, float(r_next))
                            self.last_signal_transfers.append(
                                (curr, nbr, signal_val, float(r_next))
                            )
                            queue.append((nbr, hop + 1, r_next))

            for node_id, packet in sorted(seed_packet.items()):
                self._node_to_agent[node_id].received_signals.append(packet)

    def _apply_shock(self) -> None:
        shock = self.config.shock_type
        if shock == "dissent_cost":
            mult = float(self.config.shock_cost_multiplier)
            for agent in self.agents:
                agent.dissent_cost = float(max(0.0, agent.dissent_cost * mult))
        elif shock == "network_rewire":
            public_expressions = {
                agent.node_id: float(agent.public_expression)
                for agent in self.agents
            }
            self.graph = rewire_network_step(
                self.graph,
                public_expressions=public_expressions,
                rewire_fraction=float(self.config.shock_rewire_fraction),
                homophily=float(self.config.shock_homophily),
                rng=self.rng,
            )
            block_by_node = {
                agent.node_id: int(agent.block) for agent in self.agents
            }
            self.relationship_graph = sync_relationship_graph(
                self.graph,
                self.relationship_graph,
                block_by_node,
                heterogeneous_attributes=self.config.heterogeneous_attributes,
                trust_mean=self.config.trust_mean,
                trust_std=self.config.trust_std,
                relationship_std=self.config.relationship_std,
                weak_bridge_strength=self.config.weak_bridge_strength,
                rng=self._attr_rng,
            )
            self._refresh_centralities()
            self.grid = mesa.discrete_space.Network(
                self.graph,
                random=self.random,
                layout=None,
            )
            self.space = self.grid
            for agent in self.agents:
                agent.cell = self.grid[agent.node_id]
        elif shock == "info_access":
            self._active_signal_rate = float(self.config.shock_signal_rate)
            self._active_info_accuracy = float(self.config.shock_info_accuracy)
        elif shock == "community_bridge":
            add_community_bridges(
                self.graph,
                self.relationship_graph,
                int(self.config.shock_bridge_count),
                rng=self._attr_rng,
                heterogeneous_attributes=self.config.heterogeneous_attributes,
                trust_mean=self.config.trust_mean,
                trust_std=self.config.trust_std,
                relationship_std=self.config.relationship_std,
                weak_bridge_strength=self.config.weak_bridge_strength,
            )
            self._refresh_centralities()
            self.grid = mesa.discrete_space.Network(
                self.graph,
                random=self.random,
                layout=None,
            )
            self.space = self.grid
            for agent in self.agents:
                agent.cell = self.grid[agent.node_id]
        elif shock == "credibility_shift":
            self._active_base_credibility = float(
                np.clip(
                    self._active_base_credibility
                    * float(self.config.shock_credibility_multiplier),
                    0.0,
                    1.0,
                )
            )
        elif shock == "influence_redistribution":
            if self._active_age_effect_mode == "positive":
                self._active_age_effect_mode = "negative"
            elif self._active_age_effect_mode == "negative":
                self._active_age_effect_mode = "positive"
            sorted_nodes = sorted(self._node_to_agent.keys())
            if len(sorted_nodes) >= 2:
                perm = self._attr_rng.permutation(len(sorted_nodes))
                old_exp = [self._node_to_agent[n].topic_experience_score for n in sorted_nodes]
                for idx, n in enumerate(sorted_nodes):
                    self._node_to_agent[n].topic_experience_score = old_exp[int(perm[idx])]
        else:
            raise ValueError(f"Unknown shock_type: {shock!r}")

    def step(self) -> None:
        """Advance the simulation by one synchronous step."""
        self.step_count += 1
        self._diffuse_signals()
        self.agents.do("compute_next_state")
        self.agents.do("commit_next_state")
        if (
            self.config.shock_step is not None
            and self.step_count == self.config.shock_step
        ):
            self._apply_shock()
        self._collect_step_data()
