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
    assign_influence_weights,
    build_network,
    rewire_network_step,
)

MODEL_METRIC_NAMES: tuple[str, ...] = (
    "mean_private_belief",
    "mean_public_expression",
    "mean_falsification_gap",
    "signed_falsification_bias",
    "private_polarization",
    "public_polarization",
    "consensus_index",
    "hidden_dissent_fraction",
    "signal_transfer_count",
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
        belief_update_mode: str | _UnsetType = _UNSET,
        stubbornness: float | _UnsetType = _UNSET,
        social_influence: float | _UnsetType = _UNSET,
        info_weight: float | _UnsetType = _UNSET,
        confidence_bound: float | _UnsetType = _UNSET,
        dissent_cost: float | _UnsetType = _UNSET,
        dissent_cost_std: float | _UnsetType = _UNSET,
        norm_nonlinearity: float | _UnsetType = _UNSET,
        signal_rate: float | _UnsetType = _UNSET,
        signal_quality: float | _UnsetType = _UNSET,
        true_state: float | _UnsetType = _UNSET,
        signal_noise_scale: float | _UnsetType = _UNSET,
        belief_noise_std: float | _UnsetType = _UNSET,
        p_tx: float | _UnsetType = _UNSET,
        delta_hop: float | _UnsetType = _UNSET,
        signal_ttl: int | _UnsetType = _UNSET,
        signal_seed_mode: str | _UnsetType = _UNSET,
        init_belief_mean: float | _UnsetType = _UNSET,
        init_belief_std: float | _UnsetType = _UNSET,
        init_expression_mean: float | None | _UnsetType = _UNSET,
        init_expression_std: float | _UnsetType = _UNSET,
        shock_step: int | None | _UnsetType = _UNSET,
        shock_type: str | _UnsetType = _UNSET,
        shock_cost_multiplier: float | _UnsetType = _UNSET,
        shock_rewire_fraction: float | _UnsetType = _UNSET,
        shock_homophily: float | _UnsetType = _UNSET,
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
            "belief_update_mode": belief_update_mode,
            "stubbornness": stubbornness,
            "social_influence": social_influence,
            "info_weight": info_weight,
            "confidence_bound": confidence_bound,
            "dissent_cost": dissent_cost,
            "dissent_cost_std": dissent_cost_std,
            "norm_nonlinearity": norm_nonlinearity,
            "signal_rate": signal_rate,
            "signal_quality": signal_quality,
            "true_state": true_state,
            "signal_noise_scale": signal_noise_scale,
            "belief_noise_std": belief_noise_std,
            "p_tx": p_tx,
            "delta_hop": delta_hop,
            "signal_ttl": signal_ttl,
            "signal_seed_mode": signal_seed_mode,
            "init_belief_mean": init_belief_mean,
            "init_belief_std": init_belief_std,
            "init_expression_mean": init_expression_mean,
            "init_expression_std": init_expression_std,
            "shock_step": shock_step,
            "shock_type": shock_type,
            "shock_cost_multiplier": shock_cost_multiplier,
            "shock_rewire_fraction": shock_rewire_fraction,
            "shock_homophily": shock_homophily,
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

        self.graph: nx.Graph = build_network(
            network_type=config.network_type,
            n_agents=config.n_agents,
            avg_degree=config.avg_degree,
            rewire_prob=config.rewire_prob,
            homophily=config.homophily,
            rng=self.rng,
        )
        layout_seed = int(self.rng.integers(0, 2**31 - 1))
        self._layout_pos = nx.spring_layout(self.graph, seed=layout_seed)
        self.grid = mesa.discrete_space.Network(
            self.graph,
            random=self.random,
            layout=self._layout_pos,
        )
        self.space = self.grid

        weights = assign_influence_weights(
            self.graph,
            mode=config.influence_mode,
            rng=self.rng,
        )

        self._node_to_agent: dict[int, OpinionAgent] = {}
        for node_id in sorted(int(n) for n in self.graph.nodes()):
            if config.init_belief_std > 0.0:
                b0 = float(
                    np.clip(
                        self.rng.normal(config.init_belief_mean, config.init_belief_std),
                        0.0,
                        1.0,
                    )
                )
            else:
                b0 = float(np.clip(config.init_belief_mean, 0.0, 1.0))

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

            block = int(self.graph.nodes[node_id].get("block", 0))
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

        model_reporters = {
            name: (lambda m, metric=name: compute_model_metrics(m)[metric])
            for name in MODEL_METRIC_NAMES
        }
        agent_reporters = {
            "node_id": "node_id",
            "private_belief": "private_belief",
            "public_expression": "public_expression",
            "dissent_cost": "dissent_cost",
            "influence_weight": "influence_weight",
        }
        self.datacollector = mesa.DataCollector(
            model_reporters=model_reporters,
            agent_reporters=agent_reporters,
        )
        self.datacollector.collect(self)

    def _select_seed_nodes(self) -> list[int]:
        nodes = sorted(self._node_to_agent.keys())
        if not nodes:
            return []
        mode = self.config.signal_seed_mode
        rate = float(self.config.signal_rate)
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

        if self.config.signal_rate == 0.0 or self.config.info_weight == 0.0:
            return

        q_init = float(self.config.signal_quality)
        noise_std = float(self.config.signal_noise_scale) * (1.0 - q_init)
        ttl = int(self.config.signal_ttl)
        p_tx = float(self.config.p_tx)
        delta_hop = float(self.config.delta_hop)

        seed_nodes = self._select_seed_nodes()
        for seed_node in seed_nodes:
            xi = float(self.rng.normal(0.0, noise_std)) if noise_std > 0.0 else 0.0
            signal_val = float(np.clip(self.config.true_state + xi, 0.0, 1.0))
            self._node_to_agent[seed_node].received_signals.append((signal_val, q_init))

            if ttl <= 0 or q_init <= 0.0:
                continue

            visited: set[int] = {seed_node}
            queue: deque[tuple[int, int, float]] = deque([(seed_node, 0, q_init)])
            while queue:
                curr, hop, q_eff = queue.popleft()
                if hop >= ttl or q_eff <= 0.0:
                    continue
                for nbr in sorted(int(x) for x in self.graph.neighbors(curr)):
                    if nbr in visited:
                        continue
                    if self.rng.random() < (p_tx * q_eff):
                        visited.add(nbr)
                        q_next = q_eff * delta_hop
                        self._node_to_agent[nbr].received_signals.append(
                            (signal_val, q_next)
                        )
                        self.last_signal_transfers.append(
                            (curr, nbr, signal_val, float(q_next))
                        )
                        queue.append((nbr, hop + 1, q_next))

    def _apply_shock(self) -> None:
        if self.config.shock_type == "dissent_cost":
            mult = float(self.config.shock_cost_multiplier)
            for agent in self.agents:
                agent.dissent_cost = float(max(0.0, agent.dissent_cost * mult))
        elif self.config.shock_type == "network_rewire":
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
            self.grid = mesa.discrete_space.Network(
                self.graph,
                random=self.random,
                layout=self._layout_pos,
            )
            self.space = self.grid
            for agent in self.agents:
                agent.cell = self.grid[agent.node_id]
        else:
            raise ValueError(f"Unknown shock_type: {self.config.shock_type!r}")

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
        self.datacollector.collect(self)
