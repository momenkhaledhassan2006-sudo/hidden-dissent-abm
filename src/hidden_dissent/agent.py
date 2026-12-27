"""Agent definition and two-phase synchronous opinion/expression update rules."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import mesa
import networkx as nx

from hidden_dissent.metrics import norm_salience

if TYPE_CHECKING:
    from hidden_dissent.config import SimulationConfig
    from hidden_dissent.model import HiddenDissentModel

_LOGIT_DELTA: float = 1e-4


def _logit_delta(p: float, delta: float = _LOGIT_DELTA) -> float:
    """Clamped log-odds transform ``ln(clip_delta(p) / (1 - clip_delta(p)))``."""
    p_clipped = min(1.0 - delta, max(delta, float(p)))
    return math.log(p_clipped / (1.0 - p_clipped))


def _expit(z: float) -> float:
    """Numerically stable logistic sigmoid ``1 / (1 + exp(-z))``."""
    if z >= 0.0:
        return 1.0 / (1.0 + math.exp(-z))
    ez = math.exp(z)
    return ez / (1.0 + ez)


def compute_age_effect(age_percentile: float, mode: str) -> float:
    """Evaluate synthetic age-percentile transformation ``f(A_j)`` for ``age_effect_mode``."""
    a = float(age_percentile)
    if mode == "zero":
        return 0.0
    if mode == "positive":
        return a
    if mode == "negative":
        return -a
    if mode == "inverted_u":
        return 4.0 * a * (1.0 - a)
    raise ValueError(f"Unknown age_effect_mode: {mode!r}")


def compute_directed_potentials(
    receiver: OpinionAgent,
    neighbor: OpinionAgent,
    relationship_graph: nx.DiGraph | None,
    config: SimulationConfig,
    *,
    age_effect_mode: str | None = None,
) -> tuple[float, float]:
    """Compute unnormalized epistemic and normative potentials ``(v_ep, v_norm)`` live."""
    j = neighbor.node_id
    i = receiver.node_id
    if relationship_graph is not None and relationship_graph.has_edge(j, i):
        edge_data = relationship_graph[j][i]
        t_ij = float(edge_data.get("trust", config.trust_mean))
        r_ij = float(edge_data.get("relationship_strength", 0.5))
    else:
        t_ij = float(config.trust_mean)
        r_ij = 0.5

    mode = age_effect_mode if age_effect_mode is not None else config.age_effect_mode
    f_age = compute_age_effect(float(neighbor.age_percentile), mode)
    x_j = float(neighbor.topic_experience_score)
    c_j = float(neighbor.centrality)
    w_base = float(neighbor.influence_weight)

    score_ep = (
        float(config.beta_age_ep) * f_age
        + float(config.beta_experience_ep) * x_j
        + float(config.beta_trust_ep) * t_ij
        + float(config.beta_relationship_ep) * r_ij
        + float(config.beta_centrality_ep) * c_j
    )
    score_norm = (
        float(config.beta_age_norm) * f_age
        + float(config.beta_experience_norm) * x_j
        + float(config.beta_trust_norm) * t_ij
        + float(config.beta_relationship_norm) * r_ij
        + float(config.beta_centrality_norm) * c_j
    )

    agg = config.influence_aggregation
    if agg == "exponential":
        # Guard against float overflow for very large beta_* while keeping
        # standard scores bit-for-bit identical to math.exp(score).
        v_ep = w_base * math.exp(min(700.0, max(-700.0, score_ep)))
        v_norm = w_base * math.exp(min(700.0, max(-700.0, score_norm)))
    elif agg == "additive":
        v_ep = w_base * max(1e-6, 1.0 + score_ep)
        v_norm = w_base * max(1e-6, 1.0 + score_norm)
    else:
        raise ValueError(f"Unknown influence_aggregation: {agg!r}")

    return float(v_ep), float(v_norm)


class OpinionAgent(mesa.discrete_space.CellAgent):
    """Agent with an unobservable private belief and an observable public expression."""

    model: HiddenDissentModel

    def __init__(
        self,
        model: HiddenDissentModel,
        *,
        node_id: int,
        private_belief: float,
        public_expression: float,
        dissent_cost: float,
        influence_weight: float,
        stubbornness: float,
        block: int = 0,
        age_percentile: float = 0.5,
        topic_experience_score: float = 0.5,
        centrality: float = 0.0,
        susceptibility: float = 1.0,
    ) -> None:
        super().__init__(model)
        self.node_id: int = int(node_id)
        self.private_belief: float = float(private_belief)
        self.initial_belief: float = float(private_belief)
        self.public_expression: float = float(public_expression)
        self.dissent_cost: float = float(dissent_cost)
        self.influence_weight: float = float(influence_weight)
        self.stubbornness: float = float(stubbornness)
        self.block: int = int(block)
        self.age_percentile: float = float(age_percentile)
        self.topic_experience_score: float = float(topic_experience_score)
        self.centrality: float = float(centrality)
        self.susceptibility: float = float(susceptibility)
        self.received_signals: list[tuple[float, float]] = []

        self._next_private_belief: float = self.private_belief
        self._next_public_expression: float = self.public_expression

    def _aggregate_signals(self) -> tuple[float, float, float]:
        """Aggregate positive-weight signals received during the current step."""
        pos_signals = [(float(s), float(r)) for s, r in self.received_signals if r > 0.0]
        if not pos_signals:
            return 0.0, 0.0, 0.0
        total_r = sum(r for _, r in pos_signals)
        if total_r <= 0.0:
            return 0.0, 0.0, 0.0
        r_bar = max(r for _, r in pos_signals)
        s_bar = sum(r * s for s, r in pos_signals) / total_r
        w_info = float(self.model.config.info_weight) * r_bar
        return r_bar, s_bar, w_info

    def compute_next_state(self) -> None:
        """Compute ``t+1`` private belief and public expression from ``t`` observables only."""
        config = self.model.config
        rel_graph = getattr(self.model, "relationship_graph", None)
        active_age_mode = getattr(
            self.model, "_active_age_effect_mode", config.age_effect_mode
        )

        neighbors: list[OpinionAgent] = (
            sorted(
                (
                    nbr
                    for cell in self.cell.neighborhood
                    for nbr in cell.agents
                    if nbr is not self
                ),
                key=lambda a: a.node_id,
            )
            if self.cell is not None
            else []
        )

        # Compute live directed potentials (v_ep, v_norm) for each neighbor
        potentials: dict[int, tuple[float, float]] = {
            nbr.node_id: compute_directed_potentials(
                self,
                nbr,
                rel_graph,
                config,
                age_effect_mode=active_age_mode,
            )
            for nbr in neighbors
        }

        # 1. Evidence aggregation from delivered step-t signals
        _, s_bar, w_info = self._aggregate_signals()

        # 2. Bounded-confidence attention over neighbors' observable public expressions
        eps = float(config.confidence_bound)
        att_neighbors = [
            nbr
            for nbr in neighbors
            if abs(float(nbr.public_expression) - self.private_belief) <= eps
        ]
        e_att = 0.0
        w_soc = 0.0
        if att_neighbors:
            att_pot_sum = sum(potentials[nbr.node_id][0] for nbr in att_neighbors)
            if att_pot_sum > 0.0:
                e_att = sum(
                    (potentials[nbr.node_id][0] / att_pot_sum)
                    * float(nbr.public_expression)
                    for nbr in att_neighbors
                )
                w_soc = float(self.susceptibility) * float(config.social_influence)

        # 3. Private belief update
        w_anchor = float(self.stubbornness)
        w_self = 1.0 - w_anchor
        w_total = w_anchor + w_self + w_soc + w_info

        if config.belief_update_mode == "convex_fj":
            b_det = (
                w_anchor * self.initial_belief
                + w_self * self.private_belief
                + w_soc * e_att
                + w_info * s_bar
            ) / w_total
        elif config.belief_update_mode == "weighted_logit_pooling":
            z_num = 0.0
            if w_anchor > 0.0:
                z_num += w_anchor * _logit_delta(self.initial_belief)
            if w_self > 0.0:
                z_num += w_self * _logit_delta(self.private_belief)
            if w_soc > 0.0:
                z_num += w_soc * _logit_delta(e_att)
            if w_info > 0.0:
                z_num += w_info * _logit_delta(s_bar)
            b_det = _expit(z_num / w_total)
        else:
            raise ValueError(
                f"Unsupported belief_update_mode: {config.belief_update_mode!r}"
            )

        noise_std = float(config.belief_noise_std)
        if noise_std > 0.0:
            b_next = b_det + float(self.model.rng.normal(0.0, noise_std))
        else:
            b_next = b_det
        b_next = float(min(1.0, max(0.0, b_next)))
        self._next_private_belief = b_next

        # 4. Public expression update (Kuran reputational conformity)
        if not neighbors:
            self._next_public_expression = b_next
            return

        norm_pot_sum = sum(potentials[nbr.node_id][1] for nbr in neighbors)
        if norm_pot_sum <= 0.0:
            self._next_public_expression = b_next
            return

        e_norm = sum(
            (potentials[nbr.node_id][1] / norm_pot_sum)
            * float(nbr.public_expression)
            for nbr in neighbors
        )
        salience = norm_salience(
            e_norm,
            float(config.norm_nonlinearity),
            mode=config.norm_salience_mode,
        )
        c = float(self.dissent_cost)
        e_next = (b_next + c * salience) / (1.0 + c)
        self._next_public_expression = float(min(1.0, max(0.0, e_next)))

    def commit_next_state(self) -> None:
        """Commit staged ``t+1`` states synchronously."""
        self.private_belief = self._next_private_belief
        self.public_expression = self._next_public_expression
