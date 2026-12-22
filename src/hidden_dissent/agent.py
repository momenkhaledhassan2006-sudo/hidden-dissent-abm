"""Agent definition and two-phase synchronous opinion/expression update rules."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import mesa

from hidden_dissent.metrics import norm_salience

if TYPE_CHECKING:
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
        self.received_signals: list[tuple[float, float]] = []

        self._next_private_belief: float = self.private_belief
        self._next_public_expression: float = self.public_expression

    def _aggregate_signals(self) -> tuple[float, float, float]:
        """Aggregate positive-quality signals received during the current step."""
        pos_signals = [(float(s), float(q)) for s, q in self.received_signals if q > 0.0]
        if not pos_signals:
            return 0.0, 0.0, 0.0
        total_q = sum(q for _, q in pos_signals)
        if total_q <= 0.0:
            return 0.0, 0.0, 0.0
        q_bar = max(q for _, q in pos_signals)
        s_bar = sum(q * s for s, q in pos_signals) / total_q
        w_info = float(self.model.config.info_weight) * q_bar
        return q_bar, s_bar, w_info

    def compute_next_state(self) -> None:
        """Compute ``t+1`` private belief and public expression from ``t`` observables only."""
        config = self.model.config
        neighbors: list[OpinionAgent] = (
            [
                nbr
                for cell in self.cell.neighborhood
                for nbr in cell.agents
                if nbr is not self
            ]
            if self.cell is not None
            else []
        )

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
            att_weight_sum = sum(float(nbr.influence_weight) for nbr in att_neighbors)
            if att_weight_sum > 0.0:
                e_att = (
                    sum(
                        float(nbr.influence_weight) * float(nbr.public_expression)
                        for nbr in att_neighbors
                    )
                    / att_weight_sum
                )
                w_soc = float(config.social_influence)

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
        elif config.belief_update_mode == "bayesian_log_odds":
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

        norm_weight_sum = sum(float(nbr.influence_weight) for nbr in neighbors)
        if norm_weight_sum <= 0.0:
            self._next_public_expression = b_next
            return

        e_norm = (
            sum(
                float(nbr.influence_weight) * float(nbr.public_expression)
                for nbr in neighbors
            )
            / norm_weight_sum
        )
        salience = norm_salience(e_norm, float(config.norm_nonlinearity))
        c = float(self.dissent_cost)
        e_next = (b_next + c * salience) / (1.0 + c)
        self._next_public_expression = float(min(1.0, max(0.0, e_next)))

    def commit_next_state(self) -> None:
        """Commit staged ``t+1`` states synchronously."""
        self.private_belief = self._next_private_belief
        self.public_expression = self._next_public_expression
