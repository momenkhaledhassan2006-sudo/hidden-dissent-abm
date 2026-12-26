"""Configuration dataclasses and canonical benchmark scenario presets."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Any

SCENARIO_NAMES: tuple[str, ...] = (
    # Family A: Emergence (init_expression_mean=None -> e_i(0) == b_i(0))
    "emergence_symmetric",
    "emergence_skewed",
    "emergence_polarized",
    # Family B: Persistence
    "info_only",
    "social_influence",
    "conformity_dissent",
    "combined",
    # Family C: Transitions (mid-run shocks at shock_step=30)
    "institutional_shock",
    "transition_network_rewire",
    "transition_info_access",
    "transition_community_bridge",
    "transition_credibility_shift",
)

VALID_NETWORK_TYPES: frozenset[str] = frozenset(
    {"erdos_renyi", "watts_strogatz", "barabasi_albert", "homophilic_sbm"}
)
VALID_INFLUENCE_MODES: frozenset[str] = frozenset(
    {"uniform", "degree", "lognormal", "heterogeneous"}
)
VALID_INFLUENCE_AGGREGATIONS: frozenset[str] = frozenset({"exponential", "additive"})
VALID_AGE_EFFECT_MODES: frozenset[str] = frozenset(
    {"zero", "positive", "negative", "inverted_u"}
)
VALID_BELIEF_MODES: frozenset[str] = frozenset(
    {"convex_fj", "weighted_logit_pooling"}
)
VALID_NORM_SALIENCE_MODES: frozenset[str] = frozenset({"hill", "logistic"})
VALID_SIGNAL_SEED_MODES: frozenset[str] = frozenset({"random", "hubs", "fixed"})
VALID_SHOCK_TYPES: frozenset[str] = frozenset(
    {
        "dissent_cost",
        "network_rewire",
        "info_access",
        "community_bridge",
        "credibility_shift",
        "influence_redistribution",
    }
)


@dataclass(frozen=True)
class SimulationConfig:
    """Validated parameter container for ``HiddenDissentModel`` runs."""

    n_agents: int = 80
    steps: int = 80
    network_type: str = "watts_strogatz"
    avg_degree: int = 6
    rewire_prob: float = 0.15
    homophily: float = 0.5
    influence_mode: str = "uniform"
    influence_aggregation: str = "exponential"
    heterogeneous_attributes: bool = True
    age_effect_mode: str = "zero"
    age_experience_corr: float = 0.0
    trust_mean: float = 0.5
    trust_std: float = 0.20
    relationship_std: float = 0.20
    weak_bridge_strength: float | None = None
    susceptibility_std: float = 0.0
    beta_age_ep: float = 0.0
    beta_experience_ep: float = 0.0
    beta_trust_ep: float = 0.0
    beta_relationship_ep: float = 0.0
    beta_centrality_ep: float = 0.0
    beta_age_norm: float = 0.0
    beta_experience_norm: float = 0.0
    beta_trust_norm: float = 0.0
    beta_relationship_norm: float = 0.0
    beta_centrality_norm: float = 0.0
    belief_update_mode: str = "convex_fj"
    stubbornness: float = 0.25
    social_influence: float = 0.35
    info_weight: float = 0.60
    confidence_bound: float = 0.35
    dissent_cost: float = 2.5
    dissent_cost_std: float = 0.0
    norm_nonlinearity: float = 4.0
    norm_salience_mode: str = "hill"
    signal_rate: float = 0.20
    info_accuracy: float = 0.85
    base_source_credibility: float = 0.85
    credibility_experience_weight: float = 0.0
    info_trust_weight: float = 0.0
    tx_relationship_weight: float = 0.0
    true_state: float = 0.15
    signal_noise_scale: float = 0.35
    belief_noise_std: float = 0.0
    p_tx: float = 0.70
    delta_hop: float = 0.85
    signal_ttl: int = 3
    signal_seed_mode: str = "random"
    init_belief_mean: float = 0.32
    init_belief_std: float = 0.12
    init_belief_block1_mean: float | None = None
    init_expression_mean: float | None = 0.85
    init_expression_std: float = 0.05
    shock_step: int | None = None
    shock_type: str = "dissent_cost"
    shock_cost_multiplier: float = 0.25
    shock_rewire_fraction: float = 0.30
    shock_homophily: float = 0.80
    shock_signal_rate: float = 0.40
    shock_info_accuracy: float = 0.90
    shock_bridge_count: int = 12
    shock_credibility_multiplier: float = 0.50
    collect_agent_data: bool = True

    def __post_init__(self) -> None:
        if self.n_agents < 1:
            raise ValueError(f"n_agents must be >= 1, got {self.n_agents}")
        if self.steps < 1:
            raise ValueError(f"steps must be >= 1, got {self.steps}")
        if self.network_type not in VALID_NETWORK_TYPES:
            raise ValueError(
                f"network_type must be one of {sorted(VALID_NETWORK_TYPES)}, got {self.network_type!r}"
            )
        if self.avg_degree < 0:
            raise ValueError(f"avg_degree must be >= 0, got {self.avg_degree}")
        if not (0.0 <= self.rewire_prob <= 1.0):
            raise ValueError(f"rewire_prob must be in [0, 1], got {self.rewire_prob}")
        if not (0.0 <= self.homophily <= 1.0):
            raise ValueError(f"homophily must be in [0, 1], got {self.homophily}")
        if self.influence_mode not in VALID_INFLUENCE_MODES:
            raise ValueError(
                f"influence_mode must be one of {sorted(VALID_INFLUENCE_MODES)}, got {self.influence_mode!r}"
            )
        if self.influence_aggregation not in VALID_INFLUENCE_AGGREGATIONS:
            raise ValueError(
                f"influence_aggregation must be one of {sorted(VALID_INFLUENCE_AGGREGATIONS)}, "
                f"got {self.influence_aggregation!r}"
            )
        if self.age_effect_mode not in VALID_AGE_EFFECT_MODES:
            raise ValueError(
                f"age_effect_mode must be one of {sorted(VALID_AGE_EFFECT_MODES)}, "
                f"got {self.age_effect_mode!r}"
            )
        if not (-1.0 <= self.age_experience_corr <= 1.0):
            raise ValueError(
                f"age_experience_corr must be in [-1, 1], got {self.age_experience_corr}"
            )
        if not (0.0 <= self.trust_mean <= 1.0):
            raise ValueError(f"trust_mean must be in [0, 1], got {self.trust_mean}")
        if not math.isfinite(self.trust_std) or self.trust_std < 0.0:
            raise ValueError(f"trust_std must be finite and >= 0, got {self.trust_std}")
        if not math.isfinite(self.relationship_std) or self.relationship_std < 0.0:
            raise ValueError(
                f"relationship_std must be finite and >= 0, got {self.relationship_std}"
            )
        if self.weak_bridge_strength is not None and not (
            0.0 <= self.weak_bridge_strength <= 1.0
        ):
            raise ValueError(
                f"weak_bridge_strength must be in [0, 1] or None, got {self.weak_bridge_strength}"
            )
        if self.susceptibility_std < 0.0 or not math.isfinite(self.susceptibility_std):
            raise ValueError(
                f"susceptibility_std must be finite and >= 0, got {self.susceptibility_std}"
            )

        for beta_name in (
            "beta_age_ep",
            "beta_experience_ep",
            "beta_trust_ep",
            "beta_relationship_ep",
            "beta_centrality_ep",
            "beta_age_norm",
            "beta_experience_norm",
            "beta_trust_norm",
            "beta_relationship_norm",
            "beta_centrality_norm",
        ):
            val = getattr(self, beta_name)
            if not math.isfinite(val):
                raise ValueError(f"{beta_name} must be finite, got {val}")

        if self.belief_update_mode not in VALID_BELIEF_MODES:
            raise ValueError(
                f"belief_update_mode must be one of {sorted(VALID_BELIEF_MODES)}, got {self.belief_update_mode!r}"
            )
        if not (0.0 <= self.stubbornness <= 1.0):
            raise ValueError(f"stubbornness must be in [0, 1], got {self.stubbornness}")
        if not math.isfinite(self.social_influence) or self.social_influence < 0.0:
            raise ValueError(f"social_influence must be finite and >= 0, got {self.social_influence}")
        if not math.isfinite(self.info_weight) or self.info_weight < 0.0:
            raise ValueError(f"info_weight must be finite and >= 0, got {self.info_weight}")
        if not (0.0 < self.confidence_bound <= 1.0):
            raise ValueError(
                f"confidence_bound must be in (0, 1], got {self.confidence_bound}"
            )
        if not math.isfinite(self.dissent_cost) or self.dissent_cost < 0.0:
            raise ValueError(f"dissent_cost must be finite and >= 0, got {self.dissent_cost}")
        if not math.isfinite(self.dissent_cost_std) or self.dissent_cost_std < 0.0:
            raise ValueError(f"dissent_cost_std must be finite and >= 0, got {self.dissent_cost_std}")
        if not math.isfinite(self.norm_nonlinearity) or self.norm_nonlinearity < 1.0:
            raise ValueError(
                f"norm_nonlinearity must be finite and >= 1.0, got {self.norm_nonlinearity}"
            )
        if self.norm_salience_mode not in VALID_NORM_SALIENCE_MODES:
            raise ValueError(
                f"norm_salience_mode must be one of {sorted(VALID_NORM_SALIENCE_MODES)}, "
                f"got {self.norm_salience_mode!r}"
            )
        if not (0.0 <= self.signal_rate <= 1.0):
            raise ValueError(f"signal_rate must be in [0, 1], got {self.signal_rate}")
        if not (0.0 <= self.info_accuracy <= 1.0):
            raise ValueError(f"info_accuracy must be in [0, 1], got {self.info_accuracy}")
        if not (0.0 <= self.base_source_credibility <= 1.0):
            raise ValueError(
                f"base_source_credibility must be in [0, 1], got {self.base_source_credibility}"
            )
        if not (0.0 <= self.credibility_experience_weight <= 1.0):
            raise ValueError(
                f"credibility_experience_weight must be in [0, 1], "
                f"got {self.credibility_experience_weight}"
            )
        if not (0.0 <= self.info_trust_weight <= 1.0):
            raise ValueError(
                f"info_trust_weight must be in [0, 1], got {self.info_trust_weight}"
            )
        if not (-1.0 <= self.tx_relationship_weight <= 1.0):
            raise ValueError(
                f"tx_relationship_weight must be in [-1, 1], got {self.tx_relationship_weight}"
            )
        if not (0.0 <= self.true_state <= 1.0):
            raise ValueError(f"true_state must be in [0, 1], got {self.true_state}")
        if not math.isfinite(self.signal_noise_scale) or self.signal_noise_scale < 0.0:
            raise ValueError(
                f"signal_noise_scale must be finite and >= 0, got {self.signal_noise_scale}"
            )
        if not math.isfinite(self.belief_noise_std) or self.belief_noise_std < 0.0:
            raise ValueError(f"belief_noise_std must be finite and >= 0, got {self.belief_noise_std}")
        if not (0.0 <= self.p_tx <= 1.0):
            raise ValueError(f"p_tx must be in [0, 1], got {self.p_tx}")
        if not (0.0 <= self.delta_hop <= 1.0):
            raise ValueError(f"delta_hop must be in [0, 1], got {self.delta_hop}")
        if self.signal_ttl < 0:
            raise ValueError(f"signal_ttl must be >= 0, got {self.signal_ttl}")
        if self.signal_seed_mode not in VALID_SIGNAL_SEED_MODES:
            raise ValueError(
                f"signal_seed_mode must be one of {sorted(VALID_SIGNAL_SEED_MODES)}, got {self.signal_seed_mode!r}"
            )
        if not (0.0 <= self.init_belief_mean <= 1.0):
            raise ValueError(
                f"init_belief_mean must be in [0, 1], got {self.init_belief_mean}"
            )
        if not math.isfinite(self.init_belief_std) or self.init_belief_std < 0.0:
            raise ValueError(f"init_belief_std must be finite and >= 0, got {self.init_belief_std}")
        if self.init_belief_block1_mean is not None and not (
            0.0 <= self.init_belief_block1_mean <= 1.0
        ):
            raise ValueError(
                f"init_belief_block1_mean must be in [0, 1] or None, "
                f"got {self.init_belief_block1_mean}"
            )
        if self.init_expression_mean is not None and not (
            0.0 <= self.init_expression_mean <= 1.0
        ):
            raise ValueError(
                f"init_expression_mean must be in [0, 1] or None, got {self.init_expression_mean}"
            )
        if not math.isfinite(self.init_expression_std) or self.init_expression_std < 0.0:
            raise ValueError(
                f"init_expression_std must be finite and >= 0, got {self.init_expression_std}"
            )
        if self.shock_step is not None and self.shock_step < 1:
            raise ValueError(f"shock_step must be >= 1 or None, got {self.shock_step}")
        if self.shock_type not in VALID_SHOCK_TYPES:
            raise ValueError(
                f"shock_type must be one of {sorted(VALID_SHOCK_TYPES)}, got {self.shock_type!r}"
            )
        if not math.isfinite(self.shock_cost_multiplier) or self.shock_cost_multiplier < 0.0:
            raise ValueError(
                f"shock_cost_multiplier must be finite and >= 0, got {self.shock_cost_multiplier}"
            )
        if not (0.0 <= self.shock_rewire_fraction <= 1.0):
            raise ValueError(
                f"shock_rewire_fraction must be in [0, 1], got {self.shock_rewire_fraction}"
            )
        if not (0.0 <= self.shock_homophily <= 1.0):
            raise ValueError(
                f"shock_homophily must be in [0, 1], got {self.shock_homophily}"
            )
        if not (0.0 <= self.shock_signal_rate <= 1.0):
            raise ValueError(
                f"shock_signal_rate must be in [0, 1], got {self.shock_signal_rate}"
            )
        if not (0.0 <= self.shock_info_accuracy <= 1.0):
            raise ValueError(
                f"shock_info_accuracy must be in [0, 1], got {self.shock_info_accuracy}"
            )
        if self.shock_bridge_count < 0:
            raise ValueError(
                f"shock_bridge_count must be >= 0, got {self.shock_bridge_count}"
            )
        if not math.isfinite(self.shock_credibility_multiplier) or self.shock_credibility_multiplier < 0.0:
            raise ValueError(
                f"shock_credibility_multiplier must be finite and >= 0, "
                f"got {self.shock_credibility_multiplier}"
            )

    def to_model_kwargs(self) -> dict[str, Any]:
        """Return keyword arguments suitable for ``HiddenDissentModel(**kwargs)``."""
        data = asdict(self)
        data.pop("steps", None)
        return data


def get_scenario_config(name: str) -> SimulationConfig:
    """Return the canonical ``SimulationConfig`` for one of the 12 benchmark scenarios."""
    # Family A: Emergence (strictly e_i(0) == b_i(0))
    if name == "emergence_symmetric":
        return SimulationConfig(
            social_influence=0.35,
            stubbornness=0.25,
            confidence_bound=0.35,
            dissent_cost=2.5,
            norm_nonlinearity=4.0,
            signal_rate=0.20,
            info_accuracy=0.85,
            base_source_credibility=0.85,
            true_state=0.15,
            init_belief_mean=0.50,
            init_belief_std=0.25,
            init_expression_mean=None,
        )
    if name == "emergence_skewed":
        return SimulationConfig(
            social_influence=0.35,
            stubbornness=0.25,
            confidence_bound=0.35,
            dissent_cost=2.5,
            norm_nonlinearity=4.0,
            signal_rate=0.20,
            info_accuracy=0.85,
            base_source_credibility=0.85,
            true_state=0.15,
            init_belief_mean=0.35,
            init_belief_std=0.15,
            init_expression_mean=None,
        )
    if name == "emergence_polarized":
        return SimulationConfig(
            network_type="homophilic_sbm",
            homophily=0.80,
            social_influence=0.35,
            stubbornness=0.25,
            confidence_bound=0.35,
            dissent_cost=2.5,
            norm_nonlinearity=4.0,
            signal_rate=0.20,
            info_accuracy=0.85,
            base_source_credibility=0.85,
            true_state=0.15,
            init_belief_mean=0.25,
            init_belief_block1_mean=0.75,
            init_belief_std=0.10,
            init_expression_mean=None,
        )

    # Family B: Persistence
    if name == "info_only":
        return SimulationConfig(
            social_influence=0.0,
            dissent_cost=0.0,
            signal_rate=0.25,
            info_accuracy=0.85,
            base_source_credibility=0.85,
            true_state=0.20,
            init_belief_mean=0.75,
            init_belief_std=0.12,
            init_expression_mean=None,
        )
    if name == "social_influence":
        return SimulationConfig(
            signal_rate=0.0,
            info_weight=0.0,
            dissent_cost=0.0,
            social_influence=0.60,
            stubbornness=0.15,
            confidence_bound=0.40,
            init_belief_mean=0.50,
            init_belief_std=0.25,
            init_expression_mean=None,
        )
    if name == "conformity_dissent":
        return SimulationConfig(
            signal_rate=0.0,
            info_weight=0.0,
            social_influence=0.15,
            stubbornness=0.30,
            confidence_bound=0.35,
            dissent_cost=3.0,
            norm_nonlinearity=4.0,
            init_belief_mean=0.32,
            init_belief_std=0.12,
            init_expression_mean=0.85,
        )
    if name == "combined":
        return SimulationConfig(
            signal_rate=0.20,
            info_accuracy=0.85,
            base_source_credibility=0.85,
            true_state=0.15,
            info_weight=0.60,
            social_influence=0.35,
            stubbornness=0.20,
            confidence_bound=0.35,
            dissent_cost=2.5,
            norm_nonlinearity=4.0,
            init_belief_mean=0.32,
            init_belief_std=0.12,
            init_expression_mean=0.85,
        )

    # Family C: Transitions
    if name == "institutional_shock":
        return SimulationConfig(
            init_belief_mean=0.32,
            init_belief_std=0.12,
            init_expression_mean=0.85,
            dissent_cost=3.0,
            norm_nonlinearity=4.0,
            social_influence=0.20,
            stubbornness=0.25,
            confidence_bound=0.35,
            signal_rate=0.05,
            info_accuracy=0.80,
            base_source_credibility=0.80,
            true_state=0.20,
            shock_step=30,
            shock_type="dissent_cost",
            shock_cost_multiplier=0.25,
        )
    if name == "transition_network_rewire":
        return SimulationConfig(
            init_belief_mean=0.32,
            init_belief_std=0.12,
            init_expression_mean=0.85,
            dissent_cost=3.0,
            norm_nonlinearity=4.0,
            social_influence=0.20,
            stubbornness=0.25,
            confidence_bound=0.35,
            signal_rate=0.05,
            info_accuracy=0.80,
            base_source_credibility=0.80,
            true_state=0.20,
            shock_step=30,
            shock_type="network_rewire",
            shock_rewire_fraction=0.30,
            shock_homophily=0.80,
        )
    if name == "transition_info_access":
        return SimulationConfig(
            init_belief_mean=0.32,
            init_belief_std=0.12,
            init_expression_mean=0.85,
            dissent_cost=3.0,
            norm_nonlinearity=4.0,
            social_influence=0.20,
            stubbornness=0.25,
            confidence_bound=0.35,
            signal_rate=0.05,
            info_accuracy=0.80,
            base_source_credibility=0.80,
            true_state=0.20,
            shock_step=30,
            shock_type="info_access",
            shock_signal_rate=0.40,
            shock_info_accuracy=0.90,
        )
    if name == "transition_community_bridge":
        return SimulationConfig(
            network_type="homophilic_sbm",
            homophily=0.85,
            init_belief_mean=0.25,
            init_belief_block1_mean=0.75,
            init_belief_std=0.10,
            init_expression_mean=0.85,
            dissent_cost=2.5,
            norm_nonlinearity=4.0,
            social_influence=0.25,
            stubbornness=0.25,
            confidence_bound=0.35,
            signal_rate=0.15,
            info_accuracy=0.85,
            base_source_credibility=0.85,
            true_state=0.20,
            shock_step=30,
            shock_type="community_bridge",
            shock_bridge_count=12,
        )
    if name == "transition_credibility_shift":
        return SimulationConfig(
            init_belief_mean=0.32,
            init_belief_std=0.12,
            init_expression_mean=0.85,
            dissent_cost=3.0,
            norm_nonlinearity=4.0,
            social_influence=0.20,
            stubbornness=0.25,
            confidence_bound=0.35,
            signal_rate=0.20,
            info_accuracy=0.85,
            base_source_credibility=0.85,
            true_state=0.20,
            shock_step=30,
            shock_type="credibility_shift",
            shock_credibility_multiplier=0.50,
        )

    raise ValueError(f"Unknown scenario {name!r}. Expected one of {SCENARIO_NAMES}.")
