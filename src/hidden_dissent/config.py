"""Configuration dataclasses and canonical benchmark scenario presets."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

SCENARIO_NAMES: tuple[str, ...] = (
    "info_only",
    "social_influence",
    "conformity_dissent",
    "combined",
    "institutional_shock",
)

VALID_NETWORK_TYPES: frozenset[str] = frozenset(
    {"erdos_renyi", "watts_strogatz", "barabasi_albert", "homophilic_sbm"}
)
VALID_INFLUENCE_MODES: frozenset[str] = frozenset({"uniform", "degree", "lognormal"})
VALID_BELIEF_MODES: frozenset[str] = frozenset({"convex_fj", "bayesian_log_odds"})
VALID_SIGNAL_SEED_MODES: frozenset[str] = frozenset({"random", "hubs", "fixed"})
VALID_SHOCK_TYPES: frozenset[str] = frozenset({"dissent_cost", "network_rewire"})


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
    belief_update_mode: str = "convex_fj"
    stubbornness: float = 0.25
    social_influence: float = 0.35
    info_weight: float = 0.60
    confidence_bound: float = 0.35
    dissent_cost: float = 2.5
    dissent_cost_std: float = 0.0
    norm_nonlinearity: float = 4.0
    signal_rate: float = 0.20
    signal_quality: float = 0.85
    true_state: float = 0.15
    signal_noise_scale: float = 0.35
    belief_noise_std: float = 0.0
    p_tx: float = 0.70
    delta_hop: float = 0.85
    signal_ttl: int = 3
    signal_seed_mode: str = "random"
    init_belief_mean: float = 0.32
    init_belief_std: float = 0.12
    init_expression_mean: float | None = 0.85
    init_expression_std: float = 0.05
    shock_step: int | None = None
    shock_type: str = "dissent_cost"
    shock_cost_multiplier: float = 0.25
    shock_rewire_fraction: float = 0.30
    shock_homophily: float = 0.80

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
        if self.belief_update_mode not in VALID_BELIEF_MODES:
            raise ValueError(
                f"belief_update_mode must be one of {sorted(VALID_BELIEF_MODES)}, got {self.belief_update_mode!r}"
            )
        if not (0.0 <= self.stubbornness <= 1.0):
            raise ValueError(f"stubbornness must be in [0, 1], got {self.stubbornness}")
        if self.social_influence < 0.0:
            raise ValueError(f"social_influence must be >= 0, got {self.social_influence}")
        if self.info_weight < 0.0:
            raise ValueError(f"info_weight must be >= 0, got {self.info_weight}")
        if not (0.0 < self.confidence_bound <= 1.0):
            raise ValueError(
                f"confidence_bound must be in (0, 1], got {self.confidence_bound}"
            )
        if self.dissent_cost < 0.0:
            raise ValueError(f"dissent_cost must be >= 0, got {self.dissent_cost}")
        if self.dissent_cost_std < 0.0:
            raise ValueError(f"dissent_cost_std must be >= 0, got {self.dissent_cost_std}")
        if self.norm_nonlinearity < 1.0:
            raise ValueError(
                f"norm_nonlinearity must be >= 1.0, got {self.norm_nonlinearity}"
            )
        if not (0.0 <= self.signal_rate <= 1.0):
            raise ValueError(f"signal_rate must be in [0, 1], got {self.signal_rate}")
        if not (0.0 <= self.signal_quality <= 1.0):
            raise ValueError(f"signal_quality must be in [0, 1], got {self.signal_quality}")
        if not (0.0 <= self.true_state <= 1.0):
            raise ValueError(f"true_state must be in [0, 1], got {self.true_state}")
        if self.signal_noise_scale < 0.0:
            raise ValueError(
                f"signal_noise_scale must be >= 0, got {self.signal_noise_scale}"
            )
        if self.belief_noise_std < 0.0:
            raise ValueError(f"belief_noise_std must be >= 0, got {self.belief_noise_std}")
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
        if self.init_belief_std < 0.0:
            raise ValueError(f"init_belief_std must be >= 0, got {self.init_belief_std}")
        if self.init_expression_mean is not None and not (
            0.0 <= self.init_expression_mean <= 1.0
        ):
            raise ValueError(
                f"init_expression_mean must be in [0, 1] or None, got {self.init_expression_mean}"
            )
        if self.init_expression_std < 0.0:
            raise ValueError(
                f"init_expression_std must be >= 0, got {self.init_expression_std}"
            )
        if self.shock_step is not None and self.shock_step < 1:
            raise ValueError(f"shock_step must be >= 1 or None, got {self.shock_step}")
        if self.shock_type not in VALID_SHOCK_TYPES:
            raise ValueError(
                f"shock_type must be one of {sorted(VALID_SHOCK_TYPES)}, got {self.shock_type!r}"
            )
        if self.shock_cost_multiplier < 0.0:
            raise ValueError(
                f"shock_cost_multiplier must be >= 0, got {self.shock_cost_multiplier}"
            )
        if not (0.0 <= self.shock_rewire_fraction <= 1.0):
            raise ValueError(
                f"shock_rewire_fraction must be in [0, 1], got {self.shock_rewire_fraction}"
            )
        if not (0.0 <= self.shock_homophily <= 1.0):
            raise ValueError(
                f"shock_homophily must be in [0, 1], got {self.shock_homophily}"
            )

    def to_model_kwargs(self) -> dict[str, Any]:
        """Return keyword arguments suitable for ``HiddenDissentModel(**kwargs)``."""
        data = asdict(self)
        data.pop("steps", None)
        return data


def get_scenario_config(name: str) -> SimulationConfig:
    """Return the canonical ``SimulationConfig`` for one of the five benchmark scenarios."""
    if name == "info_only":
        return SimulationConfig(
            social_influence=0.0,
            dissent_cost=0.0,
            signal_rate=0.25,
            signal_quality=0.85,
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
            signal_quality=0.85,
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
            signal_quality=0.80,
            true_state=0.20,
            shock_step=30,
            shock_type="dissent_cost",
            shock_cost_multiplier=0.25,
        )
    raise ValueError(f"Unknown scenario {name!r}. Expected one of {SCENARIO_NAMES}.")
