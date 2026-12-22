"""Hidden Dissent, Visible Consensus: Mesa 3.5 ABM package."""

from hidden_dissent.agent import OpinionAgent
from hidden_dissent.config import SCENARIO_NAMES, SimulationConfig, get_scenario_config
from hidden_dissent.metrics import (
    bimodality_coefficient,
    cascade_jump_stats,
    compute_model_metrics,
    hysteresis_area,
    norm_salience,
)
from hidden_dissent.model import HiddenDissentModel
from hidden_dissent.network import (
    assign_influence_weights,
    build_network,
    rewire_network_step,
)

__all__ = [
    "SCENARIO_NAMES",
    "SimulationConfig",
    "get_scenario_config",
    "OpinionAgent",
    "HiddenDissentModel",
    "build_network",
    "assign_influence_weights",
    "rewire_network_step",
    "norm_salience",
    "compute_model_metrics",
    "bimodality_coefficient",
    "hysteresis_area",
    "cascade_jump_stats",
]
