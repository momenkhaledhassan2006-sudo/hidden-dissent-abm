"""Hidden Dissent, Visible Consensus: Mesa 3.5 ABM package."""

from hidden_dissent.agent import (
    OpinionAgent,
    compute_age_effect,
    compute_directed_potentials,
)
from hidden_dissent.config import SCENARIO_NAMES, SimulationConfig, get_scenario_config
from hidden_dissent.metrics import (
    bimodality_coefficient,
    cascade_jump_stats,
    compute_hidden_dissent_at_threshold,
    compute_model_metrics,
    hysteresis_area,
    norm_salience,
    slope_matched_logistic_kappa,
)
from hidden_dissent.model import MODEL_METRIC_NAMES, HiddenDissentModel
from hidden_dissent.network import (
    add_community_bridges,
    assign_influence_weights,
    build_network,
    build_relationship_graph,
    compute_node_centralities,
    generate_agent_attributes,
    network_segregation_assortativity,
    rewire_network_step,
    sync_relationship_graph,
)

__all__ = [
    "SCENARIO_NAMES",
    "MODEL_METRIC_NAMES",
    "SimulationConfig",
    "get_scenario_config",
    "OpinionAgent",
    "compute_age_effect",
    "compute_directed_potentials",
    "HiddenDissentModel",
    "build_network",
    "assign_influence_weights",
    "compute_node_centralities",
    "generate_agent_attributes",
    "build_relationship_graph",
    "sync_relationship_graph",
    "add_community_bridges",
    "rewire_network_step",
    "network_segregation_assortativity",
    "norm_salience",
    "slope_matched_logistic_kappa",
    "compute_hidden_dissent_at_threshold",
    "compute_model_metrics",
    "bimodality_coefficient",
    "hysteresis_area",
    "cascade_jump_stats",
]
