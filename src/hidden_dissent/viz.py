"""Interactive Solara visualization strictly decoupled from batch experiments."""

from __future__ import annotations

from typing import Any

import matplotlib
import matplotlib.cm as cm
import matplotlib.colors as mcolors
from matplotlib.figure import Figure
import networkx as nx
import numpy as np
import solara
from mesa.visualization import Slider, SolaraViz, SpaceRenderer, make_plot_component
from mesa.visualization.components import AgentPortrayalStyle
from mesa.visualization.space_drawers import NetworkSpaceDrawer
from mesa.visualization.utils import update_counter

from hidden_dissent.agent import compute_directed_potentials
from hidden_dissent.config import (
    SCENARIO_NAMES,
    VALID_AGE_EFFECT_MODES,
    SimulationConfig,
    get_scenario_config,
)
from hidden_dissent.metrics import compute_model_metrics
from hidden_dissent.model import HiddenDissentModel


_SLIDER_PARAM_KEYS: tuple[str, ...] = (
    "dissent_cost",
    "norm_nonlinearity",
    "social_influence",
    "stubbornness",
    "confidence_bound",
    "age_effect_mode",
    "beta_experience_ep",
    "beta_trust_ep",
    "beta_age_norm",
    "beta_relationship_norm",
    "signal_rate",
    "info_accuracy",
    "info_trust_weight",
    "true_state",
    "n_agents",
)


def _preset_slider_values(scenario: str) -> dict[str, Any]:
    """Return canonical slider defaults for a named preset."""
    cfg = get_scenario_config(scenario) if scenario in SCENARIO_NAMES else SimulationConfig()
    return {k: getattr(cfg, k) for k in _SLIDER_PARAM_KEYS}


class _SolaraHiddenDissentModel(HiddenDissentModel):
    """Thin ``SolaraViz`` adapter preserving string ``scenario`` selection.

    ``mesa.Model.__init__`` sets ``self.scenario`` to an empty
    ``mesa.experimental.scenarios.Scenario`` object, which causes Mesa 3.5.5's
    ``ModelController.do_reset`` to overwrite a string ``scenario`` parameter
    with a ``Scenario`` instance on Reset. In addition, SolaraViz passes every
    slider value as an explicit kwarg on Reset; when the user switches the
    ``scenario`` dropdown to another preset, any slider still equal to the
    *previous* preset's default is ignored so the newly selected preset's true
    parameters load cleanly without changing ``HiddenDissentModel`` itself.
    """

    _last_preset_name: str | None = None
    _last_preset_defaults: dict[str, Any] | None = None

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        scenario = kwargs.get("scenario")
        if (
            isinstance(scenario, str)
            and scenario in SCENARIO_NAMES
            and self.__class__._last_preset_name is not None
            and scenario != self.__class__._last_preset_name
            and self.__class__._last_preset_defaults is not None
        ):
            prev_defaults = self.__class__._last_preset_defaults
            for key in _SLIDER_PARAM_KEYS:
                if key in kwargs and kwargs[key] == prev_defaults.get(key):
                    kwargs.pop(key)

        super().__init__(*args, **kwargs)
        if isinstance(scenario, str) and scenario in SCENARIO_NAMES:
            self.__class__._last_preset_name = scenario
            self.__class__._last_preset_defaults = _preset_slider_values(scenario)

    def _initialize(
        self,
        *,
        config: SimulationConfig,
        rng: int | np.random.Generator | None,
        scenario_name: str | None,
    ) -> None:
        super()._initialize(config=config, rng=rng, scenario_name=scenario_name)
        self._scenario = None


def _sync_drawer_bounds(drawer: NetworkSpaceDrawer) -> None:
    """Recompute viewport bounds on ``NetworkSpaceDrawer`` from ``drawer.pos``."""
    pos = drawer.pos
    x, y = list(zip(*pos.values())) if pos else ([0.0], [0.0])
    xmin, xmax = min(x), max(x)
    ymin, ymax = min(y), max(y)
    width = xmax - xmin
    height = ymax - ymin
    drawer.s_default = (180.0 / max(width, height)) ** 2 if width > 0 or height > 0 else 1.0
    drawer.viz_xmin = xmin - width / 20.0
    drawer.viz_xmax = xmax + width / 20.0
    drawer.viz_ymin = ymin - height / 20.0
    drawer.viz_ymax = ymax + height / 20.0


def _build_relationship_edge_kwargs(model: HiddenDissentModel, graph: nx.Graph) -> dict[str, Any]:
    """Compute per-edge width and RGBA shading from mean dyadic ``relationship_strength``."""
    edges = list(graph.edges())
    if not edges:
        return {"style": "-", "edge_color": "#9fb3c8", "width": 0.8, "alpha": 0.28}

    rel_graph = getattr(model, "relationship_graph", None)
    widths: list[float] = []
    edge_colors: list[tuple[float, float, float, float]] = []
    for u, v in edges:
        if rel_graph is not None:
            r_uv = (
                float(rel_graph[u][v].get("relationship_strength", 0.5))
                if rel_graph.has_edge(u, v)
                else 0.5
            )
            r_vu = (
                float(rel_graph[v][u].get("relationship_strength", 0.5))
                if rel_graph.has_edge(v, u)
                else r_uv
            )
            r_bar = float(np.clip(0.5 * (r_uv + r_vu), 0.0, 1.0))
        else:
            r_bar = 0.5
        widths.append(0.35 + 1.85 * r_bar)
        edge_colors.append((0.28, 0.42, 0.56, 0.14 + 0.52 * r_bar))

    return {
        "style": "-",
        "width": widths,
        "edge_color": edge_colors,
        "alpha": None,
    }


class _RelationshipSpaceRenderer(SpaceRenderer):
    """``SpaceRenderer`` adapter using lazy ``model.layout_pos`` and dyadic edge weights."""

    def __init__(self, model: HiddenDissentModel, backend: str | None = "matplotlib"):
        self._model = model
        super().__init__(model=model, backend=backend)

    def _get_space_drawer(self):
        return NetworkSpaceDrawer(
            self.space,
            layout_alg=lambda _graph, **_kw: self._model.layout_pos,
            layout_kwargs={},
        )

    def draw_structure(self, **kwargs):
        self.space = getattr(self._model, "grid", getattr(self._model, "space", self.space))
        if kwargs:
            self.draw_space_kwargs.update(kwargs)

        if isinstance(self.space_drawer, NetworkSpaceDrawer):
            self.space_drawer.graph = self.space.G
            self.space_drawer.pos = self._model.layout_pos
            _sync_drawer_bounds(self.space_drawer)

        merged_kwargs = dict(self.draw_space_kwargs)
        edge_kwargs = dict(merged_kwargs.get("edge_kwargs", {}))
        edge_kwargs.update(_build_relationship_edge_kwargs(self._model, self.space.G))
        merged_kwargs["edge_kwargs"] = edge_kwargs

        self.space_mesh = self.backend_renderer.draw_structure(**merged_kwargs)
        return self.space_mesh

    def draw_agents(self, agent_portrayal=None, **kwargs):
        self.space = getattr(self._model, "grid", getattr(self._model, "space", self.space))
        if isinstance(self.space_drawer, NetworkSpaceDrawer):
            self.space_drawer.graph = self.space.G
            self.space_drawer.pos = self._model.layout_pos
            _sync_drawer_bounds(self.space_drawer)
        return super().draw_agents(agent_portrayal=agent_portrayal, **kwargs)


def build_model_params(scenario: str = "combined") -> dict[str, Any]:
    """Build Mesa ``SolaraViz`` parameter controls initialized to ``scenario``."""
    cfg = (
        get_scenario_config(scenario)
        if scenario in SCENARIO_NAMES
        else SimulationConfig()
    )
    return {
        "scenario": {
            "type": "Select",
            "value": scenario if scenario in SCENARIO_NAMES else "custom",
            "values": list(SCENARIO_NAMES) + ["custom"],
            "label": "Scenario Preset",
        },
        "dissent_cost": Slider(
            "Dissent Cost (c)",
            value=float(cfg.dissent_cost),
            min=0.0,
            max=5.0,
            step=0.25,
        ),
        "norm_nonlinearity": Slider(
            "Norm Nonlinearity (gamma)",
            value=float(cfg.norm_nonlinearity),
            min=1.0,
            max=8.0,
            step=0.5,
        ),
        "social_influence": Slider(
            "Social Influence (lambda_soc)",
            value=float(cfg.social_influence),
            min=0.0,
            max=1.5,
            step=0.05,
        ),
        "stubbornness": Slider(
            "Stubbornness (lambda_anchor)",
            value=float(cfg.stubbornness),
            min=0.0,
            max=1.0,
            step=0.05,
        ),
        "confidence_bound": Slider(
            "Confidence Bound (epsilon)",
            value=float(cfg.confidence_bound),
            min=0.05,
            max=1.0,
            step=0.05,
        ),
        "age_effect_mode": {
            "type": "Select",
            "value": str(cfg.age_effect_mode),
            "values": sorted(VALID_AGE_EFFECT_MODES),
            "label": "Age-Percentile Effect Mode f(A_j)",
        },
        "beta_experience_ep": Slider(
            "Epistemic Topic-Experience Weight (beta_X^ep)",
            value=float(cfg.beta_experience_ep),
            min=-3.0,
            max=3.0,
            step=0.25,
        ),
        "beta_trust_ep": Slider(
            "Epistemic Trust Weight (beta_T^ep)",
            value=float(cfg.beta_trust_ep),
            min=-3.0,
            max=3.0,
            step=0.25,
        ),
        "beta_age_norm": Slider(
            "Normative Age-Percentile Weight (beta_A^norm)",
            value=float(cfg.beta_age_norm),
            min=-3.0,
            max=3.0,
            step=0.25,
        ),
        "beta_relationship_norm": Slider(
            "Normative Rel. Weight (beta_R^norm)",
            value=float(cfg.beta_relationship_norm),
            min=-3.0,
            max=3.0,
            step=0.25,
        ),
        "signal_rate": Slider(
            "Signal Rate (eta)",
            value=float(cfg.signal_rate),
            min=0.0,
            max=1.0,
            step=0.05,
        ),
        "info_accuracy": Slider(
            "Info Accuracy (a_info)",
            value=float(cfg.info_accuracy),
            min=0.0,
            max=1.0,
            step=0.05,
        ),
        "info_trust_weight": Slider(
            "Info Trust Weight (omega_T)",
            value=float(cfg.info_trust_weight),
            min=0.0,
            max=1.0,
            step=0.05,
        ),
        "true_state": Slider(
            "True State (v_true)",
            value=float(cfg.true_state),
            min=0.0,
            max=1.0,
            step=0.05,
        ),
        "n_agents": Slider(
            "Number of Agents (N)",
            value=int(cfg.n_agents),
            min=20,
            max=150,
            step=10,
        ),
        "rng": 42,
    }


model_params: dict[str, Any] = build_model_params("combined")

_PUBLIC_CMAP = matplotlib.colormaps["coolwarm"]


def compute_agent_influence_profiles(
    model: HiddenDissentModel,
) -> dict[int, dict[str, float]]:
    """Compute structural/relational epistemic and normative influence profiles per agent.

    Uses full neighborhoods ``N(i)`` (strictly without reading private beliefs
    ``b_i(t)``) so ``mean_ep_influence`` and ``mean_norm_influence`` reflect the
    exogenous trait and dyadic relationship weighting exerted by each agent ``j``
    across its receivers ``i``.
    """
    active_age_mode = getattr(model, "_active_age_effect_mode", model.config.age_effect_mode)
    cache_key = (model.step_count, model.graph.number_of_edges(), active_age_mode)
    cached = getattr(model, "_viz_influence_cache", None)
    if cached is not None and cached[0] == cache_key:
        return cached[1]

    node_to_agent = model._node_to_agent
    rel_graph = getattr(model, "relationship_graph", None)
    config = model.config

    ep_sum: dict[int, float] = {n: 0.0 for n in node_to_agent}
    norm_sum: dict[int, float] = {n: 0.0 for n in node_to_agent}
    trust_sum: dict[int, float] = {n: 0.0 for n in node_to_agent}
    rel_sum: dict[int, float] = {n: 0.0 for n in node_to_agent}
    deg_count: dict[int, int] = {n: 0 for n in node_to_agent}

    for i in sorted(node_to_agent.keys()):
        receiver = node_to_agent[i]
        nbrs = [
            node_to_agent[n]
            for n in sorted(int(x) for x in model.graph.neighbors(i))
            if n in node_to_agent
        ]
        if not nbrs:
            continue
        pots = {
            nbr.node_id: compute_directed_potentials(
                receiver,
                nbr,
                rel_graph,
                config,
                age_effect_mode=active_age_mode,
            )
            for nbr in nbrs
        }
        total_ep = sum(v_ep for v_ep, _ in pots.values())
        total_norm = sum(v_norm for _, v_norm in pots.values())

        for nbr in nbrs:
            j = nbr.node_id
            v_ep, v_norm = pots[j]
            ep_sum[j] += (v_ep / total_ep) if total_ep > 0.0 else 0.0
            norm_sum[j] += (v_norm / total_norm) if total_norm > 0.0 else 0.0
            if rel_graph is not None and rel_graph.has_edge(j, i):
                edata = rel_graph[j][i]
                trust_sum[j] += float(edata.get("trust", config.trust_mean))
                rel_sum[j] += float(edata.get("relationship_strength", 0.5))
            else:
                trust_sum[j] += float(config.trust_mean)
                rel_sum[j] += 0.5
            deg_count[j] += 1

    profiles: dict[int, dict[str, float]] = {}
    for n in sorted(node_to_agent.keys()):
        cnt = deg_count[n]
        profiles[n] = {
            "mean_ep_influence": ep_sum[n] / cnt if cnt > 0 else 0.0,
            "mean_norm_influence": norm_sum[n] / cnt if cnt > 0 else 0.0,
            "mean_incoming_trust": trust_sum[n] / cnt if cnt > 0 else float(config.trust_mean),
            "mean_relationship_strength": rel_sum[n] / cnt if cnt > 0 else 0.5,
        }

    model._viz_influence_cache = (cache_key, profiles)
    return profiles


def _is_uniform_normative_regime(model: HiddenDissentModel) -> bool:
    """Return True when normative weights reduce to baseline ``influence_weight``."""
    cfg = model.config
    norm_betas = (
        cfg.beta_age_norm,
        cfg.beta_experience_norm,
        cfg.beta_trust_norm,
        cfg.beta_relationship_norm,
        cfg.beta_centrality_norm,
    )
    return cfg.influence_mode == "uniform" and all(float(b) == 0.0 for b in norm_betas)


def observable_agent_portrayal(agent: Any) -> AgentPortrayalStyle:
    """Style nodes by observable ``public_expression`` and mean incoming normative influence."""
    expr = float(np.clip(agent.public_expression, 0.0, 1.0))
    rgba = _PUBLIC_CMAP(expr)
    model = getattr(agent, "model", None)

    if model is None or _is_uniform_normative_regime(model):
        rel_weight = float(getattr(agent, "influence_weight", 1.0))
    else:
        profiles = compute_agent_influence_profiles(model)
        mean_vals = [p["mean_norm_influence"] for p in profiles.values() if p["mean_norm_influence"] > 0.0]
        pop_mean = float(np.mean(mean_vals)) if mean_vals else 0.0
        agent_norm = profiles.get(agent.node_id, {}).get("mean_norm_influence", 0.0)
        if pop_mean > 0.0:
            rel_weight = agent_norm / pop_mean
        else:
            rel_weight = float(getattr(agent, "influence_weight", 1.0))

    size = float(np.clip(65.0 * rel_weight, 25.0, 240.0))
    return AgentPortrayalStyle(
        color=rgba,
        size=size,
        edgecolors="#1f2933",
        linewidths=0.75,
        zorder=2,
    )


def _post_process_space(ax: Any) -> None:
    """Annotate the network canvas to clarify public-only observability."""
    ax.set_title(
        "Observable Network: Public Expression $e_i(t)$ "
        "(node size $\\propto \\bar{\\alpha}^{\\mathrm{norm}}_i$, edge weight $\\propto R_{ij}$)\n"
        "Agents observe neighbors' public expressions only — NOT private beliefs",
        fontsize=9.2,
        fontweight="bold",
        pad=8,
    )
    fig = ax.get_figure()
    if fig is not None and len(fig.axes) == 1:
        sm = cm.ScalarMappable(
            norm=mcolors.Normalize(vmin=0.0, vmax=1.0),
            cmap=_PUBLIC_CMAP,
        )
        sm.set_array([])
        cbar = fig.colorbar(sm, ax=ax, fraction=0.04, pad=0.02)
        cbar.set_label("Observable public expression $e_i(t)$", fontsize=8.0)


def _safe_pearson_r(x: np.ndarray, y: np.ndarray) -> float:
    """Return Pearson correlation or ``0.0`` when either array has negligible variance."""
    if x.size < 2 or y.size < 2:
        return 0.0
    if float(np.std(x)) <= 1e-12 or float(np.std(y)) <= 1e-12:
        return 0.0
    corr = float(np.corrcoef(x, y)[0, 1])
    return 0.0 if np.isnan(corr) else corr


def build_observer_figure(model: HiddenDissentModel) -> Figure:
    """Build the Observer-only private vs. public diagnostic Matplotlib Figure."""
    agents = list(model.agents)
    beliefs = np.array([float(a.private_belief) for a in agents], dtype=float)
    expressions = np.array([float(a.public_expression) for a in agents], dtype=float)
    metrics = compute_model_metrics(model)

    fig = Figure(figsize=(8.8, 4.0), dpi=110)
    ax_scatter, ax_hist = fig.subplots(1, 2)

    ax_scatter.plot(
        [0.0, 1.0],
        [0.0, 1.0],
        linestyle="--",
        color="#555555",
        linewidth=1.1,
        label="Truthful line ($e = b$)",
    )
    if len(beliefs) > 0:
        gaps = np.abs(expressions - beliefs)
        sc = ax_scatter.scatter(
            beliefs,
            expressions,
            c=gaps,
            cmap="YlOrRd",
            vmin=0.0,
            vmax=1.0,
            s=36,
            edgecolors="#222222",
            linewidths=0.5,
            alpha=0.88,
        )
        fig.colorbar(sc, ax=ax_scatter, fraction=0.046, pad=0.04, label="$|e_i - b_i|$")
    ax_scatter.axhline(0.5, color="#888888", linestyle=":", linewidth=0.8)
    ax_scatter.axvline(0.5, color="#888888", linestyle=":", linewidth=0.8)
    ax_scatter.set_xlim(-0.03, 1.03)
    ax_scatter.set_ylim(-0.03, 1.03)
    ax_scatter.set_xlabel("Private belief $b_i(t)$ [UNOBSERVABLE to agents]")
    ax_scatter.set_ylabel("Public expression $e_i(t)$ [OBSERVABLE]")
    ax_scatter.set_title("Private Belief vs. Public Expression", fontsize=9.5, fontweight="bold")
    ax_scatter.legend(loc="upper left", fontsize=7.5, frameon=False)
    ax_scatter.text(
        0.03,
        0.04,
        (
            f"mean_falsification_gap={metrics['mean_falsification_gap']:.3f}\n"
            f"hidden_dissent_fraction={metrics['hidden_dissent_fraction']:.3f}\n"
            f"directional_agreement={metrics['directional_agreement']:.3f}"
        ),
        transform=ax_scatter.transAxes,
        fontsize=7.2,
        verticalalignment="bottom",
        bbox={"boxstyle": "round,pad=0.3", "facecolor": "white", "alpha": 0.82, "edgecolor": "#cbd2d9"},
    )
    ax_scatter.grid(alpha=0.25, linestyle="--")

    bins = np.linspace(0.0, 1.0, 17)
    if len(beliefs) > 0:
        ax_hist.hist(
            beliefs,
            bins=bins,
            alpha=0.58,
            color="#0072B2",
            edgecolor="white",
            label=f"Private $b_i(t)$ (mean={metrics['mean_private_belief']:.2f})",
        )
        ax_hist.hist(
            expressions,
            bins=bins,
            alpha=0.55,
            color="#D55E00",
            edgecolor="white",
            label=f"Public $e_i(t)$ (mean={metrics['mean_public_expression']:.2f})",
        )
    ax_hist.axvline(0.5, color="#444444", linestyle=":", linewidth=1.0)
    ax_hist.set_xlim(0.0, 1.0)
    ax_hist.set_xlabel("Stance value (0 = Reject, 1 = Endorse)")
    ax_hist.set_ylabel("Agent count")
    ax_hist.set_title("Dispersion, Bipolarity & Concentration", fontsize=9.5, fontweight="bold")
    ax_hist.legend(loc="upper left", fontsize=7.4, frameon=False)
    ax_hist.text(
        0.03,
        0.58,
        (
            f"private_dispersion={metrics['private_dispersion']:.3f}\n"
            f"private_bipolarity={metrics['private_bipolarity']:.3f}\n"
            f"public_dispersion={metrics['public_dispersion']:.3f}\n"
            f"public_expression_concentration={metrics['public_expression_concentration']:.3f}"
        ),
        transform=ax_hist.transAxes,
        fontsize=7.0,
        verticalalignment="top",
        bbox={"boxstyle": "round,pad=0.3", "facecolor": "white", "alpha": 0.82, "edgecolor": "#cbd2d9"},
    )
    ax_hist.grid(alpha=0.25, linestyle="--")

    fig.suptitle(
        f"Observer Diagnostic Only — Private Beliefs Are Unobservable to Agents (Step {model.step_count})",
        fontsize=10.2,
        fontweight="bold",
        color="#8B0000",
        y=1.02,
    )
    fig.tight_layout()
    return fig


def build_influence_relationship_figure(model: HiddenDissentModel) -> Figure:
    """Build figure comparing epistemic vs. normative influence and directed trust vs. tie strength."""
    profiles = compute_agent_influence_profiles(model)
    nodes = sorted(model._node_to_agent.keys())
    active_age_mode = getattr(model, "_active_age_effect_mode", model.config.age_effect_mode)

    fig = Figure(figsize=(11.6, 3.8), dpi=110)
    ax_ep_norm, ax_corr, ax_edges = fig.subplots(1, 3)

    if nodes:
        ep_vals = np.array([profiles[n]["mean_ep_influence"] for n in nodes], dtype=float)
        norm_vals = np.array([profiles[n]["mean_norm_influence"] for n in nodes], dtype=float)
        exp_vals = np.array([float(model._node_to_agent[n].topic_experience_score) for n in nodes], dtype=float)
        age_vals = np.array([float(model._node_to_agent[n].age_percentile) for n in nodes], dtype=float)
        cent_vals = np.array([float(model._node_to_agent[n].centrality) for n in nodes], dtype=float)
        trust_vals = np.array([profiles[n]["mean_incoming_trust"] for n in nodes], dtype=float)
        rel_vals = np.array([profiles[n]["mean_relationship_strength"] for n in nodes], dtype=float)

        max_lim = max(0.05, float(max(np.max(ep_vals), np.max(norm_vals))) * 1.12)
        ax_ep_norm.plot([0.0, max_lim], [0.0, max_lim], "--", color="#666666", lw=1.0, label="$\\bar{\\alpha}^{\\mathrm{ep}} = \\bar{\\alpha}^{\\mathrm{norm}}$")
        sc = ax_ep_norm.scatter(
            norm_vals,
            ep_vals,
            c=exp_vals,
            cmap="viridis",
            vmin=0.0,
            vmax=1.0,
            s=24.0 + 90.0 * cent_vals,
            edgecolors="#1f2933",
            linewidths=0.45,
            alpha=0.88,
        )
        fig.colorbar(sc, ax=ax_ep_norm, fraction=0.046, pad=0.04, label="Topic experience score $X_j$")

        combined_rank = np.argsort(-(ep_vals + norm_vals))[:3]
        for idx in combined_rank:
            nid = nodes[int(idx)]
            ax_ep_norm.annotate(
                f"#{nid}",
                (norm_vals[idx], ep_vals[idx]),
                xytext=(4, 3),
                textcoords="offset points",
                fontsize=7.2,
                color="#102a43",
                fontweight="bold",
            )
        ax_ep_norm.set_xlim(0.0, max_lim)
        ax_ep_norm.set_ylim(0.0, max_lim)
        ax_ep_norm.legend(loc="upper left", fontsize=7.2, frameon=False)
    else:
        ep_vals = norm_vals = exp_vals = age_vals = cent_vals = trust_vals = rel_vals = np.array([], dtype=float)

    ax_ep_norm.set_xlabel("Mean normative influence $\\bar{\\alpha}^{\\mathrm{norm}}_j$")
    ax_ep_norm.set_ylabel("Mean epistemic influence $\\bar{\\alpha}^{\\mathrm{ep}}_j$")
    ax_ep_norm.set_title(
        "Epistemic vs. Normative Profile\n(size $\\propto C_j$, color = $X_j$)",
        fontsize=9.0,
        fontweight="bold",
    )
    ax_ep_norm.grid(alpha=0.25, linestyle="--")

    # Panel 2: Correlation with characteristics explaining WHY agents hold influence
    trait_names = [
        "Topic exp. score $X_j$",
        "Age percentile $A_j$",
        "Centrality $C_j$",
        "Trust $T_{ij}$",
        "Rel. Strength $R_{ij}$",
    ]
    trait_arrays = [exp_vals, age_vals, cent_vals, trust_vals, rel_vals]
    ep_corrs = [_safe_pearson_r(ep_vals, t) for t in trait_arrays]
    norm_corrs = [_safe_pearson_r(norm_vals, t) for t in trait_arrays]

    y_pos = np.arange(len(trait_names))
    bar_h = 0.36
    ax_corr.barh(y_pos + bar_h / 2.0, ep_corrs, height=bar_h, color="#0072B2", alpha=0.88, label="Epistemic $\\bar{\\alpha}^{\\mathrm{ep}}$")
    ax_corr.barh(y_pos - bar_h / 2.0, norm_corrs, height=bar_h, color="#D55E00", alpha=0.85, label="Normative $\\bar{\\alpha}^{\\mathrm{norm}}$")
    ax_corr.axvline(0.0, color="#444444", linestyle="--", linewidth=0.9)
    ax_corr.set_yticks(y_pos)
    ax_corr.set_yticklabels(trait_names, fontsize=7.8)
    ax_corr.set_xlim(-1.05, 1.05)
    ax_corr.set_xlabel("Pearson $r$ with agent influence")
    ax_corr.set_title("Trait Drivers of Influence\n(Why agents are influential)", fontsize=9.0, fontweight="bold")
    ax_corr.legend(loc="lower right", fontsize=7.0, frameon=False)
    ax_corr.grid(axis="x", alpha=0.25, linestyle="--")

    # Panel 3: Directed Trust T_ij vs Relationship Strength R_ij across edges
    rel_graph = getattr(model, "relationship_graph", None)
    r_list: list[float] = []
    t_list: list[float] = []
    edge_labels: list[str] = []
    edge_scores: list[float] = []
    asym_list: list[float] = []

    if rel_graph is not None and rel_graph.number_of_edges() > 0:
        for u, v, data in sorted(rel_graph.edges(data=True), key=lambda e: (int(e[0]), int(e[1]))):
            r_ij = float(data.get("relationship_strength", 0.5))
            t_ij = float(data.get("trust", model.config.trust_mean))
            r_list.append(r_ij)
            t_list.append(t_ij)
            ep_u = profiles.get(int(u), {}).get("mean_ep_influence", 0.0)
            norm_u = profiles.get(int(u), {}).get("mean_norm_influence", 0.0)
            edge_scores.append(0.5 * (ep_u + norm_u) + 0.25 * t_ij)
            edge_labels.append(f"{u}->{v}")
            if int(u) < int(v) and rel_graph.has_edge(v, u):
                t_ji = float(rel_graph[v][u].get("trust", model.config.trust_mean))
                asym_list.append(abs(t_ij - t_ji))

        r_arr = np.asarray(r_list, dtype=float)
        t_arr = np.asarray(t_list, dtype=float)
        score_arr = np.asarray(edge_scores, dtype=float)

        sc_edge = ax_edges.scatter(
            r_arr,
            t_arr,
            c=score_arr,
            cmap="plasma",
            s=18.0 + 90.0 * np.clip(score_arr, 0.0, 1.0),
            alpha=0.68,
            edgecolors="none",
        )
        fig.colorbar(sc_edge, ax=ax_edges, fraction=0.046, pad=0.04, label="Source influence+trust score")

        top_edge_idx = np.argsort(-score_arr)[:3]
        ax_edges.scatter(
            r_arr[top_edge_idx],
            t_arr[top_edge_idx],
            facecolors="none",
            edgecolors="#8B0000",
            linewidths=1.2,
            s=85,
            label="Top influential/trusted ties",
        )
        for idx in top_edge_idx[:2]:
            ax_edges.annotate(
                edge_labels[int(idx)],
                (r_arr[idx], t_arr[idx]),
                xytext=(4, 3),
                textcoords="offset points",
                fontsize=7.0,
                color="#8B0000",
                fontweight="bold",
            )
        mean_asym = float(np.mean(asym_list)) if asym_list else 0.0
        ax_edges.text(
            0.03,
            0.04,
            f"edges={len(r_arr)} | mean T={np.mean(t_arr):.2f}\nmean R={np.mean(r_arr):.2f} | mean |T_ij-T_ji|={mean_asym:.2f}",
            transform=ax_edges.transAxes,
            fontsize=7.0,
            verticalalignment="bottom",
            bbox={"boxstyle": "round,pad=0.25", "facecolor": "white", "alpha": 0.84, "edgecolor": "#cbd2d9"},
        )
        ax_edges.legend(loc="upper left", fontsize=7.0, frameon=False)
    else:
        ax_edges.text(0.5, 0.5, "No edges in relationship graph", ha="center", va="center", fontsize=8.5)

    ax_edges.set_xlim(-0.03, 1.03)
    ax_edges.set_ylim(-0.03, 1.03)
    ax_edges.set_xlabel("Relationship strength $R_{ij}$")
    ax_edges.set_ylabel("Directed trust $T_{ij}$")
    ax_edges.set_title(
        "Directed Trust $T_{ij}$ vs. Tie Strength $R_{ij}$\n(highlighting top connections)",
        fontsize=9.0,
        fontweight="bold",
    )
    ax_edges.grid(alpha=0.25, linestyle="--")

    fig.suptitle(
        f"Epistemic vs. Normative Influence & Interpersonal Relationships "
        f"(Step {model.step_count}, age_mode={active_age_mode})",
        fontsize=10.0,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    return fig


def build_signal_transfers_figure(model: HiddenDissentModel) -> Figure:
    """Build figure showing live step-t signal transfers, accuracy, credibility, and exposure."""
    pos = model.layout_pos
    transfers = list(getattr(model, "last_signal_transfers", []))
    metrics = compute_model_metrics(model)
    exposure = float(metrics["signal_exposure_fraction"])
    n_transfers = int(metrics["signal_transfer_count"])
    a_info = float(getattr(model, "_active_info_accuracy", model.config.info_accuracy))
    kappa_0 = float(getattr(model, "_active_base_credibility", model.config.base_source_credibility))
    omega_t = float(model.config.info_trust_weight)

    fig = Figure(figsize=(5.6, 4.2), dpi=110)
    ax = fig.subplots()

    nx.draw_networkx_edges(
        model.graph,
        pos=pos,
        ax=ax,
        alpha=0.20,
        width=0.7,
        edge_color="#9aa5b1",
    )
    node_colors = [
        _PUBLIC_CMAP(float(np.clip(model._node_to_agent[n].public_expression, 0.0, 1.0)))
        if n in model._node_to_agent
        else "#cccccc"
        for n in model.graph.nodes()
    ]
    nx.draw_networkx_nodes(
        model.graph,
        pos=pos,
        ax=ax,
        node_size=36,
        node_color=node_colors,
        edgecolors="#334e68",
        linewidths=0.4,
        alpha=0.85,
    )

    if transfers:
        for u, v, sig_val, r_next in transfers:
            if u in pos and v in pos:
                x0, y0 = pos[u]
                x1, y1 = pos[v]
                edge_col = "#009E73" if sig_val < 0.5 else "#8E44AD"
                ax.annotate(
                    "",
                    xy=(x1, y1),
                    xytext=(x0, y0),
                    arrowprops={
                        "arrowstyle": "->",
                        "color": edge_col,
                        "lw": 0.9 + 1.8 * float(np.clip(r_next, 0.0, 1.0)),
                        "alpha": 0.78,
                        "shrinkA": 3,
                        "shrinkB": 3,
                    },
                )

    ax.set_axis_off()
    ax.set_title(
        f"Live Information Movement (Step {model.step_count}): "
        f"{n_transfers} transfer(s) | Exposure={exposure:.1%}",
        fontsize=9.3,
        fontweight="bold",
        pad=6,
    )
    fig.text(
        0.5,
        0.02,
        f"Info accuracy a_info={a_info:.2f} | Base credibility kappa_0={kappa_0:.2f} | "
        f"Trust weight omega_T={omega_t:.2f} | Arrow width ~ acceptance r_next",
        ha="center",
        fontsize=7.6,
        color="#334e68",
    )
    fig.tight_layout(rect=(0.0, 0.05, 1.0, 1.0))
    return fig


@solara.component
def ObserverPrivateVsPublicPanel(model: HiddenDissentModel):
    """Observer-only comparison of unobservable private beliefs vs. public expressions."""
    update_counter.get()
    fig = build_observer_figure(model)
    return solara.FigureMatplotlib(fig, format="png", bbox_inches="tight")


@solara.component
def InfluenceAndRelationshipPanel(model: HiddenDissentModel):
    """Diagnostic comparing epistemic vs. normative influence and trust vs. tie strength."""
    update_counter.get()
    fig = build_influence_relationship_figure(model)
    return solara.FigureMatplotlib(fig, format="png", bbox_inches="tight")


@solara.component
def LiveSignalTransfersPanel(model: HiddenDissentModel):
    """Visualize active step-t signal transfers, accuracy, credibility, and exposure."""
    update_counter.get()
    fig = build_signal_transfers_figure(model)
    return solara.FigureMatplotlib(fig, format="png", bbox_inches="tight")


def create_solara_page(scenario: str = "combined") -> Any:
    """Create the interactive ``SolaraViz`` dashboard for a given preset scenario."""
    params = build_model_params(scenario)
    model = _SolaraHiddenDissentModel(
        scenario=params["scenario"]["value"],
        rng=params["rng"],
    )

    renderer = _RelationshipSpaceRenderer(model, backend="matplotlib")
    renderer.setup_structure(
        node_kwargs={"alpha": 0.0, "node_size": 1},
        edge_kwargs={"style": "-"},
    )
    renderer.setup_agents(observable_agent_portrayal)
    renderer.post_process = _post_process_space
    renderer.render()

    belief_expr_plot = make_plot_component(
        {
            "mean_private_belief": "#0072B2",
            "mean_public_expression": "#D55E00",
            "mean_falsification_gap": "#009E73",
            "hidden_dissent_fraction": "#CC79A7",
        }
    )
    dispersion_plot = make_plot_component(
        {
            "private_dispersion": "#0072B2",
            "private_bipolarity": "#E69F00",
            "public_expression_concentration": "#009E73",
            "directional_agreement": "#334E68",
            "signal_exposure_fraction": "#6B4C9A",
        }
    )
    signal_count_plot = make_plot_component(
        {"signal_transfer_count": "#6B4C9A"}
    )

    return SolaraViz(
        model,
        renderer,
        components=[
            (ObserverPrivateVsPublicPanel, 0),
            (InfluenceAndRelationshipPanel, 0),
            (LiveSignalTransfersPanel, 0),
            belief_expr_plot,
            dispersion_plot,
            signal_count_plot,
        ],
        model_params=params,
        name="Hidden Dissent, Visible Consensus",
    )


page = create_solara_page()
