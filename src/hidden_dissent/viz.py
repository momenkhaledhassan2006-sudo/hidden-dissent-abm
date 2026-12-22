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
from mesa.visualization.utils import update_counter

from hidden_dissent.config import SCENARIO_NAMES, SimulationConfig, get_scenario_config
from hidden_dissent.model import HiddenDissentModel


class _SolaraHiddenDissentModel(HiddenDissentModel):
    """Thin ``SolaraViz`` adapter preserving string ``scenario`` selection.

    ``mesa.Model.__init__`` sets ``self.scenario`` to an empty
    ``mesa.experimental.scenarios.Scenario`` object, which causes Mesa 3.5.5's
    ``ModelController.do_reset`` to overwrite a string ``scenario`` parameter
    with a ``Scenario`` instance on Reset. Clearing ``self.scenario = None``
    after initialization keeps ``SolaraViz`` compatible with our ``scenario``
    preset selector while preserving all ``HiddenDissentModel`` semantics.
    """

    def _initialize(
        self,
        *,
        config: SimulationConfig,
        rng: int | np.random.Generator | None,
        scenario_name: str | None,
    ) -> None:
        super()._initialize(config=config, rng=rng, scenario_name=scenario_name)
        self._scenario = None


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
            max=6.0,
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
        "signal_rate": Slider(
            "Signal Rate (eta)",
            value=float(cfg.signal_rate),
            min=0.0,
            max=1.0,
            step=0.05,
        ),
        "signal_quality": Slider(
            "Signal Quality (q)",
            value=float(cfg.signal_quality),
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


def observable_agent_portrayal(agent: Any) -> AgentPortrayalStyle:
    """Style nodes strictly by observable ``public_expression`` and ``influence_weight``."""
    expr = float(np.clip(agent.public_expression, 0.0, 1.0))
    rgba = _PUBLIC_CMAP(expr)
    weight = float(getattr(agent, "influence_weight", 1.0))
    size = float(np.clip(55.0 * weight, 30.0, 220.0))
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
        "Observable Network: Public Expression $e_i(t)$ (size $\\propto w_i$)\n"
        "Agents observe neighbors' public expressions only — NOT private beliefs",
        fontsize=9.5,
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


@solara.component
def ObserverPrivateVsPublicPanel(model: HiddenDissentModel):
    """Observer-only comparison of unobservable private beliefs vs. public expressions."""
    update_counter.get()
    agents = list(model.agents)
    beliefs = np.array([float(a.private_belief) for a in agents], dtype=float)
    expressions = np.array([float(a.public_expression) for a in agents], dtype=float)

    fig = Figure(figsize=(8.6, 3.8), dpi=110)
    ax_scatter, ax_hist = fig.subplots(1, 2)

    # Panel 1: Scatter of unobservable private belief vs observable public expression
    ax_scatter.plot([0.0, 1.0], [0.0, 1.0], linestyle="--", color="#555555", linewidth=1.1, label="Truthful line ($e = b$)")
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
    ax_scatter.grid(alpha=0.25, linestyle="--")

    # Panel 2: Dual histogram comparing distributions
    bins = np.linspace(0.0, 1.0, 17)
    if len(beliefs) > 0:
        ax_hist.hist(
            beliefs,
            bins=bins,
            alpha=0.58,
            color="#0072B2",
            edgecolor="white",
            label=f"Private $b_i(t)$ (mean={np.mean(beliefs):.2f})",
        )
        ax_hist.hist(
            expressions,
            bins=bins,
            alpha=0.55,
            color="#D55E00",
            edgecolor="white",
            label=f"Public $e_i(t)$ (mean={np.mean(expressions):.2f})",
        )
    ax_hist.axvline(0.5, color="#444444", linestyle=":", linewidth=1.0)
    ax_hist.set_xlim(0.0, 1.0)
    ax_hist.set_xlabel("Stance value (0 = Reject, 1 = Endorse)")
    ax_hist.set_ylabel("Agent count")
    ax_hist.set_title("Population Distribution Shift", fontsize=9.5, fontweight="bold")
    ax_hist.legend(loc="best", fontsize=7.5, frameon=False)
    ax_hist.grid(alpha=0.25, linestyle="--")

    fig.suptitle(
        f"Observer Diagnostic Only — Private Beliefs Are Unobservable to Agents (Step {model.step_count})",
        fontsize=10.2,
        fontweight="bold",
        color="#8B0000",
        y=1.02,
    )
    fig.tight_layout()
    return solara.FigureMatplotlib(fig, format="png", bbox_inches="tight")


@solara.component
def LiveSignalTransfersPanel(model: HiddenDissentModel):
    """Visualize active step-t signal transfers across the network layout."""
    update_counter.get()
    pos = getattr(model, "_layout_pos", None) or nx.spring_layout(model.graph, seed=0)
    transfers = list(getattr(model, "last_signal_transfers", []))

    fig = Figure(figsize=(5.4, 4.0), dpi=110)
    ax = fig.subplots()

    nx.draw_networkx_edges(
        model.graph,
        pos=pos,
        ax=ax,
        alpha=0.22,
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
        for u, v, sig_val, q_eff in transfers:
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
                        "lw": 1.0 + 1.4 * float(np.clip(q_eff, 0.0, 1.0)),
                        "alpha": 0.78,
                        "shrinkA": 3,
                        "shrinkB": 3,
                    },
                )

    ax.set_axis_off()
    ax.set_title(
        f"Live Information Movement (Step {model.step_count}): "
        f"{len(transfers)} signal transfer(s)",
        fontsize=9.5,
        fontweight="bold",
    )
    fig.tight_layout()
    return solara.FigureMatplotlib(fig, format="png", bbox_inches="tight")


def create_solara_page(scenario: str = "combined") -> Any:
    """Create the interactive ``SolaraViz`` dashboard for a given preset scenario."""
    params = build_model_params(scenario)
    model = _SolaraHiddenDissentModel(
        scenario=params["scenario"]["value"],
        rng=params["rng"],
    )

    renderer = SpaceRenderer(model, backend="matplotlib")
    renderer.setup_structure(
        node_kwargs={"alpha": 0.0, "node_size": 1},
        edge_kwargs={"alpha": 0.28, "style": "-", "edge_color": "#9fb3c8", "width": 0.8},
    )
    renderer.setup_agents(observable_agent_portrayal)
    renderer.post_process = _post_process_space

    belief_expr_plot = make_plot_component(
        {
            "mean_private_belief": "#0072B2",
            "mean_public_expression": "#D55E00",
            "mean_falsification_gap": "#009E73",
            "hidden_dissent_fraction": "#CC79A7",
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
            (LiveSignalTransfersPanel, 0),
            belief_expr_plot,
            signal_count_plot,
        ],
        model_params=params,
        name="Hidden Dissent, Visible Consensus",
    )


page = create_solara_page()
