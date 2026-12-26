"""Decoupling, privacy, and interface tests for Solara visualization vs. scientific model."""

from __future__ import annotations

import ast
import importlib
import subprocess
import sys
from pathlib import Path

import matplotlib
import pytest

matplotlib.use("Agg", force=True)


def _run_fresh_python(code: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=False,
    )


def test_model_runs_without_importing_solara_or_viz() -> None:
    """Scientific model execution must never import solara or hidden_dissent.viz."""
    proc = _run_fresh_python(
        "import sys; "
        "from hidden_dissent import HiddenDissentModel; "
        "m = HiddenDissentModel(scenario='combined', n_agents=15, rng=42); "
        "m.step(); "
        "assert 'solara' not in sys.modules, 'solara leaked into model'; "
        "assert 'hidden_dissent.viz' not in sys.modules, 'viz leaked into model'"
    )
    assert proc.returncode == 0, proc.stderr


def test_viz_imports_headless_without_experiments_or_analysis() -> None:
    """Importing hidden_dissent.viz succeeds headless without importing experiments or analysis."""
    proc = _run_fresh_python(
        "import sys; "
        "import hidden_dissent.viz as viz; "
        "assert 'hidden_dissent.experiments' not in sys.modules, 'experiments imported by viz'; "
        "assert 'hidden_dissent.analysis' not in sys.modules, 'analysis imported by viz'; "
        "assert viz.page is not None"
    )
    assert proc.returncode == 0, proc.stderr


def test_viz_exposes_page_factory_and_v2_model_params() -> None:
    """viz exposes page, create_solara_page, all 12 scenarios + custom, and v2 controls."""
    from hidden_dissent.config import SCENARIO_NAMES

    viz = importlib.import_module("hidden_dissent.viz")

    assert viz.page is not None
    assert callable(viz.create_solara_page)
    assert isinstance(viz.model_params, dict)

    params = viz.build_model_params("combined")
    scenario_ctrl = params["scenario"]
    assert scenario_ctrl["type"] == "Select"
    assert scenario_ctrl["values"] == list(SCENARIO_NAMES) + ["custom"]
    assert len(SCENARIO_NAMES) == 12

    expected_controls = {
        "scenario",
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
        "rng",
    }
    assert expected_controls.issubset(params.keys())

    custom_params = viz.build_model_params("custom")
    assert custom_params["scenario"]["value"] == "custom"


@pytest.mark.parametrize(
    "preset",
    [
        "emergence_symmetric",
        "emergence_polarized",
        "conformity_dissent",
        "combined",
        "institutional_shock",
        "transition_community_bridge",
    ],
)
def test_create_solara_page_works_across_scenario_families(preset: str) -> None:
    """create_solara_page instantiates cleanly for emergence, persistence, and transition presets."""
    viz = importlib.import_module("hidden_dissent.viz")
    page = viz.create_solara_page(preset)
    assert page is not None


def test_solara_model_figures_and_post_shock_rendering_under_agg() -> None:
    """_SolaraHiddenDissentModel, figures, and renderer work under Agg including post-shock topologies."""
    viz = importlib.import_module("hidden_dissent.viz")

    for scenario, steps in (
        ("transition_network_rewire", 32),
        ("transition_community_bridge", 32),
    ):
        model = viz._SolaraHiddenDissentModel(
            scenario=scenario,
            n_agents=20,
            influence_mode="heterogeneous",
            age_effect_mode="positive",
            beta_experience_ep=1.0,
            beta_trust_ep=0.8,
            beta_age_norm=0.7,
            beta_relationship_norm=1.1,
            shock_step=5,
            rng=42,
        )
        # Mesa 3.5 Reset compatibility keeps _scenario = None
        assert getattr(model, "_scenario", None) is None

        renderer = viz._RelationshipSpaceRenderer(model, backend="matplotlib")
        renderer.setup_structure(
            node_kwargs={"alpha": 0.0, "node_size": 1},
            edge_kwargs={"style": "-"},
        )
        renderer.setup_agents(viz.observable_agent_portrayal)
        renderer.post_process = viz._post_process_space

        for _ in range(min(steps, 8)):
            model.step()

        # Render structure & agents after topology shock
        renderer.render()

        fig_obs = viz.build_observer_figure(model)
        assert fig_obs._suptitle is not None
        suptitle_text = fig_obs._suptitle.get_text().lower()
        assert "observer diagnostic only" in suptitle_text
        assert "unobservable" in suptitle_text

        fig_inf = viz.build_influence_relationship_figure(model)
        assert len(fig_inf.axes) >= 3

        fig_sig = viz.build_signal_transfers_figure(model)
        assert len(fig_sig.axes) >= 1


def test_observable_portrayal_and_profiles_never_read_private_beliefs() -> None:
    """observable_agent_portrayal and compute_agent_influence_profiles are strictly privacy-invariant."""
    viz = importlib.import_module("hidden_dissent.viz")

    m1 = viz._SolaraHiddenDissentModel(
        scenario="combined",
        n_agents=20,
        influence_mode="heterogeneous",
        age_effect_mode="positive",
        beta_experience_ep=1.2,
        beta_trust_ep=1.0,
        beta_age_norm=0.9,
        beta_relationship_norm=1.3,
        rng=77,
    )
    m2 = viz._SolaraHiddenDissentModel(
        scenario="combined",
        n_agents=20,
        influence_mode="heterogeneous",
        age_effect_mode="positive",
        beta_experience_ep=1.2,
        beta_trust_ep=1.0,
        beta_age_norm=0.9,
        beta_relationship_norm=1.3,
        rng=77,
    )
    m1.step()
    m2.step()

    # Scramble all private beliefs in m2 without changing public expressions or attributes
    for a in m2.agents:
        a.private_belief = 1.0 - a.private_belief
        a.initial_belief = 1.0 - a.initial_belief
    # Force recomputation of cached profiles
    if hasattr(m2, "_viz_influence_cache"):
        delattr(m2, "_viz_influence_cache")

    prof1 = viz.compute_agent_influence_profiles(m1)
    prof2 = viz.compute_agent_influence_profiles(m2)
    assert prof1 == prof2

    for nid in sorted(m1._node_to_agent.keys()):
        p1 = viz.observable_agent_portrayal(m1._node_to_agent[nid])
        p2 = viz.observable_agent_portrayal(m2._node_to_agent[nid])
        assert p1.color == p2.color
        assert p1.size == pytest.approx(p2.size, abs=0.0)


def test_viz_source_decoupling_and_privacy_labeling() -> None:
    """AST/source check confirms no experiments/analysis imports or sweeps in viz.py."""
    viz = importlib.import_module("hidden_dissent.viz")
    viz_path = Path(viz.__file__)
    source = viz_path.read_text(encoding="utf-8")
    tree = ast.parse(source)

    imported_modules: set[str] = set()
    called_names: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imported_modules.add(alias.name)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported_modules.add(node.module)
        elif isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name):
                called_names.add(node.func.id)
            elif isinstance(node.func, ast.Attribute):
                called_names.add(node.func.attr)

    assert not any("experiments" in mod or "analysis" in mod for mod in imported_modules)
    assert "run_all_experiments" not in called_names
    assert "run_single_experiment" not in called_names
    assert "batch_run" not in called_names

    lowered = source.lower()
    assert "unobservable" in lowered
    assert "observer" in lowered


def test_solara_scenario_switch_loads_new_preset_and_keeps_user_overrides() -> None:
    """Switching the scenario dropdown drops stale prior-preset sliders while keeping manual overrides."""
    from hidden_dissent.config import get_scenario_config

    viz = importlib.import_module("hidden_dissent.viz")
    viz._SolaraHiddenDissentModel._last_preset_name = None
    viz._SolaraHiddenDissentModel._last_preset_defaults = None

    # 1. Start on "combined" with its canonical slider values.
    combined_sliders = viz._preset_slider_values("combined")
    m_comb = viz._SolaraHiddenDissentModel(scenario="combined", rng=11, **combined_sliders)
    assert m_comb.config.dissent_cost == get_scenario_config("combined").dissent_cost
    assert m_comb.config.signal_rate == get_scenario_config("combined").signal_rate

    # 2. Switch scenario to "info_only" while Solara still passes "combined"'s untouched sliders.
    m_info = viz._SolaraHiddenDissentModel(scenario="info_only", rng=11, **combined_sliders)
    info_cfg = get_scenario_config("info_only")
    assert m_info.config.dissent_cost == info_cfg.dissent_cost
    assert m_info.config.social_influence == info_cfg.social_influence
    assert m_info.config.signal_rate == info_cfg.signal_rate

    # 3. Switch scenario to "emergence_symmetric" while manually overriding dissent_cost.
    info_sliders = viz._preset_slider_values("info_only")
    info_sliders["dissent_cost"] = 3.75
    m_em = viz._SolaraHiddenDissentModel(
        scenario="emergence_symmetric", rng=11, **info_sliders
    )
    em_cfg = get_scenario_config("emergence_symmetric")
    assert m_em.config.dissent_cost == 3.75  # explicit user override preserved
    assert m_em.config.signal_rate == em_cfg.signal_rate  # untouched slider switched to new preset


def test_exp9_decoupled_trust_experience_is_orthogonal() -> None:
    """Experiment 9 varies beta_trust_ep, beta_experience_ep, info_trust_weight, and credibility_experience_weight independently."""
    from hidden_dissent.experiments import run_exp9_decoupled_trust_experience

    df = run_exp9_decoupled_trust_experience([100, 101], max_workers=1)
    assert len(df) == 16 * 2
    factors = [
        "beta_trust_ep",
        "beta_experience_ep",
        "info_trust_weight",
        "credibility_experience_weight",
    ]
    assert len(df[factors].drop_duplicates()) == 16
    corr = df[factors].corr().to_numpy()
    for i in range(4):
        for j in range(4):
            expected = 1.0 if i == j else 0.0
            assert abs(corr[i, j] - expected) < 1e-12

