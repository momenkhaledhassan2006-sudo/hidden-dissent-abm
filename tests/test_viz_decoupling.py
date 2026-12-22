"""Decoupling and interface tests for Solara visualization vs. scientific model."""

from __future__ import annotations

import ast
import importlib
import subprocess
import sys
from pathlib import Path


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


def test_viz_imports_headless_without_experiments_or_sweeps() -> None:
    """Importing hidden_dissent.viz succeeds headless without importing experiments."""
    proc = _run_fresh_python(
        "import sys; "
        "import hidden_dissent.viz as viz; "
        "assert 'hidden_dissent.experiments' not in sys.modules, 'experiments imported by viz'; "
        "assert viz.page is not None"
    )
    assert proc.returncode == 0, proc.stderr


def test_viz_exposes_page_factory_and_model_params() -> None:
    """viz exposes page, create_solara_page, and scenario/parameter controls."""
    viz = importlib.import_module("hidden_dissent.viz")

    assert viz.page is not None
    assert callable(viz.create_solara_page)
    custom_page = viz.create_solara_page("conformity_dissent")
    assert custom_page is not None

    assert isinstance(viz.model_params, dict)
    assert "scenario" in viz.model_params
    assert len(viz.model_params) >= 4


def test_viz_source_decoupling_and_privacy_labeling() -> None:
    """AST/source check confirms no sweeps in viz.py and explicit non-observability label."""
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

    assert not any("experiments" in mod for mod in imported_modules)
    assert "run_all_experiments" not in called_names
    assert "run_single_experiment" not in called_names
    assert "batch_run" not in called_names

    lowered = source.lower()
    assert "unobservable" in lowered
    assert "observer" in lowered
