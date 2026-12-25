"""Smoke tests for v2 experimental runners, analysis utilities, and saved results."""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext
import os
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from hidden_dissent.analysis import (
    compare_matched_conditions,
    compute_factorial_effects,
    compute_hysteresis_summary,
    generate_all_figures,
    summarize_across_seeds,
)
from hidden_dissent.experiments import (
    run_exp1_equal_vs_heterogeneous,
    run_exp2_age_vs_expertise,
    run_exp3_trust_relationship_weakties,
    run_exp4_info_vs_social,
    run_exp7_factorial_interactions,
    run_exp8_gamma_nonlinearity,
    run_exp8_hysteresis,
    run_exp8_robustness_grid,
    run_exp8_threshold_sensitivity,
    run_family_a_emergence,
    run_family_b_persistence,
    run_family_c_transitions,
)

REPO_ROOT = Path(__file__).resolve().parents[1]

EXPECTED_CSVS: tuple[str, ...] = (
    "exp1_equal_vs_heterogeneous.csv",
    "exp2_age_vs_expertise.csv",
    "exp3_trust_relationship_weakties.csv",
    "exp4_info_vs_social.csv",
    "exp5_emergence.csv",
    "exp5_emergence_timeseries.csv",
    "exp6_transitions_summary.csv",
    "exp6_transitions_timeseries.csv",
    "exp7_factorial_interactions.csv",
    "exp8_gamma_nonlinearity.csv",
    "exp8_hysteresis.csv",
    "exp8_robustness_grid.csv",
    "exp8_threshold_sensitivity.csv",
    "scenarios_persistence.csv",
    "scenarios_timeseries.csv",
)

EXPECTED_PNGS: tuple[str, ...] = (
    "fig1_family_a_emergence.png",
    "fig2_family_b_persistence.png",
    "fig3_family_c_transitions.png",
    "fig4_exp1_influence_regimes.png",
    "fig5_exp2_age_vs_expertise.png",
    "fig6_exp3_trust_relationship_weakties.png",
    "fig7_exp4_info_vs_social.png",
    "fig8_exp7_factorial_interactions.png",
    "fig9_exp8_gamma_hysteresis.png",
    "fig10_exp8_robustness_thresholds.png",
)


def test_quick_experiment_runners_and_analysis_pipeline(tmp_path: Path) -> None:
    """All v2 experiment runners and analysis/figure functions execute cleanly on 2 seeds."""
    seeds = [100, 101]
    workers = max(1, min(8, os.cpu_count() or 1))
    ctx_mgr = ProcessPoolExecutor(max_workers=workers) if workers > 1 else nullcontext(None)
    with ctx_mgr as pool:
        em_df, em_ts_df = run_family_a_emergence(seeds, executor=pool, quick=True)
        pers_df, pers_ts_df = run_family_b_persistence(seeds, executor=pool, quick=True)
        trans_df, trans_ts_df = run_family_c_transitions(seeds, executor=pool)
        exp1_df = run_exp1_equal_vs_heterogeneous(seeds, executor=pool, quick=True)
        exp2_df = run_exp2_age_vs_expertise(seeds, executor=pool, quick=True)
        exp3_df = run_exp3_trust_relationship_weakties(seeds, executor=pool)
        exp4_df = run_exp4_info_vs_social(seeds, executor=pool)
        exp7_df = run_exp7_factorial_interactions(seeds, executor=pool, quick=True)
        gamma_df = run_exp8_gamma_nonlinearity(seeds, executor=pool, quick=True)
        hyst_df = run_exp8_hysteresis(seeds, executor=pool, quick=True)
        rob_df = run_exp8_robustness_grid(seeds, executor=pool, quick=True)
        thresh_df = run_exp8_threshold_sensitivity(seeds, executor=pool)

    assert not em_df.empty and not em_ts_df.empty
    assert {"belief_distribution", "influence_regime", "dissent_cost", "counter_evidence"}.issubset(
        em_df.columns
    )
    step0_em = em_ts_df[em_ts_df["step"] == 0]
    assert not step0_em.empty
    assert np.allclose(step0_em["mean_falsification_gap"].to_numpy(dtype=float), 0.0, atol=1e-12)

    assert not pers_df.empty and not pers_ts_df.empty
    assert set(pers_df["scenario"].unique()) == {
        "info_only",
        "social_influence",
        "conformity_dissent",
        "combined",
    }

    assert not trans_df.empty and not trans_ts_df.empty
    assert {
        "no_shock",
        "dissent_cost",
        "network_rewire",
        "info_access",
        "credibility_shift",
        "community_bridge",
        "influence_redistribution",
    }.issubset(set(trans_df["transition_condition"].unique()))

    assert {"influence_gini_ep", "influence_gini_norm", "first_50pct_exposure_step"}.issubset(
        exp1_df.columns
    )
    assert {"inexp_older_ep_infl", "exp_younger_ep_infl", "corr_topic_experience_ep_infl"}.issubset(
        exp2_df.columns
    )
    assert set(exp3_df["experiment_part"].unique()) == {"isolation", "weak_ties"}
    assert {"block1_exposure_fraction", "community_belief_gap"}.issubset(exp3_df.columns)
    assert len(exp4_df) == 16 * len(seeds)
    assert len(exp7_df) == 16 * len(seeds)
    assert not gamma_df.empty and not rob_df.empty
    assert {"hidden_dissent_tau_035", "hidden_dissent_tau_050", "hidden_dissent_tau_065"}.issubset(
        thresh_df.columns
    )

    # Verify analysis utilities
    summary = summarize_across_seeds(
        exp4_df,
        group_cols=["info_accuracy", "info_trust_weight", "trust_mean", "social_influence"],
        metric_cols=["mean_private_belief", "mean_belief_shift"],
    )
    assert len(summary) == 16
    assert (summary["mean_private_belief_ci95_low"] <= summary["mean_private_belief_mean"]).all()
    assert (summary["mean_private_belief_mean"] <= summary["mean_private_belief_ci95_high"]).all()

    eff_df = compute_factorial_effects(
        exp7_df, ["beta_T", "beta_X", "beta_A", "beta_R"], "mean_falsification_gap"
    )
    assert len(eff_df) == 15  # 2^4 - 1 non-intercept terms
    assert set(eff_df["order"].unique()) == {1, 2, 3, 4}

    matched_df = compare_matched_conditions(
        exp1_df[exp1_df["signal_seed_mode"] == "random"],
        condition_col="influence_regime",
        baseline_val="uniform",
        compare_val="heterogeneous",
        metric_cols=["mean_falsification_gap", "belief_mae"],
        group_cols=["context"],
    )
    assert len(matched_df) == 4
    assert {"mean_diff", "std_diff", "ci95_low", "ci95_high", "cohens_dz", "cohens_d", "p_value"}.issubset(
        matched_df.columns
    )

    hyst_summary = compute_hysteresis_summary(hyst_df)
    assert not hyst_summary.empty
    assert {"norm_salience_mode", "norm_nonlinearity", "hysteresis_area"}.issubset(
        hyst_summary.columns
    )

    # Write CSVs to tmp_path and verify figure generation
    data_dir = tmp_path / "data"
    fig_dir = tmp_path / "figures"
    data_dir.mkdir(parents=True, exist_ok=True)
    frames = {
        "exp5_emergence.csv": em_df,
        "exp5_emergence_timeseries.csv": em_ts_df,
        "scenarios_persistence.csv": pers_df,
        "scenarios_timeseries.csv": pers_ts_df,
        "exp6_transitions_summary.csv": trans_df,
        "exp6_transitions_timeseries.csv": trans_ts_df,
        "exp1_equal_vs_heterogeneous.csv": exp1_df,
        "exp2_age_vs_expertise.csv": exp2_df,
        "exp3_trust_relationship_weakties.csv": exp3_df,
        "exp4_info_vs_social.csv": exp4_df,
        "exp7_factorial_interactions.csv": exp7_df,
        "exp8_gamma_nonlinearity.csv": gamma_df,
        "exp8_hysteresis.csv": hyst_df,
        "exp8_robustness_grid.csv": rob_df,
        "exp8_threshold_sensitivity.csv": thresh_df,
    }
    for fname, frame in frames.items():
        frame.to_csv(data_dir / fname, index=False)

    generated = generate_all_figures(data_dir, fig_dir)
    assert sorted(p.name for p in generated) == sorted(EXPECTED_PNGS)
    for png in generated:
        assert png.exists() and png.stat().st_size > 0


def test_saved_results_deliverables_and_emergence_t0_alignment() -> None:
    """All 15 v2 CSVs, 10 PNGs, legacy_v1 archive note, and t=0 emergence alignment exist."""
    data_dir = REPO_ROOT / "results" / "data"
    fig_dir = REPO_ROOT / "results" / "figures"
    legacy_readme = REPO_ROOT / "results" / "legacy_v1" / "README.md"

    assert legacy_readme.exists() and legacy_readme.stat().st_size > 0

    for csv_name in EXPECTED_CSVS:
        p = data_dir / csv_name
        assert p.exists(), f"Missing results CSV: {p}"
        assert p.stat().st_size > 0, f"Empty results CSV: {p}"

    for png_name in EXPECTED_PNGS:
        p = fig_dir / png_name
        assert p.exists(), f"Missing results PNG: {p}"
        assert p.stat().st_size > 0, f"Empty results PNG: {p}"

    em_ts = pd.read_csv(data_dir / "exp5_emergence_timeseries.csv")
    step0 = em_ts[em_ts["step"] == 0]
    assert not step0.empty
    assert np.allclose(step0["mean_falsification_gap"].to_numpy(dtype=float), 0.0, atol=1e-12)
