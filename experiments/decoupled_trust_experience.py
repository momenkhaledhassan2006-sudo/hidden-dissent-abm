"""Standalone runner for Experiment 9: decoupled 2^4 sensitivity analysis.

Separates dyadic epistemic softmax weights (``beta_trust_ep``, ``beta_experience_ep``)
from signal-acceptance and credibility-gating weights (``info_trust_weight``,
``credibility_experience_weight``) without modifying existing Experiment 1-8 outputs.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import time

from hidden_dissent.analysis import (
    _apply_plot_style,
    _plot_exp9_decoupled_trust_experience,
    compute_factorial_effects,
)
from hidden_dissent.experiments import run_exp9_decoupled_trust_experience


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Run Experiment 9 decoupled 2^4 trust/experience factorial."
    )
    parser.add_argument("--quick", action="store_true", help="Use 5 seeds.")
    parser.add_argument("--seeds", type=int, default=100, help="Number of matched seeds.")
    parser.add_argument("--output-dir", type=Path, default=Path("results/data"))
    parser.add_argument("--figures-dir", type=Path, default=Path("results/figures"))
    parser.add_argument("--workers", type=int, default=None)
    args = parser.parse_args()

    n_seeds = 5 if args.quick else int(args.seeds)
    seeds = list(range(100, 100 + n_seeds))
    args.output_dir.mkdir(parents=True, exist_ok=True)
    args.figures_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    df = run_exp9_decoupled_trust_experience(seeds, max_workers=args.workers)
    csv_path = args.output_dir / "exp9_decoupled_trust_experience.csv"
    df.to_csv(csv_path, index=False)

    _apply_plot_style()
    fig_path = _plot_exp9_decoupled_trust_experience(
        df, args.figures_dir / "fig11_exp9_decoupled_trust_experience.png"
    )

    factors = [
        "beta_trust_ep",
        "beta_experience_ep",
        "info_trust_weight",
        "credibility_experience_weight",
    ]
    print(f"Exp 9 finished in {time.perf_counter() - t0:.1f}s ({len(df)} runs -> {csv_path})")
    print(f"Saved figure -> {fig_path}")
    for metric in (
        "mean_falsification_gap",
        "belief_mae",
        "hidden_dissent_fraction",
        "influence_gini_ep",
    ):
        eff = compute_factorial_effects(df, factors, metric)
        print(f"\n=== Factorial Effects: {metric} ===")
        print(eff[eff["order"] <= 2].to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
