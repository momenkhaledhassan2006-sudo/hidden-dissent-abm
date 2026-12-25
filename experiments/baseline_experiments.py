"""Modular runner for Family A (Emergence), Family B (Persistence), Family C (Transitions), and Exp 1."""

from __future__ import annotations

import argparse
from pathlib import Path
import time

from hidden_dissent.experiments import (
    run_exp1_equal_vs_heterogeneous,
    run_family_a_emergence,
    run_family_b_persistence,
    run_family_c_transitions,
)


def run_baseline_programme(
    output_dir: Path,
    *,
    n_seeds: int = 100,
    n_seeds_exp1: int = 200,
    max_workers: int | None = None,
) -> dict[str, Path]:
    """Execute Family A, B, C and Exp 1, saving CSV outputs to ``output_dir``."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    seeds = list(range(100, 100 + n_seeds))
    seeds_exp1 = list(range(100, 100 + n_seeds_exp1))

    em_df, em_ts_df = run_family_a_emergence(seeds, max_workers=max_workers)
    pers_df, pers_ts_df = run_family_b_persistence(seeds, max_workers=max_workers)
    trans_df, trans_ts_df = run_family_c_transitions(seeds, max_workers=max_workers)
    exp1_df = run_exp1_equal_vs_heterogeneous(seeds_exp1, max_workers=max_workers)

    tables = {
        "exp5_emergence": em_df,
        "exp5_emergence_timeseries": em_ts_df,
        "scenarios_persistence": pers_df,
        "scenarios_timeseries": pers_ts_df,
        "exp6_transitions_summary": trans_df,
        "exp6_transitions_timeseries": trans_ts_df,
        "exp1_equal_vs_heterogeneous": exp1_df,
    }
    written: dict[str, Path] = {}
    for name, df in tables.items():
        path = out / f"{name}.csv"
        df.to_csv(path, index=False)
        written[name] = path
    return written


def main() -> int:
    parser = argparse.ArgumentParser(description="Run baseline Family A/B/C and Exp 1.")
    parser.add_argument("--quick", action="store_true", help="Use 5 seeds instead of 100/200.")
    parser.add_argument("--output-dir", type=Path, default=Path("results/data"))
    parser.add_argument("--workers", type=int, default=None)
    args = parser.parse_args()

    t0 = time.perf_counter()
    written = run_baseline_programme(
        args.output_dir,
        n_seeds=5 if args.quick else 100,
        n_seeds_exp1=5 if args.quick else 200,
        max_workers=args.workers,
    )
    print(f"Baseline programme finished in {time.perf_counter() - t0:.1f}s ({len(written)} files).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
