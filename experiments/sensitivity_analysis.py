"""Modular runner for Nonlinearity, Hysteresis, Robustness & Threshold Sensitivity (Exp 8)."""

from __future__ import annotations

import argparse
from pathlib import Path
import time

from hidden_dissent.experiments import (
    run_exp8_gamma_nonlinearity,
    run_exp8_hysteresis,
    run_exp8_robustness_grid,
    run_exp8_threshold_sensitivity,
)


def run_sensitivity_programme(
    output_dir: Path,
    *,
    quick: bool = False,
    n_seeds: int = 100,
    max_workers: int | None = None,
) -> dict[str, Path]:
    """Execute Experiment 8 suites and save CSV outputs to ``output_dir``."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    seeds = list(range(100, 100 + n_seeds))

    tables = {
        "exp8_gamma_nonlinearity": run_exp8_gamma_nonlinearity(
            seeds, max_workers=max_workers, quick=quick
        ),
        "exp8_hysteresis": run_exp8_hysteresis(
            seeds, max_workers=max_workers, quick=quick
        ),
        "exp8_robustness_grid": run_exp8_robustness_grid(
            seeds, max_workers=max_workers, quick=quick
        ),
        "exp8_threshold_sensitivity": run_exp8_threshold_sensitivity(
            seeds, max_workers=max_workers
        ),
    }
    written: dict[str, Path] = {}
    for name, df in tables.items():
        path = out / f"{name}.csv"
        df.to_csv(path, index=False)
        written[name] = path
    return written


def main() -> int:
    parser = argparse.ArgumentParser(description="Run Experiment 8 sensitivity/robustness suites.")
    parser.add_argument("--quick", action="store_true", help="Use lighter grids and 5 seeds.")
    parser.add_argument("--output-dir", type=Path, default=Path("results/data"))
    parser.add_argument("--workers", type=int, default=None)
    args = parser.parse_args()

    t0 = time.perf_counter()
    written = run_sensitivity_programme(
        args.output_dir,
        quick=args.quick,
        n_seeds=5 if args.quick else 100,
        max_workers=args.workers,
    )
    print(f"Sensitivity programme finished in {time.perf_counter() - t0:.1f}s ({len(written)} files).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
