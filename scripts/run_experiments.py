"""CLI entry point to execute benchmark experiments and generate figures."""

from __future__ import annotations

import argparse
from pathlib import Path
import time

from hidden_dissent.analysis import generate_all_figures
from hidden_dissent.experiments import run_all_experiments


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run Hidden Dissent ABM experiments and generate summary figures."
    )
    mode_group = parser.add_mutually_exclusive_group()
    mode_group.add_argument(
        "--quick",
        action="store_true",
        help="Run a fast 5-seed verification suite.",
    )
    mode_group.add_argument(
        "--full",
        action="store_true",
        help="Run the full 20-seed benchmark suite (default).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("results"),
        help="Directory for output CSV summaries and PNG figures (default: results/).",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    quick = bool(args.quick and not args.full)
    output_dir = Path(args.output_dir)
    n_seeds = 5 if quick else 20

    print(
        f"Running Hidden Dissent experiments ({'quick' if quick else 'full'} mode, "
        f"{n_seeds} seeds) -> {output_dir}"
    )
    t0 = time.perf_counter()
    outputs = run_all_experiments(output_dir=output_dir, quick=quick)
    t_exp = time.perf_counter() - t0
    print(f"Completed {len(outputs)} experiment tables in {t_exp:.1f}s:")
    for name, df in outputs.items():
        csv_path = output_dir / f"{name}.csv"
        print(f"  - {csv_path} ({len(df)} rows)")

    t1 = time.perf_counter()
    figures = generate_all_figures(results_dir=output_dir, figures_dir=output_dir)
    t_fig = time.perf_counter() - t1
    print(f"Generated {len(figures)} figures in {t_fig:.1f}s:")
    for fig_path in figures:
        print(f"  - {fig_path}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
