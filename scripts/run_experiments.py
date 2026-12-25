"""CLI entry point to execute the revised experimental programme and generate figures."""

from __future__ import annotations

import argparse
from pathlib import Path
import time

from hidden_dissent.analysis import generate_all_figures
from hidden_dissent.experiments import run_full_suite, run_quick_suite


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run Hidden Dissent ABM experimental programme and generate figures."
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
        help="Run the full 100/200-seed controlled experimental suite (default).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("results"),
        help="Base output directory containing data/ and figures/ (default: results/).",
    )
    parser.add_argument(
        "--figures-only",
        action="store_true",
        help="Generate figures strictly from existing CSV files in <output-dir>/data/.",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=None,
        help="Optional number of parallel worker processes (default: auto).",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    quick = bool(args.quick and not args.full)
    output_dir = Path(args.output_dir)
    data_dir = output_dir / "data"
    figures_dir = output_dir / "figures"

    if not args.figures_only:
        mode_label = "quick (5 seeds)" if quick else "full (100/200 matched seeds)"
        print(f"Running Hidden Dissent experimental programme [{mode_label}] -> {data_dir}")
        t0 = time.perf_counter()
        if quick:
            outputs = run_quick_suite(output_dir=data_dir, max_workers=args.workers)
        else:
            outputs = run_full_suite(output_dir=data_dir, max_workers=args.workers)
        t_exp = time.perf_counter() - t0
        print(f"Completed {len(outputs)} experiment CSV tables in {t_exp:.1f}s:")
        for name, df in outputs.items():
            csv_path = data_dir / f"{name}.csv"
            print(f"  - {csv_path} ({len(df)} rows)")
    else:
        print(f"Skipping simulation runs; regenerating figures from {data_dir}")

    t1 = time.perf_counter()
    figures = generate_all_figures(results_dir=data_dir, figures_dir=figures_dir)
    t_fig = time.perf_counter() - t1
    print(f"Generated {len(figures)} figures in {t_fig:.1f}s:")
    for fig_path in figures:
        print(f"  - {fig_path}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
