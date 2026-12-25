"""Modular runner for Influence & Information Experiments (Exp 2, Exp 3, Exp 4, Exp 7)."""

from __future__ import annotations

import argparse
from pathlib import Path
import time

from hidden_dissent.experiments import (
    run_exp2_age_vs_expertise,
    run_exp3_trust_relationship_weakties,
    run_exp4_info_vs_social,
    run_exp7_factorial_interactions,
)


def run_influence_programme(
    output_dir: Path,
    *,
    n_seeds_core: int = 100,
    n_seeds_factorial: int = 100,
    max_workers: int | None = None,
) -> dict[str, Path]:
    """Execute Experiments 2, 3, 4, and 7, saving CSV outputs to ``output_dir``."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    seeds_core = list(range(100, 100 + n_seeds_core))
    seeds_fact = list(range(100, 100 + n_seeds_factorial))

    tables = {
        "exp2_age_vs_expertise": run_exp2_age_vs_expertise(
            seeds_core, max_workers=max_workers
        ),
        "exp3_trust_relationship_weakties": run_exp3_trust_relationship_weakties(
            seeds_core, max_workers=max_workers
        ),
        "exp4_info_vs_social": run_exp4_info_vs_social(
            seeds_core, max_workers=max_workers
        ),
        "exp7_factorial_interactions": run_exp7_factorial_interactions(
            seeds_fact, max_workers=max_workers
        ),
    }
    written: dict[str, Path] = {}
    for name, df in tables.items():
        path = out / f"{name}.csv"
        df.to_csv(path, index=False)
        written[name] = path
    return written


def main() -> int:
    parser = argparse.ArgumentParser(description="Run Experiments 2, 3, 4, and 7.")
    parser.add_argument("--quick", action="store_true", help="Use 5 seeds.")
    parser.add_argument("--output-dir", type=Path, default=Path("results/data"))
    parser.add_argument("--workers", type=int, default=None)
    args = parser.parse_args()

    t0 = time.perf_counter()
    written = run_influence_programme(
        args.output_dir,
        n_seeds_core=5 if args.quick else 100,
        n_seeds_factorial=5 if args.quick else 100,
        max_workers=args.workers,
    )
    print(f"Influence programme finished in {time.perf_counter() - t0:.1f}s ({len(written)} files).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
