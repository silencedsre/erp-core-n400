"""
ERP CORE N400 pipeline — full run.

    python main.py

Runs Scripts #1-8 for every subject discovered in `Config.bids_root` (real
BIDS subjects if the dataset is present, else `Config.fallback_subjects`),
then Scripts #9-12 to build and plot the grand average and measure N400.

Edit config.py to point `bids_root` / `param_dir` at a real dataset before
running for real; the defaults let every module import and the artifact
detectors/parameter loading logic be unit-tested without one.
"""

from __future__ import annotations

from config import DEFAULT_CONFIG
from preprocessing.run_subject_pipeline import run_all_subjects
from analysis.script9_grand_average import build_grand_averages
from analysis.script12_measure_erps import compare_electrode_strategies
from plots.script10_plot_grand_average import plot_grand_averages
from plots.script11_plot_topomaps import plot_grand_topomaps


def main() -> None:
    cfg = DEFAULT_CONFIG

    print("=== Scripts #1-8: per-subject pipeline ===")
    run_all_subjects(cfg)

    print("=== Script #9: grand average ERPs ===")
    build_grand_averages(cfg)

    print("=== Script #10: plot grand average ERPs ===")
    plot_grand_averages(cfg)

    print("=== Script #11: plot grand average topomaps ===")
    plot_grand_topomaps(cfg)

    print("=== Script #12: measure N400 (original CPz vs. combined cluster) ===")
    compare_electrode_strategies(cfg)

    print(f"Done. Outputs under: {cfg.output_root}")


if __name__ == "__main__":
    main()
