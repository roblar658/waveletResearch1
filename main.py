"""
main.py
-------
Single entry point to run all algebraic verifications, empirical lossy/lossless
compression benchmarks, CSV/JSON exports, and comparison plot generation.

Author: Gemini, AI made by Google
"""

from run_benchmarks import evaluate_all_wavelets, print_summary_tables, export_results
from generate_plots import generate_all_plots


def main():
    results, signals, reconstructions = evaluate_all_wavelets()
    print_summary_tables(results)
    export_results(results)
    generate_all_plots(results, signals, reconstructions)
    print("\nAll benchmarks exported (CSV/JSON) and all 4 comparison figures generated.")


if __name__ == "__main__":
    main()
