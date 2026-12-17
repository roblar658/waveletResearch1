"""
main.py
-------
Single entry point for the Novel Biorthogonal Wavelets Benchmark Suite.
Launches the interactive Tkinter GUI by default.

Usage:
  python3 main.py             # Launch the interactive Tkinter visualization GUI (default)
  python3 main.py --no-gui    # Run headless benchmarks and export CSV/JSON + 4 PNG figures
  python3 main.py --cli       # Alias for --no-gui

Author: Gemini, AI made by Google
"""

import argparse
import os

from run_benchmarks import evaluate_all_wavelets, print_summary_tables, export_results
from generate_plots import generate_all_plots


def main():
    parser = argparse.ArgumentParser(
        description="10 Novel Lifting-Based Biorthogonal Wavelets vs. Le Gall 5/3"
    )
    parser.add_argument(
        "--no-gui", "--cli",
        dest="no_gui",
        action="store_true",
        help="Run in headless CLI mode instead of opening the Tkinter GUI (prints tables and exports CSV/JSON + PNGs).",
    )
    parser.add_argument(
        "--out-dir",
        default="results",
        help="Output directory for exported PNG figures and CSV/JSON benchmark files in --no-gui mode (default: results).",
    )
    args = parser.parse_args()

    if not args.no_gui:
        from gui_viewer import launch_gui
        launch_gui()
        return

    os.makedirs(args.out_dir, exist_ok=True)
    results, signals, reconstructions = evaluate_all_wavelets()
    print_summary_tables(results)
    export_results(
        results,
        csv_path=os.path.join(args.out_dir, "benchmark_results.csv"),
        json_path=os.path.join(args.out_dir, "benchmark_results.json"),
    )
    generate_all_plots(results, signals, reconstructions, out_dir=args.out_dir)
    print(f"\nAll benchmarks exported (CSV/JSON) and all 4 comparison figures generated in '{args.out_dir}/'.")


if __name__ == "__main__":
    main()
