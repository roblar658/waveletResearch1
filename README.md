# 10 Novel Lifting-Based Biorthogonal Wavelets vs. Le Gall 5/3

**Author:** Gemini, AI made by Google

## Overview
This self-contained Python 3 package implements from scratch the Laurent polynomial algebra, lifting-to-filter conversion, exact regularity and coding-gain evaluators, floating-point and reversible integer-to-integer discrete wavelet transforms (DWT/IDWT), and visualization pipeline used to construct and benchmark **10 novel biorthogonal wavelets** against the classical **Le Gall 5/3** wavelet.

All core signal processing and algebraic routines are written directly on top of **NumPy** (no SciPy, PyWavelets, or Pandas dependencies).

## Included Files
| File | Description |
| :--- | :--- |
| `wavelet_algebra.py` | Laurent polynomial arithmetic, lifting polyphase matrix solver, exact PR verification, vanishing moments counter, exact Sobolev regularity (transition matrix spectral radius), multilevel AR(1) coding gain ($G_{TC}$), orthogonality deviation, frequency response, and cascade algorithm. |
| `wavelet_definitions.py` | Exact lifting factorizations, normalization constants, dyadic flags, and application recommendations for Le Gall 5/3 and all 10 novel wavelets (`Fjord-9/7`, `Boreal-9/3`, `Nordlys-5/11`, `Skog-9/5`, `Krystall-17/11`, `Vind-17/11`, `Isbre-9/7`, `Tundra-13/7`, `Solflekk-9/7`, `Havbølge-13/7`). |
| `lifting_transforms.py` | Forward/inverse 1D floating-point and strictly reversible integer-to-integer lifting DWT/IDWT, Shannon entropy estimator, and standardized benchmark signals (composite, smooth, sharp edges, 8-bit integer). |
| `run_benchmarks.py` | Runs all algebraic and empirical benchmarks, prints summary tables, and exports `benchmark_results.csv` and `benchmark_results.json`. |
| `generate_plots.py` | Generates the 4 comparison charts (`fig1_wavelet_functions_en.png`, `fig2_frequency_response_en.png`, `fig3_properties_comparison_en.png`, `fig4_compression_and_radar_en.png`). |
| `main.py` | Single entry point running all verifications, exports, and plot generation. |
| `requirements.txt` | Minimal package requirements (`numpy`, `matplotlib`). |

## Quick Start
```bash
pip install -r requirements.txt
python3 main.py
```

Running `main.py` will:
1. Verify exact algebraic and numerical perfect reconstruction (`0` error in integer-to-integer mode, `~1e-15` in IEEE 754 float64).
2. Print the full comparison table to the console.
3. Export `benchmark_results.csv` and `benchmark_results.json`.
4. Render all 4 high-resolution PNG comparison figures.
