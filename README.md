# 10 Novel Lifting-Based Biorthogonal Wavelets vs. Le Gall 5/3 & CDF 9/7

## Overview
This self-contained Python 3 project implements from scratch the Laurent polynomial algebra, lifting-to-filter conversion, exact regularity and coding-gain evaluators (1-, 3-, and 5-level AR(1)), floating-point and reversible integer-to-integer discrete wavelet transforms (DWT/IDWT), static publication-quality figures, and an **interactive Tkinter desktop GUI** comparing **10 novel biorthogonal wavelets** against both JPEG 2000 reference baselines: **Le Gall 5/3** (lossless) and **Cohen–Daubechies–Feauveau 9/7** (lossy).

All core algebraic and signal-processing routines are built directly on **NumPy** (plus **Matplotlib** and Python's standard-library **Tkinter** — no SciPy, PyWavelets, or Pandas required).

## Images

<img width="950" height="536" alt="image" src="https://github.com/user-attachments/assets/673c2da6-c7ca-45a9-a170-7826659b364a" />
<img width="955" height="545" alt="image" src="https://github.com/user-attachments/assets/225f2402-cf28-45bc-b4c6-d66dbabeeb77" />
<img width="952" height="540" alt="image" src="https://github.com/user-attachments/assets/b52953c3-cb6a-4210-b1f4-f9a94c181e8e" />
<img width="955" height="512" alt="image" src="https://github.com/user-attachments/assets/ca619c96-ad08-42d2-b8e5-5d2e033a4025" />
<img width="959" height="551" alt="image" src="https://github.com/user-attachments/assets/db0667a6-1c41-4280-8d3c-1f4ded035ae9" />
<img width="957" height="545" alt="image" src="https://github.com/user-attachments/assets/e0dde7fc-3e96-4ccd-ae1e-38400f868262" />


## Included Files
| File | Description |
| :--- | :--- |
| `main.py` | Default entry point: launches the interactive Tkinter GUI (`python3 main.py`). Pass `--no-gui` (or `--cli`) to run headless benchmarks and export CSV/JSON + PNG figures. |
| `gui_viewer.py` | Interactive Tkinter GUI with 6 tabs: all 4 zoomable comparison charts (with Matplotlib navigation toolbars), a live **Interactive Compression Lab** (switch reference between Le Gall 5/3 and CDF 9/7, select any wavelet, signal type, keep-ratio %, and DWT levels), a **Metrics & Recommendations** table with filter coefficients, and one-click export. |
| `wavelet_algebra.py` | Laurent polynomial arithmetic, lifting polyphase matrix solver, exact PR verification, vanishing moments counter, exact Sobolev regularity, multilevel AR(1) coding gain ($G_{TC}$), orthogonality deviation, frequency response, and cascade algorithm. |
| `wavelet_definitions.py` | Exact lifting factorizations, normalization constants, dyadic flags, and application recommendations for Le Gall 5/3, CDF 9/7, and all 10 novel wavelets (`Fjord-9/7` through `Havbølge-13/7`). |
| `lifting_transforms.py` | Forward/inverse 1D floating-point and strictly reversible integer-to-integer lifting DWT/IDWT, Shannon entropy estimator, and standardized benchmark signals. |
| `run_benchmarks.py` | Evaluates all algebraic and empirical benchmarks, prints console summary tables, and exports CSV/JSON data. |
| `generate_plots.py` | Backend-agnostic Matplotlib `Figure` builders for all 4 comparison charts plus the live head-to-head comparison plot used by the GUI. |
| `results/` | Pre-generated `benchmark_results.csv`, `benchmark_results.json`, and all 4 high-resolution English PNG figures. |
| `requirements.txt` | Minimal package requirements (`numpy`, `matplotlib`). |

## Quick Start

Install dependencies:
```bash
pip install -r requirements.txt
```

### Launch the Interactive Tkinter GUI (Default)
```bash
python3 main.py
```

### Run Headless Benchmarks & Regenerate All Figures (CLI Mode)
```bash
python3 main.py --no-gui
```
