# 10 Novel Lifting-Based Biorthogonal Wavelets vs. Le Gall 5/3

## Overview
This self-contained Python 3 project implements from scratch the Laurent polynomial algebra, lifting-to-filter conversion, exact regularity and coding-gain evaluators, floating-point and reversible integer-to-integer discrete wavelet transforms (DWT/IDWT), static publication-quality figures, and an **interactive Tkinter desktop GUI** comparing **10 novel biorthogonal wavelets** against the classical **Le Gall 5/3** wavelet.

All core algebraic and signal-processing routines are built directly on **NumPy** (plus **Matplotlib** and Python's standard-library **Tkinter** — no SciPy, PyWavelets, or Pandas required).

## Images

<img width="948" height="566" alt="image" src="https://github.com/user-attachments/assets/f3177cc3-ab60-4855-b258-80ea369904d2" />
<img width="959" height="549" alt="image" src="https://github.com/user-attachments/assets/61e479e2-b70e-4e06-afe1-da1bd39b9fd2" />
<img width="958" height="538" alt="image" src="https://github.com/user-attachments/assets/4bf1e7f3-db74-4f80-b4c4-19dc93e4760a" />
<img width="949" height="536" alt="image" src="https://github.com/user-attachments/assets/e10a1ffa-1bb6-431b-9626-598c8f29ec41" />
<img width="949" height="530" alt="image" src="https://github.com/user-attachments/assets/7993457f-295b-48fb-b61f-00b74c6d1791" />
<img width="953" height="520" alt="image" src="https://github.com/user-attachments/assets/07a32aa9-abd4-4ea4-8be1-dd0b881bf9d9" />

## Included Files
| File | Description |
| :--- | :--- |
| `main.py` | Default entry point: launches the interactive Tkinter GUI (`python3 main.py`). Pass `--no-gui` (or `--cli`) to run headless benchmarks and export CSV/JSON + PNG figures. |
| `gui_viewer.py` | Interactive Tkinter GUI with 6 tabs: all 4 zoomable comparison charts (with Matplotlib navigation toolbars), a live **Interactive Compression Lab** (select any wavelet, signal type, keep-ratio %, and DWT levels vs. Le Gall 5/3), a sortable **Metrics & Recommendations** table with filter coefficients, and one-click export. |
| `wavelet_algebra.py` | Laurent polynomial arithmetic, lifting polyphase matrix solver, exact PR verification, vanishing moments counter, exact Sobolev regularity, multilevel AR(1) coding gain ($G_{TC}$), orthogonality deviation, frequency response, and cascade algorithm. |
| `wavelet_definitions.py` | Exact lifting factorizations, normalization constants, dyadic flags, and application recommendations for Le Gall 5/3 and all 10 novel wavelets (`Fjord-9/7` through `Havbølge-13/7`). |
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

## License

MIT License - see [LICENSE](LICENSE).
