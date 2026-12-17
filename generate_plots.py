"""
generate_plots.py
-----------------
Generates all four publication-quality English comparison charts:
  1. fig1_wavelet_functions_en.png     (Scaling phi(t) and Wavelet psi(t))
  2. fig2_frequency_response_en.png    (Linear & dB Frequency Selectivity)
  3. fig3_properties_comparison_en.png (2x2 Quantitative Properties Dashboard)
  4. fig4_compression_and_radar_en.png (Reconstruction Error + Multi-Criteria Radar)

Author: Gemini, AI made by Google
"""

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from wavelet_algebra import cascade_functions
from run_benchmarks import evaluate_all_wavelets


def configure_style():
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 9.5,
        "axes.titlesize": 10.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.5,
        "axes.edgecolor": "#334155",
        "axes.linewidth": 0.8,
        "grid.color": "#CBD5E1",
        "grid.linestyle": "--",
        "grid.linewidth": 0.6,
        "figure.dpi": 220,
        "savefig.dpi": 220,
        "savefig.bbox": "tight",
        "savefig.facecolor": "white",
    })


def plot_fig1_wavelet_functions(results: list, out_path: str = "fig1_wavelet_functions_en.png"):
    fig, axes = plt.subplots(3, 4, figsize=(14, 9.2))
    axes = axes.flatten()
    for i, r in enumerate(results):
        ax = axes[i]
        t_phi, phi, t_psi, psi = cascade_functions(r["H"], r["G"], iterations=8)
        is_ref = (i == 0)
        ax.set_facecolor("#FEF2F2" if is_ref else "#F8FAFC")
        ax.axhline(0, color="#94A3B8", lw=0.7)
        ax.plot(t_phi, phi, color="#0F172A" if is_ref else "#334155", lw=1.45, ls="--",
                alpha=0.82, label=r"$\phi(t)$ (scaling)")
        ax.plot(t_psi, psi, color=r["color"], lw=1.95, label=r"$\psi(t)$ (wavelet)")
        ax.set_xlim(-3.2, 3.2)
        ax.set_ylim(-1.15, 1.65)
        ax.set_title(f"{r['label']}\nSobolev $s={r['s_syn']:.2f}$, VM=({r['vm_an']},{r['vm_syn']})",
                     fontsize=9.2, color="#991B1B" if is_ref else "#0F172A")
        ax.grid(True, alpha=0.5)
        if i == 0:
            ax.legend(loc="upper right", fontsize=7.5, framealpha=0.92)
        if i >= 8:
            ax.set_xlabel("$t$", fontsize=8.5)
        if i % 4 == 0:
            ax.set_ylabel("Amplitude", fontsize=8.5)

    ax12 = axes[11]
    ax12.axis("off")
    summary_txt = (
        "Cascade Algorithm (8 iterations)\n"
        "───────────────────────────\n"
        "• Solid line: Synthesis wavelet ψ(t)\n"
        "  (L²-normalized, ∫ψ(t)dt = 0)\n"
        "• Dashed line: Scaling function φ(t)\n"
        "  (normalized to ∫φ(t)dt = 1)\n\n"
        "Key Observations:\n"
        "• Le Gall 5/3: Exact hat function φ(t)\n"
        "  (piecewise linear, s = 1.50).\n"
        "• Boreal-9/3: Identical φ(t), but wider\n"
        "  and smoother dual wavelet sidelobes.\n"
        "• Krystall-17/11: C²-smooth (s = 2.84).\n"
        "• Skog-9/5: Strongly asymmetric profile.\n"
        "• Isbre-9/7: Sharpest peak (s = 1.34)."
    )
    ax12.text(0.03, 0.96, summary_txt, va="top", ha="left", fontsize=8.5,
              bbox=dict(boxstyle="round,pad=0.6", facecolor="#F1F5F9", edgecolor="#94A3B8", lw=1.0))

    fig.suptitle("Synthesis Wavelets ψ(t) and Scaling Functions φ(t): Le Gall 5/3 vs. 10 Novel Wavelets",
                 fontsize=13, fontweight="bold", y=0.992, color="#0F172A")
    fig.subplots_adjust(left=0.05, right=0.98, top=0.91, bottom=0.06, hspace=0.38, wspace=0.22)
    plt.savefig(out_path)
    plt.close()


def plot_fig2_frequency_response(results: list, out_path: str = "fig2_frequency_response_en.png"):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.2))
    for ax in (ax1, ax2):
        ax.axvspan(0, 1 / 3, color="#DCFCE7", alpha=0.35, label="Passband [0, π/3]" if ax is ax1 else None)
        ax.axvspan(2 / 3, 1.0, color="#FEE2E2", alpha=0.35, label="Stopband [2π/3, π]" if ax is ax1 else None)
        ax.axvline(0.5, color="#64748B", ls=":", lw=1.0)

    for i, r in enumerate(results):
        w_norm = r["w"] / np.pi
        mag = r["resp"]
        mag_db = 20.0 * np.log10(np.maximum(mag, 1e-4))
        if i == 0:
            ax1.plot(w_norm, mag, color="#B91C1C", lw=2.8, ls="--", zorder=10, label=r["label"])
            ax2.plot(w_norm, mag_db, color="#B91C1C", lw=2.8, ls="--", zorder=10, label=r["label"])
        else:
            lw = 2.0 if r["short"] in ("Krystall-17/11", "Solflekk-9/7", "Havbølge-13/7", "Skog-9/5") else 1.25
            alpha = 0.95 if lw > 1.5 else 0.72
            ax1.plot(w_norm, mag, color=r["color"], lw=lw, alpha=alpha, label=r["label"])
            ax2.plot(w_norm, mag_db, color=r["color"], lw=lw, alpha=alpha, label=r["label"])

    ax1.set_title("Linear Frequency Response |H̃(ω)| / √2 (Analysis Low-Pass)")
    ax1.set_xlabel("Normalized Frequency ω / π")
    ax1.set_ylabel("Normalized Magnitude")
    ax1.set_xlim(0, 1)
    ax1.set_ylim(0, 1.32)
    ax1.grid(True, alpha=0.5)

    ax2.set_title("Logarithmic Frequency Response (dB) — Stopband Attenuation")
    ax2.set_xlabel("Normalized Frequency ω / π")
    ax2.set_ylabel("Attenuation (dB)")
    ax2.set_xlim(0, 1)
    ax2.set_ylim(-42, 3)
    ax2.grid(True, alpha=0.5)
    ax2.legend(loc="lower left", fontsize=7.6, ncol=2, framealpha=0.92)

    fig.suptitle("Frequency Selectivity: Analysis Low-Pass Filter H̃(eʲω) Compared Against Le Gall 5/3",
                 fontsize=12.5, fontweight="bold", y=1.01, color="#0F172A")
    plt.tight_layout()
    plt.savefig(out_path)
    plt.close()


def plot_fig3_properties_dashboard(results: list, out_path: str = "fig3_properties_comparison_en.png"):
    fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(14.0, 9.6))
    names_short = [r["short"] for r in results]
    y_pos = np.arange(len(results))

    # (a) Sobolev regularity
    s_syn_vals = [r["s_syn"] for r in results]
    s_an_vals = [r["s_an"] for r in results]
    h_bar = 0.36
    ax1.barh(y_pos - h_bar / 2, s_syn_vals, height=h_bar, color="#1D4ED8", alpha=0.88, label="Synthesis s(φ)")
    ax1.barh(y_pos + h_bar / 2, s_an_vals, height=h_bar, color="#0EA5E9", alpha=0.85, label="Analysis s(φ̃)")
    ax1.axvline(results[0]["s_syn"], color="#B91C1C", ls="--", lw=1.2, alpha=0.8)
    ax1.axvline(results[0]["s_an"], color="#B91C1C", ls=":", lw=1.2, alpha=0.8)
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels(names_short, fontsize=8.8)
    ax1.invert_yaxis()
    ax1.set_xlim(0, 3.25)
    ax1.set_xlabel("Sobolev Regularity s (higher = smoother)")
    ax1.set_title("(a) Exact Sobolev Regularity (Synthesis vs. Analysis)")
    ax1.grid(True, axis="x", alpha=0.5)
    ax1.legend(loc="lower right", fontsize=8.2)
    for i, (v1, v2) in enumerate(zip(s_syn_vals, s_an_vals)):
        ax1.text(v1 + 0.05, i - h_bar / 2, f"{v1:.2f}", va="center", fontsize=7.6, color="#1E3A8A")
        ax1.text(v2 + 0.05, i + h_bar / 2, f"{v2:.2f}", va="center", fontsize=7.6, color="#0369A1")

    # (b) Orthogonality deviation
    od_vals = [r["od"] for r in results]
    bar_cols_b = ["#B91C1C" if i == 0 else ("#15803D" if v < results[0]["od"] else "#64748B")
                  for i, v in enumerate(od_vals)]
    ax2.barh(y_pos, od_vals, height=0.62, color=bar_cols_b, alpha=0.88)
    ax2.axvline(results[0]["od"], color="#B91C1C", ls="--", lw=1.3, label="Le Gall 5/3 (0.500)")
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels(names_short, fontsize=8.8)
    ax2.invert_yaxis()
    ax2.set_xlabel("Normalized Deviation ||h − h̃||₂ / ||h||₂ (lower = closer to orthogonal)")
    ax2.set_title("(b) Orthogonality Deviation (Green = better than Le Gall 5/3)")
    ax2.set_xlim(0, 0.72)
    ax2.grid(True, axis="x", alpha=0.5)
    ax2.legend(loc="lower right", fontsize=8.2)
    for i, v in enumerate(od_vals):
        ax2.text(v + 0.012, i, f"{v:.3f}", va="center", fontsize=8, fontweight="bold" if i in (0, 9) else "normal")

    # (c) Stopband attenuation
    sb_vals = [r["sb_db"] for r in results]
    bar_cols_c = ["#B91C1C" if i == 0 else ("#0284C7" if v > results[0]["sb_db"] else "#94A3B8")
                  for i, v in enumerate(sb_vals)]
    ax3.barh(y_pos, sb_vals, height=0.62, color=bar_cols_c, alpha=0.88)
    ax3.axvline(results[0]["sb_db"], color="#B91C1C", ls="--", lw=1.3, label="Le Gall 5/3 (4.08 dB)")
    ax3.set_yticks(y_pos)
    ax3.set_yticklabels(names_short, fontsize=8.8)
    ax3.invert_yaxis()
    ax3.set_xlabel("Stopband Attenuation in [2π/3, π] (dB, higher = better)")
    ax3.set_title("(c) Stopband Attenuation (Blue = better than Le Gall 5/3)")
    ax3.set_xlim(0, 12.2)
    ax3.grid(True, axis="x", alpha=0.5)
    ax3.legend(loc="upper right", fontsize=8.2)
    for i, v in enumerate(sb_vals):
        ax3.text(v + 0.16, i, f"{v:.2f} dB", va="center", fontsize=8, fontweight="bold" if i in (0, 9, 10) else "normal")

    # (d) Coding gain vs PSNR
    ax4.axvline(results[0]["cg3"], color="#B91C1C", ls="--", lw=1.1, alpha=0.7)
    ax4.axhline(results[0]["psnr15"], color="#B91C1C", ls="--", lw=1.1, alpha=0.7)
    ax4.fill_between([results[0]["cg3"], 9.52], results[0]["psnr15"], 48.3,
                     color="#DCFCE7", alpha=0.35, label="Dominates Le Gall 5/3")

    label_pos = {
        "Le Gall 5/3":    (9.335, 42.20),
        "Fjord-9/7":      (9.305, 45.25),
        "Boreal-9/3":     (9.397, 42.98),
        "Nordlys-5/11":   (9.365, 44.05),
        "Krystall-17/11": (9.375, 47.62),
        "Vind-17/11":     (9.442, 44.45),
        "Isbre-9/7":      (9.260, 41.32),
        "Tundra-13/7":    (9.450, 45.65),
        "Solflekk-9/7":   (9.430, 43.42),
        "Havbølge-13/7":  (9.420, 46.38),
    }
    for i, r in enumerate(results):
        name = r["short"]
        if name == "Skog-9/5":
            continue
        marker = "*" if i == 0 else ("o" if r["dyadic"] else "s")
        sz = 195 if i == 0 else 85
        ax4.scatter(r["cg3"], r["psnr15"], color=r["color"], marker=marker, s=sz,
                    edgecolor="#0F172A", lw=0.8, zorder=5)
        tx, ty = label_pos[name]
        if name in ("Vind-17/11", "Tundra-13/7", "Fjord-9/7", "Nordlys-5/11"):
            ax4.annotate(name, xy=(r["cg3"], r["psnr15"]), xytext=(tx, ty), fontsize=7.9, color="#0F172A",
                         arrowprops=dict(arrowstyle="-", color="#64748B", lw=0.7, shrinkA=0, shrinkB=4))
        else:
            ax4.text(tx, ty, name, fontsize=8.0,
                     fontweight="bold" if i in (0, 5, 10) else "normal", color="#0F172A")

    ax4.set_xlim(9.23, 9.51)
    ax4.set_ylim(40.2, 48.3)
    ax4.set_xlabel("3-Level AR(1) Coding Gain G_TC (dB, ρ = 0.95)")
    ax4.set_ylabel("Empirical PSNR at 15% Coefficients (dB)")
    ax4.set_title("(d) Coding Gain vs. Compression PSNR (○=dyadic, □=non-dyadic)")
    ax4.grid(True, alpha=0.5)
    ax4.legend(loc="lower left", fontsize=8.2)
    ax4.text(9.238, 46.85, "Note: Skog-9/5 (asym.)\nlies outside axis range:\nG_TC = 7.76 dB, PSNR = 43.25 dB",
             fontsize=7.6, bbox=dict(boxstyle="round,pad=0.35", facecolor="#FEF9C3", edgecolor="#CA8A04", lw=0.8))

    fig.suptitle("Quantitative Comparison of Mathematical and Signal-Processing Properties vs. Le Gall 5/3",
                 fontsize=13, fontweight="bold", y=0.985, color="#0F172A")
    fig.subplots_adjust(left=0.09, right=0.98, top=0.92, bottom=0.07, hspace=0.28, wspace=0.28)
    plt.savefig(out_path)
    plt.close()


def plot_fig4_compression_and_radar(results: list, signals: dict, reconstructions: dict,
                                    out_path: str = "fig4_compression_and_radar_en.png"):
    t_sig = signals["t"]
    sig = signals["composite"]

    fig = plt.figure(figsize=(14.0, 6.0))
    gs = fig.add_gridspec(2, 2, width_ratios=[1.25, 1.05], height_ratios=[1.45, 1.0],
                          left=0.06, right=0.90, top=0.89, bottom=0.09, hspace=0.32, wspace=0.32)

    ax_sig = fig.add_subplot(gs[0, 0])
    mask = (t_sig >= 0.30) & (t_sig <= 0.65)
    ax_sig.plot(t_sig[mask], sig[mask], color="#0F172A", lw=2.0, label="Original Signal", zorder=5)
    ax_sig.plot(t_sig[mask], reconstructions["Le Gall 5/3"][mask], color="#B91C1C", lw=1.4, ls="--",
                label=f"Le Gall 5/3 ({results[0]['psnr15']:.2f} dB)", zorder=4)
    ax_sig.plot(t_sig[mask], reconstructions["Krystall-17/11"][mask], color="#7C3AED", lw=1.4,
                label=f"Krystall-17/11 ({results[5]['psnr15']:.2f} dB)", zorder=6)
    ax_sig.plot(t_sig[mask], reconstructions["Havbølge-13/7"][mask], color="#0284C7", lw=1.3, ls="-.",
                label=f"Havbølge-13/7 ({results[10]['psnr15']:.2f} dB)", zorder=4)
    ax_sig.set_title("Reconstruction Keeping Top 15% DWT Coefficients (Jump t=0.35 + Chirp t=0.55)")
    ax_sig.set_ylabel("Signal Value x(t)")
    ax_sig.grid(True, alpha=0.5)
    ax_sig.legend(loc="upper left", fontsize=7.6, framealpha=0.92, ncol=2)

    ax_err = fig.add_subplot(gs[1, 0], sharex=ax_sig)
    ax_err.plot(t_sig[mask], np.abs(sig[mask] - reconstructions["Le Gall 5/3"][mask]),
                color="#B91C1C", lw=1.5, ls="--", label="Error: Le Gall 5/3")
    ax_err.plot(t_sig[mask], np.abs(sig[mask] - reconstructions["Krystall-17/11"][mask]),
                color="#7C3AED", lw=1.5, label="Error: Krystall-17/11")
    ax_err.plot(t_sig[mask], np.abs(sig[mask] - reconstructions["Havbølge-13/7"][mask]),
                color="#0284C7", lw=1.3, ls="-.", label="Error: Havbølge-13/7")
    ax_err.set_title("Pointwise Absolute Reconstruction Error |x(t) − x̂(t)| (lower = more accurate)")
    ax_err.set_xlabel("Time t")
    ax_err.set_ylabel("|Error|")
    ax_err.set_ylim(0, 0.16)
    ax_err.grid(True, alpha=0.5)
    ax_err.legend(loc="upper right", fontsize=7.6, framealpha=0.92)

    ax_rad = fig.add_subplot(gs[:, 1], polar=True)
    categories = [
        "Coding Gain\n(G_TC)", "Compression\n(PSNR 15%)", "Stopband\n(dB)",
        "Smoothness\n(Sobolev)", "Orthogonality\n(1 − dev)", "Compactness\n(short taps)",
    ]
    n_cat = len(categories)
    angles = np.linspace(0, 2 * np.pi, n_cat, endpoint=False).tolist()
    angles += angles[:1]

    def norm_metric(vals, invert=False):
        arr = np.array(vals, dtype=float)
        if invert:
            arr = -arr
        mn, mx = arr.min(), arr.max()
        return 0.15 + 0.85 * (arr - mn) / (mx - mn + 1e-12)

    m_cg = norm_metric([r["cg3"] for r in results])
    m_psnr = norm_metric([r["psnr15"] for r in results])
    m_sb = norm_metric([r["sb_db"] for r in results])
    m_sob = norm_metric([0.5 * (r["s_syn"] + r["s_an"]) for r in results])
    m_ort = norm_metric([r["od"] for r in results], invert=True)
    m_comp = norm_metric([r["n_ht"] + r["n_h"] for r in results], invert=True)

    for idx in [0, 2, 5, 9, 10]:
        r = results[idx]
        vals = [m_cg[idx], m_psnr[idx], m_sb[idx], m_sob[idx], m_ort[idx], m_comp[idx]]
        vals += vals[:1]
        lw = 2.6 if idx == 0 else 1.85
        ls = "--" if idx == 0 else "-"
        ax_rad.plot(angles, vals, color=r["color"], lw=lw, ls=ls, label=r["short"])
        ax_rad.fill(angles, vals, color=r["color"], alpha=0.07 if idx != 0 else 0.11)

    ax_rad.set_xticks(angles[:-1])
    ax_rad.set_xticklabels(categories, fontsize=8.3)
    ax_rad.tick_params(axis="x", pad=16)
    ax_rad.set_ylim(0, 1.05)
    ax_rad.set_yticks([0.25, 0.5, 0.75, 1.0])
    ax_rad.set_yticklabels(["25%", "50%", "75%", "100%"], fontsize=7.2, color="#64748B")
    ax_rad.set_title("Multi-Criteria Profile (Normalized 0–100%)\nLe Gall 5/3 vs. Specialist Wavelets", pad=22)
    ax_rad.legend(loc="upper right", bbox_to_anchor=(1.34, 1.12), fontsize=8.0, framealpha=0.94)

    plt.savefig(out_path)
    plt.close()


def generate_all_plots(results=None, signals=None, reconstructions=None):
    configure_style()
    if results is None:
        results, signals, reconstructions = evaluate_all_wavelets()
    plot_fig1_wavelet_functions(results)
    plot_fig2_frequency_response(results)
    plot_fig3_properties_dashboard(results)
    plot_fig4_compression_and_radar(results, signals, reconstructions)


if __name__ == "__main__":
    generate_all_plots()
    print("Generated all 4 English comparison figures successfully.")
