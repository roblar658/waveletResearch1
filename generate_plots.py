"""
generate_plots.py
-----------------
Backend-agnostic Matplotlib Figure builders for all four publication-quality
English comparison charts plus a live head-to-head explorer figure for Tkinter:
  1. fig1_wavelet_functions_en.png     (Scaling phi(t) and Wavelet psi(t) for all 12 wavelets)
  2. fig2_frequency_response_en.png    (Linear & dB Frequency Selectivity)
  3. fig3_properties_comparison_en.png (2x2 Quantitative Properties Dashboard)
  4. fig4_compression_and_radar_en.png (Reconstruction Error + Multi-Criteria Radar)
"""

import os
import numpy as np
import matplotlib as mpl
from matplotlib.figure import Figure
from matplotlib.backends.backend_agg import FigureCanvasAgg

from wavelet_algebra import cascade_functions
from lifting_transforms import nonlinear_approx_psnr
from run_benchmarks import evaluate_all_wavelets


def configure_style():
    mpl.rcParams.update({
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
    })


def save_figure(fig: Figure, out_path: str, dpi: int = 220):
    """Render an OO Figure to disk via Agg without touching any interactive backend."""
    FigureCanvasAgg(fig)
    fig.savefig(out_path, dpi=dpi, bbox_inches="tight", facecolor="white")


def build_fig1_wavelet_functions(results: list, figsize=(14.0, 9.2)) -> Figure:
    configure_style()
    fig = Figure(figsize=figsize, facecolor="white")
    axes = [fig.add_subplot(3, 4, idx + 1) for idx in range(len(results))]

    for i, r in enumerate(results):
        ax = axes[i]
        t_phi, phi, t_psi, psi = cascade_functions(r["H"], r["G"], iterations=8)
        if r["short"] == "Le Gall 5/3":
            ax.set_facecolor("#FEF2F2")
            title_col = "#991B1B"
        elif r["short"] == "CDF 9/7":
            ax.set_facecolor("#FDF2F8")
            title_col = "#9D174D"
        else:
            ax.set_facecolor("#F8FAFC")
            title_col = "#0F172A"

        ax.axhline(0, color="#94A3B8", lw=0.7)
        ax.plot(t_phi, phi, color="#0F172A" if r.get("is_ref") else "#334155", lw=1.45, ls="--",
                alpha=0.82, label=r"$\phi(t)$ (scaling)")
        ax.plot(t_psi, psi, color=r["color"], lw=1.95, label=r"$\psi(t)$ (wavelet)")
        ax.set_xlim(-3.2, 3.2)
        ax.set_ylim(-1.15, 1.65)
        ax.set_title(f"{r['label']}\nSobolev $s={r['s_syn']:.2f}$, VM=({r['vm_an']},{r['vm_syn']})",
                     fontsize=9.1, color=title_col)
        ax.grid(True, alpha=0.5)
        if i in (0, 1):
            ax.legend(loc="upper right", fontsize=7.3, framealpha=0.92)
        if i >= 8:
            ax.set_xlabel("$t$", fontsize=8.5)
        if i % 4 == 0:
            ax.set_ylabel("Amplitude", fontsize=8.5)

    fig.suptitle(
        "Synthesis Wavelets ψ(t) and Scaling Functions φ(t): Le Gall 5/3 & CDF 9/7 (Refs) vs. 10 Novel Wavelets",
        fontsize=12.6, fontweight="bold", y=0.985, color="#0F172A",
    )
    fig.subplots_adjust(left=0.05, right=0.98, top=0.90, bottom=0.06, hspace=0.40, wspace=0.22)
    return fig


def build_fig2_frequency_response(results: list, figsize=(13.5, 5.4)) -> Figure:
    configure_style()
    fig = Figure(figsize=figsize, facecolor="white")
    ax1 = fig.add_subplot(1, 2, 1)
    ax2 = fig.add_subplot(1, 2, 2)

    for ax in (ax1, ax2):
        ax.axvspan(0, 1 / 3, color="#DCFCE7", alpha=0.35, label="Passband [0, π/3]" if ax is ax1 else None)
        ax.axvspan(2 / 3, 1.0, color="#FEE2E2", alpha=0.35, label="Stopband [2π/3, π]" if ax is ax1 else None)
        ax.axvline(0.5, color="#64748B", ls=":", lw=1.0)

    for r in results:
        w_norm = r["w"] / np.pi
        mag = r["resp"]
        mag_db = 20.0 * np.log10(np.maximum(mag, 1e-4))
        if r["short"] == "Le Gall 5/3":
            ax1.plot(w_norm, mag, color=r["color"], lw=2.7, ls="--", zorder=11, label=r["label"])
            ax2.plot(w_norm, mag_db, color=r["color"], lw=2.7, ls="--", zorder=11, label=r["label"])
        elif r["short"] == "CDF 9/7":
            ax1.plot(w_norm, mag, color=r["color"], lw=2.7, ls="-.", zorder=12, label=r["label"])
            ax2.plot(w_norm, mag_db, color=r["color"], lw=2.7, ls="-.", zorder=12, label=r["label"])
        else:
            lw = 1.9 if r["short"] in ("Krystall-17/11", "Solflekk-9/7", "Havbølge-13/7", "Skog-9/5") else 1.2
            alpha = 0.92 if lw > 1.5 else 0.70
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
    ax2.legend(loc="lower left", fontsize=7.4, ncol=2, framealpha=0.93)

    fig.suptitle(
        "Frequency Selectivity: Analysis Low-Pass Filter H̃(eʲω) vs. Le Gall 5/3 & CDF 9/7",
        fontsize=12.4, fontweight="bold", y=0.98, color="#0F172A",
    )
    fig.subplots_adjust(left=0.06, right=0.98, top=0.86, bottom=0.12, wspace=0.18)
    return fig


def build_fig3_properties_dashboard(results: list, figsize=(14.2, 10.0)) -> Figure:
    configure_style()
    fig = Figure(figsize=figsize, facecolor="white")
    ax1 = fig.add_subplot(2, 2, 1)
    ax2 = fig.add_subplot(2, 2, 2)
    ax3 = fig.add_subplot(2, 2, 3)
    ax4 = fig.add_subplot(2, 2, 4)

    ref_lg = next(r for r in results if r["short"] == "Le Gall 5/3")
    ref_cdf = next(r for r in results if r["short"] == "CDF 9/7")

    names_short = [r["short"] for r in results]
    y_pos = np.arange(len(results))

    # (a) Sobolev regularity
    s_syn_vals = [r["s_syn"] for r in results]
    s_an_vals = [r["s_an"] for r in results]
    h_bar = 0.36
    ax1.barh(y_pos - h_bar / 2, s_syn_vals, height=h_bar, color="#1D4ED8", alpha=0.88, label="Synthesis s(φ)")
    ax1.barh(y_pos + h_bar / 2, s_an_vals, height=h_bar, color="#0EA5E9", alpha=0.85, label="Analysis s(φ̃)")
    ax1.axvline(ref_lg["s_syn"], color="#B91C1C", ls="--", lw=1.1, alpha=0.85, label="Le Gall s(φ)")
    ax1.axvline(ref_cdf["s_syn"], color="#BE185D", ls="-.", lw=1.2, alpha=0.85, label="CDF 9/7 s(φ)")
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels(names_short, fontsize=8.6)
    ax1.invert_yaxis()
    ax1.set_xlim(0, 3.28)
    ax1.set_xlabel("Sobolev Regularity s (higher = smoother)")
    ax1.set_title("(a) Exact Sobolev Regularity (Synthesis vs. Analysis)")
    ax1.grid(True, axis="x", alpha=0.5)
    ax1.legend(loc="lower right", fontsize=7.6)
    for i, (v1, v2) in enumerate(zip(s_syn_vals, s_an_vals)):
        ax1.text(v1 + 0.04, i - h_bar / 2, f"{v1:.2f}", va="center", fontsize=7.3, color="#1E3A8A")
        ax1.text(v2 + 0.04, i + h_bar / 2, f"{v2:.2f}", va="center", fontsize=7.3, color="#0369A1")

    # (b) Orthogonality deviation
    od_vals = [r["od"] for r in results]
    bar_cols_b = []
    for r in results:
        if r["short"] == "Le Gall 5/3":
            bar_cols_b.append("#B91C1C")
        elif r["short"] == "CDF 9/7":
            bar_cols_b.append("#BE185D")
        elif r["od"] < ref_lg["od"]:
            bar_cols_b.append("#15803D")
        else:
            bar_cols_b.append("#64748B")
    ax2.barh(y_pos, od_vals, height=0.62, color=bar_cols_b, alpha=0.88)
    ax2.axvline(ref_lg["od"], color="#B91C1C", ls="--", lw=1.2, label=f"Le Gall 5/3 ({ref_lg['od']:.3f})")
    ax2.axvline(ref_cdf["od"], color="#BE185D", ls="-.", lw=1.2, label=f"CDF 9/7 ({ref_cdf['od']:.3f})")
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels(names_short, fontsize=8.6)
    ax2.invert_yaxis()
    ax2.set_xlabel("Normalized Deviation ||h − h̃||₂ / ||h||₂ (lower = closer to orthogonal)")
    ax2.set_title("(b) Orthogonality Deviation (Green = better than Le Gall 5/3)")
    ax2.set_xlim(0, 0.72)
    ax2.grid(True, axis="x", alpha=0.5)
    ax2.legend(loc="lower right", fontsize=7.8)
    for i, r in enumerate(results):
        v = r["od"]
        bold = r["short"] in ("Le Gall 5/3", "CDF 9/7", "Solflekk-9/7")
        ax2.text(v + 0.011, i, f"{v:.3f}", va="center", fontsize=7.8, fontweight="bold" if bold else "normal")

    # (c) Stopband attenuation
    sb_vals = [r["sb_db"] for r in results]
    bar_cols_c = []
    for r in results:
        if r["short"] == "Le Gall 5/3":
            bar_cols_c.append("#B91C1C")
        elif r["short"] == "CDF 9/7":
            bar_cols_c.append("#BE185D")
        elif r["sb_db"] > ref_lg["sb_db"]:
            bar_cols_c.append("#0284C7")
        else:
            bar_cols_c.append("#94A3B8")
    ax3.barh(y_pos, sb_vals, height=0.62, color=bar_cols_c, alpha=0.88)
    ax3.axvline(ref_lg["sb_db"], color="#B91C1C", ls="--", lw=1.2, label=f"Le Gall 5/3 ({ref_lg['sb_db']:.2f} dB)")
    ax3.axvline(ref_cdf["sb_db"], color="#BE185D", ls="-.", lw=1.2, label=f"CDF 9/7 ({ref_cdf['sb_db']:.2f} dB)")
    ax3.set_yticks(y_pos)
    ax3.set_yticklabels(names_short, fontsize=8.6)
    ax3.invert_yaxis()
    ax3.set_xlabel("Stopband Attenuation in [2π/3, π] (dB, higher = better)")
    ax3.set_title("(c) Stopband Attenuation (Blue = better than Le Gall 5/3)")
    ax3.set_xlim(0, 12.6)
    ax3.grid(True, axis="x", alpha=0.5)
    ax3.legend(loc="center right", bbox_to_anchor=(0.99, 0.56), fontsize=7.8, framealpha=0.92)
    for i, r in enumerate(results):
        v = r["sb_db"]
        bold = r["short"] in ("Le Gall 5/3", "CDF 9/7", "Solflekk-9/7", "Havbølge-13/7")
        ax3.text(v + 0.14, i, f"{v:.2f} dB", va="center", fontsize=7.8, fontweight="bold" if bold else "normal")

    # (d) Coding gain vs PSNR
    ax4.axvline(ref_lg["cg3"], color="#B91C1C", ls="--", lw=1.1, alpha=0.75)
    ax4.axhline(ref_lg["psnr15"], color="#B91C1C", ls="--", lw=1.1, alpha=0.75)
    ax4.axvline(ref_cdf["cg3"], color="#BE185D", ls="-.", lw=1.1, alpha=0.75)
    ax4.axhline(ref_cdf["psnr15"], color="#BE185D", ls="-.", lw=1.1, alpha=0.75)
    ax4.fill_between([ref_lg["cg3"], 9.52], ref_lg["psnr15"], 48.3,
                     color="#DCFCE7", alpha=0.30, label="Dominates Le Gall 5/3")

    label_pos = {
        "Le Gall 5/3":    (9.326, 42.18),
        "CDF 9/7":        (9.464, 45.78),
        "Fjord-9/7":      (9.302, 45.28),
        "Boreal-9/3":     (9.394, 42.95),
        "Nordlys-5/11":   (9.358, 44.00),
        "Krystall-17/11": (9.373, 47.62),
        "Vind-17/11":     (9.415, 44.30),
        "Isbre-9/7":      (9.260, 41.32),
        "Tundra-13/7":    (9.395, 46.08),
        "Solflekk-9/7":   (9.430, 43.38),
        "Havbølge-13/7":  (9.435, 47.25),
    }
    for r in results:
        name = r["short"]
        if name == "Skog-9/5":
            continue
        if name == "Le Gall 5/3":
            marker, sz = "*", 195
        elif name == "CDF 9/7":
            marker, sz = "P", 130
        else:
            marker, sz = ("o" if r["dyadic"] else "s"), 82
        ax4.scatter(r["cg3"], r["psnr15"], color=r["color"], marker=marker, s=sz,
                    edgecolor="#0F172A", lw=0.8, zorder=6 if r.get("is_ref") else 5)
        tx, ty = label_pos[name]
        if name in ("Vind-17/11", "Tundra-13/7", "Fjord-9/7", "Nordlys-5/11", "CDF 9/7", "Havbølge-13/7"):
            ax4.annotate(
                name, xy=(r["cg3"], r["psnr15"]), xytext=(tx, ty), fontsize=7.8,
                fontweight="bold" if name in ("CDF 9/7", "Havbølge-13/7") else "normal",
                color="#9D174D" if name == "CDF 9/7" else "#0F172A",
                arrowprops=dict(arrowstyle="-", color="#64748B", lw=0.7, shrinkA=0, shrinkB=4),
            )
        else:
            ax4.text(tx, ty, name, fontsize=7.9,
                     fontweight="bold" if name in ("Le Gall 5/3", "Krystall-17/11") else "normal",
                     color="#991B1B" if name == "Le Gall 5/3" else "#0F172A")

    ax4.set_xlim(9.23, 9.52)
    ax4.set_ylim(40.2, 48.3)
    ax4.set_xlabel("3-Level AR(1) Coding Gain G_TC (dB, ρ = 0.95)")
    ax4.set_ylabel("Empirical PSNR at 15% Coefficients (dB)")
    ax4.set_title("(d) Coding Gain vs. PSNR (★=Le Gall, ✚=CDF 9/7, ○=dyadic, □=non-dyadic)")
    ax4.grid(True, alpha=0.5)
    ax4.legend(loc="lower left", fontsize=8.0)
    ax4.text(9.236, 46.82, "Note: Skog-9/5 (asym.)\nlies outside axis range:\nG_TC = 7.76 dB, PSNR = 43.25 dB",
             fontsize=7.4, bbox=dict(boxstyle="round,pad=0.35", facecolor="#FEF9C3", edgecolor="#CA8A04", lw=0.8))

    fig.suptitle(
        "Quantitative Comparison of Mathematical and Signal-Processing Properties vs. Le Gall 5/3 & CDF 9/7",
        fontsize=12.6, fontweight="bold", y=0.985, color="#0F172A",
    )
    fig.subplots_adjust(left=0.09, right=0.98, top=0.91, bottom=0.07, hspace=0.30, wspace=0.28)
    return fig


def build_fig4_compression_and_radar(results: list, signals: dict, reconstructions: dict,
                                     figsize=(14.2, 6.2)) -> Figure:
    configure_style()
    t_sig = signals["t"]
    sig = signals["composite"]
    by_short = {r["short"]: r for r in results}

    fig = Figure(figsize=figsize, facecolor="white")
    gs = fig.add_gridspec(2, 2, width_ratios=[1.25, 1.08], height_ratios=[1.45, 1.0],
                          left=0.06, right=0.89, top=0.89, bottom=0.09, hspace=0.34, wspace=0.30)

    ax_sig = fig.add_subplot(gs[0, 0])
    mask = (t_sig >= 0.30) & (t_sig <= 0.65)
    ax_sig.plot(t_sig[mask], sig[mask], color="#0F172A", lw=2.0, label="Original Signal", zorder=4)
    ax_sig.plot(t_sig[mask], reconstructions["Le Gall 5/3"][mask], color="#B91C1C", lw=1.4, ls="--",
                label=f"Le Gall 5/3 ({by_short['Le Gall 5/3']['psnr15']:.2f} dB)", zorder=5)
    ax_sig.plot(t_sig[mask], reconstructions["CDF 9/7"][mask], color="#BE185D", lw=1.5, ls="-.",
                label=f"CDF 9/7 ({by_short['CDF 9/7']['psnr15']:.2f} dB)", zorder=6)
    ax_sig.plot(t_sig[mask], reconstructions["Krystall-17/11"][mask], color="#7C3AED", lw=1.35,
                label=f"Krystall-17/11 ({by_short['Krystall-17/11']['psnr15']:.2f} dB)", zorder=7)
    ax_sig.plot(t_sig[mask], reconstructions["Havbølge-13/7"][mask], color="#0284C7", lw=1.25, ls=":",
                label=f"Havbølge-13/7 ({by_short['Havbølge-13/7']['psnr15']:.2f} dB)", zorder=5)
    ax_sig.set_title("Reconstruction Keeping Top 15% DWT Coefficients (Jump t=0.35 + Chirp t=0.55)")
    ax_sig.set_ylabel("Signal Value x(t)")
    ax_sig.grid(True, alpha=0.5)
    ax_sig.legend(loc="upper left", fontsize=7.3, framealpha=0.92, ncol=2)

    ax_err = fig.add_subplot(gs[1, 0], sharex=ax_sig)
    ax_err.plot(t_sig[mask], np.abs(sig[mask] - reconstructions["Le Gall 5/3"][mask]),
                color="#B91C1C", lw=1.4, ls="--", label="Le Gall 5/3")
    ax_err.plot(t_sig[mask], np.abs(sig[mask] - reconstructions["CDF 9/7"][mask]),
                color="#BE185D", lw=1.5, ls="-.", label="CDF 9/7")
    ax_err.plot(t_sig[mask], np.abs(sig[mask] - reconstructions["Krystall-17/11"][mask]),
                color="#7C3AED", lw=1.4, label="Krystall-17/11")
    ax_err.plot(t_sig[mask], np.abs(sig[mask] - reconstructions["Havbølge-13/7"][mask]),
                color="#0284C7", lw=1.3, ls=":", label="Havbølge-13/7")
    ax_err.set_title("Pointwise Absolute Reconstruction Error |x(t) − x̂(t)| (lower = more accurate)")
    ax_err.set_xlabel("Time t")
    ax_err.set_ylabel("|Error|")
    ax_err.set_ylim(0, 0.16)
    ax_err.grid(True, alpha=0.5)
    ax_err.legend(loc="upper right", fontsize=7.4, framealpha=0.92, ncol=2)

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

    radar_names = ["Le Gall 5/3", "CDF 9/7", "Boreal-9/3", "Krystall-17/11", "Solflekk-9/7", "Havbølge-13/7"]
    for idx, r in enumerate(results):
        if r["short"] not in radar_names:
            continue
        vals = [m_cg[idx], m_psnr[idx], m_sb[idx], m_sob[idx], m_ort[idx], m_comp[idx]]
        vals += vals[:1]
        if r["short"] == "Le Gall 5/3":
            lw, ls, alp = 2.5, "--", 0.08
        elif r["short"] == "CDF 9/7":
            lw, ls, alp = 2.5, "-.", 0.09
        else:
            lw, ls, alp = 1.75, "-", 0.06
        ax_rad.plot(angles, vals, color=r["color"], lw=lw, ls=ls, label=r["short"])
        ax_rad.fill(angles, vals, color=r["color"], alpha=alp)

    ax_rad.set_xticks(angles[:-1])
    ax_rad.set_xticklabels(categories, fontsize=8.3)
    ax_rad.tick_params(axis="x", pad=16)
    ax_rad.set_ylim(0, 1.05)
    ax_rad.set_yticks([0.25, 0.5, 0.75, 1.0])
    ax_rad.set_yticklabels(["25%", "50%", "75%", "100%"], fontsize=7.2, color="#64748B")
    ax_rad.set_title("Multi-Criteria Profile (Normalized 15–100%)\nLe Gall 5/3 & CDF 9/7 vs. Specialist Wavelets", pad=22)
    ax_rad.legend(loc="upper right", bbox_to_anchor=(1.36, 1.13), fontsize=7.8, framealpha=0.94)
    return fig


def build_head_to_head_figure(ref: dict, target: dict, signals: dict,
                              signal_key: str = "composite",
                              keep_ratio: float = 0.15,
                              levels: int = 4,
                              figsize=(13.2, 6.8)):
    """
    Build a 2x2 interactive head-to-head comparison Figure between any chosen
    reference wavelet (Le Gall 5/3 or CDF 9/7) and any target wavelet,
    returning (fig, ref_psnr, target_psnr).
    """
    configure_style()
    fig = Figure(figsize=figsize, facecolor="white")
    ax1 = fig.add_subplot(2, 2, 1)
    ax2 = fig.add_subplot(2, 2, 2)
    ax3 = fig.add_subplot(2, 2, 3)
    ax4 = fig.add_subplot(2, 2, 4)

    ref_ls = "--" if ref["short"] == "Le Gall 5/3" else "-."

    # (1) Synthesis wavelets psi(t) & scaling phi(t)
    t_pr, phi_r, t_wr, psi_r = cascade_functions(ref["H"], ref["G"], iterations=8)
    t_pt, phi_t, t_wt, psi_t = cascade_functions(target["H"], target["G"], iterations=8)
    ax1.axhline(0, color="#94A3B8", lw=0.7)
    ax1.plot(t_wr, psi_r, color=ref["color"], lw=1.9, ls=ref_ls, label=f"ψ(t) {ref['short']} (s={ref['s_syn']:.2f})")
    ax1.plot(t_wt, psi_t, color=target["color"], lw=2.1, label=f"ψ(t) {target['short']} (s={target['s_syn']:.2f})")
    ax1.plot(t_pt, phi_t, color="#334155", lw=1.2, ls=":", alpha=0.8, label=f"φ(t) {target['short']}")
    ax1.set_xlim(-3.2, 3.2)
    ax1.set_title("Wavelet ψ(t) & Scaling φ(t) Comparison")
    ax1.set_xlabel("t")
    ax1.set_ylabel("Amplitude")
    ax1.grid(True, alpha=0.5)
    ax1.legend(loc="upper right", fontsize=8.0, framealpha=0.92)

    # (2) Frequency response (dB)
    w_norm = ref["w"] / np.pi
    r_db = 20.0 * np.log10(np.maximum(ref["resp"], 1e-4))
    t_db = 20.0 * np.log10(np.maximum(target["resp"], 1e-4))
    ax2.axvspan(0, 1 / 3, color="#DCFCE7", alpha=0.35)
    ax2.axvspan(2 / 3, 1.0, color="#FEE2E2", alpha=0.35)
    ax2.axvline(0.5, color="#64748B", ls=":", lw=1.0)
    ax2.plot(w_norm, r_db, color=ref["color"], lw=2.0, ls=ref_ls, label=f"{ref['short']} (SB {ref['sb_db']:.2f} dB)")
    ax2.plot(w_norm, t_db, color=target["color"], lw=2.2, label=f"{target['short']} (SB {target['sb_db']:.2f} dB)")
    ax2.set_xlim(0, 1)
    ax2.set_ylim(-42, 3)
    ax2.set_title("Analysis Low-Pass Frequency Response (dB)")
    ax2.set_xlabel("Normalized Frequency ω / π")
    ax2.set_ylabel("Magnitude (dB)")
    ax2.grid(True, alpha=0.5)
    ax2.legend(loc="lower left", fontsize=8.2, framealpha=0.92)

    # (3) Empirical Signal Compression Reconstruction
    t_sig = signals["t"]
    sig = signals[signal_key]
    psnr_r, rec_r = nonlinear_approx_psnr(sig, ref["steps"], ref["K"], keep_ratio=keep_ratio, levels=levels)
    psnr_t, rec_t = nonlinear_approx_psnr(sig, target["steps"], target["K"], keep_ratio=keep_ratio, levels=levels)

    ax3.plot(t_sig, sig, color="#0F172A", lw=1.8, label="Original Signal", zorder=4)
    ax3.plot(t_sig, rec_r, color=ref["color"], lw=1.4, ls=ref_ls, label=f"{ref['short']} ({psnr_r:.2f} dB)", zorder=5)
    ax3.plot(t_sig, rec_t, color=target["color"], lw=1.4, label=f"{target['short']} ({psnr_t:.2f} dB)", zorder=6)
    ax3.set_title(f"Signal Reconstruction ({signal_key.title()}, Top {int(round(keep_ratio*100))}% Coeffs, {levels} Lvls)")
    ax3.set_xlabel("Time t")
    ax3.set_ylabel("x(t)")
    ax3.grid(True, alpha=0.5)
    ax3.legend(loc="upper right", fontsize=8.0, framealpha=0.92)

    # (4) Pointwise Absolute Error
    err_r = np.abs(sig - rec_r)
    err_t = np.abs(sig - rec_t)
    ax4.plot(t_sig, err_r, color=ref["color"], lw=1.4, ls=ref_ls, alpha=0.88,
             label=f"{ref['short']} (Max {err_r.max():.4f})")
    ax4.plot(t_sig, err_t, color=target["color"], lw=1.5,
             label=f"{target['short']} (Max {err_t.max():.4f})")
    ax4.set_title(f"Pointwise Error |x(t) − x̂(t)| (ΔPSNR = {psnr_t - psnr_r:+.2f} dB)")
    ax4.set_xlabel("Time t")
    ax4.set_ylabel("|Error|")
    ax4.grid(True, alpha=0.5)
    ax4.legend(loc="upper right", fontsize=8.0, framealpha=0.92)

    fig.suptitle(f"Head-to-Head Interactive Lab: {target['label']} vs. {ref['label']}",
                 fontsize=12.2, fontweight="bold", y=0.985, color="#0F172A")
    fig.subplots_adjust(left=0.06, right=0.98, top=0.90, bottom=0.09, hspace=0.36, wspace=0.20)
    return fig, psnr_r, psnr_t


def generate_all_plots(results=None, signals=None, reconstructions=None, out_dir: str = "."):
    """Build and save all 4 static PNG figures into out_dir."""
    if results is None:
        results, signals, reconstructions = evaluate_all_wavelets()
    os.makedirs(out_dir, exist_ok=True)
    save_figure(build_fig1_wavelet_functions(results), os.path.join(out_dir, "fig1_wavelet_functions_en.png"))
    save_figure(build_fig2_frequency_response(results), os.path.join(out_dir, "fig2_frequency_response_en.png"))
    save_figure(build_fig3_properties_dashboard(results), os.path.join(out_dir, "fig3_properties_comparison_en.png"))
    save_figure(build_fig4_compression_and_radar(results, signals, reconstructions),
                os.path.join(out_dir, "fig4_compression_and_radar_en.png"))


if __name__ == "__main__":
    generate_all_plots(out_dir="results")
    print("Generated all 4 English comparison figures into results/ successfully.")
