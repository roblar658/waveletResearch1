"""
gui_viewer.py
-------------
Interactive Tkinter GUI for exploring all visualizations, quantitative metrics,
filter coefficients, compression recommendations, and live head-to-head DWT
compression experiments comparing 10 novel wavelets against Le Gall 5/3 and CDF 9/7.

Dependencies: Python standard library (tkinter), numpy, matplotlib.
"""

import os
import sys
import tkinter as tk
from tkinter import ttk, messagebox, filedialog

import numpy as np
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk

from wavelet_algebra import poly_to_array
from run_benchmarks import evaluate_all_wavelets, export_results
from generate_plots import (
    build_fig1_wavelet_functions,
    build_fig2_frequency_response,
    build_fig3_properties_dashboard,
    build_fig4_compression_and_radar,
    build_head_to_head_figure,
    generate_all_plots,
)


class WaveletBenchmarkGUI(tk.Tk):
    """Main Tkinter desktop application for the Novel Wavelets Benchmark Suite."""

    def __init__(self):
        super().__init__()
        self.title("Novel Biorthogonal Wavelets vs. Le Gall 5/3 & CDF 9/7 — Interactive Visualizer")
        self.geometry("1400x890")
        self.minsize(1120, 720)
        self.configure(bg="#F1F5F9")

        # Cross-platform UI fonts (Tkinter strictly requires integer font sizes)
        if sys.platform == "win32":
            self.ui_font = "Segoe UI"
            self.mono_font = "Consolas"
        else:
            self.ui_font = "DejaVu Sans"
            self.mono_font = "DejaVu Sans Mono"

        # Run full algebraic & empirical evaluation once at startup
        self.results, self.signals, self.reconstructions = evaluate_all_wavelets()
        self.by_short = {r["short"]: r for r in self.results}

        self._configure_ttk_styles()
        self._build_header()
        self._build_notebook()
        self._build_statusbar()

    def _configure_ttk_styles(self):
        style = ttk.Style(self)
        try:
            style.theme_use("clam")
        except tk.TclError:
            pass
        style.configure("TNotebook", background="#E2E8F0", borderwidth=0)
        style.configure("TNotebook.Tab", padding=(14, 7), font=(self.ui_font, 9, "bold"),
                        background="#CBD5E1", foreground="#1E293B")
        style.map("TNotebook.Tab",
                  background=[("selected", "#FFFFFF")],
                  foreground=[("selected", "#0F172A")])
        style.configure("Header.TButton", font=(self.ui_font, 9, "bold"), padding=(10, 5))
        style.configure("Treeview", font=(self.ui_font, 9), rowheight=26)
        style.configure("Treeview.Heading", font=(self.ui_font, 9, "bold"),
                        background="#1E293B", foreground="#FFFFFF")

    def _build_header(self):
        hdr = tk.Frame(self, bg="#0F172A", height=58)
        hdr.pack(fill=tk.X, side=tk.TOP)
        hdr.pack_propagate(False)

        title_lbl = tk.Label(
            hdr,
            text="10 Novel Lifting-Based Biorthogonal Wavelets vs. Le Gall 5/3 & CDF 9/7",
            bg="#0F172A", fg="#F8FAFC",
            font=(self.ui_font, 13, "bold"),
        )
        title_lbl.pack(side=tk.LEFT, padx=16, pady=8)

        sub_lbl = tk.Label(
            hdr,
            text="Interactive Visualizer & Compression Lab",
            bg="#0F172A", fg="#94A3B8",
            font=(self.ui_font, 9),
        )
        sub_lbl.pack(side=tk.LEFT, padx=6, pady=10)

        btn_export = ttk.Button(
            hdr,
            text="Export All PNGs + CSV/JSON...",
            style="Header.TButton",
            command=self._export_all_dialog,
        )
        btn_export.pack(side=tk.RIGHT, padx=16, pady=12)

    def _build_notebook(self):
        self.notebook = ttk.Notebook(self)
        self.notebook.pack(fill=tk.BOTH, expand=True, padx=10, pady=(8, 4))

        # Static/Zoomable Matplotlib Visualization Tabs (Figs 1–4)
        self._add_figure_tab(
            "1. Wavelets φ(t) & ψ(t)",
            build_fig1_wavelet_functions(self.results, figsize=(12.6, 7.6)),
        )
        self._add_figure_tab(
            "2. Frequency Response",
            build_fig2_frequency_response(self.results, figsize=(12.6, 5.4)),
        )
        self._add_figure_tab(
            "3. Properties Dashboard",
            build_fig3_properties_dashboard(self.results, figsize=(12.6, 8.0)),
        )
        self._add_figure_tab(
            "4. Compression & Radar",
            build_fig4_compression_and_radar(self.results, self.signals, self.reconstructions, figsize=(12.6, 5.8)),
        )

        # Interactive Head-to-Head Explorer Tab
        self._build_interactive_lab_tab()

        # Metrics & Recommendations Table Tab
        self._build_metrics_table_tab()

    def _add_figure_tab(self, tab_title: str, fig):
        frame = tk.Frame(self.notebook, bg="white")
        self.notebook.add(frame, text=tab_title)

        canvas = FigureCanvasTkAgg(fig, master=frame)
        canvas.draw()
        toolbar = NavigationToolbar2Tk(canvas, frame, pack_toolbar=False)
        toolbar.update()
        toolbar.pack(side=tk.TOP, fill=tk.X)
        canvas.get_tk_widget().pack(side=tk.TOP, fill=tk.BOTH, expand=True, padx=4, pady=4)

    def _build_interactive_lab_tab(self):
        tab = tk.Frame(self.notebook, bg="#F8FAFC")
        self.notebook.add(tab, text="5. Interactive Compression Lab")

        # Top control bar
        ctrl = tk.Frame(tab, bg="#E2E8F0", pady=8, padx=12)
        ctrl.pack(fill=tk.X, side=tk.TOP)

        tk.Label(ctrl, text="Reference:", bg="#E2E8F0", fg="#0F172A",
                 font=(self.ui_font, 9, "bold")).pack(side=tk.LEFT, padx=(0, 5))
        ref_names = [r["short"] for r in self.results if r.get("is_ref")]
        self.var_ref = tk.StringVar(value="CDF 9/7")
        cb_ref = ttk.Combobox(ctrl, textvariable=self.var_ref, values=ref_names,
                              state="readonly", width=13)
        cb_ref.pack(side=tk.LEFT, padx=(0, 12))
        cb_ref.bind("<<ComboboxSelected>>", lambda _e: self._refresh_lab_plot())

        tk.Label(ctrl, text="Compare Wavelet:", bg="#E2E8F0", fg="#0F172A",
                 font=(self.ui_font, 9, "bold")).pack(side=tk.LEFT, padx=(0, 5))
        all_names = [r["short"] for r in self.results]
        self.var_wavelet = tk.StringVar(value="Havbølge-13/7")
        cb_wav = ttk.Combobox(ctrl, textvariable=self.var_wavelet, values=all_names,
                              state="readonly", width=16)
        cb_wav.pack(side=tk.LEFT, padx=(0, 12))
        cb_wav.bind("<<ComboboxSelected>>", lambda _e: self._refresh_lab_plot())

        tk.Label(ctrl, text="Signal:", bg="#E2E8F0", fg="#0F172A",
                 font=(self.ui_font, 9, "bold")).pack(side=tk.LEFT, padx=(0, 5))
        self.var_signal = tk.StringVar(value="composite")
        cb_sig = ttk.Combobox(ctrl, textvariable=self.var_signal,
                              values=["composite", "smooth", "edges"],
                              state="readonly", width=11)
        cb_sig.pack(side=tk.LEFT, padx=(0, 12))
        cb_sig.bind("<<ComboboxSelected>>", lambda _e: self._refresh_lab_plot())

        tk.Label(ctrl, text="Keep Coeffs (%):", bg="#E2E8F0", fg="#0F172A",
                 font=(self.ui_font, 9, "bold")).pack(side=tk.LEFT, padx=(0, 4))
        self.var_keep = tk.IntVar(value=15)
        self.lbl_keep_val = tk.Label(ctrl, text="15%", bg="#E2E8F0", fg="#0369A1",
                                     font=(self.ui_font, 9, "bold"), width=4)
        self.scale_keep = ttk.Scale(ctrl, from_=5, to=50, orient=tk.HORIZONTAL, length=120)
        self.scale_keep.set(15)
        self.scale_keep.configure(command=self._on_keep_slide)
        self.scale_keep.pack(side=tk.LEFT, padx=(0, 4))
        self.lbl_keep_val.pack(side=tk.LEFT, padx=(0, 12))

        tk.Label(ctrl, text="Levels:", bg="#E2E8F0", fg="#0F172A",
                 font=(self.ui_font, 9, "bold")).pack(side=tk.LEFT, padx=(0, 4))
        self.var_levels = tk.IntVar(value=4)
        spin_lvl = ttk.Spinbox(ctrl, from_=1, to=5, textvariable=self.var_levels,
                               width=3, state="readonly", command=self._refresh_lab_plot)
        spin_lvl.pack(side=tk.LEFT, padx=(0, 10))

        ttk.Button(ctrl, text="Update", command=self._refresh_lab_plot).pack(side=tk.LEFT)

        # Info ribbon displaying live delta metrics & recommendation
        self.lab_info_var = tk.StringVar(value="")
        info_bar = tk.Label(
            tab, textvariable=self.lab_info_var,
            bg="#EFF6FF", fg="#1E3A8A", anchor=tk.W, justify=tk.LEFT,
            font=(self.ui_font, 9), padx=12, pady=6, relief=tk.GROOVE, bd=1,
        )
        info_bar.pack(fill=tk.X, side=tk.TOP, padx=8, pady=(6, 2))

        # Dynamic plot container
        self.lab_plot_container = tk.Frame(tab, bg="white")
        self.lab_plot_container.pack(fill=tk.BOTH, expand=True, padx=8, pady=4)
        self.lab_canvas = None
        self.lab_toolbar = None
        self._refresh_lab_plot()

    def _on_keep_slide(self, val_str):
        if not hasattr(self, "lab_plot_container"):
            return
        val = int(round(float(val_str)))
        if val != self.var_keep.get():
            self.var_keep.set(val)
            self.lbl_keep_val.config(text=f"{val}%")
            self._refresh_lab_plot()

    def _refresh_lab_plot(self):
        ref = self.by_short[self.var_ref.get()]
        target = self.by_short[self.var_wavelet.get()]
        sig_key = self.var_signal.get()
        keep_ratio = self.var_keep.get() / 100.0
        levels = self.var_levels.get()

        fig, psnr_r, psnr_t = build_head_to_head_figure(
            ref, target, self.signals,
            signal_key=sig_key, keep_ratio=keep_ratio, levels=levels,
            figsize=(12.4, 6.2),
        )

        for widget in self.lab_plot_container.winfo_children():
            widget.destroy()

        self.lab_canvas = FigureCanvasTkAgg(fig, master=self.lab_plot_container)
        self.lab_canvas.draw()
        self.lab_toolbar = NavigationToolbar2Tk(self.lab_canvas, self.lab_plot_container, pack_toolbar=False)
        self.lab_toolbar.update()
        self.lab_toolbar.pack(side=tk.TOP, fill=tk.X)
        self.lab_canvas.get_tk_widget().pack(side=tk.TOP, fill=tk.BOTH, expand=True)

        delta_psnr = psnr_t - psnr_r
        delta_ent = target["int_entropy"] - ref["int_entropy"]
        self.lab_info_var.set(
            f"{target['label']} vs. {ref['short']}  |  Taps: {target['n_ht']}/{target['n_h']}  |  "
            f"VM: ({target['vm_an']},{target['vm_syn']})  |  "
            f"Dyadic: {'Yes' if target['dyadic'] else 'No'}  |  "
            f"Live PSNR: {psnr_t:.2f} dB ({delta_psnr:+.2f} dB vs. {ref['short']})  |  "
            f"Lossless 3L Int Entropy: {target['int_entropy']:.3f} bps ({delta_ent:+.3f} bps, PR Err={target['int_pr_err']})\n"
            f"Recommended Use: {target['recommended_use']}"
        )

    def _build_metrics_table_tab(self):
        tab = tk.Frame(self.notebook, bg="#F8FAFC")
        self.notebook.add(tab, text="6. Metrics & Recommendations")

        columns = (
            "Wavelet", "Taps", "VM", "Sym", "Dyadic", "Sob(s/a)",
            "OrthoDev", "SB(dB)", "CG3(dB)", "CG5(dB)", "Comp15%", "Smth10%", "Edge15%", "IntEnt(bps)"
        )
        col_widths = {
            "Wavelet": 130, "Taps": 58, "VM": 46, "Sym": 46, "Dyadic": 56,
            "Sob(s/a)": 82, "OrthoDev": 72, "SB(dB)": 64, "CG3(dB)": 68, "CG5(dB)": 68,
            "Comp15%": 70, "Smth10%": 70, "Edge15%": 70, "IntEnt(bps)": 84,
        }

        tree_frame = tk.Frame(tab, bg="#F8FAFC")
        tree_frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=(10, 4))

        self.tree = ttk.Treeview(tree_frame, columns=columns, show="headings", selectmode="browse")
        for col in columns:
            self.tree.heading(col, text=col)
            self.tree.column(col, width=col_widths[col], anchor=tk.W if col == "Wavelet" else tk.CENTER)

        vsb = ttk.Scrollbar(tree_frame, orient="vertical", command=self.tree.yview)
        self.tree.configure(yscrollcommand=vsb.set)
        self.tree.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        vsb.pack(side=tk.RIGHT, fill=tk.Y)

        for idx, r in enumerate(self.results):
            if r["short"] == "Le Gall 5/3":
                tag = "ref_lg"
            elif r["short"] == "CDF 9/7":
                tag = "ref_cdf"
            else:
                tag = "even" if idx % 2 == 0 else "odd"
            self.tree.insert(
                "", tk.END, iid=r["short"], tags=(tag,),
                values=(
                    r["short"],
                    f"{r['n_ht']}/{r['n_h']}",
                    f"{r['vm_an']}/{r['vm_syn']}",
                    "Yes" if r["sym"] else "No",
                    "Yes" if r["dyadic"] else "No",
                    f"{r['s_syn']:.2f}/{r['s_an']:.2f}",
                    f"{r['od']:.4f}",
                    f"{r['sb_db']:.2f}",
                    f"{r['cg3']:.3f}",
                    f"{r['cg5']:.3f}",
                    f"{r['psnr15']:.2f}",
                    f"{r['psnr_smooth']:.2f}",
                    f"{r['psnr_edges']:.2f}",
                    f"{r['int_entropy']:.3f}",
                ),
            )
        self.tree.tag_configure("ref_lg", background="#FEE2E2", font=(self.ui_font, 9, "bold"))
        self.tree.tag_configure("ref_cdf", background="#FCE7F3", font=(self.ui_font, 9, "bold"))
        self.tree.tag_configure("even", background="#F8FAFC")
        self.tree.tag_configure("odd", background="#FFFFFF")
        self.tree.bind("<<TreeviewSelect>>", self._on_table_select)

        # Detail panel below table
        detail_box = tk.LabelFrame(tab, text="Selected Wavelet Details, Filter Coefficients & Recommendations",
                                   bg="#F8FAFC", fg="#0F172A", font=(self.ui_font, 9, "bold"),
                                   padx=10, pady=8)
        detail_box.pack(fill=tk.X, side=tk.BOTTOM, padx=10, pady=(4, 10))

        self.detail_text = tk.Text(detail_box, height=8, wrap=tk.WORD, bg="#FFFFFF", fg="#0F172A",
                                   font=(self.mono_font, 9), relief=tk.FLAT, padx=8, pady=6)
        self.detail_text.pack(fill=tk.X)
        self.tree.selection_set(self.results[1]["short"])
        self._show_wavelet_details(self.results[1])

    def _on_table_select(self, _event):
        sel = self.tree.selection()
        if sel:
            self._show_wavelet_details(self.by_short[sel[0]])

    def _show_wavelet_details(self, r: dict):
        ht_arr, ht_k0 = poly_to_array(r["Ht"])
        h_arr, h_k0 = poly_to_array(r["H"])
        ht_str = ", ".join(f"{x / np.sqrt(2.0):.5f}" for x in ht_arr)
        h_str = ", ".join(f"{x / np.sqrt(2.0):.5f}" for x in h_arr)

        lines = [
            f"Wavelet:             {r['label']}  ({r['family']})",
            f"Recommended Use:     {r['recommended_use']}",
            f"Algebraic PR Error:  {r['pr_alg']:.2e}  |  4-Level Float PR: {r['pr_sig']:.2e}  |  3-Level Int PR Error: {r['int_pr_err']}",
            f"Lifting Complexity:  {r['n_steps']} steps, {r['ops']} tap ops, Dyadic bit-shift friendly: {'Yes' if r['dyadic'] else 'No'}  |  CG3: {r['cg3']:.3f} dB, CG5: {r['cg5']:.3f} dB",
            f"h_tilde / sqrt(2) [k0={ht_k0}]: [{ht_str}]",
            f"h       / sqrt(2) [k0={h_k0}]: [{h_str}]",
        ]
        self.detail_text.configure(state=tk.NORMAL)
        self.detail_text.delete("1.0", tk.END)
        self.detail_text.insert("1.0", "\n".join(lines))
        self.detail_text.configure(state=tk.DISABLED)

    def _build_statusbar(self):
        self.status_var = tk.StringVar(
            value=f"Ready — Loaded 12 wavelets (Le Gall 5/3 & CDF 9/7 references + 10 novel) | Raw 8-bit entropy: {self.results[0]['raw_entropy']:.3f} bps"
        )
        bar = tk.Label(self, textvariable=self.status_var, bg="#E2E8F0", fg="#334155",
                       anchor=tk.W, font=(self.ui_font, 8), padx=12, pady=4)
        bar.pack(fill=tk.X, side=tk.BOTTOM)

    def _export_all_dialog(self):
        out_dir = filedialog.askdirectory(title="Select Folder to Export Figures & Benchmark Data",
                                          initialdir=os.getcwd())
        if not out_dir:
            return
        try:
            generate_all_plots(self.results, self.signals, self.reconstructions, out_dir=out_dir)
            export_results(
                self.results,
                csv_path=os.path.join(out_dir, "benchmark_results.csv"),
                json_path=os.path.join(out_dir, "benchmark_results.json"),
            )
            self.status_var.set(f"Exported 4 PNG figures, CSV, and JSON to: {out_dir}")
            messagebox.showinfo(
                "Export Complete",
                f"Saved all 4 high-resolution PNG figures, benchmark_results.csv, "
                f"and benchmark_results.json to:\n\n{out_dir}",
            )
        except Exception as exc:
            messagebox.showerror("Export Failed", str(exc))


def launch_gui():
    app = WaveletBenchmarkGUI()
    app.mainloop()


if __name__ == "__main__":
    launch_gui()
