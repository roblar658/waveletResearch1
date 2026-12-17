"""
run_benchmarks.py
-----------------
Evaluates algebraic, spectral, regularity, coding-gain (1-, 3-, and 5-level),
lossy PSNR, and lossless integer-to-integer entropy benchmarks for the
Le Gall 5/3 and CDF 9/7 reference wavelets alongside all 10 novel wavelets.
Exports results to benchmark_results.csv and benchmark_results.json.
"""

import csv
import json
import numpy as np

from wavelet_algebra import (
    lifting_to_filters,
    verify_perfect_reconstruction,
    poly_to_array,
    count_vanishing_moments,
    sobolev_regularity,
    coding_gain_multilevel,
    ortho_deviation,
    check_symmetry,
    freq_response_curve,
)
from wavelet_definitions import get_wavelet_catalog
from lifting_transforms import (
    multilevel_dwt,
    multilevel_idwt,
    multilevel_int_dwt,
    multilevel_int_idwt,
    shannon_entropy_bits,
    generate_benchmark_signals,
    nonlinear_approx_psnr,
)


def evaluate_all_wavelets():
    """Run full mathematical and empirical evaluation across all 12 wavelets."""
    catalog = get_wavelet_catalog()
    signals = generate_benchmark_signals(n=512)
    raw_entropy = shannon_entropy_bits(signals["int8"])

    results = []
    reconstructions = {}

    for entry in catalog:
        steps = entry["steps"]
        K = entry["K"]
        ht, gt, h, g = lifting_to_filters(steps, K)

        pr_alg = verify_perfect_reconstruction(ht, gt, h, g)
        n_ht = len(poly_to_array(ht)[0])
        n_h = len(poly_to_array(h)[0])
        vm_an = count_vanishing_moments(gt, 1.0)
        vm_syn = count_vanishing_moments(g, 1.0)
        sym = check_symmetry(ht) and check_symmetry(h)
        s_syn = sobolev_regularity(h)
        s_an = sobolev_regularity(ht)
        od = ortho_deviation(ht, h)

        w, resp = freq_response_curve(ht)
        pb_rip = float(np.max(np.abs(resp[w <= np.pi / 3.0] - 1.0)))
        sb_db = float(-20.0 * np.log10(max(float(np.max(resp[w >= 2.0 * np.pi / 3.0])), 1e-12)))
        idx3 = np.where(resp <= 1.0 / np.sqrt(2.0))[0]
        wc = float(w[idx3[0]] / np.pi) if len(idx3) > 0 else 0.5

        cg1 = coding_gain_multilevel(ht, gt, h, g, rho=0.95, levels=1)
        cg3 = coding_gain_multilevel(ht, gt, h, g, rho=0.95, levels=3)
        cg5 = coding_gain_multilevel(ht, gt, h, g, rho=0.95, levels=5)

        # Floating-point empirical PR error
        coeffs = multilevel_dwt(signals["composite"], steps, K, levels=4)
        rec_full = multilevel_idwt(coeffs, steps, K)
        pr_sig = float(np.max(np.abs(signals["composite"] - rec_full)))

        # Non-linear approximation PSNR benchmarks
        psnr15, rec15 = nonlinear_approx_psnr(signals["composite"], steps, K, keep_ratio=0.15, levels=4)
        psnr_smooth, _ = nonlinear_approx_psnr(signals["smooth"], steps, K, keep_ratio=0.10, levels=4)
        psnr_edges, _ = nonlinear_approx_psnr(signals["edges"], steps, K, keep_ratio=0.15, levels=4)
        reconstructions[entry["short"]] = rec15

        # Lossless reversible integer-to-integer 3-level entropy benchmark
        int_bands = multilevel_int_dwt(signals["int8"], steps, levels=3)
        rec_int = multilevel_int_idwt(int_bands, steps)
        int_pr_err = int(np.max(np.abs(signals["int8"] - rec_int)))
        int_entropy = sum(
            (len(b) / float(len(signals["int8"]))) * shannon_entropy_bits(b)
            for b in int_bands
        )

        ops = sum(len(p) for _, p in steps)

        results.append({
            "label": entry["label"],
            "short": entry["short"],
            "is_ref": entry.get("is_ref", False),
            "family": entry["family"],
            "recommended_use": entry["recommended_use"],
            "steps": steps,
            "K": K,
            "dyadic": entry["dyadic"],
            "color": entry["color"],
            "Ht": ht,
            "Gt": gt,
            "H": h,
            "G": g,
            "w": w,
            "resp": resp,
            "n_ht": n_ht,
            "n_h": n_h,
            "vm_an": vm_an,
            "vm_syn": vm_syn,
            "sym": sym,
            "n_steps": len(steps),
            "ops": ops,
            "s_syn": s_syn,
            "s_an": s_an,
            "od": od,
            "pb_rip": pb_rip,
            "sb_db": sb_db,
            "wc": wc,
            "cg1": cg1,
            "cg3": cg3,
            "cg5": cg5,
            "pr_alg": pr_alg,
            "pr_sig": pr_sig,
            "psnr15": psnr15,
            "psnr_smooth": psnr_smooth,
            "psnr_edges": psnr_edges,
            "int_entropy": int_entropy,
            "int_pr_err": int_pr_err,
            "raw_entropy": raw_entropy,
        })

    return results, signals, reconstructions


def print_summary_tables(results: list):
    """Print clean console summary tables."""
    print("=" * 124)
    print("MATHEMATICAL & SIGNAL-PROCESSING BENCHMARK: LE GALL 5/3 & CDF 9/7 vs. 10 NOVEL WAVELETS")
    print("=" * 124)
    hdr = (
        f"{'Wavelet':<16} {'Taps':<6} {'VM':<4} {'Sym':<4} {'Dya':<4} "
        f"{'Sob(s/a)':<10} {'Ortho':<7} {'SB(dB)':<7} {'CG3(dB)':<8} {'CG5(dB)':<8} "
        f"{'Comp15%':<8} {'Smth10%':<8} {'Edge15%':<8} {'IntEnt':<7} {'IntErr'}"
    )
    print(hdr)
    print("-" * len(hdr))
    for r in results:
        taps_str = f"{r['n_ht']}/{r['n_h']}"
        vm_str = f"{r['vm_an']}/{r['vm_syn']}"
        sym_str = "Yes" if r["sym"] else "No"
        dya_str = "Yes" if r["dyadic"] else "No"
        sob_str = f"{r['s_syn']:.2f}/{r['s_an']:.2f}"
        print(
            f"{r['short']:<16} {taps_str:<6} {vm_str:<4} {sym_str:<4} {dya_str:<4} "
            f"{sob_str:<10} {r['od']:<7.4f} {r['sb_db']:<7.2f} {r['cg3']:<8.3f} {r['cg5']:<8.3f} "
            f"{r['psnr15']:<8.2f} {r['psnr_smooth']:<8.2f} {r['psnr_edges']:<8.2f} "
            f"{r['int_entropy']:<7.3f} {r['int_pr_err']}"
        )
    print(f"\nRaw 8-bit signal Shannon entropy: {results[0]['raw_entropy']:.3f} bits/sample")


def export_results(results: list, csv_path: str = "benchmark_results.csv", json_path: str = "benchmark_results.json"):
    """Export all scalar metrics and normalized filter coefficients to CSV and JSON."""
    fieldnames = [
        "short", "label", "is_ref", "family", "n_ht", "n_h", "vm_an", "vm_syn",
        "sym", "dyadic", "n_steps", "ops", "s_syn", "s_an", "od",
        "pb_rip", "sb_db", "wc", "cg1", "cg3", "cg5", "pr_alg", "pr_sig",
        "psnr15", "psnr_smooth", "psnr_edges", "int_entropy", "int_pr_err",
        "recommended_use",
    ]
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in results:
            row = {k: (round(r[k], 6) if isinstance(r[k], float) else r[k]) for k in fieldnames}
            writer.writerow(row)

    json_data = []
    for r in results:
        ht_arr, ht_k0 = poly_to_array(r["Ht"])
        h_arr, h_k0 = poly_to_array(r["H"])
        item = {k: r[k] for k in fieldnames}
        item["h_tilde_norm_sqrt2"] = {"k0": int(ht_k0), "coeffs": [round(float(x), 8) for x in ht_arr / np.sqrt(2.0)]}
        item["h_norm_sqrt2"] = {"k0": int(h_k0), "coeffs": [round(float(x), 8) for x in h_arr / np.sqrt(2.0)]}
        json_data.append(item)

    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(json_data, f, indent=2, ensure_ascii=False)


if __name__ == "__main__":
    res, _, _ = evaluate_all_wavelets()
    print_summary_tables(res)
    export_results(res)
    print("\nExported benchmark_results.csv and benchmark_results.json.")
