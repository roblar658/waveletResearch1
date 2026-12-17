"""
lifting_transforms.py
---------------------
From-scratch 1D floating-point and reversible integer-to-integer lifting DWT/IDWT,
Shannon entropy estimator, and standardized test signal generators.

Author: Gemini, AI made by Google
"""

import numpy as np


def lifting_forward_1d(x: np.ndarray, steps: list, K: float = np.sqrt(2.0)):
    """Single-level circular 1D lifting forward DWT (floating-point)."""
    s = x[0::2].astype(np.float64, copy=True)
    d = x[1::2].astype(np.float64, copy=True)
    for kind, poly in steps:
        if kind == "P":
            acc = np.zeros_like(d)
            for k, v in poly.items():
                acc += v * np.roll(s, -k)
            d -= acc
        elif kind == "U":
            acc = np.zeros_like(s)
            for k, v in poly.items():
                acc += v * np.roll(d, -k)
            s += acc
    return s * K, d / K


def lifting_inverse_1d(s: np.ndarray, d: np.ndarray, steps: list, K: float = np.sqrt(2.0)) -> np.ndarray:
    """Single-level circular 1D lifting inverse DWT (floating-point)."""
    s = s / K
    d = d * K
    for kind, poly in reversed(steps):
        if kind == "U":
            acc = np.zeros_like(s)
            for k, v in poly.items():
                acc += v * np.roll(d, -k)
            s -= acc
        elif kind == "P":
            acc = np.zeros_like(d)
            for k, v in poly.items():
                acc += v * np.roll(s, -k)
            d += acc
    out = np.zeros(len(s) + len(d), dtype=np.float64)
    out[0::2] = s
    out[1::2] = d
    return out


def multilevel_dwt(x: np.ndarray, steps: list, K: float = np.sqrt(2.0), levels: int = 4) -> list:
    """Multi-level 1D floating-point DWT returning [d1, d2, ..., dJ, sJ]."""
    coeffs = []
    cur = x.astype(np.float64, copy=True)
    for _ in range(levels):
        cur, d = lifting_forward_1d(cur, steps, K)
        coeffs.append(d)
    coeffs.append(cur)
    return coeffs


def multilevel_idwt(coeffs: list, steps: list, K: float = np.sqrt(2.0)) -> np.ndarray:
    """Multi-level 1D floating-point inverse DWT."""
    cur = coeffs[-1].copy()
    for d in reversed(coeffs[:-1]):
        cur = lifting_inverse_1d(cur, d, steps, K)
    return cur


def int_lifting_forward_1d(x_int: np.ndarray, steps: list):
    """
    Single-level strictly reversible integer-to-integer lifting DWT
    using nearest-integer rounding (exact 0-error invertibility).
    """
    s = x_int[0::2].astype(np.int64, copy=True)
    d = x_int[1::2].astype(np.int64, copy=True)
    for kind, poly in steps:
        if kind == "P":
            acc = np.zeros_like(d, dtype=np.float64)
            for k, v in poly.items():
                acc += v * np.roll(s, -k)
            d -= np.floor(acc + 0.5).astype(np.int64)
        elif kind == "U":
            acc = np.zeros_like(s, dtype=np.float64)
            for k, v in poly.items():
                acc += v * np.roll(d, -k)
            s += np.floor(acc + 0.5).astype(np.int64)
    return s, d


def int_lifting_inverse_1d(s: np.ndarray, d: np.ndarray, steps: list) -> np.ndarray:
    """Exact inverse of int_lifting_forward_1d."""
    s = s.astype(np.int64, copy=True)
    d = d.astype(np.int64, copy=True)
    for kind, poly in reversed(steps):
        if kind == "U":
            acc = np.zeros_like(s, dtype=np.float64)
            for k, v in poly.items():
                acc += v * np.roll(d, -k)
            s -= np.floor(acc + 0.5).astype(np.int64)
        elif kind == "P":
            acc = np.zeros_like(d, dtype=np.float64)
            for k, v in poly.items():
                acc += v * np.roll(s, -k)
            d += np.floor(acc + 0.5).astype(np.int64)
    out = np.zeros(len(s) + len(d), dtype=np.int64)
    out[0::2] = s
    out[1::2] = d
    return out


def multilevel_int_dwt(x_int: np.ndarray, steps: list, levels: int = 3) -> list:
    """Multi-level reversible integer-to-integer DWT."""
    bands = []
    cur = x_int.astype(np.int64, copy=True)
    for _ in range(levels):
        cur, d = int_lifting_forward_1d(cur, steps)
        bands.append(d)
    bands.append(cur)
    return bands


def multilevel_int_idwt(bands: list, steps: list) -> np.ndarray:
    """Exact inverse of multilevel_int_dwt."""
    cur = bands[-1].copy()
    for d in reversed(bands[:-1]):
        cur = int_lifting_inverse_1d(cur, d, steps)
    return cur


def shannon_entropy_bits(arr: np.ndarray) -> float:
    """First-order empirical Shannon entropy (bits per symbol)."""
    _, counts = np.unique(arr, return_counts=True)
    p = counts / float(np.sum(counts))
    return float(-np.sum(p * np.log2(p)))


def generate_benchmark_signals(n: int = 512) -> dict:
    """
    Build standardized 1D test signals:
      - composite: smooth trend + harmonics + quadratic + step jumps + localized chirp
      - smooth:    purely smooth cubic polynomial + low-frequency sinusoids
      - edges:     piecewise-constant scanline with sharp discontinuities
      - int8:      8-bit integer quantized version of composite signal
    """
    t = np.linspace(0.0, 1.0, n, endpoint=False)
    composite = (
        1.5 * np.sin(2.0 * np.pi * 3.0 * t)
        + 0.7 * np.cos(2.0 * np.pi * 11.0 * t)
        + 2.0 * (t - 0.5) ** 2
        + 1.2 * (t > 0.35).astype(np.float64)
        - 0.9 * (t > 0.72).astype(np.float64)
        + 0.8 * np.exp(-((t - 0.55) / 0.04) ** 2) * np.sin(2.0 * np.pi * 45.0 * t)
    )
    smooth = (
        2.0 * np.sin(2.0 * np.pi * 2.0 * t)
        + 0.9 * np.cos(2.0 * np.pi * 5.0 * t)
        + 3.0 * (t - 0.5) ** 3
        - 1.2 * (t - 0.5) ** 2
    )
    edges = (
        1.5 * ((t >= 0.10) & (t < 0.30)).astype(np.float64)
        + 3.0 * ((t >= 0.30) & (t < 0.42)).astype(np.float64)
        + 0.5 * ((t >= 0.42) & (t < 0.68)).astype(np.float64)
        + 2.4 * ((t >= 0.68) & (t < 0.85)).astype(np.float64)
        + 1.1 * (t >= 0.85).astype(np.float64)
    )
    int8 = np.round((composite - composite.min()) / (composite.max() - composite.min()) * 255.0).astype(np.int64)
    return {"t": t, "composite": composite, "smooth": smooth, "edges": edges, "int8": int8}


def nonlinear_approx_psnr(sig: np.ndarray, steps: list, K: float, keep_ratio: float = 0.15, levels: int = 4):
    """
    Evaluate non-linear wavelet approximation PSNR (dB) keeping the top `keep_ratio`
    largest-magnitude coefficients across all subbands.
    """
    coeffs = multilevel_dwt(sig, steps, K, levels=levels)
    flat = np.concatenate(coeffs)
    k_keep = max(1, int(keep_ratio * len(flat)))
    thresh = np.sort(np.abs(flat))[-k_keep]
    coeffs_th = [np.where(np.abs(c) >= thresh, c, 0.0) for c in coeffs]
    rec = multilevel_idwt(coeffs_th, steps, K)
    mse = float(np.mean((sig - rec) ** 2))
    peak = float(np.max(sig) - np.min(sig))
    psnr = 10.0 * np.log10((peak ** 2) / max(mse, 1e-18))
    return float(psnr), rec
