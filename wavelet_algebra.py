"""
wavelet_algebra.py
------------------
From-scratch Laurent polynomial algebra and exact biorthogonal wavelet analysis.
No SciPy or external wavelet libraries required (NumPy only).

Author: Gemini, AI made by Google
"""

import numpy as np


# ---------------------------------------------------------------------------
# Laurent Polynomial Arithmetic: dict mapping integer exponent k -> float coeff
# ---------------------------------------------------------------------------

def poly_add(a: dict, b: dict) -> dict:
    res = dict(a)
    for k, v in b.items():
        res[k] = res.get(k, 0.0) + v
    return {k: v for k, v in res.items() if abs(v) > 1e-13}


def poly_sub(a: dict, b: dict) -> dict:
    res = dict(a)
    for k, v in b.items():
        res[k] = res.get(k, 0.0) - v
    return {k: v for k, v in res.items() if abs(v) > 1e-13}


def poly_mul(a: dict, b: dict) -> dict:
    res = {}
    for k1, v1 in a.items():
        for k2, v2 in b.items():
            res[k1 + k2] = res.get(k1 + k2, 0.0) + v1 * v2
    return {k: v for k, v in res.items() if abs(v) > 1e-13}


def poly_scale(a: dict, s: float) -> dict:
    return {k: v * s for k, v in a.items() if abs(v * s) > 1e-13}


def poly_upsample(a: dict) -> dict:
    """Evaluate A(z^2)."""
    return {2 * k: v for k, v in a.items()}


def poly_neg_z(a: dict) -> dict:
    """Evaluate A(-z)."""
    return {k: v * ((-1) ** k) for k, v in a.items()}


def poly_to_array(a: dict):
    """Convert Laurent polynomial dict to dense numpy array and minimum exponent kmin."""
    if not a:
        return np.array([0.0]), 0
    kmin, kmax = min(a.keys()), max(a.keys())
    arr = np.zeros(kmax - kmin + 1, dtype=np.float64)
    for k, v in a.items():
        arr[k - kmin] = v
    return arr, kmin


# ---------------------------------------------------------------------------
# Lifting Polyphase Matrix -> Equivalent Biorthogonal Analysis/Synthesis Filters
# ---------------------------------------------------------------------------

def lifting_to_filters(steps: list, K: float = np.sqrt(2.0)):
    """
    Convert a sequence of lifting steps [('P', P_dict), ('U', U_dict), ...]
    and scaling factor K into the four equivalent biorthogonal filters:
      H_tilde (analysis LP), G_tilde (analysis HP),
      H (synthesis LP), G (synthesis HP).
    """
    m00, m01 = {0: 1.0}, {}
    m10, m11 = {}, {0: 1.0}
    for kind, poly in steps:
        if kind == 'P':
            nm10 = poly_sub(m10, poly_mul(poly, m00))
            nm11 = poly_sub(m11, poly_mul(poly, m01))
            m10, m11 = nm10, nm11
        elif kind == 'U':
            nm00 = poly_add(m00, poly_mul(poly, m10))
            nm01 = poly_add(m01, poly_mul(poly, m11))
            m00, m01 = nm00, nm01
        else:
            raise ValueError(f"Unknown lifting step kind: {kind}")

    m00 = poly_scale(m00, K)
    m01 = poly_scale(m01, K)
    m10 = poly_scale(m10, 1.0 / K)
    m11 = poly_scale(m11, 1.0 / K)

    h_tilde = poly_add(poly_upsample(m00), poly_mul({1: 1.0}, poly_upsample(m01)))
    g_tilde = poly_add(poly_upsample(m10), poly_mul({1: 1.0}, poly_upsample(m11)))

    # Synthesis polyphase matrix N(z) = M(z)^{-1} (det M(z) = 1 identically)
    n00, n01 = m11, poly_scale(m01, -1.0)
    n10, n11 = poly_scale(m10, -1.0), m00

    h = poly_add(poly_upsample(n00), poly_mul({-1: 1.0}, poly_upsample(n10)))
    g = poly_add(poly_upsample(n01), poly_mul({-1: 1.0}, poly_upsample(n11)))
    return h_tilde, g_tilde, h, g


def verify_perfect_reconstruction(h_tilde: dict, g_tilde: dict, h: dict, g: dict) -> float:
    """
    Check algebraic perfect reconstruction and alias cancellation:
      H_tilde(z)*H(z) + G_tilde(z)*G(z) == 2
      H_tilde(-z)*H(z) + G_tilde(-z)*G(z) == 0
    Returns total absolute algebraic error.
    """
    pr = poly_add(poly_mul(h_tilde, h), poly_mul(g_tilde, g))
    alias = poly_add(poly_mul(poly_neg_z(h_tilde), h), poly_mul(poly_neg_z(g_tilde), g))
    err_pr = abs(pr.get(0, 0.0) - 2.0) + sum(abs(v) for k, v in pr.items() if k != 0)
    err_alias = sum(abs(v) for v in alias.values())
    return float(err_pr + err_alias)


# ---------------------------------------------------------------------------
# Mathematical & Signal-Processing Property Evaluators
# ---------------------------------------------------------------------------

def count_vanishing_moments(poly: dict, root: float = 1.0) -> int:
    """Count exact multiplicity of root z = root (default z = 1 for HP filters)."""
    arr, _ = poly_to_array(poly)
    coeffs = arr.copy()
    count = 0
    while len(coeffs) > 1:
        val = np.polyval(coeffs[::-1], root)
        if abs(val) < 1e-7:
            q, r = np.polydiv(coeffs[::-1], np.array([1.0, -root]))
            if abs(r[0]) < 1e-6:
                count += 1
                coeffs = q[::-1]
            else:
                break
        else:
            break
    return count


def sobolev_regularity(h_poly: dict) -> float:
    """
    Exact Sobolev regularity s of the scaling function associated with low-pass mask H(z),
    computed via spectral radius of the autocorrelation transition operator T_R.
    """
    m_arr, _ = poly_to_array(h_poly)
    m_arr = m_arr / np.sum(m_arr)
    p = m_arr[::-1]
    k_zeros = 0
    while len(p) > 1 and abs(np.polyval(p, -1.0)) < 1e-7:
        q, r = np.polydiv(p, np.array([0.5, 0.5]))
        if abs(r[0]) < 1e-6:
            k_zeros += 1
            p = q
        else:
            break

    autocorr = np.convolve(p, p[::-1])
    half_len = (len(autocorr) - 1) // 2
    if half_len == 0:
        rho = 2.0 * abs(autocorr[0])
    else:
        idx = np.arange(-half_len, half_len + 1)
        mat = np.zeros((2 * half_len + 1, 2 * half_len + 1), dtype=np.float64)
        for a, i in enumerate(idx):
            for b, j in enumerate(idx):
                pos = 2 * i - j + half_len
                if 0 <= pos < len(autocorr):
                    mat[a, b] = 2.0 * autocorr[pos]
        eigs = np.linalg.eigvals(mat)
        rho = float(np.max(np.abs(eigs)))
    return float(k_zeros - 0.5 * np.log2(rho))


def coding_gain_multilevel(h_tilde: dict, g_tilde: dict, h: dict, g: dict,
                           rho: float = 0.95, levels: int = 3) -> float:
    """
    Exact J-level dyadic biorthogonal subband coding gain G_TC (in dB)
    for a stationary zero-mean AR(1) source with correlation coefficient rho.
    """
    an_branches, syn_branches, dec_factors = [], [], []
    curr_ht, curr_h = {0: 1.0}, {0: 1.0}
    for lvl in range(levels):
        scale_up = 2 ** lvl
        gt_up = {k * scale_up: v for k, v in g_tilde.items()}
        g_up = {k * scale_up: v for k, v in g.items()}
        ht_up = {k * scale_up: v for k, v in h_tilde.items()}
        h_up = {k * scale_up: v for k, v in h.items()}
        an_branches.append(poly_mul(curr_ht, gt_up))
        syn_branches.append(poly_mul(curr_h, g_up))
        dec_factors.append(2 ** (lvl + 1))
        curr_ht = poly_mul(curr_ht, ht_up)
        curr_h = poly_mul(curr_h, h_up)

    an_branches.append(curr_ht)
    syn_branches.append(curr_h)
    dec_factors.append(2 ** levels)

    prod_val = 1.0
    for an_p, syn_p, dec in zip(an_branches, syn_branches, dec_factors):
        alpha = 1.0 / dec
        an_arr, _ = poly_to_array(an_p)
        syn_arr, _ = poly_to_array(syn_p)
        n = len(an_arr)
        idx = np.arange(n)
        cov = rho ** np.abs(idx[:, None] - idx[None, :])
        var_k = float(an_arr @ cov @ an_arr)
        a_k = float(np.sum(syn_arr ** 2))
        prod_val *= (a_k * var_k) ** alpha
    return float(10.0 * np.log10(1.0 / prod_val))


def ortho_deviation(h_tilde: dict, h: dict) -> float:
    """Normalized L2 deviation between analysis and synthesis LP filters: ||h - h_tilde||_2 / ||h||_2."""
    all_k = sorted(set(h_tilde.keys()) | set(h.keys()))
    vh = np.array([h.get(k, 0.0) for k in all_k], dtype=np.float64)
    vht = np.array([h_tilde.get(k, 0.0) for k in all_k], dtype=np.float64)
    return float(np.linalg.norm(vh - vht) / np.linalg.norm(vh))


def check_symmetry(poly: dict) -> bool:
    """Return True if the filter impulse response is symmetric (linear phase)."""
    arr, _ = poly_to_array(poly)
    return bool(np.allclose(arr, arr[::-1], atol=1e-9))


def freq_response_curve(h_poly: dict, n_pts: int = 4096):
    """Evaluate normalized magnitude response |H(e^{j*omega})| / sqrt(2) on [0, pi]."""
    arr, kmin = poly_to_array(h_poly)
    w = np.linspace(0.0, np.pi, n_pts)
    z = np.exp(1j * w)
    ks = np.arange(kmin, kmin + len(arr))
    resp = np.abs(np.sum(arr[:, None] * (z[None, :] ** ks[:, None]), axis=0)) / np.sqrt(2.0)
    return w, resp


def cascade_functions(h_poly: dict, g_poly: dict, iterations: int = 8):
    """
    Generate continuous synthesis scaling function phi(t) and mother wavelet psi(t)
    via the dyadic cascade refinement algorithm.
    """
    h_arr, _ = poly_to_array(h_poly)
    g_arr, _ = poly_to_array(g_poly)
    h_c = h_arr * np.sqrt(2.0)
    g_c = g_arr * np.sqrt(2.0)

    phi = h_c.copy()
    for _ in range(iterations - 1):
        up = np.zeros(2 * len(phi) - 1, dtype=np.float64)
        up[::2] = phi
        phi = np.convolve(up, h_c)

    psi = g_c.copy()
    for _ in range(iterations - 1):
        up = np.zeros(2 * len(psi) - 1, dtype=np.float64)
        up[::2] = psi
        psi = np.convolve(up, h_c)

    step = 1.0 / (2 ** iterations)
    t_phi = np.arange(len(phi), dtype=np.float64) * step
    t_phi -= t_phi[np.argmax(phi)]

    t_psi = np.arange(len(psi), dtype=np.float64) * step
    idx_peak = int(np.argmax(np.abs(psi)))
    if psi[idx_peak] < 0:
        psi = -psi
    t_psi -= t_psi[idx_peak]

    phi = phi / (np.sum(phi) * step)
    psi = psi / np.sqrt(np.sum(psi ** 2) * step)
    return t_phi, phi, t_psi, psi
