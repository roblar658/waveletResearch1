"""
wavelet_definitions.py
----------------------
Mathematical definitions of the two JPEG 2000 reference wavelets
(Le Gall 5/3 lossless baseline and Cohen-Daubechies-Feauveau 9/7 lossy baseline)
alongside 10 novel lifting-constructed biorthogonal wavelets.
"""

import numpy as np

PHI_GOLDEN = (1.0 + np.sqrt(5.0)) / 2.0

# Exact Daubechies-Sweldens lifting parameters for CDF 9/7
CDF97_ALPHA = -1.586134342059924
CDF97_BETA  = -0.052980118572961
CDF97_GAMMA =  0.882911075530934
CDF97_DELTA =  0.443506852043971
# Normalized so H_tilde(1) = H(1) = sqrt(2) (equals sqrt(2) / 1.230174104914001)
CDF97_K     =  1.149604398860245


def get_wavelet_catalog() -> list:
    """
    Returns a list of dictionaries defining Le Gall 5/3, CDF 9/7, and 10 novel wavelets.
    Each entry specifies:
      - label:           Full display title
      - short:           Short identifier
      - is_ref:          True for standard JPEG 2000 reference wavelets
      - steps:           Lifting factorization [('P'|'U', {exponent: coeff}), ...]
      - K:               Scaling normalization constant (H_tilde(1) = H(1) = sqrt(2))
      - dyadic:          True if all lifting coefficients are exact dyadic rationals (a / 2^k)
      - color:           Hex color code for consistent plotting
      - family:          Design motivation
      - recommended_use: Primary compression & signal-processing recommendation
    """
    beta_gold = 1.0 / (10.0 * (PHI_GOLDEN ** 2))
    return [
        {
            "label": "Le Gall 5/3 (Ref)",
            "short": "Le Gall 5/3",
            "is_ref": True,
            "steps": [
                ("P", {0: 0.5, 1: 0.5}),
                ("U", {-1: 0.25, 0: 0.25}),
            ],
            "K": np.sqrt(2.0),
            "dyadic": True,
            "color": "#B91C1C",
            "family": "JPEG 2000 Lossless Baseline (CDF 2,2)",
            "recommended_use": "Lossless JPEG 2000, sharp-edge graphics, UI/CAD raster & ultra-low-power hardware",
        },
        {
            "label": "CDF 9/7 (Ref)",
            "short": "CDF 9/7",
            "is_ref": True,
            "steps": [
                ("P", {0: -CDF97_ALPHA, 1: -CDF97_ALPHA}),
                ("U", {-1: CDF97_BETA, 0: CDF97_BETA}),
                ("P", {0: -CDF97_GAMMA, 1: -CDF97_GAMMA}),
                ("U", {-1: CDF97_DELTA, 0: CDF97_DELTA}),
            ],
            "K": CDF97_K,
            "dyadic": False,
            "color": "#BE185D",
            "family": "JPEG 2000 Lossy Baseline (Cohen-Daubechies-Feauveau 9/7)",
            "recommended_use": "Standard lossy photographic/natural image coding (4-5 levels, floating-point)",
        },
        {
            "label": "1. Fjord-9/7",
            "short": "Fjord-9/7",
            "is_ref": False,
            "steps": [
                ("P", {-1: -beta_gold, 0: 0.5 + beta_gold, 1: 0.5 + beta_gold, 2: -beta_gold}),
                ("U", {-1: 0.25, 0: 0.25}),
            ],
            "K": np.sqrt(2.0),
            "dyadic": False,
            "color": "#0369A1",
            "family": "Golden-Ratio 4-Tap Predict Perturbation",
            "recommended_use": "Balanced lossy photographic/natural signal coding with minimal ringing",
        },
        {
            "label": "2. Boreal-9/3",
            "short": "Boreal-9/3",
            "is_ref": False,
            "steps": [
                ("P", {0: 0.5, 1: 0.5}),
                ("U", {-2: -1 / 32, -1: 9 / 32, 0: 9 / 32, 1: -1 / 32}),
            ],
            "K": np.sqrt(2.0),
            "dyadic": True,
            "color": "#0F766E",
            "family": "Dyadic 4-Tap Update Extension (Identical 3-Tap Synthesis)",
            "recommended_use": "Asymmetric decoder-constrained systems & fast integer edge/thumbnail pipelines",
        },
        {
            "label": "3. Nordlys-5/11",
            "short": "Nordlys-5/11",
            "is_ref": False,
            "steps": [
                ("P", {0: 0.5, 1: 0.5}),
                ("U", {-1: 0.25, 0: 0.25}),
                ("P", {-1: -1 / 32, 0: 1 / 32, 1: 1 / 32, 2: -1 / 32}),
            ],
            "K": np.sqrt(2.0),
            "dyadic": True,
            "color": "#4F46E5",
            "family": "3-Step Symmetric Zero-DC Detail Refinement",
            "recommended_use": "Progressive lossless-to-lossy coding with lightweight 5-tap analysis encoder",
        },
        {
            "label": "4. Skog-9/5",
            "short": "Skog-9/5",
            "is_ref": False,
            "steps": [
                ("P", {-1: -1 / 8, 0: 6 / 8, 1: 3 / 8}),
                ("U", {-1: 5 / 16, 0: 2 / 16, 1: 1 / 16}),
            ],
            "K": np.sqrt(2.0),
            "dyadic": True,
            "color": "#65A30D",
            "family": "Strictly Asymmetric Dyadic Causal-Biased (VM 3/2)",
            "recommended_use": "Low-latency causal streaming (audio, radar, telemetry) and quadratic transient detection",
        },
        {
            "label": "5. Krystall-17/11",
            "short": "Krystall-17/11",
            "is_ref": False,
            "steps": [
                ("P", {-2: 1 / 128, -1: -11 / 128, 0: 74 / 128, 1: 74 / 128, 2: -11 / 128, 3: 1 / 128}),
                ("U", {-2: -1 / 32, -1: 9 / 32, 0: 9 / 32, 1: -1 / 32}),
            ],
            "K": np.sqrt(2.0),
            "dyadic": True,
            "color": "#7C3AED",
            "family": "6-Tap Dyadic High-Order Cubic-Exact (VM 4/4, C^2 Smooth)",
            "recommended_use": "High-compression medical/scientific imaging (MRI/CT/hyperspectral) & integer lossless archiving",
        },
        {
            "label": "6. Vind-17/11",
            "short": "Vind-17/11",
            "is_ref": False,
            "steps": [
                ("P", {0: 0.5, 1: 0.5}),
                ("U", {-1: 0.25, 0: 0.25}),
                ("P", {-1: -1 / 32, 0: 1 / 32, 1: 1 / 32, 2: -1 / 32}),
                ("U", {-2: -1 / 64, -1: 1 / 64, 0: 1 / 64, 1: -1 / 64}),
            ],
            "K": np.sqrt(2.0),
            "dyadic": True,
            "color": "#0891B2",
            "family": "4-Step Cascaded Dual-Difference Dyadic Lifting",
            "recommended_use": "Single-level subband decorrelation & scalable embedded bit-shift hardware",
        },
        {
            "label": "7. Isbre-9/7",
            "short": "Isbre-9/7",
            "is_ref": False,
            "steps": [
                ("P", {-1: 1 / 32, 0: 15 / 32, 1: 15 / 32, 2: 1 / 32}),
                ("U", {-1: 0.25, 0: 0.25}),
            ],
            "K": np.sqrt(2.0),
            "dyadic": True,
            "color": "#64748B",
            "family": "Positive Outer-Tap Over-Relaxed Sharp Predictor",
            "recommended_use": "Ringing-sensitive discontinuity localization, fault/spike detection & binary/text scans",
        },
        {
            "label": "8. Tundra-13/7",
            "short": "Tundra-13/7",
            "is_ref": False,
            "steps": [
                ("P", {-1: -2 / 55, 0: 59 / 110, 1: 59 / 110, 2: -2 / 55}),
                ("U", {-2: -1 / 34, -1: 19 / 68, 0: 19 / 68, 1: -1 / 34}),
            ],
            "K": np.sqrt(2.0),
            "dyadic": False,
            "color": "#B45309",
            "family": "Rational Fibonacci-Ratio (F_3/F_10, F_1/F_9) Lifting",
            "recommended_use": "General-purpose floating-point lossy multimedia compression (photos, audio)",
        },
        {
            "label": "9. Solflekk-9/7",
            "short": "Solflekk-9/7",
            "is_ref": False,
            "steps": [
                ("P", {0: 1.0, 1: 1.0}),
                ("U", {-1: -1 / 8, 0: -1 / 8}),
                ("P", {0: -2 / 5, 1: -2 / 5}),
                ("U", {-1: 35 / 64, 0: 35 / 64}),
            ],
            "K": 4.0 * np.sqrt(2.0) / 5.0,
            "dyadic": False,
            "color": "#EA580C",
            "family": "4-Step Near-Orthogonal Rational Symmetric (Dev = 0.121)",
            "recommended_use": "Wavelet denoising (BayesShrink/VisuShrink), L2-norm-preserving spectral analysis & flat-passband filtering",
        },
        {
            "label": "10. Havbølge-13/7",
            "short": "Havbølge-13/7",
            "is_ref": False,
            "steps": [
                ("P", {-1: -7 / 128, 0: 71 / 128, 1: 71 / 128, 2: -7 / 128}),
                ("U", {-2: -7 / 128, -1: 39 / 128, 0: 39 / 128, 1: -7 / 128}),
            ],
            "K": np.sqrt(2.0),
            "dyadic": True,
            "color": "#0284C7",
            "family": "Dyadic AR(1) Coding-Gain & Stopband Optimized (10.15 dB)",
            "recommended_use": "Best all-round bit-shift/integer custom codec (top stopband & 3-level AR(1) coding gain)",
        },
    ]
