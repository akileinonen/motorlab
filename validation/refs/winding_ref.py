"""Independent winding-factor references.

Nothing here imports motorlab.  Two independent sources are provided:

1. Closed-form textbook formulas (pitch x distribution factor).
2. A table of values published in the fractional-slot literature.

Closed forms
------------
Integer-slot winding, q slots per pole per phase, 60-degree phase belts,
electrical harmonic h (Pyrhonen, Jokinen, Hrabovcova, "Design of Rotating
Electrical Machines", 2nd ed., eqs. 2.24 and 2.32):

    k_d(h) = sin(h pi / 6) / (q sin(h pi / (6 q)))
    k_p(h) = sin(h (y / tau_p) pi / 2)          y = coil span, tau_p = pole pitch (slots)

Fractional-slot tooth-coil (concentrated) winding, double layer, working
harmonic (Cros & Viarouge, IEEE Trans. EC 17(2), 2002; Bianchi & Dai Pre,
IEE Proc. EPA 153(3), 2006):

    k_p = sin(pi p / Qs)                       (coil spans one slot pitch)
    k_d = sin(pi/6) / (m sin(pi/(6 m)))        (m phasors spread over a 60 deg belt)

The Qs/t coil EMF phasors of one machine period (t = gcd(Qs, p)) form a
regular star with Qs/t spokes.  If Qs/t is odd, reversing coils doubles the
star to 2Qs/t directions and a phase belt holds m = Qs/(3t) of them; if Qs/t
is even, opposite spokes coincide after reversal and m = Qs/(6t).
"""
from math import gcd, pi, sin


def kd_integer(q: int, h: int = 1) -> float:
    return sin(h * pi / 6) / (q * sin(h * pi / (6 * q)))


def kp(span_slots: int, Qs: int, poles: int, h: int = 1) -> float:
    return sin(h * span_slots * poles / Qs * pi / 2)


def kw_tooth_coil_double_layer(Qs: int, poles: int) -> float:
    """Fundamental winding factor of the optimum double-layer tooth-coil winding."""
    p = poles // 2
    t = gcd(Qs, p)
    spokes = Qs // t
    m = spokes // 3 if spokes % 2 else spokes // 6
    kd = sin(pi / 6) / (m * sin(pi / (6 * m)))
    return abs(sin(pi * p / Qs)) * kd


# ---------------------------------------------------------------------------
# Published fundamental winding factors, double-layer concentrated windings.
# Source: F. Libert, J. Soulard, "Investigation on pole-slot combinations for
# permanent-magnet machines with concentrated windings", ICEM 2004, Table I;
# the same values appear in F. Meier, PhD thesis, KTH 2008, Table 3.1 and in
# J. Cros, P. Viarouge, IEEE Trans. Energy Conv. 17(2), 2002.
# Values are printed to three decimals in the sources.
# ---------------------------------------------------------------------------
LITERATURE_KW_DOUBLE_LAYER = {
    # (slots, poles): kw1
    (3, 2): 0.866, (3, 4): 0.866,
    (6, 4): 0.866, (6, 8): 0.866,
    (9, 6): 0.866, (9, 8): 0.945, (9, 10): 0.945, (9, 12): 0.866,
    (12, 8): 0.866, (12, 10): 0.933, (12, 14): 0.933, (12, 16): 0.866,
    (15, 10): 0.866, (15, 14): 0.951, (15, 16): 0.951, (15, 20): 0.866,
    (18, 12): 0.866, (18, 14): 0.902, (18, 16): 0.945, (18, 20): 0.945,
    (18, 22): 0.902, (18, 24): 0.866,
    (21, 14): 0.866, (21, 16): 0.890, (21, 20): 0.953, (21, 22): 0.953,
    (21, 26): 0.890, (21, 28): 0.866,
    (24, 16): 0.866, (24, 20): 0.933, (24, 22): 0.949, (24, 26): 0.949,
    (24, 28): 0.933, (24, 32): 0.866,
    (27, 18): 0.866, (27, 20): 0.877, (27, 22): 0.915, (27, 24): 0.945,
    (27, 26): 0.954, (27, 28): 0.954, (27, 30): 0.945,
    (36, 24): 0.866, (36, 30): 0.933, (36, 32): 0.945, (36, 34): 0.953,
    (36, 38): 0.953, (36, 40): 0.945, (36, 42): 0.933,
}

# Single-layer (alternate teeth wound) tooth-coil windings.
# Source: D. Ishak, Z.Q. Zhu, D. Howe, "Comparison of PM brushless motors,
# having either all teeth or alternate teeth wound", IEEE Trans. Energy
# Conv. 21(1), 2006 (12s/10p: 0.966 alternate teeth vs 0.933 all teeth);
# A.M. EL-Refaie, IEEE Trans. Ind. Electron. 57(1), 2010.
LITERATURE_KW_SINGLE_LAYER = {
    (6, 4): 0.866, (12, 8): 0.866,
    (12, 10): 0.966, (12, 14): 0.966,
    (24, 20): 0.966, (24, 22): 0.958, (24, 26): 0.958,
    (18, 14): 0.902, (18, 16): 0.945,
}

# Classic integer-slot values (any machines textbook, e.g. Pyrhonen Table 2.x;
# Fitzgerald & Kingsley App. B).  (q, harmonic): distribution factor magnitude
TEXTBOOK_KD = {
    (1, 1): 1.0, (2, 1): 0.9659, (3, 1): 0.9598, (4, 1): 0.9577, (5, 1): 0.9567,
    (2, 5): 0.2588, (2, 7): 0.2588, (3, 5): 0.2176, (3, 7): 0.1774,
    (4, 5): 0.2053, (4, 7): 0.1576, (2, 11): 0.9659, (2, 13): 0.9659,
}

# Air-gap harmonic leakage factor sigma_delta of tooth-coil windings.
# Source: P. Ponomarev, P. Lindh, J. Pyrhonen, "Effect of slot-and-pole
# combination on the leakage inductance and the performance of tooth-coil
# permanent-magnet synchronous machines", IEEE Trans. Ind. Electron. 60(10),
# 2013, Table I (double layer).  q: sigma_delta
LITERATURE_SIGMA_DELTA = {(12, 8): 0.46, (12, 10): 0.97, (12, 14): 2.9, (9, 8): 1.2}


def harmonic_leakage_exact(C, p, n_t=24):
    """sigma_delta by Parseval in real space (no harmonic series, no truncation).

    C: conductor matrix (3, Qs), one turn per coil.  With point-like slot
    currents the air-gap MMF is a staircase, constant over each tooth.  Its
    mean square over space and time equals sum_nu F_nu^2 / 2 over ALL space
    harmonics, so  sigma = <F^2> / (F_p^2 / 2) - 1.
    """
    import numpy as np
    from math import pi as _pi
    C = np.asarray(C, dtype=float)
    Q = C.shape[1]
    ms = 0.0
    for t in np.arange(n_t) * 2 * _pi / n_t:
        i = np.cos(t - np.arange(3) * 2 * _pi / 3)
        F = np.cumsum(C.T @ i)
        F -= F.mean()
        ms += np.mean(F ** 2) / n_t
    S = (C[0] * np.exp(-1j * p * 2 * _pi * np.arange(Q) / Q)).sum()
    Fp = 1.5 * abs(S) / (_pi * p)
    return ms / (Fp ** 2 / 2) - 1.0
