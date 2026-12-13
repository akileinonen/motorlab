"""Run the polar finite-volume reference for a Case and return comparable numbers."""
from math import pi
import numpy as np

GO_SIGN = +1      # + conductor = current along +z (out of the page)


def _step(n_period, n_pos):
    """Largest step (in cells) that divides the period and gives >= n_pos samples."""
    for step in range(max(1, n_period // n_pos), 0, -1):
        if n_period % step == 0:
            return step
    return 1


def fundamental(y, harmonic=1):
    """Complex amplitude c of harmonic h in samples of one period: y ~ Re(c e^{-j h x})."""
    n = len(y)
    x = 2 * pi * np.arange(n) / n
    return 2 * np.mean(y * np.exp(1j * harmonic * x))


def reference_flux_linkage(case, ref, C, n_pos=None):
    """Phase flux linkages over one electrical period from the field solution.

    C is the conductor matrix (3, Qs) for one turn per coil.  motorlab's
    convention (machine.py: "right-handed linkage, psi = L (A_go - A_return)"):
    a + entry carries current along +z, so psi = +L N sum_s C[ph, s] A_s and the
    slot current for phase currents i is +N C^T i.  GO_SIGN holds that choice;
    self-inductance comes out positive either way, flux and torque signs do not.
    Returns (alpha, psi[3, n]).
    """
    n_el = 2 * ref.n_pp                       # cells per electrical period
    step = 1 if n_pos is None else _step(n_el, n_pos)
    shifts = np.arange(0, n_el, step)
    psi = np.zeros((3, len(shifts)))
    for i, k in enumerate(shifts):
        As = np.tile(ref.slot_potential(ref.solve(int(k))), ref.t)
        psi[:, i] = GO_SIGN * case.L * case.turns * (C @ As)
    return shifts * ref.dth, psi


def reference_cogging(case, ref, n_pos=30):
    """Cogging torque [N m] over one cogging period."""
    from math import lcm
    n_cog = ref.nth * ref.t // lcm(case.Qs, case.poles)
    step = _step(n_cog, n_pos)
    shifts = np.arange(0, n_cog, step)
    T = np.array([case.L * ref.torque_per_length(ref.solve(int(k))) for k in shifts])
    return shifts * ref.dth, T


def reference_inductance(case, ref, C):
    """(L_self, M) [H] of phases A / A-B without end windings, magnets unmagnetised."""
    I = 1.0
    cur = GO_SIGN * C[0, :ref.nq] * case.turns * I        # +z slot currents for i_a = 1 A
    As = np.tile(ref.slot_potential(ref.solve(0, slot_current=cur, magnets=False)), ref.t)
    psi = GO_SIGN * case.L * case.turns * (C @ As)
    return psi[0] / I, psi[1] / I


def reference_torque(case, ref, C, i_abc_of_alpha, n_pos=24):
    """Torque [N m] vs rotor position with phase currents i_abc_of_alpha(alpha) -> (3,)."""
    n_el = 2 * ref.n_pp
    step = _step(n_el, n_pos)
    shifts = np.arange(0, n_el, step)
    T = []
    for k in shifts:
        i = i_abc_of_alpha(k * ref.dth)
        cur = GO_SIGN * (C[:, :ref.nq].T @ i) * case.turns
        T.append(case.L * ref.torque_per_length(ref.solve(int(k), slot_current=cur)))
    return shifts * ref.dth, np.array(T)


def notch_slot_permeance(case):
    """1-D slot-leakage permeance coefficient of the sector notch, uniform current density.

    Field crosses the notch along arcs of length w(r) = (b_o/R_s) r; the current
    enclosed between radius r and the slot bottom is the area fraction f(r):
        lambda = integral f(r)^2 / w(r) dr      (L_slot = mu0 L lambda n^2 per slot)
    """
    from scipy.integrate import quad
    s = 1 if case.rotor == "inner" else -1
    Rs, Rb = case.R_s, case.R_s + s * case.slot_depth
    beta = case.b_o / Rs
    f = lambda r: (Rb ** 2 - r ** 2) / (Rb ** 2 - Rs ** 2)
    val, _ = quad(lambda r: f(r) ** 2 / (beta * r), min(Rs, Rb), max(Rs, Rb))
    return val


def notch_slot_inductance(case, C):
    """(self, mutual A-B) slot-leakage inductance [H] of the notch geometry."""
    mu0 = 4e-7 * pi
    k = mu0 * case.L * notch_slot_permeance(case) * case.turns ** 2
    return k * float(np.sum(C[0] * C[0])), k * float(np.sum(C[0] * C[1]))


def trapezoid_slot_permeance(w_bottom, w_top, depth):
    """1-D leakage permeance of a trapezoidal slot uniformly filled with current.

    y from the slot bottom; current below y is the area fraction f(y);
    lambda = integral_0^d f(y)^2 / w(y) dy   ( = d/(3w) for a rectangle ).
    """
    from scipy.integrate import quad
    w = lambda y: w_bottom + (w_top - w_bottom) * y / depth
    area = lambda y: w_bottom * y + (w_top - w_bottom) * y * y / (2 * depth)
    val, _ = quad(lambda y: (area(y) / area(depth)) ** 2 / w(y), 0.0, depth)
    return val
