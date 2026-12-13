"""Independent references for the open-circuit air-gap field of a slotless
surface-PM machine.  Nothing here imports motorlab.

Three independent routes to the same answer:

A. ``vector_potential_harmonics``  - per-harmonic solution in the magnetic
   VECTOR potential (motorlab uses the scalar potential), four unknowns per
   harmonic solved as a 4x4 linear system.
B. ``zhu1993_radial_internal``     - the printed closed form of Zhu, Howe,
   Bolte, Ackermann, IEEE Trans. Magn. 29(1), 1993, eq. (28) region I, for
   an internal rotor with radial magnetisation.
C. ``finite_volume_polar``         - brute-force numerical solution of the
   PDE on a polar grid with equivalent magnetisation currents; no Fourier
   series anywhere, so it also checks the magnetisation harmonics.

Derivation for route A
----------------------
B = curl(A z^):  B_r = (1/r) dA/dtheta,  B_theta = -dA/dr.
Magnet:  B = mu0 mu_r H + mu0 M, curl H = 0  =>  -laplace(A) = mu0 (curl M)_z.
With M = M_r(theta) r^ + M_t(theta) theta^ (no r dependence),
M_r = sum M_rn cos(k theta), M_t = sum M_tn sin(k theta):

    (curl M)_z = (1/r) d(r M_t)/dr - (1/r) dM_r/dtheta
               = (1/r) sum (M_tn + k M_rn) sin(k theta)

Note the source combination (M_tn + k M_rn) differs from the scalar-potential
one (M_rn + k M_tn), so the two formulations only agree if both are right.

A = sum a(r) sin(k theta):
    air   : a = c1 r^k + c2 r^-k
    magnet: a = c3 r^k + c4 r^-k + a_p,   a_p = mu0 Mv r / (k^2 - 1)   (k != 1)
                                          a_p = -mu0 Mv r ln(r) / 2     (k == 1)
    with Mv = M_tn + k M_rn.
Conditions (H_theta = -(1/mu0 mu_r) dA/dr - M_t/mu_r in the magnet):
    stator iron  r = R_s : a_I'  = 0
    rotor iron   r = R_r : a_II' + mu0 M_tn = 0
    interface    r = R_m : a_I = a_II,   mu_r a_I' = a_II' + mu0 M_tn
"""
from math import pi
import numpy as np

MU0 = 4e-7 * pi


# --- magnetisation harmonics by numerical quadrature (no closed forms) -----
def magnetisation_harmonics_quad(Br, p, alpha_p, n, kind, npts=200001):
    """(M_rn, M_tn) for electrical harmonics n by direct numerical integration."""
    M = Br / MU0
    half = alpha_p * pi / (2 * p)
    th = np.linspace(-pi / (2 * p), pi / (2 * p), npts)     # one north pole pitch
    inside = np.abs(th) <= half
    if kind == "radial":
        Mr, Mt = np.where(inside, M, 0.0), np.zeros_like(th)
    elif kind == "parallel":
        Mr, Mt = np.where(inside, M * np.cos(th), 0.0), np.where(inside, -M * np.sin(th), 0.0)
    else:
        raise ValueError(kind)
    out_r, out_t = [], []
    for nn in np.atleast_1d(n):
        k = nn * p
        # half-wave symmetry: coefficient = (2 p / pi) * integral over one pole
        out_r.append(2 * p / pi * np.trapezoid(Mr * np.cos(k * th), th))
        out_t.append(2 * p / pi * np.trapezoid(Mt * np.sin(k * th), th))
    return np.array(out_r), np.array(out_t)


# --- route A ---------------------------------------------------------------
def vector_potential_harmonics(R_s, R_m, R_r, p, Br, mu_r, alpha_p, kind, n, r_eval):
    """B_r and B_theta harmonic amplitudes at r_eval (air gap) for harmonics n.

    B_r = sum Br_n cos(k theta),  B_theta = sum Bt_n sin(k theta).
    Radii are normalised by R_m internally to keep the 4x4 systems well scaled.
    """
    Mrn, Mtn = magnetisation_harmonics_quad(Br, p, alpha_p, n, kind)
    s = R_m
    Rs, Rm, Rr, re = R_s / s, 1.0, R_r / s, r_eval / s
    Brn, Btn = [], []
    for nn, Mr, Mt in zip(np.atleast_1d(n), Mrn, Mtn):
        k = float(nn * p)
        Mv = Mt + k * Mr
        if k != 1:
            ap = lambda r: MU0 * Mv * r / (k * k - 1)
            dap = lambda r: MU0 * Mv / (k * k - 1)
        else:
            ap = lambda r: -MU0 * Mv * r * np.log(r) / 2
            dap = lambda r: -MU0 * Mv * (np.log(r) + 1) / 2
        # unknowns c1..c4 scaled so that powers are O(1): r^k/Rs^k etc.
        f = lambda r, R: (r / R) ** k
        g = lambda r, R: (R / r) ** k
        # air: a = c1 f(r,Rs) + c2 g(r,Rm); magnet: a = c3 f(r,Rm) + c4 g(r,Rr) + ap
        A = np.zeros((4, 4)); b = np.zeros(4)
        A[0, 0], A[0, 1] = k / Rs * f(Rs, Rs), -k / Rs * g(Rs, Rm)                 # a_I'(Rs) = 0
        A[1, 2], A[1, 3] = k / Rr * f(Rr, Rm), -k / Rr * g(Rr, Rr)                 # a_II'(Rr) = -mu0 Mt - ap'
        b[1] = -MU0 * Mt - dap(Rr)
        A[2, 0], A[2, 1], A[2, 2], A[2, 3] = f(Rm, Rs), g(Rm, Rm), -f(Rm, Rm), -g(Rm, Rr)
        b[2] = ap(Rm)
        A[3, 0], A[3, 1] = mu_r * k / Rm * f(Rm, Rs), -mu_r * k / Rm * g(Rm, Rm)
        A[3, 2], A[3, 3] = -k / Rm * f(Rm, Rm), k / Rm * g(Rm, Rr)
        b[3] = dap(Rm) + MU0 * Mt
        c = np.linalg.solve(A, b)
        a = c[0] * f(re, Rs) + c[1] * g(re, Rm)
        da = k / re * (c[0] * f(re, Rs) - c[1] * g(re, Rm))
        Brn.append(k * a / re)
        Btn.append(-da)
    return np.array(Brn), np.array(Btn)


# --- route B ---------------------------------------------------------------
def zhu1993_radial_internal(R_s, R_m, R_r, p, Br, mu_r, alpha_p, n, r):
    """Radial-field harmonics, internal rotor, radial magnetisation, np != 1.

    Zhu et al. 1993 Part I:
      B_rI(r) = sum  (mu0 M_n / mu_r) * np / ((np)^2 - 1)
                * [ (np-1) + 2 (Rr/Rm)^(np+1) - (np+1) (Rr/Rm)^(2np) ]
                / [ (mu_r+1)/mu_r (1 - (Rr/Rs)^(2np)) - (mu_r-1)/mu_r ((Rm/Rs)^(2np) - (Rr/Rm)^(2np)) ]
                * [ (r/Rs)^(np-1) (Rm/Rs)^(np+1) + (Rm/r)^(np+1) ] cos(np theta)
      M_n = 2 (Br/mu0) alpha_p sin(n pi alpha_p / 2) / (n pi alpha_p / 2)
    """
    out = []
    for nn in np.atleast_1d(n):
        k = nn * p
        x = nn * pi * alpha_p / 2
        Mn = 2 * (Br / MU0) * alpha_p * np.sin(x) / x
        num = (k - 1) + 2 * (R_r / R_m) ** (k + 1) - (k + 1) * (R_r / R_m) ** (2 * k)
        den = ((mu_r + 1) / mu_r * (1 - (R_r / R_s) ** (2 * k))
               - (mu_r - 1) / mu_r * ((R_m / R_s) ** (2 * k) - (R_r / R_m) ** (2 * k)))
        rad = (r / R_s) ** (k - 1) * (R_m / R_s) ** (k + 1) + (R_m / r) ** (k + 1)
        out.append(MU0 * Mn / mu_r * k / (k * k - 1) * num / den * rad)
    return np.array(out)


# --- route C ---------------------------------------------------------------
def finite_volume_polar(R_s, R_m, R_r, p, Br, mu_r, alpha_p, kind="radial",
                        nr_mag=80, nr_gap=40, nth=360):
    """Numerical A_z on a polar grid over one pole pair (periodic in theta).

    Cell-centred unknowns would smear the interfaces, so nodes are placed ON
    r = R_r, R_m, R_s and on the magnet side edges, and the equation is
    integrated over the dual cell of each node (finite volume):

        sum over faces of  nu * (dA/dn) * face length  = - I_enclosed

    nu = 1/(mu0 mu_r) inside the magnet, 1/mu0 in air (arithmetic face average
    of the two adjacent primal cells, exact for faces lying in an interface).
    Sources are the bound currents of M: surface currents K = M x n on every
    magnet face (for parallel magnetisation the volume curl is zero inside a
    block; for radial magnetisation the volume current M_r-independent of r
    gives curl M = 0 inside as well), i.e.
        side edges (theta = +-half):  K_z = -+M_r(theta_edge)   [A/m along r]
        arcs r = R_m and r = R_r:     K_z = +-M_theta(theta)    [A/m along the arc]
    Iron boundaries: H_theta = 0, the natural (zero-flux) boundary of the
    finite-volume form once the arc surface currents at R_r are included.
    Returns (theta, B_r at stator surface R_s) with theta = 0 on a north pole axis.
    """
    import scipy.sparse as sp
    import scipy.sparse.linalg as spl
    inner = R_r < R_m
    lo, hi = (R_r, R_s) if inner else (R_s, R_r)
    if inner:
        r = np.concatenate([np.linspace(R_r, R_m, nr_mag + 1), np.linspace(R_m, R_s, nr_gap + 1)[1:]])
        cell_mag = np.arange(len(r) - 1) < nr_mag
    else:
        r = np.concatenate([np.linspace(R_s, R_m, nr_gap + 1), np.linspace(R_m, R_r, nr_mag + 1)[1:]])
        cell_mag = np.arange(len(r) - 1) >= nr_gap
    nr = len(r)
    period = 2 * pi / p
    # choose nth so the magnet edges fall on nodes
    half = alpha_p * pi / (2 * p)
    dth = period / nth
    je = half / dth
    if abs(je - round(je)) > 1e-9:
        raise ValueError("choose nth so that alpha_p*nth/4 is an integer")
    je = int(round(je))
    th = (np.arange(nth) - nth // 2) * dth          # theta = 0 at index nth//2
    M = Br / MU0

    def pole_of(thc):
        """(sign, local angle) of the magnet covering angle thc, or (0, 0)."""
        t = (thc + pi / (2 * p)) % (pi / p) - pi / (2 * p)
        idx = np.round((thc - t) / (pi / p)).astype(int)
        sgn = np.where(idx % 2 == 0, 1.0, -1.0)
        return np.where(np.abs(t) < half - 1e-12, sgn, 0.0), t

    thc = th + dth / 2                               # primal cell centres in theta (cell j between node j and j+1)
    sgn_c, tloc_c = pole_of(thc)
    in_mag = np.outer(cell_mag, sgn_c != 0)          # (nr-1, nth) primal cells
    nu = np.where(in_mag, 1 / (MU0 * mu_r), 1 / MU0)
    # magnetisation in primal cells (at cell centre)
    if kind == "radial":
        Mr_c = np.outer(cell_mag, sgn_c) * M
        Mt_c = np.zeros_like(Mr_c)
    else:
        Mr_c = np.outer(cell_mag, sgn_c * np.cos(tloc_c)) * M
        Mt_c = np.outer(cell_mag, -sgn_c * np.sin(tloc_c)) * M

    idx = lambda i, j: i * nth + (j % nth)
    rows, cols, vals = [], [], []
    rhs = np.zeros(nr * nth)
    rc = 0.5 * (r[:-1] + r[1:])                      # primal cell centre radii
    dr = np.diff(r)
    for i in range(nr):
        for j in range(nth):
            me = idx(i, j)
            diag = 0.0
            # --- theta-direction faces (between node j and j+-1), radial extent of dual cell
            for dj, jc in ((+1, j), (-1, j - 1)):
                coef = 0.0
                if i > 0:        # lower half: primal cell (i-1, jc)
                    coef += nu[i - 1, jc % nth] * (dr[i - 1] / 2) / (r[i] * dth)
                if i < nr - 1:   # upper half: primal cell (i, jc)
                    coef += nu[i, jc % nth] * (dr[i] / 2) / (r[i] * dth)
                rows.append(me); cols.append(idx(i, j + dj)); vals.append(-coef); diag += coef
            # --- r-direction faces
            for di in (+1, -1):
                ii = i + di
                if ii < 0 or ii >= nr:
                    continue
                ic = i if di > 0 else i - 1
                coef = 0.5 * (nu[ic, j % nth] + nu[ic, (j - 1) % nth]) * rc[ic] * dth / dr[ic]
                rows.append(me); cols.append(idx(ii, j)); vals.append(-coef); diag += coef
            rows.append(me); cols.append(me); vals.append(diag)
            # --- bound current enclosed by the dual cell = closed line integral of M . dl
            # around the dual cell boundary (Stokes), evaluated piecewise in the
            # four surrounding primal cells.
            I = 0.0
            for ic, sr in ((i, +1), (i - 1, -1)):          # upper / lower primal row
                if ic < 0 or ic >= nr - 1:
                    continue                                # iron surface: H_theta = 0
                for jc, st in ((j, +1), (j - 1, -1)):      # high-theta / low-theta column
                    mr, mt = Mr_c[ic, jc % nth], Mt_c[ic, jc % nth]
                    # CCW path: outer arc runs +theta, inner arc -theta,
                    # high-theta radial face runs -r, low-theta face +r.
                    I += (mt * sr * rc[ic] * dth / 2 - mr * st * dr[ic] / 2) / mu_r
            rhs[me] = I
    K = sp.csr_matrix((vals, (rows, cols)), shape=(nr * nth, nr * nth))
    # gauge: pure Neumann problem is singular up to a constant -> pin one node
    K = K.tolil(); K[0, :] = 0; K[0, 0] = 1; rhs[0] = 0; K = K.tocsr()
    A = spl.spsolve(K, rhs).reshape(nr, nth)
    i_s = nr - 1 if inner else 0
    Br_s = (np.roll(A[i_s], -1) - np.roll(A[i_s], 1)) / (2 * dth) / r[i_s]
    return th, Br_s
