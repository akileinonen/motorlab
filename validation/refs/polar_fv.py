"""Brute-force 2-D magnetostatic reference solver on a polar grid.

Independent of motorlab (imports nothing from it) and of any Fourier-series
reasoning: the PDE is integrated numerically, iron is infinitely permeable,
magnets are represented by their magnetisation, slots are real notches in the
stator bore.  It exists so that motorlab's analytic slotting models (Carter
coefficient, flux linkage through teeth, cogging estimate, air-gap + slot
inductance, torque constant) can be compared with a direct field solution of
a geometry both codes can describe exactly.

Formulation
-----------
Unknown: A_z at grid nodes (r_i, theta_j), theta periodic over the sector.
B_r = (1/r) dA/dtheta, B_theta = -dA/dr.  Constitutive law per primal cell:

    air    : H = B / mu0
    magnet : H = B / (mu0 mu_r) - M / mu_r
    iron   : H = 0   (mu -> infinity)

Ampere's law is imposed on the dual cell of every node (finite volume):

    closed integral of H . dl  =  enclosed free current

The dual-cell boundary is made of 8 half-faces, each lying inside one of the
four primal cells around the node, so material interfaces that coincide with
grid lines are represented exactly; path pieces inside iron contribute
nothing, which is the natural H_tangential = 0 condition on iron surfaces.
Bound magnet currents need no special treatment: they are the M/mu_r part of
the same line integral.
"""
from math import pi, gcd
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spl

MU0 = 4e-7 * pi
AIR, MAGNET, IRON = 0, 1, 2


def solve_polar(r, nth, sector, mat, mu_r, Mr, Mt, J):
    """Solve for A on nodes (len(r), nth); cell arrays have shape (len(r)-1, nth).

    Primal cell (i, j) spans r[i]..r[i+1] and theta_j..theta_{j+1} (periodic).
    """
    nr = len(r)
    dth = sector / nth
    dr = np.diff(r)
    rc = 0.5 * (r[:-1] + r[1:])
    nu = np.where(mat == IRON, 0.0, np.where(mat == MAGNET, 1.0 / (MU0 * mu_r), 1.0 / MU0))
    mr = np.where(mat == MAGNET, Mr / mu_r, 0.0)
    mt = np.where(mat == MAGNET, Mt / mu_r, 0.0)
    pad = lambda a: np.vstack([np.zeros((1, nth)), a, np.zeros((1, nth))])   # rows -1 and nr-1 -> 0
    nuP, mrP, mtP = pad(nu), pad(mr), pad(mt)
    JP = pad(J * (rc * dr)[:, None] * dth / 4.0)          # quarter-cell currents
    drP = np.concatenate([[0.0], dr, [0.0]])
    rcP = np.concatenate([[0.0], rc, [0.0]])
    lo, up = slice(0, nr), slice(1, nr + 1)               # primal row below / above node row i
    # coupling node (i,j) <-> (i,j+1): radial half-faces in cells (i-1,j) and (i,j)
    c_th = (nuP[lo] * drP[lo, None] / 2 + nuP[up] * drP[up, None] / 2) / (r[:, None] * dth)
    # coupling node (i,j) <-> (i+1,j): arc half-faces in cells (i,j-1) and (i,j)
    c_r = 0.5 * (nu + np.roll(nu, 1, axis=1)) * (rc * dth / dr)[:, None]
    # right-hand side: line integral of M/mu_r (CCW) + enclosed free current
    rhs = np.zeros((nr, nth))
    for P, sr in ((up, +1), (lo, -1)):                    # primal row above / below
        for shift, st in ((0, +1), (1, -1)):              # primal column j / j-1
            sh = (lambda a: np.roll(a, shift, axis=1))
            rhs += sh(mtP[P]) * sr * (rcP[P] * dth / 2)[:, None] - sh(mrP[P]) * st * (drP[P] / 2)[:, None]
            rhs += sh(JP[P])
    idx = np.arange(nr * nth).reshape(nr, nth)
    rows = [idx.ravel(), np.roll(idx, -1, axis=1).ravel(), idx[:-1].ravel(), idx[1:].ravel()]
    cols = [np.roll(idx, -1, axis=1).ravel(), idx.ravel(), idx[1:].ravel(), idx[:-1].ravel()]
    vals = [-c_th.ravel(), -c_th.ravel(), -c_r.ravel(), -c_r.ravel()]
    diag = c_th + np.roll(c_th, 1, axis=1)
    diag[:-1] += c_r
    diag[1:] += c_r
    dead = diag.ravel() == 0.0                            # nodes buried in iron
    live = np.flatnonzero(~dead)
    pin = live[0]                                         # fix the free constant
    d = diag.ravel().copy()
    d[dead] = 1.0
    K = sp.csr_matrix((np.concatenate(vals + [d]),
                       (np.concatenate(rows + [idx.ravel()]), np.concatenate(cols + [idx.ravel()]))),
                      shape=(nr * nth, nr * nth)).tolil()
    b = rhs.ravel().copy()
    K[pin, :] = 0.0
    K[pin, pin] = 1.0
    b[pin] = 0.0
    A = spl.spsolve(K.tocsr(), b)
    return A.reshape(nr, nth)


class SlottedSPM:
    """Slotted surface-PM machine with ideal iron on a polar grid.

    Slots are notches of constant angular width ``b_o / R_s`` and radial depth
    ``slot_depth`` cut into the stator bore; slot ``s`` is centred at
    ``2 pi s / Qs`` (motorlab's convention).  Rotor angle alpha = position of a
    north-pole centre, stepped in whole grid cells.

    The grid covers 1/gcd(Qs, p) of the machine.  ``n_slot_pitch`` cells per
    slot pitch must make the pole pitch, magnet arc and slot opening whole
    (even) numbers of cells; the constructor checks this.
    """

    def __init__(self, Qs, poles, R_s, airgap, h_m, alpha_p, b_o, slot_depth, Br, mu_r=1.05,
                 rotor="inner", kind="radial", n_slot_pitch=120, n_gap=12, n_mag=24, n_slot=30):
        p = poles // 2
        self.Qs, self.poles, self.p = Qs, poles, p
        self.t = gcd(Qs, p)
        self.sector = 2 * pi / self.t
        self.nq, self.npole = Qs // self.t, poles // self.t      # slots / poles in the sector
        self.nth = n_slot_pitch * self.nq
        self.dth = self.sector / self.nth
        self.n_sp = n_slot_pitch
        whole = lambda x: abs(x - round(x)) < 1e-9
        self.n_pp = self.nth / self.npole
        self.n_mh = alpha_p * self.n_pp / 2                        # half magnet arc in cells
        self.n_oh = b_o / R_s / self.dth / 2                       # half slot opening in cells
        if not (whole(self.n_pp) and whole(self.n_mh) and whole(self.n_oh)):
            raise ValueError(f"grid does not align: pole pitch {self.n_pp}, half magnet "
                             f"{self.n_mh}, half opening {self.n_oh} cells")
        self.n_pp, self.n_mh, self.n_oh = int(round(self.n_pp)), int(round(self.n_mh)), int(round(self.n_oh))
        s = 1 if rotor == "inner" else -1
        self.sgn = s
        self.R_s, self.R_m, self.R_r = R_s, R_s - s * airgap, R_s - s * (airgap + h_m)
        self.R_sb = R_s + s * slot_depth
        seg = [(self.R_r, self.R_m, n_mag, "mag"), (self.R_m, self.R_s, n_gap, "gap"),
               (self.R_s, self.R_sb, n_slot, "slot")]
        if s < 0:
            seg = [(b, a, n, name) for a, b, n, name in reversed(seg)]
        r, region = [seg[0][0]], []
        for a, b, n, name in seg:
            r += list(np.linspace(a, b, n + 1)[1:])
            region += [name] * n
        self.r = np.array(r)
        self.region = np.array(region)
        self.rc = 0.5 * (self.r[:-1] + self.r[1:])
        self.dr = np.diff(self.r)
        self.Br, self.mu_r, self.kind, self.alpha_p = Br, mu_r, kind, alpha_p
        # stator mask (fixed): theta cell j spans j*dth .. (j+1)*dth; slot centre at node s*n_sp
        jj = np.arange(self.nth)
        off = (jj + self.n_sp // 2) % self.n_sp - self.n_sp // 2     # node offset from nearest slot centre
        self.in_opening = (off >= -self.n_oh) & (off < self.n_oh)    # cells inside a slot opening
        self.slot_of_cell = ((jj + self.n_sp // 2) // self.n_sp) % self.nq
        self.gap_rows = np.flatnonzero(self.region == "gap")
        self.slot_rows = np.flatnonzero(self.region == "slot")
        self.mag_rows = np.flatnonzero(self.region == "mag")

    # -- problem set-up ------------------------------------------------------
    def _cells(self, shift, magnets=True):
        nrc = len(self.rc)
        mat = np.full((nrc, self.nth), AIR)
        mat[np.ix_(self.slot_rows, np.flatnonzero(~self.in_opening))] = IRON
        Mr = np.zeros((nrc, self.nth)); Mt = np.zeros_like(Mr)
        jj = np.arange(self.nth) - shift
        # cell centre offset (in cells, half-integer) from nearest pole centre
        x = (jj + 0.5 + self.n_pp / 2) % self.n_pp - self.n_pp / 2
        pole = np.floor((jj + 0.5 + self.n_pp / 2) / self.n_pp).astype(int)
        inside = np.abs(x) < self.n_mh
        sgn = np.where(pole % 2 == 0, 1.0, -1.0) * inside
        mat[np.ix_(self.mag_rows, np.flatnonzero(inside))] = MAGNET
        if magnets:
            M = self.Br / MU0
            if self.kind == "radial":
                mr_row, mt_row = sgn * M, 0.0 * sgn
            else:
                mr_row, mt_row = sgn * M * np.cos(x * self.dth), -sgn * M * np.sin(x * self.dth)
            Mr[self.mag_rows] = mr_row
            Mt[self.mag_rows] = mt_row
        return mat, Mr, Mt

    def solve(self, shift=0, slot_current=None, magnets=True):
        """A on the grid.  ``slot_current[s]``: total +z current [A] in slot s of the sector."""
        mat, Mr, Mt = self._cells(shift, magnets)
        J = np.zeros_like(Mr)
        if slot_current is not None:
            area = np.zeros(self.nq)
            cell_area = np.outer(self.rc[self.slot_rows] * self.dr[self.slot_rows], np.ones(self.nth)) * self.dth
            for s_ in range(self.nq):
                area[s_] = cell_area[:, self.in_opening & (self.slot_of_cell == s_)].sum()
            Jrow = np.where(self.in_opening, np.asarray(slot_current)[self.slot_of_cell] / area[self.slot_of_cell], 0.0)
            J[self.slot_rows] = Jrow
        return solve_polar(self.r, self.nth, self.sector, mat, self.mu_r, Mr, Mt, J)

    def alpha(self, shift):
        return shift * self.dth

    # -- post-processing -----------------------------------------------------
    def slot_potential(self, A):
        """Area-weighted mean A over each slot (sector slots 0..nq-1)."""
        An = 0.25 * (A[:-1] + A[1:] + np.roll(A[:-1], -1, axis=1) + np.roll(A[1:], -1, axis=1))  # cell centres
        w = np.outer(self.rc * self.dr, np.ones(self.nth))
        out = np.zeros(self.nq)
        for s_ in range(self.nq):
            cols = np.flatnonzero(self.in_opening & (self.slot_of_cell == s_))
            sel = np.ix_(self.slot_rows, cols)
            out[s_] = (An[sel] * w[sel]).sum() / w[sel].sum()
        return out

    def torque_per_length(self, A):
        """Torque on the ROTOR per metre of stack [N], full machine, Maxwell
        stress averaged over the interior node rows of the air gap."""
        rows = self.gap_rows[1:]               # node rows strictly inside the gap
        T = []
        for i in rows:
            Br = (np.roll(A[i], -1) - np.roll(A[i], 1)) / (2 * self.dth) / self.r[i]
            Bt = -(A[i + 1] - A[i - 1]) / (self.r[i + 1] - self.r[i - 1])
            T.append(self.r[i] ** 2 / MU0 * np.sum(Br * Bt) * self.dth)
        return self.sgn * self.t * float(np.mean(T))

    def gap_Br(self, A, frac=0.5):
        i = self.gap_rows[int(len(self.gap_rows) * frac)]
        return self.r[i], (np.roll(A[i], -1) - np.roll(A[i], 1)) / (2 * self.dth) / self.r[i]
