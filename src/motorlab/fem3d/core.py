"""Finite-element core: nonlinear 3-D magnetostatics in the magnetic scalar potential.

Formulation (see docs/FEM3D.md for the derivation)
--------------------------------------------------
    H = T0 - grad(phi)                 curl T0 = J   (source field, edge elements)
    B = B(H)                           mu H + Br, a B-H curve, or a lamination stack
    div B = 0   <=>   int B(T0 - grad phi) . grad w dV = 0   for every test function w

phi is a first-order (P1) nodal field on tetrahedra, so grad(phi) is constant
per element and tangentially continuous.  T0 lives in the lowest-order Nedelec
(edge) space, which contains grad(P1): where no current flows T0 is a discrete
gradient and H = T0 - grad(phi) can vanish exactly in iron (no cancellation
error).  The weak form is the stationarity condition of the magnetic co-energy

    Pi(phi) = int w'(H) dV,     w'(H) = int_0^H B . dH

which is convex for monotone B-H curves: the solution is its unique minimiser,
Newton's method with the exact tangent  dB/dH  converges quadratically, and

    torque        T     = + d Pi / d alpha   (constant currents)
    flux linkage  psi_k = + d Pi / d i_k

Natural boundary condition: B . n = 0 (flux wall / symmetry plane).  Essential
condition phi = 0: surface of ideal iron (H tangential = 0).

Every element vertex carries a (dof, sign) pair; dof = -1 is a Dirichlet node and
the sign implements antiperiodic sector boundaries.
"""
from __future__ import annotations

import os
from dataclasses import dataclass

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import splu

from ..fem.core import MU0, NU0, BHCurve, LinearMaterial, SolveInfo, _norm

# local vertex pairs (i <= j) of a symmetric 4x4 element matrix
_PI = np.array([0, 0, 0, 0, 1, 1, 1, 2, 2, 3])
_PJ = np.array([0, 1, 2, 3, 1, 2, 3, 2, 3, 3])
# local edges (i < j) of a tetrahedron
_EI = np.array([0, 0, 0, 1, 1, 2])
_EJ = np.array([1, 2, 3, 2, 3, 3])


# ---------------------------------------------------------------------------
# materials in H-form
# ---------------------------------------------------------------------------
class HCurve:
    """B(H) of a material given in the 2-D solver's form (a :class:`BHCurve` or linear).

    The 3-D solver needs B as a function of H; the 2-D solver stores H(B).  The
    inverse is evaluated to round-off (table look-up followed by Newton steps on
    the same piecewise cubic), so both solvers use exactly the same curve.
    """

    def __init__(self, mat):
        self.mat = mat
        self.linear = not isinstance(mat, BHCurve)
        if self.linear:
            self.mu_init = 1.0 / float(mat.nu_of_B2(np.zeros(1))[0][0])
        else:
            self.mu_init = 1.0 / mat.nu_init

    def B_dB(self, H):
        """|B| and dB/dH for H >= 0."""
        H = np.asarray(H, float)
        if self.linear:
            return self.mu_init * H, np.full(H.shape, self.mu_init)
        m = self.mat
        Hc = np.minimum(H, m.Hmax)
        i = np.clip(np.searchsorted(m.H, Hc, side="right") - 1, 0, len(m.H) - 2)
        lo, hi = m.B[i], m.B[i + 1]
        B = lo + (hi - lo) * (Hc - m.H[i]) / (m.H[i + 1] - m.H[i])
        for _ in range(6):                               # Newton on h(B) = H inside the bracket
            h, dh = m._h_dh(B)
            B = np.clip(B - (h - Hc) / dh, lo, hi)
        h, dh = m._h_dh(B)
        out = H > m.Hmax
        return np.where(out, m.Bmax + MU0 * (H - m.Hmax), B), np.where(out, MU0, 1.0 / dh)

    def coenergy(self, H, B=None):
        """w'(H) = int_0^H B dH = H B - int_0^B H dB  [J/m^3]."""
        H = np.asarray(H, float)
        if self.linear:
            return 0.5 * self.mu_init * H * H
        if B is None:
            B = self.B_dB(H)[0]
        return H * B - self.mat.energy_density(B)


@dataclass
class Material:
    """Constitutive data of a set of elements.

    mu_lin   (m,)   permeability of linear elements (air, magnets)
    Br       (m, 3) remanence (zero outside magnets)
    iso      [(element indices, HCurve)]            isotropic nonlinear iron
    lam      [(element indices, HCurve, mu_z)]      lamination stack: the curve acts on
             the in-plane field, the axial direction is linear with permeability mu_z
    """
    mu_lin: np.ndarray
    Br: np.ndarray
    iso: list
    lam: list
    c_lin: np.ndarray | None = None     # extra axial permeability of linear elements (frozen stacks)

    def evaluate(self, H, tangent: bool = True):
        """B (m, 3) and the tangent coefficients (a, b, q, c):

            dB/dH = a I + b q q^T + c z z^T
        """
        B = self.mu_lin[:, None] * H + self.Br
        a = self.mu_lin.copy()
        b = np.zeros(len(a))
        c = np.zeros(len(a))
        q = np.zeros_like(H)
        if self.c_lin is not None:
            c += self.c_lin
            B[:, 2] += self.c_lin * H[:, 2]
        for idx, cur in self.iso:
            h = H[idx]
            hn = np.sqrt(np.einsum("ij,ij->i", h, h))
            ok = hn > 1e-12
            hs = np.where(ok, hn, 1.0)
            Bn, dB = cur.B_dB(hn)
            mu = np.where(ok, Bn / hs, cur.mu_init)
            B[idx] = mu[:, None] * h
            a[idx] = mu
            b[idx] = np.where(ok, dB - mu, 0.0)
            q[idx] = h / hs[:, None]
        for idx, cur, mu_z in self.lam:
            h = H[idx]
            hn = np.hypot(h[:, 0], h[:, 1])
            ok = hn > 1e-12
            hs = np.where(ok, hn, 1.0)
            Bn, dB = cur.B_dB(hn)
            mu = np.where(ok, Bn / hs, cur.mu_init)
            B[idx, 0] = mu * h[:, 0]
            B[idx, 1] = mu * h[:, 1]
            B[idx, 2] = mu_z * h[:, 2]
            a[idx] = mu
            b[idx] = np.where(ok, dB - mu, 0.0)
            c[idx] = mu_z - mu
            q[idx, 0] = h[:, 0] / hs
            q[idx, 1] = h[:, 1] / hs
        return B, a, b, q, c

    def coenergy_density(self, H, B):
        w = 0.5 * self.mu_lin * np.einsum("ij,ij->i", H, H) + np.einsum("ij,ij->i", self.Br, H)
        if self.c_lin is not None:
            w += 0.5 * self.c_lin * H[:, 2] ** 2
        for idx, cur in self.iso:
            hn = np.sqrt(np.einsum("ij,ij->i", H[idx], H[idx]))
            bn = np.sqrt(np.einsum("ij,ij->i", B[idx], B[idx]))
            w[idx] = cur.coenergy(hn, bn)
        for idx, cur, mu_z in self.lam:
            hn = np.hypot(H[idx, 0], H[idx, 1])
            bn = np.hypot(B[idx, 0], B[idx, 1])
            w[idx] = cur.coenergy(hn, bn) + 0.5 * mu_z * H[idx, 2] ** 2
        return w

    @classmethod
    def frozen(cls, a, c):
        """Linear material with the secant permeabilities (a in-plane, a + c axial) of a
        converged state and the magnets switched off (frozen-permeability inductances)."""
        return cls(np.array(a, float), np.zeros((len(a), 3)), [], [], np.array(c, float))

    @classmethod
    def concat(cls, parts):
        off = np.cumsum([0] + [len(p.mu_lin) for p in parts])
        cl = None
        if any(p.c_lin is not None for p in parts):
            cl = np.concatenate([np.zeros(len(p.mu_lin)) if p.c_lin is None else p.c_lin for p in parts])
        return cls(np.concatenate([p.mu_lin for p in parts]), np.concatenate([p.Br for p in parts]),
                   [(i + o, cur) for p, o in zip(parts, off) for i, cur in p.iso],
                   [(i + o, cur, mz) for p, o in zip(parts, off) for i, cur, mz in p.lam], cl)


# ---------------------------------------------------------------------------
# elements
# ---------------------------------------------------------------------------
def tet_geometry(X):
    """Gradients of the barycentric coordinates (m, 4, 3) and signed volumes (m,) of tetrahedra X (m, 4, 3)."""
    e1, e2, e3 = X[:, 1] - X[:, 0], X[:, 2] - X[:, 0], X[:, 3] - X[:, 0]
    c23, c31, c12 = np.cross(e2, e3), np.cross(e3, e1), np.cross(e1, e2)
    det = np.einsum("ij,ij->i", e1, c23)
    G = np.empty((len(X), 4, 3))
    inv = 1.0 / det
    G[:, 1] = c23 * inv[:, None]
    G[:, 2] = c31 * inv[:, None]
    G[:, 3] = c12 * inv[:, None]
    G[:, 0] = -(G[:, 1] + G[:, 2] + G[:, 3])
    return G, det / 6.0


@dataclass
class Tets:
    """P1 tetrahedra with per-vertex (dof, sign) and precomputed geometry."""
    dof: np.ndarray        # (m, 4) int, -1 = Dirichlet (phi = 0)
    sgn: np.ndarray        # (m, 4) float
    G: np.ndarray          # (m, 4, 3) gradients of the shape functions
    vol: np.ndarray        # (m,) > 0

    @classmethod
    def from_coords(cls, X, dof, sgn=None):
        G, V = tet_geometry(X)
        if np.any(V <= 0):
            raise ValueError("degenerate or inverted tetrahedron in mesh")
        return cls(np.asarray(dof, int), np.ones(dof.shape) if sgn is None else np.asarray(sgn, float), G, V)

    @classmethod
    def concat(cls, parts):
        return cls(*[np.concatenate([getattr(p, k) for p in parts]) for k in ("dof", "sgn", "G", "vol")])

    def __len__(self):
        return len(self.vol)

    def local(self, u):
        return np.where(self.dof >= 0, u[np.maximum(self.dof, 0)], 0.0) * self.sgn

    def grad(self, u):
        """grad(phi) per element (m, 3)."""
        return np.einsum("ti,tid->td", self.local(u), self.G)

    def scatter(self, f_local, n_dof):
        m = self.dof >= 0
        return np.bincount(self.dof[m], weights=(f_local * self.sgn)[m], minlength=n_dof)


class Assembler:
    """Repeated assembly of symmetric 4x4 element matrices on a fixed mesh (upper triangle, CSR)."""

    def __init__(self, el: Tets, n_dof: int):
        self.n_dof = n_dof
        di, dj = el.dof[:, _PI], el.dof[:, _PJ]
        ok = (di >= 0) & (dj >= 0)
        r, c = np.minimum(di, dj)[ok], np.maximum(di, dj)[ok]
        offd = np.broadcast_to(_PI != _PJ, ok.shape)[ok]
        w = (el.sgn[:, _PI] * el.sgn[:, _PJ])[ok] * np.where((r == c) & offd, 2.0, 1.0)
        key = r.astype(np.int64) * n_dof + c
        uniq, self._inv = np.unique(key, return_inverse=True)
        self._ok, self._w = ok, w
        ur, uc = np.divmod(uniq, n_dof)
        self.indices = uc.astype(np.int32)
        self.indptr = np.concatenate([[0], np.cumsum(np.bincount(ur, minlength=n_dof))]).astype(np.int32)
        self.nnz = len(uniq)
        self.keys = uniq

    @property
    def pattern(self):
        return sp.csr_matrix((np.ones(self.nnz), self.indices, self.indptr), shape=(self.n_dof, self.n_dof))

    def data(self, v10):
        return np.bincount(self._inv, weights=v10[self._ok] * self._w, minlength=self.nnz)

    def upper(self, v10):
        return sp.csr_matrix((self.data(v10), self.indices, self.indptr), shape=(self.n_dof, self.n_dof))


class LinearSolver:
    """Direct solver for the symmetric positive definite systems (sparse Cholesky).

    MKL Pardiso through the optional ``pypardiso`` package, with a nested-dissection
    ordering (3-D meshes) and the symbolic analysis reused while the sparsity
    pattern stays the same; otherwise SciPy SuperLU, which is only practical for
    small meshes.  ``MOTORLAB_FEM_SOLVER=superlu`` forces the fallback.
    """
    _tls = None

    def __init__(self):
        from ..fem.core import LinearSolver as L2
        self.kind = L2.pick_backend()
        self._lu = None
        if self.kind == "pardiso":
            import threading
            if LinearSolver._tls is None:
                LinearSolver._tls = threading.local()
            st = LinearSolver._tls
            if getattr(st, "ps", None) is None or getattr(st, "pid", None) != os.getpid():
                import pypardiso
                st.ps, st.pattern, st.pid = pypardiso.PyPardisoSolver(mtype=2), None, os.getpid()
                for k, v in ((1, 1), (2, 3), (10, 8), (18, -1), (21, 1)):
                    st.ps.set_iparm(k, v)
            self._st = st

    def factor(self, U):
        if self.kind == "pardiso":
            st = self._st
            pat = st.pattern
            same = pat is not None and len(U.indices) == len(pat[1]) and \
                np.array_equal(U.indptr, pat[0]) and np.array_equal(U.indices, pat[1])
            zero = np.zeros(U.shape[0])
            if not same:
                if pat is not None:
                    st.ps.free_memory(everything=True)
                st.ps.set_phase(11)
                st.ps._call_pardiso(U, zero)
                st.pattern = (U.indptr.copy(), U.indices.copy())
            self._U = U
            st.ps.set_phase(22)
            st.ps._call_pardiso(U, zero)
        else:
            A = (U + sp.triu(U, 1).T).tocsc()
            self._lu = splu(A, permc_spec="MMD_AT_PLUS_A")
        return self

    def solve(self, b):
        if self.kind == "pardiso":
            self._st.ps.set_phase(33)
            return self._st.ps._call_pardiso(self._U, np.ascontiguousarray(b, dtype=float))
        return self._lu.solve(b)

    def close(self):
        self._lu = None


# ---------------------------------------------------------------------------
# the nonlinear solve
# ---------------------------------------------------------------------------
def stiffness10(el: Tets) -> np.ndarray:
    """V grad N_i . grad N_j for the ten vertex pairs of each element: (m, 10)."""
    S = np.empty((len(el), 10))
    for k, (i, j) in enumerate(zip(_PI, _PJ)):
        S[:, k] = np.einsum("td,td->t", el.G[:, i], el.G[:, j])
    S *= el.vol[:, None]
    return S


class Problem:
    """The discrete problem  int B(T0 - grad phi) . grad w = 0  on a set of tetrahedra.

    el, mat, T0   elements, their constitutive data and the source field at the centroids
    pattern       (indices, indptr) of the upper-triangular CSR matrix
    assemble      K10 (m, 10) for all elements -> matrix data in that pattern
    assemble_nl   K10 for the nonlinear elements only -> matrix data (optional; with it the
                  constant contribution of the linear elements is assembled once)
    base_data     matrix data of the linear elements, if the caller has it cached
    """

    def __init__(self, el: Tets, n_dof: int, mat: Material, T0: np.ndarray, pattern, assemble,
                 S10=None, assemble_nl=None, base_data=None):
        self.el, self.n_dof, self.mat, self.T0 = el, n_dof, mat, T0
        self.indices, self.indptr = pattern
        self.assemble, self.assemble_nl = assemble, assemble_nl
        self.S10 = stiffness10(el) if S10 is None else S10
        self.dofc = np.maximum(el.dof, 0)
        self.wgt = np.where(el.dof >= 0, el.sgn, 0.0)
        self._flat = self.dofc.ravel()
        self._VG = el.G * (el.vol[:, None] * self.wgt)[:, :, None]      # for residuals
        self._Gw = el.G * self.wgt[:, :, None]                          # for gradients
        # ---- nonlinear subset
        groups = [(idx, cur, None) for idx, cur in mat.iso] + list(mat.lam)
        self.groups = groups
        self.nl = np.concatenate([g[0] for g in groups]) if groups else np.zeros(0, int)
        off = np.cumsum([0] + [len(g[0]) for g in groups])
        self._gsl = [slice(off[i], off[i + 1]) for i in range(len(groups))]
        nl = self.nl
        self._nl_flat = self.dofc[nl].ravel()
        self._nl_VG, self._nl_Gw, self._nl_T0 = self._VG[nl], self._Gw[nl], T0[nl]
        self._nl_S10, self._nl_vol, self._nl_G = self.S10[nl], el.vol[nl], el.G[nl]
        self._nl_c = np.zeros(len(nl))                                  # axial extra permeability
        self._nl_muinit = np.zeros(len(nl))
        for (idx, cur, mu_z), sl in zip(groups, self._gsl):
            self._nl_muinit[sl] = cur.mu_init
            if mu_z is not None:
                self._nl_c[sl] = mu_z                                   # minus a, per iteration
        # ---- linear elements: constant matrix and load
        a_lin = mat.mu_lin.copy()
        a_lin[nl] = 0.0
        c_lin = mat.c_lin
        if base_data is None:
            K = a_lin[:, None] * self.S10
            if c_lin is not None:
                nz = np.flatnonzero(c_lin)
                gz = el.G[nz, :, 2]
                K[nz] += (c_lin[nz] * el.vol[nz])[:, None] * gz[:, _PI] * gz[:, _PJ]
            base_data = assemble(K)
        self.base_data = base_data
        Bs = a_lin[:, None] * T0 + mat.Br
        if c_lin is not None:
            Bs[:, 2] += c_lin * T0[:, 2]
        Bs[nl] = 0.0
        self.f_lin = np.bincount(self._flat, weights=np.einsum("tid,td->ti", self._VG, Bs).ravel(),
                                 minlength=n_dof)
        U = self.matrix(base_data)
        self._Kb = U + sp.triu(U, 1).T.tocsr()

    def matrix(self, data):
        return sp.csr_matrix((data, self.indices, self.indptr), shape=(self.n_dof, self.n_dof))

    # ---- full evaluation (all elements)
    def field(self, u):
        return self.T0 - np.einsum("ti,tid->td", u[self.dofc], self._Gw)

    def state(self, u):
        """H, B, tangent coefficients and residual R_i = - int B . grad N_i at the potential u."""
        H = self.field(u)
        B, a, b, q, c = self.mat.evaluate(H)
        r = np.einsum("tid,td->ti", self._VG, B)
        R = -np.bincount(self._flat, weights=r.ravel(), minlength=self.n_dof)
        return H, B, (a, b, q, c), R

    def tangent(self, coef):
        """Matrix of dR/du for the tangent  dB/dH = a I + b q q^T + c z z^T  of every element."""
        a, b, q, c = coef
        el = self.el
        K = a[:, None] * self.S10
        nz = np.flatnonzero(b)
        if len(nz):
            gq = np.einsum("tid,td->ti", el.G[nz], q[nz])
            K[nz] += (b[nz] * el.vol[nz])[:, None] * gq[:, _PI] * gq[:, _PJ]
        nz = np.flatnonzero(c)
        if len(nz):
            gz = el.G[nz, :, 2]
            K[nz] += (c[nz] * el.vol[nz])[:, None] * gz[:, _PI] * gz[:, _PJ]
        return self.matrix(self.assemble(K))

    def coenergy(self, H, B):
        return float(np.sum(self.mat.coenergy_density(H, B) * self.el.vol))

    # ---- nonlinear subset
    def nl_field(self, u):
        return self._nl_T0 - np.einsum("ti,tid->td", u[self._nl_flat.reshape(-1, 4)], self._nl_Gw)

    def nl_from_H(self, H):
        """Point of the curve at the field H: (B, a, b, q, c) on the nonlinear elements."""
        B = np.empty_like(H)
        a, b, c = np.empty(len(H)), np.empty(len(H)), np.zeros(len(H))
        q = np.zeros_like(H)
        for (idx, cur, mu_z), sl in zip(self.groups, self._gsl):
            h = H[sl]
            hp = h if mu_z is None else h * np.array([1.0, 1.0, 0.0])
            hn = np.sqrt(np.einsum("ij,ij->i", hp, hp))
            ok = hn > 1e-12
            hs = np.where(ok, hn, 1.0)
            Bn, dB = cur.B_dB(hn)
            mu = np.where(ok, Bn / hs, cur.mu_init)
            B[sl] = mu[:, None] * hp
            a[sl], b[sl] = mu, np.where(ok, dB - mu, 0.0)
            q[sl] = hp / hs[:, None]
            if mu_z is not None:
                B[sl, 2] = mu_z * h[:, 2]
                c[sl] = mu_z - mu
        return B, a, b, q, c

    def nl_from_B(self, Bt):
        """Point of the curve at the flux density Bt: (H, a, b, q, c), from H(B) directly."""
        H = np.empty_like(Bt)
        a, b, c = np.empty(len(Bt)), np.empty(len(Bt)), np.zeros(len(Bt))
        q = np.zeros_like(Bt)
        for (idx, cur, mu_z), sl in zip(self.groups, self._gsl):
            bv = Bt[sl]
            bp = bv if mu_z is None else bv * np.array([1.0, 1.0, 0.0])
            b2 = np.einsum("ij,ij->i", bp, bp)
            nu, dnu = cur.mat.nu_of_B2(b2)
            bn = np.sqrt(b2)
            ok = bn > 1e-9
            mu = 1.0 / nu
            mud = 1.0 / (nu + 2.0 * b2 * dnu)
            H[sl] = nu[:, None] * bp
            a[sl], b[sl] = mu, np.where(ok, mud - mu, 0.0)
            q[sl] = bp / np.where(ok, bn, 1.0)[:, None]
            if mu_z is not None:
                H[sl, 2] = bv[:, 2] / mu_z
                c[sl] = mu_z - mu
        return H, a, b, q, c

    def nl_matrix_rhs(self, a, b, q, c, P):
        """Linearised problem  B = D H + P  on the nonlinear elements: matrix and load vector."""
        G, V = self._nl_G, self._nl_vol
        K = a[:, None] * self._nl_S10
        gq = np.einsum("tid,td->ti", G, q)
        K += (b * V)[:, None] * gq[:, _PI] * gq[:, _PJ]
        nz = np.flatnonzero(c)
        if len(nz):
            gz = G[nz, :, 2]
            K[nz] += (c[nz] * V[nz])[:, None] * gz[:, _PI] * gz[:, _PJ]
        T0 = self._nl_T0
        Bs = a[:, None] * T0 + (b * np.einsum("td,td->t", q, T0))[:, None] * q + P
        Bs[:, 2] += c * T0[:, 2]
        f = np.bincount(self._nl_flat, weights=np.einsum("tid,td->ti", self._nl_VG, Bs).ravel(),
                        minlength=self.n_dof)
        data = self.base_data + (self.assemble_nl(K) if self.assemble_nl is not None else self._embed(K))
        return self.matrix(data), self.f_lin + f

    def _embed(self, K_nl):
        K = np.zeros((len(self.el), 10))
        K[self.nl] = K_nl
        return self.assemble(K)

    def nl_residual(self, u, B_nl):
        """True residual at u, given the true flux density in the nonlinear elements."""
        r = np.einsum("tid,td->ti", self._nl_VG, B_nl)
        return self._Kb @ u - self.f_lin - np.bincount(self._nl_flat, weights=r.ravel(), minlength=self.n_dof)


def solve_scalar_potential(prob: Problem, u0=None, tol: float = 1e-8, max_iter: int = 60,
                           method: str = "auto"):
    """Solve the nonlinear problem; returns (u, H, B, tangent coefficients, SolveInfo).

    The convergence test is the same for both methods: the true nonlinear residual
    relative to the load,  |R(u)| / |f| < tol.

    method "b" (default).  Newton's method with the linearisation points moved in B.
    Every nonlinear element carries a point (H_l, B_l) of its curve and the
    tangent D there; the linear problem  B = B_l + D (H - H_l)  is solved for phi,
    which gives H* = T0 - grad(phi) and B* = B_l + D (H* - H_l); the new point is
    (H(B*), B*).  At the solution the map has zero derivative, so convergence is
    quadratic like Newton's, but it follows the convex curve H(B), as the vector
    potential formulation does.  (Plain Newton in H moves the point to (H*, B(H*)):
    B(H) is concave, each step under-shoots below the knee and 15 to 20 iterations
    are needed in saturated iron.)

    method "h".  Newton in H with an exact line search on the convex co-energy Pi:
    along the Newton direction du the slope g(s) = R(u + s du) . du is monotone,
    and its zero is located by the secant / Illinois rule.  Slower but globally
    convergent; "auto" switches to it if the B iteration stops reducing the residual.
    """
    lin = LinearSolver()
    n = prob.n_dof
    if not len(prob.nl):
        u = lin.factor(prob.matrix(prob.base_data)).solve(prob.f_lin)
        lin.close()
        H, B, coef, R = prob.state(u)
        return u, H, B, coef, SolveInfo(1, True, _norm(R) / (_norm(prob.f_lin) + 1e-300), [])
    it, hist = 0, []
    u_best, rn_best = None, np.inf
    fnorm = None
    if method in ("auto", "b"):
        if u0 is None:
            m = len(prob.nl)
            a = prob._nl_muinit.copy()
            b, q, P = np.zeros(m), np.zeros((m, 3)), np.zeros((m, 3))
            c = np.where(prob._nl_c > 0, prob._nl_c - a, 0.0)
        else:
            Hn = prob.nl_field(np.asarray(u0, float))
            _, a, b, q, c = prob.nl_from_H(Hn)
            hq = np.einsum("td,td->t", q, Hn)
            P = -(b * hq)[:, None] * q
        bad = 0
        while it < max_iter:
            it += 1
            K, f = prob.nl_matrix_rhs(a, b, q, c, P)
            if fnorm is None:
                fnorm = _norm(f) + 1e-300
            u = lin.factor(K).solve(f)
            Hs = prob.nl_field(u)
            Bs = a[:, None] * Hs + (b * np.einsum("td,td->t", q, Hs))[:, None] * q + P
            Bs[:, 2] += c * Hs[:, 2]
            rn = _norm(prob.nl_residual(u, prob.nl_from_H(Hs)[0])) / fnorm
            hist.append(rn)
            if rn < rn_best:
                u_best, rn_best, bad = u, rn, 0
            else:
                bad += 1
            if rn < tol or (method == "auto" and bad >= 4):
                break
            if it <= 2 and u0 is None:
                # the first steps from the unsaturated state overshoot far beyond saturation;
                # limiting |B| of the linearisation points there shortens the way back
                bn = np.sqrt(np.einsum("td,td->t", Bs, Bs))
                Bs = Bs * np.minimum(1.0, 1.8 / np.maximum(bn, 1e-30))[:, None]
            Hl, a, b, q, c = prob.nl_from_B(Bs)
            P = -(b * np.einsum("td,td->t", q, Hl))[:, None] * q
        if rn_best < tol or method == "b":
            lin.close()
            H, B, coef, R = prob.state(u_best)
            return u_best, H, B, coef, SolveInfo(it, bool(rn_best < tol), float(rn_best), hist)
        u0 = u_best
    # ---- Newton in H with line search
    u = np.zeros(n) if u0 is None else np.array(u0, float)
    H, B, coef, R = prob.state(u)
    if fnorm is None:
        fnorm = _norm(prob.state(np.zeros(n))[3]) + 1e-300
    rn = _norm(R)
    hist.append(rn / fnorm)
    conv = rn / fnorm < tol
    while not conv and it < max_iter:
        it += 1
        du = lin.factor(prob.tangent(coef)).solve(-R)
        g0 = float(R @ du)
        if not g0 < 0:
            break
        s, trial = 1.0, prob.state(u + du)
        g = float(trial[3] @ du)
        if abs(g) > 0.5 * abs(g0):
            lo, glo, hi, ghi = 0.0, g0, None, None
            best = (abs(g), s, trial)
            for _ in range(8):
                if g > 0:
                    hi, ghi = s, g
                else:
                    lo, glo = s, g
                if hi is None:
                    s = min(4.0 * s, s - g * s / (g - g0)) if g > g0 else 4.0 * s
                else:
                    s = lo - glo * (hi - lo) / (ghi - glo)
                    s = min(max(s, lo + 0.1 * (hi - lo)), hi - 0.1 * (hi - lo))
                trial = prob.state(u + s * du)
                g = float(trial[3] @ du)
                if abs(g) < best[0]:
                    best = (abs(g), s, trial)
                if abs(g) <= 0.3 * abs(g0):
                    break
            _, s, trial = best
        u = u + s * du
        H, B, coef, R = trial
        rn_new = _norm(R)
        hist.append(rn_new / fnorm)
        conv = rn_new / fnorm < tol
        if abs(g0) < 1e-28 * (1.0 + fnorm * fnorm) and rn_new >= rn:
            break
        rn = rn_new
    lin.close()
    return u, H, B, coef, SolveInfo(it, bool(conv), float(rn / fnorm), hist)
