"""Finite-element core: nonlinear 2-D magnetostatics in the vector potential A_z.

Equations
---------
With B = curl(A_z z^) = (dA/dy, -dA/dx) and the constitutive law

    H = nu(|B|^2) B - nu Br           (Br = remanence, zero outside magnets)

Ampere's law curl H = J z^ in weak form (test function w, natural boundary
condition H_tangential = 0, essential condition A = 0) reads

    int nu grad A . grad w dS = int J w dS + int nu (Br_x dw/dy - Br_y dw/dx) dS

First-order triangles: A = sum_i a_i N_i, grad N_i = (b_i, c_i) / (2 D), D = area.

    S_ij = (b_i b_j + c_i c_j) / (4 D)                 element stiffness / nu
    B^2  = a^T S a / D                                  (constant per element)
    r_i  = nu (S a)_i - f_i                              residual
    J_ij = nu S_ij + (2 nu' / D) (S a)_i (S a)_j         Newton tangent, nu' = d nu / d(B^2)

The tangent is the exact derivative of the residual, so Newton converges
quadratically near the solution; a backtracking line search on the residual
norm makes it robust far from it.  For a monotone B-H curve the energy
functional is strictly convex and the solution is unique.

Constraints
-----------
Every element vertex carries a (dof, sign) pair.  dof = -1 is a homogeneous
Dirichlet node.  The sign implements antiperiodic boundaries: the vertex
value is sign * u[dof].
"""
from __future__ import annotations

import os
from dataclasses import dataclass

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import splu
from scipy.interpolate import PchipInterpolator

MU0 = 4e-7 * np.pi
NU0 = 1.0 / MU0


# ---------------------------------------------------------------------------
# materials
# ---------------------------------------------------------------------------
class BHCurve:
    """Monotone C1 B-H curve (PCHIP through the table, slope 1/mu0 beyond it).

    Provides the reluctivity nu(B^2), its derivative, and the energy density
    w(B) = int_0^B H dB needed for energy-based checks.
    """

    def __init__(self, B, H, name: str = "bh"):
        B, H = np.asarray(B, float), np.asarray(H, float)
        if B[0] != 0.0 or H[0] != 0.0:
            raise ValueError("B-H table must start at (0, 0)")
        if np.any(np.diff(B) <= 0) or np.any(np.diff(H) <= 0):
            raise ValueError("B-H table must be strictly increasing")
        self.name = name
        self.B, self.H = B, H
        self._h = PchipInterpolator(B, H)
        self._dh = self._h.derivative()
        self._w = self._h.antiderivative()
        self.Bmax, self.Hmax = float(B[-1]), float(H[-1])
        self._wmax = float(self._w(self.Bmax))
        self.nu_init = float(self._dh(0.0))
        # power-basis coefficients per interval for a single-pass evaluation of H and dH/dB
        self._c = np.ascontiguousarray(self._h.c)        # (4, n_intervals), highest power first
        d = np.diff(B)
        self._uniform = bool(np.allclose(d, d[0], rtol=1e-9))
        self._inv_dB = 1.0 / d[0]

    def _h_dh(self, Bc):
        """H and dH/dB for 0 <= Bc <= Bmax in one pass (same piecewise cubic as self._h)."""
        n = len(self.B) - 1
        if self._uniform:
            i = np.minimum((Bc * self._inv_dB).astype(np.intp), n - 1)
        else:
            i = np.clip(np.searchsorted(self.B, Bc, side="right") - 1, 0, n - 1)
        t = Bc - self.B[i]
        c3, c2, c1, c0 = self._c[0][i], self._c[1][i], self._c[2][i], self._c[3][i]
        return ((c3 * t + c2) * t + c1) * t + c0, (3.0 * c3 * t + 2.0 * c2) * t + c1

    @classmethod
    def from_material(cls, mat, stacking: float = 1.0, B_max: float = 5.0, n: int = 501):
        """Sample any object with ``nu_of_B2(B2) -> (nu, dnu/dB2)`` into a BHCurve.

        stacking < 1 homogenises a lamination stack for in-plane flux: steel and
        insulation see the same H and share the flux in parallel,

            B_avg = k B_steel(H) + (1 - k) mu0 H
        """
        if isinstance(mat, BHCurve) and stacking >= 1.0:
            return mat
        B = np.linspace(0.0, B_max, n)
        nu, _ = mat.nu_of_B2(B * B)
        H = np.asarray(nu) * B
        k = float(stacking)
        if k < 1.0:
            B = k * B + (1.0 - k) * MU0 * H
        keep = np.concatenate([[True], (np.diff(H) > 0) & (np.diff(B) > 0)])
        return cls(B[keep], H[keep], name=getattr(mat, "name", "bh"))

    def H_of_B(self, B):
        B = np.abs(np.asarray(B, float))
        return np.where(B <= self.Bmax, self._h(np.minimum(B, self.Bmax)),
                        self.Hmax + (B - self.Bmax) * NU0)

    def nu_of_B2(self, B2):
        B2 = np.asarray(B2, float)
        B = np.sqrt(np.maximum(B2, 0.0))
        small = B < 1e-9
        Bs = np.where(small, 1e-9, B)
        inside = Bs <= self.Bmax
        Bc = np.minimum(Bs, self.Bmax)
        Hc, dHc = self._h_dh(Bc)
        H = np.where(inside, Hc, self.Hmax + (Bs - self.Bmax) * NU0)
        dH = np.where(inside, dHc, NU0)
        nu = np.where(small, self.nu_init, H / Bs)
        dnu = np.where(small, 0.0, (dH - H / Bs) / (2.0 * Bs * Bs))
        return nu, dnu

    def energy_density(self, B):
        """w(B) = int_0^B H dB  [J/m^3]."""
        B = np.abs(np.asarray(B, float))
        d = np.maximum(B - self.Bmax, 0.0)
        return np.where(B <= self.Bmax, self._w(np.minimum(B, self.Bmax)),
                        self._wmax + self.Hmax * d + 0.5 * NU0 * d * d)


class LinearMaterial:
    def __init__(self, mu_r: float, name: str = "linear"):
        self.mu_r, self.name = float(mu_r), name
        self.nu = NU0 / self.mu_r

    def nu_of_B2(self, B2):
        B2 = np.asarray(B2, float)
        return np.full(B2.shape, self.nu), np.zeros(B2.shape)

    def energy_density(self, B):
        return 0.5 * self.nu * np.asarray(B, float) ** 2


# ---------------------------------------------------------------------------
# elements
# ---------------------------------------------------------------------------
@dataclass
class Elements:
    """A set of P1 triangles with per-vertex (dof, sign) and precomputed geometry."""
    dof: np.ndarray        # (m, 3) int, -1 = Dirichlet
    sgn: np.ndarray        # (m, 3) float
    b: np.ndarray          # (m, 3)
    c: np.ndarray          # (m, 3)
    area: np.ndarray       # (m,)

    @classmethod
    def from_coords(cls, xe, ye, dof, sgn=None):
        b = np.stack([ye[:, 1] - ye[:, 2], ye[:, 2] - ye[:, 0], ye[:, 0] - ye[:, 1]], 1)
        c = np.stack([xe[:, 2] - xe[:, 1], xe[:, 0] - xe[:, 2], xe[:, 1] - xe[:, 0]], 1)
        area = 0.5 * (b[:, 0] * c[:, 1] - b[:, 1] * c[:, 0])
        if np.any(area <= 0):
            raise ValueError("degenerate or clockwise triangle in mesh")
        return cls(np.asarray(dof, int), np.ones(b.shape) if sgn is None else np.asarray(sgn, float),
                   b, c, area)

    @classmethod
    def concat(cls, parts):
        return cls(*[np.concatenate([getattr(p, k) for p in parts])
                     for k in ("dof", "sgn", "b", "c", "area")])

    def __len__(self):
        return len(self.area)

    def local(self, u: np.ndarray) -> np.ndarray:
        """Vertex values a (m, 3) for the dof vector u."""
        return np.where(self.dof >= 0, u[np.maximum(self.dof, 0)], 0.0) * self.sgn

    def flux_density(self, u):
        a = self.local(u)
        inv = 1.0 / (2.0 * self.area)
        return np.einsum("ti,ti->t", a, self.c) * inv, -np.einsum("ti,ti->t", a, self.b) * inv

    def scatter(self, f_local: np.ndarray, n_dof: int) -> np.ndarray:
        """Assemble element vertex contributions (m, 3) into a dof vector."""
        m = self.dof >= 0
        return np.bincount(self.dof[m], weights=(f_local * self.sgn)[m], minlength=n_dof)

    def matrix(self, Ke: np.ndarray, n_dof: int):
        """General (slow) assembly of full element matrices (m, 3, 3) into CSC."""
        rows = np.repeat(self.dof, 3, axis=1).ravel()
        cols = np.tile(self.dof, (1, 3)).ravel()
        vals = (Ke * self.sgn[:, :, None] * self.sgn[:, None, :]).ravel()
        m = (rows >= 0) & (cols >= 0)
        return sp.coo_matrix((vals[m], (rows[m], cols[m])), shape=(n_dof, n_dof)).tocsc()


_PI = np.array([0, 0, 0, 1, 1, 2])       # local index pairs (i <= j) of a symmetric 3x3 matrix
_PJ = np.array([0, 1, 2, 1, 2, 2])


class Assembler:
    """Fast repeated assembly of symmetric element matrices on a fixed mesh.

    The sparsity pattern of the upper triangle is computed once; every later
    assembly is a single ``bincount`` into that pattern.  ``upper(v6)`` takes
    the six independent entries (00, 01, 02, 11, 12, 22) of each element matrix.
    """

    def __init__(self, el: Elements, n_dof: int):
        self.n_dof = n_dof
        self.S6 = (el.b[:, _PI] * el.b[:, _PJ] + el.c[:, _PI] * el.c[:, _PJ]) / (4.0 * el.area[:, None])
        di, dj = el.dof[:, _PI], el.dof[:, _PJ]
        ok = (di >= 0) & (dj >= 0)
        r, c = np.minimum(di, dj)[ok], np.maximum(di, dj)[ok]
        # an off-diagonal local pair that lands on one dof contributes K_ij + K_ji
        w = (el.sgn[:, _PI] * el.sgn[:, _PJ])[ok] * np.where((r == c) & (_PI != _PJ)[None, :].repeat(len(el), 0)[ok], 2.0, 1.0)
        key = r.astype(np.int64) * n_dof + c
        uniq, self._inv = np.unique(key, return_inverse=True)
        self._ok, self._w = ok, w
        ur, uc = np.divmod(uniq, n_dof)
        self.indices = uc.astype(np.int32)
        self.indptr = np.concatenate([[0], np.cumsum(np.bincount(ur, minlength=n_dof))]).astype(np.int32)
        self.nnz = len(uniq)
        self.keys = uniq                 # sorted row * n_dof + col of the pattern entries

    @property
    def pattern(self):
        return sp.csr_matrix((np.ones(self.nnz), self.indices, self.indptr), shape=(self.n_dof, self.n_dof))

    def data(self, v6: np.ndarray) -> np.ndarray:
        return np.bincount(self._inv, weights=v6[self._ok] * self._w, minlength=self.nnz)

    def upper(self, v6: np.ndarray):
        return sp.csr_matrix((self.data(v6), self.indices, self.indptr), shape=(self.n_dof, self.n_dof))


class LinearSolver:
    """Direct solver for the symmetric positive definite FE systems.

    Uses Intel MKL Pardiso through the optional ``pypardiso`` package when it is
    installed (sparse Cholesky, symbolic analysis reused across Newton
    iterations), otherwise SciPy's SuperLU with a minimum-degree ordering of
    A + A^T.  Both are exact direct factorisations; the choice changes speed only.
    ``MOTORLAB_FEM_SOLVER=superlu`` forces the fallback.
    """
    backend = None

    @classmethod
    def pick_backend(cls):
        if cls.backend is None:
            cls.backend = "superlu"
            if os.environ.get("MOTORLAB_FEM_SOLVER", "").lower() != "superlu":
                try:
                    import pypardiso  # noqa: F401
                    cls.backend = "pardiso"
                except Exception:
                    pass
        return cls.backend

    _tls = None                           # one Pardiso handle per thread, reused across solves

    def __init__(self):
        self.kind = self.pick_backend()
        self._lu = None
        if self.kind == "pardiso":
            import threading
            if LinearSolver._tls is None:
                LinearSolver._tls = threading.local()
            st = LinearSolver._tls
            if getattr(st, "ps", None) is None or getattr(st, "pid", None) != os.getpid():
                import pypardiso
                st.ps, st.pattern, st.pid = pypardiso.PyPardisoSolver(mtype=2), None, os.getpid()
                # explicit parameters: minimum-degree ordering (the analysis is redone for
                # every rotor angle, and for these 2-D meshes it is 3x cheaper than nested
                # dissection at almost the same fill), default pivot perturbation for SPD
                for k, v in ((1, 1), (2, 0), (10, 8), (18, -1), (21, 1)):
                    st.ps.set_iparm(k, v)
            self._st = st

    def factor(self, U):
        """Factorise the matrix whose upper triangle (CSR, sorted) is ``U``."""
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


def _norm(v: np.ndarray) -> float:
    # not np.linalg.norm: a threaded BLAS call here leaves spinning threads that
    # slow the (also threaded) sparse factorisation that follows
    return float(np.sqrt(np.add.reduce(v * v)))


@dataclass
class SolveInfo:
    iterations: int
    converged: bool
    residual: float            # relative residual norm
    history: list


def solve_magnetostatic(el: Elements, n_dof: int, nu_lin: np.ndarray, f: np.ndarray,
                        materials=(), mat_index: np.ndarray | None = None,
                        u0: np.ndarray | None = None, tol: float = 1e-8, max_iter: int = 50,
                        assemble=None, S6: np.ndarray | None = None):
    """Solve  R(u) = K(u) u - f = 0.

    nu_lin    reluctivity per element for linear elements
    materials sequence of nonlinear materials (objects with nu_of_B2)
    mat_index per element: index into ``materials`` or -1 for linear elements
    f         load vector (n_dof,)
    assemble  optional callable v6 (m, 6) -> upper-triangular CSR matrix (a cached
              :class:`Assembler`); with it ``S6`` (m, 6) must be given
    Returns (u, nu, SolveInfo); nu is the converged reluctivity per element.
    """
    if assemble is None:
        asm = Assembler(el, n_dof)
        assemble, S6 = asm.upper, asm.S6
    lin = LinearSolver()
    masks = []
    if mat_index is not None:
        masks = [(np.flatnonzero(mat_index == k), m) for k, m in enumerate(materials)]
        masks = [(idx, m) for idx, m in masks if len(idx)]
    if not masks:
        u = lin.factor(assemble(nu_lin[:, None] * S6)).solve(f)
        lin.close()
        return u, nu_lin.copy(), SolveInfo(1, True, 0.0, [])
    inv_area = 1.0 / el.area
    valid = el.dof >= 0
    dofc = np.maximum(el.dof, 0)
    wgt = np.where(valid, el.sgn, 0.0)
    dof_flat = dofc.ravel()

    def state(u):
        a = u[dofc] * wgt
        a0, a1, a2 = a[:, 0], a[:, 1], a[:, 2]
        Sa = np.empty_like(a)
        Sa[:, 0] = S6[:, 0] * a0 + S6[:, 1] * a1 + S6[:, 2] * a2
        Sa[:, 1] = S6[:, 1] * a0 + S6[:, 3] * a1 + S6[:, 4] * a2
        Sa[:, 2] = S6[:, 2] * a0 + S6[:, 4] * a1 + S6[:, 5] * a2
        B2 = (a0 * Sa[:, 0] + a1 * Sa[:, 1] + a2 * Sa[:, 2]) * inv_area
        nu, dnu = nu_lin.copy(), np.zeros(len(nu_lin))
        for idx, m in masks:
            nu[idx], dnu[idx] = m.nu_of_B2(B2[idx])
        R = np.bincount(dof_flat, weights=(nu[:, None] * Sa * wgt).ravel(), minlength=n_dof) - f
        return Sa, nu, dnu, R

    fnorm = _norm(f) + 1e-300
    u = np.zeros(n_dof) if u0 is None else np.array(u0, float)
    Sa, nu, dnu, R = state(u)
    rn = _norm(R)
    hist = [rn / fnorm]
    conv = rn / fnorm < tol
    it = 0
    while not conv and it < max_iter:
        it += 1
        J6 = nu[:, None] * S6 + (2.0 * dnu * inv_area)[:, None] * (Sa[:, _PI] * Sa[:, _PJ])
        du = lin.factor(assemble(J6)).solve(-R)
        step = 1.0
        while True:
            trial = state(u + step * du)
            rn2 = _norm(trial[3])
            if rn2 < rn or step < 1e-4:
                break
            step *= 0.5
        if rn2 >= rn:            # stagnation at round-off level: no descent step exists
            break
        u = u + step * du
        Sa, nu, dnu, R = trial
        rn = rn2
        hist.append(rn / fnorm)
        conv = rn / fnorm < tol
    lin.close()
    return u, nu, SolveInfo(it, bool(conv), float(rn / fnorm), hist)
