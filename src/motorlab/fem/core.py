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

    @classmethod
    def from_material(cls, mat, stacking: float = 1.0, B_max: float = 3.0, n: int = 301):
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
        H = np.where(inside, self._h(Bc), self.Hmax + (Bs - self.Bmax) * NU0)
        dH = np.where(inside, self._dh(Bc), NU0)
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
        rows = np.repeat(self.dof, 3, axis=1).ravel()
        cols = np.tile(self.dof, (1, 3)).ravel()
        vals = (Ke * self.sgn[:, :, None] * self.sgn[:, None, :]).ravel()
        m = (rows >= 0) & (cols >= 0)
        return sp.coo_matrix((vals[m], (rows[m], cols[m])), shape=(n_dof, n_dof)).tocsc()


@dataclass
class SolveInfo:
    iterations: int
    converged: bool
    residual: float            # relative residual norm
    history: list


def solve_magnetostatic(el: Elements, n_dof: int, nu_lin: np.ndarray, f: np.ndarray,
                        materials=(), mat_index: np.ndarray | None = None,
                        u0: np.ndarray | None = None, tol: float = 1e-8, max_iter: int = 50):
    """Solve  R(u) = K(u) u - f = 0.

    nu_lin    reluctivity per element for linear elements
    materials sequence of nonlinear materials (objects with nu_of_B2)
    mat_index per element: index into ``materials`` or -1 for linear elements
    f         load vector (n_dof,)
    Returns (u, nu, SolveInfo); nu is the converged reluctivity per element.
    """
    S = (el.b[:, :, None] * el.b[:, None, :] + el.c[:, :, None] * el.c[:, None, :]) \
        / (4.0 * el.area[:, None, None])
    masks = []
    if mat_index is not None:
        masks = [(np.flatnonzero(mat_index == k), m) for k, m in enumerate(materials)]
        masks = [(idx, m) for idx, m in masks if len(idx)]
    if not masks:
        K = el.matrix(nu_lin[:, None, None] * S, n_dof)
        u = splu(K).solve(f)
        return u, nu_lin.copy(), SolveInfo(1, True, 0.0, [])

    def state(u):
        a = el.local(u)
        Sa = np.einsum("tij,tj->ti", S, a)
        B2 = np.einsum("ti,ti->t", a, Sa) / el.area
        nu, dnu = nu_lin.copy(), np.zeros(len(nu_lin))
        for idx, m in masks:
            nu[idx], dnu[idx] = m.nu_of_B2(B2[idx])
        return Sa, nu, dnu, el.scatter(nu[:, None] * Sa, n_dof) - f

    u = np.zeros(n_dof) if u0 is None else np.array(u0, float)
    fnorm = np.linalg.norm(f) + 1e-300
    Sa, nu, dnu, R = state(u)
    rn = np.linalg.norm(R)
    hist = [rn / fnorm]
    conv = rn / fnorm < tol
    it = 0
    while not conv and it < max_iter:
        it += 1
        Je = nu[:, None, None] * S + (2.0 * dnu / el.area)[:, None, None] * Sa[:, :, None] * Sa[:, None, :]
        du = splu(el.matrix(Je, n_dof)).solve(-R)
        step = 1.0
        while True:
            trial = state(u + step * du)
            rn2 = np.linalg.norm(trial[3])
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
    return u, nu, SolveInfo(it, bool(conv), float(rn / fnorm), hist)
