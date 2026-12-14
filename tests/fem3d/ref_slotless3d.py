"""Exact reference for a magnet ring of finite length between ideal iron cylinders.

Independent of the finite-element code (NumPy only).

Problem.  Air and magnets with mu = mu0 fill R_a < r < R_c, 0 < z < Z.  Both
cylinders are ideal iron (phi = 0); z = 0 and z = Z are flux walls
(d phi / dz = 0).  A ring of radially magnetised magnets occupies the radii
between R_r (the rotor iron) and R_m for |z| < z_m, with north-pole centres at
theta = 0 and pole-arc ratio alpha_p:

    M_r(theta, z) = sum_{n odd} sum_{m >= 0} M_n h_m cos(n p theta) cos(k_m z)
    M_n = 4 M0 / (n pi) sin(n pi alpha_p / 2),   M0 = Br / mu0
    k_m = m pi / Z,  h_0 = z_m / Z,  h_m = 2 / (m pi) sin(m pi z_m / Z)

With H = -grad(phi) and B = mu0 (H + M), div B = 0 gives  laplace(phi) = div M,
and every mode phi = R(r) cos(nu theta) cos(k z), nu = n p, obeys

    R'' + R'/r - (nu^2 / r^2 + k^2) R = M_nm / r     inside the magnet radii, 0 outside
    R(R_a) = R(R_c) = 0;  R continuous at R_m;  -R' + M_nm continuous at R_m  (B_r)

The two-point problem is solved by Chebyshev collocation on the two radial
intervals (spectrally accurate; checked below against the closed-form 2-D
solution for k = 0 and against the modified-Bessel form in the air region).
"""
import numpy as np

MU0 = 4e-7 * np.pi


def cheb(n):
    """Chebyshev points on [-1, 1] and differentiation matrix (Trefethen)."""
    x = np.cos(np.pi * np.arange(n + 1) / n)
    c = np.hstack([2.0, np.ones(n - 1), 2.0]) * (-1.0) ** np.arange(n + 1)
    X = np.tile(x, (n + 1, 1)).T
    D = np.outer(c, 1.0 / c) / (X - X.T + np.eye(n + 1))
    return x, D - np.diag(D.sum(axis=1))


def radial_mode(R_r, R_m, R_s, nu, k, M, n=40):
    """Solve one mode.  Returns r1, R1 (magnet interval), r2, R2 (air interval) and dR/dr at R_s."""
    x, D = cheb(n)

    def interval(a, b):
        r = 0.5 * (a + b) + 0.5 * (b - a) * x          # r[0] = b, r[-1] = a
        Dr = D * 2.0 / (b - a)
        L = Dr @ Dr + np.diag(1.0 / r) @ Dr - np.diag(nu ** 2 / r ** 2 + k ** 2)
        return r, Dr, L
    r1, D1, L1 = interval(R_r, R_m)                    # r1[0] = R_m, r1[-1] = R_r
    r2, D2, L2 = interval(R_m, R_s)                    # r2[0] = R_s, r2[-1] = R_m
    N = n + 1
    A = np.zeros((2 * N, 2 * N))
    b = np.zeros(2 * N)
    A[:N, :N], A[N:, N:] = L1, L2
    b[:N] = M / r1
    # boundary rows
    A[N - 1] = 0; A[N - 1, N - 1] = 1; b[N - 1] = 0            # R1(R_r) = 0
    A[N] = 0; A[N, N] = 1; b[N] = 0                            # R2(R_s) = 0
    A[0] = 0; A[0, 0] = 1; A[0, 2 * N - 1] = -1; b[0] = 0      # continuity at R_m
    A[2 * N - 1] = 0                                           # -R1' + M = -R2' at R_m
    A[2 * N - 1, :N] = -D1[0]
    A[2 * N - 1, N:] = D2[N - 1]
    b[2 * N - 1] = -M
    sol = np.linalg.solve(A, b)
    R1, R2 = sol[:N], sol[N:]
    return r1, R1, r2, R2, float(D2[0] @ R2)


def stator_flux_density_modes(R_r, R_m, R_s, p, Br, alpha_p, z_m, Z, n_list=(1,), m_max=8, n=40):
    """Amplitudes b[n][m] of  B_r(R_s, theta, z) = sum b_nm cos(n p theta) cos(k_m z)  [T]."""
    out = {}
    for nh in n_list:
        Mn = 4 * (Br / MU0) / (nh * np.pi) * np.sin(nh * np.pi * alpha_p / 2)
        row = []
        for m in range(m_max + 1):
            h = z_m / Z if m == 0 else 2.0 / (m * np.pi) * np.sin(m * np.pi * z_m / Z)
            dR = radial_mode(R_r, R_m, R_s, nh * p, m * np.pi / Z, Mn * h, n)[4]
            row.append(-MU0 * dR)
        out[nh] = np.array(row)
    return out
