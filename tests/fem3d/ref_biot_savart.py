"""Biot-Savart field of the winding model in free space (independent reference, NumPy only).

Current density of one coil with N turns carrying i, wound around the teeth
between slot ``slot_in`` and slot ``slot_out`` (see docs/FEM3D.md):

* go side: the +theta half of slot_in, theta_a < theta < theta_a + tt(r); return side: the
  -theta half of slot_out, theta_b - tt(r) < theta < theta_b; tt(r) = tau_s/2 - asin(w_t / 2r),
  radii between the slot top and bottom.  J_z = +- N i / A, A = int r tt dr.
* |z| <= z1: straight bars.  z1 < |z| < z2: the bars fade linearly, J_z g(z), and the end turn
  J_theta = t(r, theta) dg/dz closes the turns, with the stream function
  t = -N i r tt / A (u_go - u_return), u = fraction of the side crossed (0 before, 1 after).

B(x) = mu0 / 4 pi  int J x (x - x') / |x - x'|^3 dV'   by the midpoint rule.
"""
import numpy as np

MU0 = 4e-7 * np.pi


def winding_field(points, coils, N, current, Qs, tooth_width, r_top, r_bot, z1, z2,
                  nr=24, nth=40, nz=120):
    """B (n, 3) at ``points`` (n, 3) for coils [(sign, slot_in, slot_out)] of one phase."""
    tau = 2 * np.pi / Qs
    r_lo, r_hi = sorted((r_top, r_bot))

    def tt(r):
        return tau / 2 - np.arcsin(tooth_width / (2 * r))
    xg, wg = np.polynomial.legendre.leggauss(32)
    rq = 0.5 * (r_lo + r_hi) + 0.5 * (r_hi - r_lo) * xg
    A = 0.5 * (r_hi - r_lo) * np.sum(wg * rq * tt(rq))
    r = r_lo + (np.arange(nr) + 0.5) * (r_hi - r_lo) / nr
    z = -z2 + (np.arange(nz) + 0.5) * 2 * z2 / nz
    g = np.clip((z2 - np.abs(z)) / (z2 - z1), 0.0, 1.0)
    dg = np.where((np.abs(z) > z1) & (np.abs(z) < z2), -np.sign(z) / (z2 - z1), 0.0)
    B = np.zeros_like(points)
    for sign, s_in, s_out in coils:
        th_a = s_in * tau
        th_b = th_a + ((s_out - s_in) % Qs) * tau
        th = th_a + (np.arange(nth) + 0.5) * (th_b - th_a) / nth
        R, T, Z = np.meshgrid(r, th, z, indexing="ij")
        w = tt(R)
        u = np.clip((T - th_a) / w, 0, 1) - np.clip((T - (th_b - w)) / w, 0, 1)
        in_go = (T < th_a + w)
        in_ret = (T > th_b - w)
        Jz = sign * N * current / A * (in_go.astype(float) - in_ret.astype(float)) * g[None, None, :]
        t = -sign * N * current * R * w / A * u
        Jt = t * dg[None, None, :]
        dV = R * ((r_hi - r_lo) / nr) * ((th_b - th_a) / nth) * (2 * z2 / nz)
        src = np.stack([R * np.cos(T), R * np.sin(T), Z], -1).reshape(-1, 3)
        J = np.stack([-Jt * np.sin(T), Jt * np.cos(T), Jz], -1).reshape(-1, 3) * dV.reshape(-1, 1)
        keep = np.abs(J).sum(axis=1) > 0
        src, J = src[keep], J[keep]
        for k, x in enumerate(points):
            d = x[None, :] - src
            B[k] += MU0 / (4 * np.pi) * np.sum(np.cross(J, d) / (np.einsum("ij,ij->i", d, d) ** 1.5)[:, None], axis=0)
    return B
