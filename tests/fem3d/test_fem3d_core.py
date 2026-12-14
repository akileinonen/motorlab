"""Building blocks of the 3-D solver: curves in H-form, tangents, meshes."""
import numpy as np
import pytest

from fem_helpers import make_machine
from motorlab.fem import MeshParams, BHCurve
from motorlab.fem.core import MU0
from motorlab.fem.mesh import build_spm_mesh
from motorlab.fem.motor import _bh_source
from motorlab.fem3d import HCurve, Material, ExtrudedMesh, graded_levels
from motorlab.fem3d.core import tet_geometry


@pytest.fixture(scope="module")
def curve():
    m = make_machine()
    return BHCurve.from_material(_bh_source(m.steel), 0.96)


def test_inverse_curve_is_exact(curve):
    """B(H) of the 3-D solver is the inverse of the 2-D solver's H(B) to round-off."""
    hc = HCurve(curve)
    H = np.concatenate([[0.0], np.logspace(-2, 6.5, 4000)])
    B, dB = hc.B_dB(H)
    assert np.allclose(curve.H_of_B(B), H, rtol=1e-11, atol=1e-9)
    e = 1e-5 * np.maximum(H[1:], 1.0)
    fd = (hc.B_dB(H[1:] + e)[0] - hc.B_dB(H[1:] - e)[0]) / (2 * e)
    assert np.allclose(dB[1:], fd, rtol=2e-4)
    assert np.all(np.diff(B) > 0)


def test_coenergy_is_integral_of_B(curve):
    hc = HCurve(curve)
    H = np.linspace(0, 3e4, 400001)
    B = hc.B_dB(H)[0]
    quad = np.concatenate([[0.0], np.cumsum(0.5 * (B[1:] + B[:-1]) * np.diff(H))])
    assert np.allclose(hc.coenergy(H), quad, rtol=1e-6, atol=1e-4)     # trapezoid rule


@pytest.mark.parametrize("laminated", [False, True])
def test_tangent_is_derivative_of_B(curve, laminated):
    """dB/dH = a I + b q q^T + c z z^T, and B = d(co-energy)/dH, for iron and lamination stacks."""
    rng = np.random.default_rng(1)
    n = 200
    H = rng.normal(size=(n, 3)) * np.logspace(1, 4.5, n)[:, None]
    idx = np.arange(n)
    hc = HCurve(curve)
    mu_z = 20 * MU0
    mat = Material(np.zeros(n), np.zeros((n, 3)), [] if laminated else [(idx, hc)],
                   [(idx, hc, mu_z)] if laminated else [])
    B, a, b, q, c = mat.evaluate(H)
    D = a[:, None, None] * np.eye(3) + b[:, None, None] * q[:, :, None] * q[:, None, :]
    D[:, 2, 2] += c
    for d in range(3):
        e = np.zeros(3)
        e[d] = 1.0
        h = 1e-4 * np.linalg.norm(H, axis=1)[:, None] * e
        fd = (mat.evaluate(H + h)[0] - mat.evaluate(H - h)[0]) / (2 * h[:, d:d + 1])
        assert np.allclose(D[:, :, d], fd, rtol=2e-4, atol=1e-9)
        w = (mat.coenergy_density(H + h, mat.evaluate(H + h)[0]) -
             mat.coenergy_density(H - h, mat.evaluate(H - h)[0])) / (2 * h[:, d])
        assert np.allclose(w, B[:, d], rtol=1e-5, atol=1e-7)
    if laminated:
        assert np.allclose(B[:, 2], mu_z * H[:, 2])
    else:
        assert np.allclose(np.cross(B, H), 0.0, atol=1e-9 * np.abs(B).max() * np.abs(H).max())


def test_graded_levels():
    z = graded_levels([0.0, 0.015, 0.017, 0.05], [0.015], 0.001, 0.6, 0.008)
    assert z[0] == 0.0 and z[-1] == 0.05 and np.all(np.diff(z) > 0)
    for b in (0.015, 0.017):
        assert np.min(np.abs(z - b)) < 1e-15
    d = np.diff(z)
    k = np.searchsorted(z, 0.015)
    assert d[k - 1] < 0.0016 and d.max() <= 0.008 * 1.3 and d[0] > 2 * d[k - 1]


def _faces(M, alpha):
    band = M.band(alpha)[0]
    d = np.concatenate([M.static.dof, band.dof])
    f = np.concatenate([d[:, [0, 1, 2]], d[:, [0, 1, 3]], d[:, [0, 2, 3]], d[:, [1, 2, 3]]])
    f.sort(axis=1)
    key = (f[:, 0].astype(np.int64) * M.n_dof + f[:, 1]) * M.n_dof + f[:, 2]
    return np.bincount(np.unique(key, return_counts=True)[1]), M.static.vol.sum() + band.vol.sum()


@pytest.mark.parametrize("shift", [None, [0, 1, 2, 3, 4], [0, -1, -2, -2, -1], [2, 1, 0, 1, 2]])
def test_mesh_is_conforming(shift):
    """Every interior face belongs to exactly two tetrahedra - straight and twisted rotors, any angle."""
    m = make_machine()
    m2 = build_spm_mesh(m.geom, m.winding, MeshParams.fast())
    z = np.linspace(0, 0.01, 5)
    M = ExtrudedMesh(m2, z, shift)
    r = np.hypot(m2.x, m2.y)
    exact = np.pi * (r.max() ** 2 - r.min() ** 2) / m2.n_sectors * 0.01
    ref = None
    for alpha in (0.0, 0.3 * m2.ring_pitch, -0.4 * m2.ring_pitch, 7.5 * m2.ring_pitch):
        cnt, vol = _faces(M, alpha)
        assert len(cnt) == 3 and cnt[0] == 0          # no face shared by three or more
        ref = ref if ref is not None else cnt[1]
        assert cnt[1] == ref                           # same number of boundary faces: no cracks
        assert abs(vol / exact - 1) < 1e-4             # chords instead of arcs
    # boundary faces: two caps plus inner and outer cylinder
    n_cap = len(m2.tri) + 2 * m2.N
    assert ref == 2 * n_cap + 2 * 2 * m2.N * 4


def test_tet_geometry():
    X = np.array([[[0, 0, 0], [1, 0, 0], [0, 2, 0], [0, 0, 3.0]]])
    G, V = tet_geometry(X)
    assert np.isclose(V[0], 1.0)
    assert np.allclose(G[0], [[-1, -0.5, -1 / 3], [1, 0, 0], [0, 0.5, 0], [0, 0, 1 / 3]])
