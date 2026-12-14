"""Post-processing of 3-D solutions: point sampling, flux lines, statistics, slices, VTK export."""
import base64
import xml.etree.ElementTree as ET

import numpy as np
import pytest

from fem_helpers import make_machine
from motorlab.fem import MeshParams
from motorlab.fem.mesh import MAGNET, STATOR_IRON, P_TOOTH
from motorlab.fem3d import MotorFEM3D, post


@pytest.fixture(scope="module")
def solved():
    m = make_machine()
    f = MotorFEM3D(m, MeshParams.fast())
    a = f.d_axis_angle() + 0.05
    sol = f.solve(a, f.dq_currents(a, 0.0, 10.0))
    return f, sol, post.FieldFrame.from_solution(sol)


def test_sampler_reproduces_the_field_in_the_magnets(solved):
    """In the magnets the field is smooth, so the nodal interpolation must agree with the
    element values at the element centroids (stator frame, rotor turned to its angle)."""
    f, sol, fr = solved
    S = post.FieldSampler(f, fr)
    idx = np.flatnonzero(f.region == MAGNET)[::53]
    P = post._rot(f.mesh.t_centroid[idx], sol.alpha)
    Bel = post._rot(fr.Bv[idx].astype(float), sol.alpha)
    Bs, ok = S.B(P)
    assert ok.all()
    err = np.linalg.norm(Bs - Bel, axis=1)
    assert np.median(err) < 0.05 * np.median(np.linalg.norm(Bel, axis=1))


def test_sampler_symmetries(solved):
    """Mirror plane: B_z is odd in z, the in-plane field even.  Antiperiodic sector: the
    field one sector on is the rotated field with the sector's sign."""
    f, sol, fr = solved
    S = post.FieldSampler(f, fr)
    rng = np.random.default_rng(1)
    g = f.geom
    r = rng.uniform(g.R_r + 1e-4, g.R_s + 0.004, 40)
    th = rng.uniform(0, 2 * np.pi, 40)
    z = rng.uniform(0.001, 0.014, 40)
    P = np.column_stack([r * np.cos(th), r * np.sin(th), z])
    B, ok = S.B(P)
    Bm, _ = S.B(P * [1, 1, -1])
    assert ok.all()
    assert np.allclose(Bm, B * [1, 1, -1], atol=1e-12)
    sa, sg = f.mesh2.sector_angle, float(f.mesh2.sector_sign)
    B2, _ = S.B(post._rot(P, sa))
    assert np.allclose(B2, sg * post._rot(B, sa), atol=1e-9)
    assert not S.B(np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]]))[1].any()        # inside the bore, far outside


def test_flux_lines_follow_the_field_and_close(solved):
    """Lines seeded at mid-stack stay in the mirror plane and close on themselves; every
    line's tangent is along the sampled field."""
    f, sol, fr = solved
    S = post.FieldSampler(f, fr)
    seeds = post.seed_points(f, sol.alpha)
    assert 20 < len(seeds) <= 90
    lines = post.trace_lines(S, seeds)
    assert len(lines) == len(seeds)
    mid = [ln for ln, s in zip(lines, seeds) if s[2] == 0.0]
    assert len(mid) == 4 * f.p
    assert max(np.abs(ln["points"][:, 2]).max() for ln in mid) < 1e-12
    assert np.mean([ln["closed"] for ln in mid]) > 0.9
    R = f.geom.outer_radius
    for ln in lines[::5]:
        P = ln["points"]
        assert np.linalg.norm(np.diff(P, axis=0), axis=1).max() < 0.08 * R       # no jumps
        mids = 0.5 * (P[1:] + P[:-1])
        B, ok = S.B(mids)
        t = np.diff(P, axis=0)
        cos = np.einsum("ij,ij->i", t, B) / (np.linalg.norm(t, axis=1) * np.linalg.norm(B, axis=1) + 1e-300)
        inner = slice(1, -2 if ln["closed"] else None)                              # the closing chord is not a field step
        assert np.median(np.abs(cos[inner][ok[inner]])) > 0.99
    # a line through a tooth links a coil: somewhere along it the field is iron-level
    assert max(ln["b"].max() for ln in mid) > 1.0


def test_flux_lines_end_where_the_field_is_too_weak_to_follow(solved):
    """No line is followed below the cutoff, so none wanders through the far air region;
    the leakage lines above the stack end are still drawn, and cutoff=0 traces on."""
    f, sol, fr = solved
    S = post.FieldSampler(f, fr)
    seeds = post.seed_points(f, sol.alpha)
    Bs, ok = S.B(seeds)
    b_ref = np.linalg.norm(Bs[ok], axis=1).max()
    lines = post.trace_lines(S, seeds)
    full = post.trace_lines(S, seeds, cutoff=0.0)
    zs = 0.5 * f.geom.stack_length
    R = f.geom.outer_radius
    assert len(lines) == len(full) == len(seeds)     # no line is lost
    assert sum(ln["closed"] for ln in lines) == sum(ln["closed"] for ln in full)
    live = lines
    assert min(ln["b"].min() for ln in live) >= post.LINE_CUTOFF * b_ref
    zmax = max(np.abs(ln["points"][:, 2]).max() for ln in live)
    zmax_full = max(np.abs(ln["points"][:, 2]).max() for ln in full)
    assert zmax < zs + 0.5 * R                      # stays near the motor
    assert zmax <= zmax_full + 1e-12
    assert min(ln["b"].min() for ln in full) < post.LINE_CUTOFF * b_ref    # the cutoff does act
    # real end leakage is kept: lines seeded beyond the stack end are still drawn there
    above = [ln for ln, s in zip(lines, seeds) if abs(s[2]) > zs]
    assert above and np.mean([len(ln["points"]) > 5 for ln in above]) > 0.8
    # a cut line is the start of the full line: nothing else about the trace changed
    for a, b in zip(lines[::7], full[::7]):
        if not a["closed"] and not b["closed"] and len(a["points"]) > 2:
            d = np.linalg.norm(b["points"][:, None, :] - a["points"][None, :, :], axis=2).min(axis=0)
            assert d.max() < 1.01 * R / 90       # one step: the two keep alternate points


def test_region_statistics_and_slices_are_the_element_values(solved):
    f, sol, fr = solved
    rows = {r["region"]: r for r in post.region_stats(f, fr)}
    assert {"Tooth bodies", "Tooth tips", "Stator yoke", "End laminations (last layer)", "Rotor yoke", "Magnets"} <= set(rows)
    for r in rows.values():
        assert 0 < r["B_mean"] <= r["B_p99"] <= r["B_max"] and r["mu_r_min"] >= 1.0
    body = f.part == P_TOOTH
    V = f.static.vol
    assert rows["Tooth bodies"]["B_mean"] == pytest.approx(np.sum(sol.B[body] * V[body]) / V[body].sum(), rel=1e-5)
    assert rows["Tooth bodies"]["volume_m3"] == pytest.approx(f.n_sec * 2 * V[body].sum(), rel=1e-9)
    assert rows["Magnets"]["mu_r_min"] == pytest.approx(f.machine.magnet.mu_r, rel=1e-4)
    sv = post.slice_values(f, fr)
    M = f.mesh
    nt = len(f.mesh2.tri)
    assert sv["b"].shape == (M.nlay, nt) == sv["region"].shape
    # volume-weighted mean of the slice values over the stator iron equals the element mean
    cellV = np.bincount(M.t_lay * nt + M.t_tri, weights=V, minlength=M.nlay * nt).reshape(M.nlay, nt)
    st = sv["region"] == STATOR_IRON
    sel = f.region == STATOR_IRON
    assert np.sum(sv["b"][st] * cellV[st]) / cellV[st].sum() == pytest.approx(np.sum(sol.B[sel] * V[sel]) / V[sel].sum(), rel=1e-5)
    assert (sv["region"][-1] == 0).all()                                            # top layer is air
    geo = post.slice_geometry(f)
    assert len(geo["x"]) == f.mesh2.n_nodes and len(geo["z"]) == M.nlev and geo["mirror"]


def test_surface_carries_h_and_permeability(solved):
    f, sol, fr = solved
    p = f.field_surface(fr, (0.0, np.pi / 2))["parts"]
    assert set(p["stator"]) >= {"pos", "b", "h", "mu_r", "tri", "tri_mid"}
    assert p["magnet"]["mu_r"].min() == pytest.approx(f.machine.magnet.mu_r, rel=1e-3)
    assert p["stator"]["mu_r"].max() > 500 and p["stator"]["h"].min() >= 0


def test_vtu_export_round_trip(solved, tmp_path):
    """The file is valid VTK XML and holds exactly the mesh and the element fields."""
    f, sol, fr = solved
    info = post.write_vtu(f, fr, tmp_path / "field.vtu")
    root = ET.parse(tmp_path / "field.vtu").getroot()
    assert root.attrib["type"] == "UnstructuredGrid" and root.attrib["header_type"] == "UInt32"
    piece = root.find("./UnstructuredGrid/Piece")
    n_pts, n_cells = int(piece.attrib["NumberOfPoints"]), int(piece.attrib["NumberOfCells"])
    assert (n_pts, n_cells) == (info["points"], info["cells"]) == (f.mesh2.n_nodes * f.mesh.nlev, len(f.static.vol))

    def read(el, dtype):
        raw = base64.b64decode(el.text)
        n = int(np.frombuffer(raw[:4], "<u4")[0])
        assert n == len(raw) - 4
        return np.frombuffer(raw[4:], dtype)
    arrays = {a.attrib.get("Name", "points"): a for a in piece.iter("DataArray")}
    X = read(arrays["points"], "<f4").reshape(-1, 3)
    conn = read(arrays["connectivity"], "<i4").reshape(-1, 4)
    assert len(X) == n_pts and conn.max() == n_pts - 1
    assert (read(arrays["types"], "u1") == 10).all() and read(arrays["offsets"], "<i4")[-1] == 4 * n_cells
    P = X[conn].astype(float)
    vol = np.abs(np.einsum("ij,ij->i", P[:, 1] - P[:, 0], np.cross(P[:, 2] - P[:, 0], P[:, 3] - P[:, 0]))) / 6
    assert np.allclose(vol, f.static.vol, rtol=2e-3, atol=1e-15)                  # float32 coordinates
    B = read(arrays["B"], "<f4").reshape(-1, 3)
    assert np.allclose(np.linalg.norm(B, axis=1), sol.B, rtol=1e-5, atol=1e-7)    # rotation keeps |B|
    assert np.allclose(read(arrays["B_magnitude"], "<f4"), sol.B, rtol=1e-5, atol=1e-7)
    assert (read(arrays["region"], "<i4") == f.region).all()
    st = ~f.mesh2.elem_rotor[f.mesh.t_tri]
    assert np.allclose(B[st], sol.Bv[st], rtol=1e-5, atol=1e-7)                   # stator elements are not rotated
