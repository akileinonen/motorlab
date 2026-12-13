"""DXF / STEP / STL writers, checked with independent readers where available
(ezdxf for DXF, Open CASCADE for STEP).  Those two are optional test
dependencies: ``pip install ezdxf cadquery-ocp``."""
import struct
from math import pi

import numpy as np
import pytest

from motorlab.buildkit import parts as P
from motorlab.buildkit.dxf import dxf_text, write_dxf
from motorlab.buildkit.mesh import (MeshError, extrude_mesh, mesh_is_watertight, mesh_volume,
                                 part_mesh, triangulate, write_stl)
from motorlab.buildkit.plan import resolve
from motorlab.buildkit.profile import Profile, circle_loop, polygon_loop, rounded_rect_loop
from motorlab.buildkit.step import step_text, write_step


def _profiles(design):
    g = resolve(design).geometry
    out = [P.stator_profile(g), P.rotor_profile(g), P.rotor_profile(g, rib_height=1.0)]
    try:
        out.append(P.magnet_fixture_profile(g))
    except Exception:
        pass
    return out


def _parts(design):
    inp = resolve(design)
    return P.all_parts(inp.geometry, inp.wspec, inp.winding.coil_span)


# ---------------------------------------------------------------- triangulation
def test_triangulate_square_with_holes():
    outer = [(0, 0), (10, 0), (10, 10), (0, 10)]
    holes = [[(1, 1), (3, 1), (3, 3), (1, 3)], [(6, 6), (8, 6), (8, 8), (6, 8)],
             [(6, 1), (8, 1), (8, 3), (6, 3)], [(4, 4), (5, 4), (5, 5), (4, 5)]]
    Pn, T = triangulate(outer, holes)
    u, v = Pn[T[:, 1]] - Pn[T[:, 0]], Pn[T[:, 2]] - Pn[T[:, 0]]
    a = 0.5 * np.abs(u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0])
    assert a.sum() == pytest.approx(100 - 3 * 4 - 1)
    cent = Pn[T].mean(axis=1)                       # no triangle may lie inside a hole
    for h in holes:
        (x0, y0), (x1, y1) = h[0], h[2]
        assert not np.any((cent[:, 0] > x0) & (cent[:, 0] < x1) & (cent[:, 1] > y0) & (cent[:, 1] < y1))


def test_triangulate_concave_comb_and_random_stars():
    comb = [(0, 0), (9, 0), (9, 5), (8, 5), (8, 1), (7, 1), (7, 5), (6, 5), (6, 1), (5, 1),
            (5, 5), (4, 5), (4, 1), (3, 1), (3, 5), (2, 5), (2, 1), (1, 1), (1, 5), (0, 5)]
    Pn, T = triangulate(comb)
    assert len(T) == len(comb) - 2
    rng = np.random.default_rng(7)
    for _ in range(25):
        n = int(rng.integers(5, 60))
        ang = np.sort(rng.uniform(0, 2 * pi, n))
        r = rng.uniform(2.0, 10.0, n)
        star = np.column_stack([r * np.cos(ang), r * np.sin(ang)])
        hole = 0.5 * np.column_stack([np.cos(np.linspace(0, 2 * pi, 9)[:-1]),
                                      np.sin(np.linspace(0, 2 * pi, 9)[:-1])])
        if np.diff(ang).max() > 2.5 or (2 * pi - ang[-1] + ang[0]) > 2.5:
            continue                                # origin might be outside: skip the hole case
        triangulate(star, [hole])                   # raises if the areas do not add up


def test_triangulate_rejects_hole_outside():
    with pytest.raises(MeshError):
        triangulate([(0, 0), (1, 0), (1, 1), (0, 1)], [[(5, 5), (6, 5), (6, 6), (5, 6)]])


# ---------------------------------------------------------------- STL
def test_stl_meshes_are_closed_and_have_the_right_volume(design):
    for part in _parts(design):
        for body in part.bodies:
            m = extrude_mesh(body.profile, body.z0, body.height, tol=0.02)
            assert mesh_is_watertight(m), part.name
            v = mesh_volume(m)
            # chords replace arcs: outer arcs lose a little, hole arcs gain a little
            assert v == pytest.approx(body.volume, rel=5e-3)
        fine = sum(mesh_volume(extrude_mesh(b.profile, b.z0, b.height, tol=0.0005))
                   for b in part.bodies)
        assert fine == pytest.approx(part.volume, rel=2e-4)


def test_stl_file_format(tmp_path):
    prof = Profile(rounded_rect_loop(20, 10, 2), [circle_loop(2)])
    m = extrude_mesh(prof, 0.0, 5.0)
    f = tmp_path / "a.stl"
    write_stl(f, m, "test")
    raw = f.read_bytes()
    n = struct.unpack("<I", raw[80:84])[0]
    assert n == len(m) and len(raw) == 84 + 50 * n
    rec = np.frombuffer(raw[84:], dtype=[("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")])
    np.testing.assert_allclose(rec["v"], m, atol=1e-5)
    # stored normals are unit length and match the right-hand rule of the vertices
    nrm = np.cross(rec["v"][:, 1] - rec["v"][:, 0], rec["v"][:, 2] - rec["v"][:, 0])
    nrm /= np.linalg.norm(nrm, axis=1, keepdims=True)
    np.testing.assert_allclose(rec["n"], nrm, atol=1e-4)
    assert rec["v"][:, :, 2].min() == 0.0 and rec["v"][:, :, 2].max() == 5.0


# ---------------------------------------------------------------- DXF
def test_dxf_structure_without_external_reader(design):
    for prof in _profiles(design):
        txt = dxf_text(prof)
        tokens = txt.split("\n")
        assert "AC1009" in tokens and tokens[-2] == "EOF"
        assert txt.count("POLYLINE") + txt.count("CIRCLE") >= len(prof.loops)
        n_vertex = tokens.count("VERTEX")
        n_segs = sum(len(l.segs) for l in prof.loops if l.circle() is None)
        assert n_vertex == n_segs


def test_dxf_read_back_with_ezdxf(design, tmp_path):
    ezdxf = pytest.importorskip("ezdxf")
    from ezdxf import path as ezpath
    for i, prof in enumerate(_profiles(design)):
        f = tmp_path / f"p{i}.dxf"
        write_dxf(f, prof)
        doc = ezdxf.readfile(f)
        assert not doc.audit().errors
        ents = list(doc.modelspace())
        assert len(ents) == len(prof.loops)
        areas, lengths = [], []
        for e in ents:
            if e.dxftype() == "POLYLINE":
                assert e.is_closed
            pts = np.array([(v.x, v.y) for v in ezpath.make_path(e).flattening(1e-4)])
            x, y = pts[:, 0], pts[:, 1]
            areas.append(abs(0.5 * (np.dot(x, np.roll(y, -1)) - np.dot(np.roll(x, -1), y))))
            lengths.append(np.hypot(*np.diff(np.vstack([pts, pts[:1]]), axis=0).T).sum())
        assert sorted(areas) == pytest.approx(sorted(abs(l.area()) for l in prof.loops), rel=1e-3)
        assert sum(lengths) == pytest.approx(prof.cut_length(), rel=1e-3)
        # bulges reproduce the exact arc radii and centres
        from ezdxf.math import bulge_to_arc
        loops = [l for l in prof.loops if l.circle() is None]
        polys = [e for e in ents if e.dxftype() == "POLYLINE"]
        for l, e in zip(loops, polys):
            vs = list(e.vertices)
            for i, sg in enumerate(l.segs):
                b = vs[i].dxf.get("bulge", 0.0)
                assert (abs(b) > 0) == sg.is_arc
                if sg.is_arc:
                    c, _, _, r = bulge_to_arc(vs[i].dxf.location, vs[(i + 1) % len(vs)].dxf.location, b)
                    assert r == pytest.approx(sg.radius, abs=1e-5)
                    assert (c.x, c.y) == pytest.approx(sg.center, abs=1e-4)
        layers = {e.dxf.layer for e in ents}
        assert layers <= {"OUTER", "INNER"} and "OUTER" in layers
        # outside contour is the largest loop
        outer = [e for e in ents if e.dxf.layer == "OUTER"]
        assert len(outer) == 1


# ---------------------------------------------------------------- STEP
def test_step_text_is_well_formed(design):
    for part in _parts(design):
        txt = step_text(part, timestamp="2026-01-01T00:00:00")
        assert txt.startswith("ISO-10303-21;") and txt.rstrip().endswith("END-ISO-10303-21;")
        assert txt.count("MANIFOLD_SOLID_BREP") == len(part.bodies)
        n_seg = sum(len(l.segs) for b in part.bodies for l in b.profile.loops)
        assert txt.count("ADVANCED_FACE") == n_seg + 2 * len(part.bodies)
        n_arc = sum(s.is_arc for b in part.bodies for l in b.profile.loops for s in l.segs)
        assert txt.count("CYLINDRICAL_SURFACE") == n_arc
        assert txt.count("=CIRCLE(") == 2 * n_arc
        # every reference points to a defined entity
        import re
        ids = {int(x) for x in re.findall(r"^#(\d+)=", txt, flags=re.M)}
        refs = {int(x) for x in re.findall(r"[(,]#(\d+)", txt)}
        assert refs <= ids
        assert step_text(part, timestamp="x") == step_text(part, timestamp="x")   # deterministic


def test_step_read_back_with_open_cascade(design, tmp_path):
    pytest.importorskip("OCP")
    from OCP.BRepCheck import BRepCheck_Analyzer
    from OCP.BRepGProp import BRepGProp
    from OCP.GProp import GProp_GProps
    from OCP.IFSelect import IFSelect_RetDone
    from OCP.STEPControl import STEPControl_Reader
    from OCP.TopAbs import TopAbs_FACE, TopAbs_SOLID
    from OCP.TopExp import TopExp_Explorer

    def count(shape, kind):
        ex, n = TopExp_Explorer(shape, kind), 0
        while ex.More():
            n += 1
            ex.Next()
        return n

    for part in _parts(design):
        f = tmp_path / f"{part.name}.step"
        write_step(f, part)
        rd = STEPControl_Reader()
        assert rd.ReadFile(str(f)) == IFSelect_RetDone
        rd.TransferRoots()
        shape = rd.OneShape()
        assert BRepCheck_Analyzer(shape).IsValid(), part.name
        assert count(shape, TopAbs_SOLID) == len(part.bodies)
        n_seg = sum(len(l.segs) for b in part.bodies for l in b.profile.loops)
        assert count(shape, TopAbs_FACE) == n_seg + 2 * len(part.bodies)
        vol, surf = GProp_GProps(), GProp_GProps()
        BRepGProp.VolumeProperties_s(shape, vol)
        BRepGProp.SurfaceProperties_s(shape, surf)
        assert vol.Mass() == pytest.approx(part.volume, rel=1e-7)        # positive: normals outward
        area = sum(2 * abs(b.profile.area()) + b.profile.cut_length() * b.height
                   for b in part.bodies)
        assert surf.Mass() == pytest.approx(area, rel=1e-7)
        c = vol.CentreOfMass()
        if len(part.bodies) == 1 and part.name in ("stator_core", "rotor_body", "magnet_fixture"):
            assert abs(c.X()) < 1e-6 and abs(c.Y()) < 1e-6
            assert c.Z() == pytest.approx(0.5 * part.bodies[0].height)
