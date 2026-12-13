"""Diagrams, guide rendering, the build package and the command line."""
import csv
import json
import xml.etree.ElementTree as ET

import pytest

from motorlab.buildkit import (build_package, connection_diagram_svg, guide_html, guide_markdown,
                            winding_diagram_svg, winding_plan)
from motorlab.buildkit.cli import main
from motorlab.buildkit.diagram import PHASE_COLORS, _coil_side_positions, loop_path
from motorlab.buildkit.plan import resolve
from motorlab.buildkit.profile import circle_loop

from build_helpers import make_design

SVG = "{http://www.w3.org/2000/svg}"


def test_winding_diagram_marks_every_coil_side_with_the_right_polarity(design):
    inp = resolve(design)
    plan = winding_plan(design)
    svg = winding_diagram_svg(design, plan)
    root = ET.fromstring(svg)                                   # well-formed XML
    n_coils = len(inp.winding.coils)
    sides = _coil_side_positions(inp, plan)
    assert len(sides) == 2 * n_coils
    # dots (towards the viewer) are exactly the simulator's positive conductors
    C = inp.winding.conductor_matrix()
    for s in sides:
        assert (C[s["phase"], s["slot"]] > 0) == s["toward_viewer"] or abs(C[s["phase"], s["slot"]]) != 1
    assert sum(s["toward_viewer"] for s in sides) == n_coils
    # one ring per coil side in its phase colour, plus the legend
    rings = [c for c in root.iter(SVG + "circle") if c.get("fill") == "#fff"
             and c.get("stroke") in PHASE_COLORS]
    assert len(rings) == 2 * n_coils
    texts = [t.text for t in root.iter(SVG + "text")]
    for ph in plan["phases"]:
        for p in ph["paths"]:
            for c in p["coils"]:
                assert c["id"] in texts
    for k in range(1, inp.winding.Qs + 1):
        assert str(k) in texts
    assert texts.count("START") == texts.count("END") == 3 * plan["summary"]["parallel_paths"]
    # coil sides are drawn inside their slots
    from build_helpers import point_in_profile
    from motorlab.buildkit.parts import stator_profile
    prof = stator_profile(inp.geometry)
    assert not any(point_in_profile(prof, s["x"], s["y"]) for s in sides)


def test_connection_diagram_lists_every_coil(design):
    plan = winding_plan(design)
    root = ET.fromstring(connection_diagram_svg(design, plan))
    texts = [t.text for t in root.iter(SVG + "text")]
    ids = [c["id"] for ph in plan["phases"] for p in ph["paths"] for c in p["coils"]]
    for i in ids:
        assert texts.count(i) == 1
    boxes = [r for r in root.iter(SVG + "rect") if r.get("rx") == "6"]
    assert len(boxes) == len(ids)
    assert ("star point" in texts) == (plan["connection"]["type"] == "star")


def test_svg_arc_flags():
    d = loop_path(circle_loop(10.0), 2.0, 100.0, 100.0)
    assert d.startswith("M120 100") and d.count("A20 20 0") == 2 and d.endswith("Z")
    # counter-clockwise in a y-up frame is sweep-flag 0 on a y-down screen
    assert "A20 20 0 0 0 80 100" in d


def test_guides_render(design):
    plan = winding_plan(design)
    md = guide_markdown(design, plan)
    html = guide_html(design, plan)
    assert md.startswith("# Winding guide")
    for st in plan["steps"]:
        assert st["title"] in md and st["title"] in html
    assert md.count("- [ ] Coil ") == plan["summary"]["coils_total"]
    assert html.count("<svg") == 2 and html.rstrip().endswith("</html>")
    assert "Bill of materials" in html and "Resistance check values" in md


def test_build_package_writes_everything(tmp_path):
    d = make_design("outer", 12, 14)
    man = build_package(d, tmp_path / "out")
    out = tmp_path / "out"
    for name in man["files"]:
        assert (out / name).is_file() and (out / name).stat().st_size > 100, name
    assert {"cad/stator_lamination.dxf", "cad/rotor_lamination.dxf", "cad/magnet_fixture.dxf",
            "cad/stator_core.step", "cad/stator_core.stl", "cad/rotor_body.step",
            "cad/magnet_fixture.stl", "cad/coil_former_core.step", "cad/coil_former_cheek.stl",
            "cad/stator_holder.step", "winding_guide.html", "bom.csv"} <= set(man["files"])
    saved = json.loads((out / "build.json").read_text())
    assert saved["plan"]["summary"]["slots"] == 12
    assert {p["name"] for p in saved["parts"]} >= {"stator_core", "rotor_body", "magnet_fixture"}
    rows = list(csv.DictReader(open(out / "bom.csv")))
    assert len(rows) == len(man["plan"]["bom"]) and rows[0]["item"] == "Enamelled copper wire"
    for f in ("winding_diagram.svg", "connection_diagram.svg", "cad/stator_lamination.svg"):
        ET.parse(out / f)
    nocad = build_package(d, tmp_path / "nocad", cad=False)
    assert not (tmp_path / "nocad" / "cad").exists() and nocad["parts"] == []


def test_package_skips_parts_that_cannot_exist(tmp_path):
    d = make_design("inner", 12, 10, magnet_arc_ratio=1.0)
    man = build_package(d, tmp_path)
    assert [s["name"] for s in man["skipped"]] == ["magnet_fixture"]
    assert "cad/magnet_fixture.dxf" not in man["files"]
    assert (tmp_path / "cad" / "rotor_body.step").is_file()


def test_cli(tmp_path, capsys):
    f = tmp_path / "d.json"
    f.write_text(json.dumps(make_design("inner", 12, 10)))
    assert main([str(f)]) == 0
    plan = json.loads(capsys.readouterr().out)
    assert plan["summary"]["poles"] == 10
    assert main([str(f), "--out", str(tmp_path / "b"), "--naming", "UVW",
                 "--options", '{"lead_length": 0.3}']) == 0
    res = json.loads(capsys.readouterr().out)
    assert set(res["line_to_line_ohm"]) == {"U-V", "V-W", "W-U"}
    assert (tmp_path / "b" / "cad" / "stator_lamination.dxf").is_file()
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps(make_design("inner", 12, 10, parallel_paths=5)))
    assert main([str(bad)]) == 2
    assert "error" in json.loads(capsys.readouterr().out)
    assert main([str(tmp_path / "missing.json")]) == 2
