"""Write the complete build package for a design into one folder."""
from __future__ import annotations

import csv
import json
from dataclasses import asdict
from pathlib import Path

from . import parts as P
from .diagram import connection_diagram_svg, profile_svg, winding_diagram_svg
from .dxf import write_dxf
from .guide import guide_html, guide_markdown
from .mesh import part_mesh, write_stl
from .plan import BuildOptions, resolve, winding_plan
from .profile import ProfileError
from .step import write_step


def build_package(design, outdir, options=None, cad: bool = True) -> dict:
    """Generate guide, diagrams, BOM and CAD files.  Returns a manifest dict
    (also written to ``build.json``) with the plan, the parts and every file."""
    inp = resolve(design)
    opt = BuildOptions.from_any(options)
    g = inp.geometry
    out = Path(outdir)
    out.mkdir(parents=True, exist_ok=True)
    plan = winding_plan(inp, opt)
    files: dict[str, str] = {}
    part_rows = []
    skipped = []

    if cad:
        cad_dir = out / "cad"
        cad_dir.mkdir(exist_ok=True)
        flats = [("stator_lamination", "stator lamination, cut from electrical steel",
                  lambda: P.stator_profile(g, opt.stator_bolt_holes)),
                 ("rotor_lamination", "rotor back iron (lamination or turning template)",
                  lambda: P.rotor_profile(g, opt.shaft_diameter_mm)),
                 ("magnet_fixture", "magnet spacing fixture, also cuttable from 3-5 mm acrylic",
                  lambda: P.magnet_fixture_profile(g, opt.fixture_clearance_mm, opt.fixture_wall_mm,
                                                   opt.magnet_block_width_mm))]
        for name, desc, make in flats:
            try:
                prof = make()
            except ProfileError as e:
                skipped.append({"name": name, "reason": str(e)})
                continue
            write_dxf(cad_dir / f"{name}.dxf", prof)
            (cad_dir / f"{name}.svg").write_text(profile_svg(prof, name.replace("_", " ")))
            w, h = prof.size()
            files[f"cad/{name}.dxf"] = (f"{desc}; {w:.2f} x {h:.2f} mm, cut length "
                                        f"{prof.cut_length():.0f} mm, units mm")
        for part in P.all_parts(g, inp.wspec, inp.winding.coil_span, asdict(opt)):
            write_step(cad_dir / f"{part.name}.step", part)
            write_stl(cad_dir / f"{part.name}.stl", part_mesh(part, opt.stl_tolerance_mm), part.name)
            part_rows.append(part.summary())
            sx, sy, sz = part.bbox()
            files[f"cad/{part.name}.step"] = f"{part.title} (exact solid)"
            files[f"cad/{part.name}.stl"] = (f"{part.title} for 3D printing, {sx:.1f} x {sy:.1f} x "
                                             f"{sz:.1f} mm" + (f", print {part.quantity}"
                                                               if part.quantity > 1 else ""))

    (out / "winding_diagram.svg").write_text(winding_diagram_svg(inp, plan))
    (out / "connection_diagram.svg").write_text(connection_diagram_svg(inp, plan))
    (out / "winding_guide.md").write_text(guide_markdown(inp, plan, files=files))
    (out / "winding_guide.html").write_text(guide_html(inp, plan, files=files))
    with open(out / "bom.csv", "w", newline="") as f:
        wr = csv.DictWriter(f, ["item", "quantity", "unit", "spec", "note"])
        wr.writeheader()
        wr.writerows(plan["bom"])
    manifest = {
        "name": inp.name, "outdir": str(out),
        "files": {"winding_guide.html": "printable step-by-step guide",
                  "winding_guide.md": "the same guide as Markdown",
                  "winding_diagram.svg": "stator cross-section with coil polarities",
                  "connection_diagram.svg": "connection schematic",
                  "bom.csv": "bill of materials", "build.json": "all of this as data", **files},
        "parts": part_rows, "skipped": skipped,
        "magnet": P.magnet_dimensions(g), "options": asdict(opt), "plan": plan,
    }
    (out / "build.json").write_text(json.dumps(manifest, indent=1, default=float))
    return manifest
