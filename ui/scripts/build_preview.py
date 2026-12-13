#!/usr/bin/env python3
"""Build the static web preview (no Python server needed) into ui/preview/.

    cd ui && npm run build && python scripts/build_preview.py

The preview page runs the real motorlab package in the browser through
Pyodide and falls back to results precomputed here for the presets.
"""
from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

UI = Path(__file__).resolve().parents[1]
ROOT = UI.parent
sys.path.insert(0, str(UI / "server"))
sys.path.insert(0, str(ROOT / "src"))
import api  # noqa: E402

PYODIDE_URL = "https://cdn.jsdelivr.net/pyodide/v0.27.7/full/"
SEARCH = ("motorlab is an electric motor design tool for brushless permanent-magnet motors. "
          "Edit slots, poles, magnets and winding, see the motor in 3D with phase-coloured coils, "
          "follow a hand-winding guide, and read plots of back-EMF, torque, air-gap field and efficiency maps. "
          "Dark three-pane engineering interface; a BLDC / PMSM motor calculator and simulator.")


def main():
    static = UI / "server" / "static"
    out = UI / "preview"
    if not (static / "index.html").is_file():
        sys.exit("build the UI first: npm run build")
    shutil.rmtree(out, ignore_errors=True)
    shutil.copytree(static, out)

    presets = {}
    for p in api.PRESETS:
        d = p["design"]
        ev = api.evaluate(d)
        speed = 0.6 * ev["drive"]["no_load_speed_rpm"]
        torque = 0.3 * ev["parameters"]["kt_Nm_per_Apeak"] * d["drive"]["i_max"]
        presets[p["name"]] = {
            "evaluate": ev,
            "waveforms": api.waveforms(d),
            "field": api.field(d),
            "efficiency_map": api.efficiency_map(d),
            "operating_point": api.operating_point(d, speed, torque_Nm=torque),
        }
    python = {"server/api.py": (UI / "server" / "api.py").read_text()}
    # ship exactly the core modules the bridge loaded while computing the above
    for name, mod in sorted(sys.modules.items()):
        f = getattr(mod, "__file__", None)
        if name.split(".")[0] == "motorlab" and f:
            python["src/" + Path(f).resolve().relative_to(ROOT / "src").as_posix()] = Path(f).read_text()
    data = {"pyodide_url": PYODIDE_URL, "catalog": api.catalog(), "combos": api.combos(72, 80),
            "presets": presets, "python": python}
    (out / "preview.json").write_text(json.dumps(data, separators=(",", ":"), allow_nan=False))

    html = (out / "index.html").read_text()
    html = html.replace("<title>motorlab</title>",
                        "<title>motorlab motor design</title>\n"
                        f'    <meta name="claude:search" content="{SEARCH}">\n'
                        "    <script>window.__MOTORLAB_PREVIEW__ = true;</script>")
    html = "<!DOCTYPE html>" + html[html.index("\n"):]
    assert "__MOTORLAB_PREVIEW__" in html
    (out / "index.html").write_text(html)
    size = sum(f.stat().st_size for f in out.rglob("*") if f.is_file())
    print(f"preview written to {out} ({size / 1e6:.1f} MB, {len(python)} python files)")


if __name__ == "__main__":
    main()
