"""Command line interface.  Every command prints JSON to stdout.

    motorlab example [outrunner|inrunner]            starting design file
    motorlab evaluate design.json [--detail] [--set geometry.tooth_width=0.006 ...]
    motorlab winding 12 14 [--layers 2]              winding layout and factors
    motorlab combos [--max-slots 36 --max-poles 42 --min-kw 0.9 --concentrated]
    motorlab plan design.json                        hand-winding instructions
    motorlab autowind design.json --kv 90            choose turns and wire
    motorlab point design.json --speed 1000 --torque 0.5
    motorlab map design.json [--png map.png]         efficiency map
    motorlab sweep design.json --param geometry.magnet_thickness --values 0.002,0.003
    motorlab build design.json --out DIR             winding guide, diagrams, CAD files
    motorlab opt tools                               optimization studies (agent tools)
    motorlab materials                               built-in material data
    motorlab schema                                  design fields and metric keys

Exit code 0 on success, 2 if the design cannot be built (error JSON on stdout).
"""
from __future__ import annotations

import argparse
import json
import sys
from dataclasses import fields

from . import design as D
from .winding.layout import Winding, WindingError, combo_table
from .core.materials import material_catalog


def _parse_value(s: str):
    try:
        return json.loads(s)
    except json.JSONDecodeError:
        return s


def _load(args) -> dict:
    d = D._as_dict(args.design)
    for item in getattr(args, "set", None) or []:
        k, v = item.split("=", 1)
        D.set_path(d, k, _parse_value(v))
    return d


def _out(obj) -> None:
    json.dump(D._clean(obj), sys.stdout, indent=2)
    sys.stdout.write("\n")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="motorlab", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("example")
    p.add_argument("kind", nargs="?", default="outrunner")

    def design_cmd(name):
        q = sub.add_parser(name)
        q.add_argument("design")
        q.add_argument("--set", action="append", metavar="PATH=VALUE")
        return q

    p = design_cmd("evaluate")
    p.add_argument("--detail", action="store_true")
    design_cmd("plan")
    p = design_cmd("autowind")
    p.add_argument("--kv", type=float)
    p.add_argument("--no-load-rpm", type=float)
    p.add_argument("--turns", type=int)
    p.add_argument("--max-fill", type=float, default=0.58)
    p.add_argument("--max-strands", type=int, default=4)
    p.add_argument("--wire-system", default="metric", choices=["metric", "awg", "both"])
    p = design_cmd("point")
    p.add_argument("--speed", type=float, required=True)
    p.add_argument("--torque", type=float)
    p.add_argument("--iq", type=float)
    p.add_argument("--id", type=float)
    p.add_argument("--no-thermal", action="store_true")
    p = design_cmd("map")
    p.add_argument("--n-speed", type=int, default=25)
    p.add_argument("--n-torque", type=int, default=25)
    p.add_argument("--max-speed", type=float)
    p.add_argument("--png")
    p = design_cmd("sweep")
    p.add_argument("--param", required=True)
    p.add_argument("--values", required=True, help="comma separated")
    p.add_argument("--metrics", help="comma separated metric keys (default: all)")

    p = design_cmd("fem")
    p.add_argument("--current", type=float, default=0.0, help="peak line current [A]")
    p.add_argument("--gamma", type=float, default=0.0, help="current advance angle [deg]")
    p.add_argument("--speed", type=float, help="rpm, adds iron loss")
    p.add_argument("--refine", type=float, default=1.0, help="mesh refinement factor")
    p.add_argument("--points", type=int, default=72)
    p.add_argument("--waveforms", action="store_true")

    p = design_cmd("fem3d")
    p.add_argument("--current", type=float, default=0.0, help="peak line current [A]")
    p.add_argument("--gamma", type=float, default=0.0, help="current advance angle [deg]")
    p.add_argument("--overhang", type=float, default=0.0, help="magnet overhang per end [m]")
    p.add_argument("--skew", type=float, help="rotor skew [deg] (default: geometry.skew_deg)")
    p.add_argument("--fine", action="store_true", help="default cross-section mesh instead of the fast one")
    p.add_argument("--axial-refine", type=float, default=1.0, help="axial refinement factor")
    p.add_argument("--points", type=int, default=24)
    p.add_argument("--waveforms", action="store_true")

    p = sub.add_parser("winding")
    p.add_argument("slots", type=int)
    p.add_argument("poles", type=int)
    p.add_argument("--layers", type=int, default=2)
    p.add_argument("--span", type=int)
    p = sub.add_parser("combos")
    p.add_argument("--max-slots", type=int, default=36)
    p.add_argument("--max-poles", type=int, default=42)
    p.add_argument("--layers", type=int, default=2)
    p.add_argument("--min-kw", type=float, default=0.85)
    p.add_argument("--concentrated", action="store_true")
    sub.add_parser("materials")
    sub.add_parser("schema")
    try:                                  # build package: winding guide, diagrams, CAD
        from .buildkit.cli import add_subparser
        add_subparser(sub)
    except ImportError:
        pass

    try:                                  # optimization studies and agent tools
        from .opt.cli import add_subparser as add_opt
        add_opt(sub)
    except ImportError:
        pass

    args = ap.parse_args(argv)
    try:
        return _run(args)
    except (D.DesignError, WindingError, ValueError, KeyError, FileNotFoundError) as e:
        _out({"error": type(e).__name__, "message": str(e)})
        return 2


def _run(args) -> int:
    c = args.cmd
    if getattr(args, "func", None):
        return args.func(args) or 0
    if c == "example":
        _out(D.example_design(args.kind))
    elif c == "evaluate":
        _out(D.evaluate(_load(args), detail=args.detail))
    elif c == "fem":
        from .fem import MotorFEM
        from .fem.mesh import MeshParams
        machine, _, _ = D.load_design(_load(args))
        _out(MotorFEM(machine, mesh=MeshParams(refine=args.refine)).report(
            i_peak=args.current, gamma_deg=args.gamma, speed_rpm=args.speed,
            n_points=args.points, waveforms=args.waveforms))
    elif c == "fem3d":
        from .fem3d import MotorFEM3D, AxialMesh
        from .fem.mesh import MeshParams
        machine, _, _ = D.load_design(_load(args))
        _out(MotorFEM3D(machine, mesh=MeshParams() if args.fine else MeshParams.fast(),
                        axial=AxialMesh(refine=args.axial_refine), magnet_overhang=args.overhang,
                        skew_deg=args.skew).report(
            i_peak=args.current, gamma_deg=args.gamma, n_points=args.points, waveforms=args.waveforms))
    elif c == "plan":
        from .pmsm.spec import winding_plan
        machine, _, _ = D.load_design(_load(args))
        _out(winding_plan(machine))
    elif c == "autowind":
        from .pmsm.spec import design_winding, winding_plan
        d = design_winding(_load(args), target_kv=args.kv, target_no_load_rpm=args.no_load_rpm,
                           turns_per_coil=args.turns, max_fill=args.max_fill,
                           max_strands=args.max_strands, system=args.wire_system)
        machine, _, _ = D.load_design(d)
        _out({"design": d, "plan": winding_plan(machine)})
    elif c == "point":
        from .pmsm.performance import Performance
        machine, drive, thermal = D.load_design(_load(args))
        perf = Performance(machine, drive, thermal)
        _out(perf.solve(args.speed, torque=args.torque, i_q=args.iq, i_d=args.id,
                        thermal=not args.no_thermal))
    elif c == "map":
        from .pmsm.performance import Performance
        machine, drive, thermal = D.load_design(_load(args))
        m = Performance(machine, drive, thermal).efficiency_map(args.n_speed, args.n_torque, args.max_speed)
        if args.png:
            from .plots import plot_efficiency_map
            plot_efficiency_map(m, args.png)
            m["png"] = args.png
        _out(m)
    elif c == "sweep":
        base = _load(args)
        keys = args.metrics.split(",") if args.metrics else None
        rows = []
        for v in args.values.split(","):
            d = D._as_dict(base)
            val = _parse_value(v)
            D.set_path(d, args.param, val)
            try:
                r = D.evaluate(d)
                row = {args.param: val, **({k: r.get(k) for k in keys} if keys else r)}
            except D.DesignError as e:
                row = {args.param: val, "error": str(e)}
            rows.append(row)
        _out(rows)
    elif c == "winding":
        _out(Winding(args.slots, args.poles, layers=args.layers, coil_span=args.span).to_dict())
    elif c == "combos":
        _out(combo_table(range(3, args.max_slots + 1, 3), range(2, args.max_poles + 1, 2),
                         layers=args.layers, min_kw=args.min_kw,
                         concentrated_only=args.concentrated))
    elif c == "materials":
        _out(material_catalog())
    elif c == "schema":
        from .pmsm.geometry import SPMGeometry
        from .pmsm.machine import WindingSpec
        from .pmsm.performance import Drive, RotorConstruction, Thermal

        def fl(cls):
            return {f.name: str(f.type) for f in fields(cls)}
        ex = D.evaluate(D.example_design("outrunner"))
        _out({"schema_version": D.SCHEMA_VERSION, "machine_types": sorted(D.MACHINE_TYPES),
              "units": "SI (m, A, V, T, kg, s); temperatures in C; angles named *_deg in degrees",
              "design": {"machine_type": "str", "geometry": fl(SPMGeometry), "winding": fl(WindingSpec),
                         "magnet": "name or dict", "steel": "name or dict", "rotor_steel": "name or dict",
                         "drive": fl(Drive), "thermal": fl(Thermal),
                         "rotor": fl(RotorConstruction),
                         "operating": {"speed_rpm": "float", "torque_Nm": "float (or i_q_A, i_d_A)"}},
              "metrics": sorted(k for k in ex if k not in ("warnings",)),
              "materials": {k: sorted(v) for k, v in material_catalog().items()}})
    return 0


if __name__ == "__main__":
    sys.exit(main())
