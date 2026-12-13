"""``python -m motorlab.buildkit design.json --out DIR`` and a hook for the main CLI."""
from __future__ import annotations

import argparse
import json
import sys

from .package import build_package
from .plan import BuildError, winding_plan


def _configure(p: argparse.ArgumentParser) -> None:
    p.add_argument("design", help="design JSON file")
    p.add_argument("--out", "-o", default=None, help="output folder (default: no files, plan only)")
    p.add_argument("--options", help="JSON file or inline JSON with BuildOptions fields")
    p.add_argument("--naming", choices=["ABC", "UVW", "RST"], help="phase letters")
    p.add_argument("--no-cad", action="store_true", help="skip DXF/STEP/STL")
    p.add_argument("--full", action="store_true", help="print the whole plan, not a summary")
    p.set_defaults(func=run)


def add_subparser(subparsers) -> None:
    """Register ``motorlab build`` on an argparse subparsers object."""
    _configure(subparsers.add_parser(
        "build", help="winding guide, BOM and CAD files for a design"))


def run(args) -> int:
    opts = {}
    if args.options:
        text = args.options
        opts = json.loads(text) if text.lstrip().startswith("{") else json.load(open(text))
    if args.naming:
        opts["naming"] = args.naming
    try:
        if args.out:
            man = build_package(args.design, args.out, opts, cad=not args.no_cad)
            plan = man["plan"]
            result = man if args.full else {
                "outdir": man["outdir"], "files": man["files"], "skipped": man["skipped"],
                "summary": plan["summary"], "warnings": plan["warnings"],
                "slot_fill": {k: plan["slot_fill"][k] for k in ("copper_fill", "insulated_fill", "verdict")},
                "line_to_line_ohm": plan["resistance"]["line_to_line_ohm"],
                "wire_to_buy_m": plan["wire"]["length_to_buy_m"],
            }
        else:
            result = winding_plan(args.design, opts)
    except (BuildError, ValueError, KeyError, OSError) as e:
        print(json.dumps({"error": str(e)}))
        return 2
    json.dump(result, sys.stdout, indent=1, default=float)
    print()
    return 0


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="python -m motorlab.buildkit", description=__doc__)
    _configure(p)
    args = p.parse_args(argv)
    return args.func(args)
