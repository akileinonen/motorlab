"""``motorlab opt`` - optimization studies from the command line.  Output is JSON.

    motorlab opt tools                                   list every tool and its arguments
    motorlab opt <tool> [--json '{...}' | --file args.json] [key=value ...]

Examples::

    motorlab opt spec_from_requirements torque_Nm=0.6 speed_rpm=600 v_dc=24 \\
        max_outer_diameter_mm=63 > req.json
    motorlab opt create_study --file req.json            (uses the "spec" entry of the file)
    motorlab opt run study=outrunner_12N14P algorithm=nsga2 budget=800
    motorlab opt results study=outrunner_12N14P top=5
    motorlab opt export_design study=outrunner_12N14P candidate=1 path=best.json

Exit code 0 on success, 2 on a bad request (error JSON on stdout).
"""
from __future__ import annotations

import argparse
import json
import sys

from . import tools


def _parse(s: str):
    try:
        return json.loads(s)
    except json.JSONDecodeError:
        return s


def configure(p: argparse.ArgumentParser) -> None:
    p.description = __doc__
    p.formatter_class = argparse.RawDescriptionHelpFormatter
    p.add_argument("tool", help="tool name, or 'tools' to list them")
    p.add_argument("pairs", nargs="*", metavar="key=value", help="arguments (values parsed as JSON)")
    p.add_argument("--json", dest="json_args", help="arguments as a JSON object")
    p.add_argument("--file", help="read arguments from a JSON file ('-' for stdin)")
    p.set_defaults(func=run)


def add_subparser(subparsers) -> None:
    """Register ``motorlab opt`` on an argparse subparsers object."""
    configure(subparsers.add_parser("opt", help="optimization studies (see motorlab opt tools)"))


def run(args) -> int:
    if args.tool == "tools":
        json.dump(tools.describe(), sys.stdout, indent=2)
        sys.stdout.write("\n")
        return 0
    if args.tool == "_run":                       # internal: background run of a study
        from .study import Study
        Study(args.pairs[0]).run(**json.loads(args.pairs[1]))
        return 0
    a: dict = {}
    try:
        if args.file:
            a.update(json.load(sys.stdin if args.file == "-" else open(args.file)))
        if args.json_args:
            a.update(json.loads(args.json_args))
        for item in args.pairs:
            if "=" not in item:
                raise ValueError(f"expected key=value, got {item!r}")
            k, v = item.split("=", 1)
            a[k] = _parse(v)
        # convenience: a file produced by spec_from_requirements / example_spec holds {"spec": ...}
        allowed = tools.TOOLS.get(args.tool, {}).get("inputSchema", {}).get("properties", {})
        if args.file and allowed and "spec" in a:
            a = {k: v for k, v in a.items() if k in allowed}
        out = tools.call(args.tool, a)
    except (ValueError, OSError) as exc:
        json.dump({"error": type(exc).__name__, "message": str(exc)}, sys.stdout, indent=2)
        sys.stdout.write("\n")
        return 2
    json.dump(out, sys.stdout, indent=2)
    sys.stdout.write("\n")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="motorlab opt")
    configure(ap)
    return run(ap.parse_args(argv))


if __name__ == "__main__":
    sys.exit(main())
