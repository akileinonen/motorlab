"""Model Context Protocol server exposing the optimization tools over stdio.

    python -m motorlab.opt.mcp_server            (or the ``motorlab-mcp`` command)

Register it in an MCP client, for example Claude Code::

    claude mcp add motorlab -- python -m motorlab.opt.mcp_server

Implements the parts of MCP that tools need (JSON-RPC 2.0, one message per
line): ``initialize``, ``ping``, ``tools/list``, ``tools/call``.  No
dependencies beyond motorlab itself, no network access.
"""
from __future__ import annotations

import json
import sys

from . import tools

PROTOCOL_VERSIONS = ("2025-06-18", "2025-03-26", "2024-11-05")
INSTRUCTIONS = (
    "motorlab designs electric motors that a person winds by hand. Typical flow: "
    "requirements_schema -> spec_from_requirements -> validate_spec (n_samples=40 shows whether "
    "the problem is feasible) -> create_study -> run (background=true for long runs, then poll "
    "status) -> results -> sensitivity on the chosen candidate -> fem_check (finite element "
    "verification, about 100 s) -> export_design. Chain runs with warm_start=true. Report "
    "assumptions and notes from spec_from_requirements to the user. Optimization uses validated "
    "analytic models; cogging torque and torque ripple are only estimates there, so always run "
    "fem_check on the design you recommend and report its notes."
)


def handle(msg: dict) -> dict | None:
    """Answer one JSON-RPC message (None for notifications)."""
    mid, method, params = msg.get("id"), msg.get("method"), msg.get("params") or {}
    if method is None or (mid is None and method != "initialize"):
        return None                                      # response or notification

    def ok(result):
        return {"jsonrpc": "2.0", "id": mid, "result": result}

    def err(code, message):
        return {"jsonrpc": "2.0", "id": mid, "error": {"code": code, "message": message}}

    if method == "initialize":
        want = params.get("protocolVersion")
        from .. import __version__
        return ok({"protocolVersion": want if want in PROTOCOL_VERSIONS else PROTOCOL_VERSIONS[0],
                   "capabilities": {"tools": {"listChanged": False}},
                   "serverInfo": {"name": "motorlab", "version": __version__},
                   "instructions": INSTRUCTIONS})
    if method == "ping":
        return ok({})
    if method == "tools/list":
        return ok({"tools": tools.describe()})
    if method == "tools/call":
        name, args = params.get("name"), params.get("arguments") or {}
        try:
            out = tools.call(name, args)
            return ok({"content": [{"type": "text", "text": json.dumps(out)}],
                       "structuredContent": out, "isError": False})
        except ValueError as exc:                        # ToolError and friends: tell the model
            return ok({"content": [{"type": "text", "text": f"{type(exc).__name__}: {exc}"}],
                       "isError": True})
        except Exception as exc:                         # noqa: BLE001 - keep the server alive
            return ok({"content": [{"type": "text",
                                    "text": f"internal error: {type(exc).__name__}: {exc}"}],
                       "isError": True})
    return err(-32601, f"method not found: {method}")


def serve(stdin=None, stdout=None) -> None:
    stdin, stdout = stdin or sys.stdin, stdout or sys.stdout
    for line in stdin:
        line = line.strip()
        if not line:
            continue
        try:
            msg = json.loads(line)
        except json.JSONDecodeError:
            reply = {"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": "parse error"}}
        else:
            batch = msg if isinstance(msg, list) else [msg]
            replies = [r for r in (handle(m) for m in batch) if r is not None]
            reply = replies if isinstance(msg, list) else (replies[0] if replies else None)
        if reply:
            stdout.write(json.dumps(reply) + "\n")
            stdout.flush()


def main() -> int:
    serve()
    return 0


if __name__ == "__main__":
    sys.exit(main())
