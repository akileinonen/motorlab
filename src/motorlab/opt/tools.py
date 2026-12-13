"""Tool interface for agents: plain JSON in, plain JSON out.

``TOOLS`` lists every tool with a description and the JSON schema of its
arguments; ``call(name, args)`` runs one.  The same functions back the
command line (``motorlab opt <tool> ...``), the MCP server
(``python -m motorlab.opt.mcp_server``) and the web UI bridge.

Typical flow::

    requirements_schema                      what can be asked for
    spec_from_requirements {requirements}    -> study specification
    validate_spec {spec}                     checks it, evaluates the starting design
    create_study {spec}                      -> study name
    run {study, algorithm, budget}           optimise (background=true for long runs)
    status {study}                           progress of a run
    results {study}                          ranked candidates or Pareto front with rationale
    sensitivity {study, candidate}           which variables matter around a design
    fem_check {study, candidate}             finite element verification of the chosen design
    export_design {study, candidate}         design file for evaluate / plan / build
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

from .. import design as D
from .motor import (DEFAULT_LIMITS, DEFAULT_PRICES, DERIVED_METRICS, EXAMPLE_SPECS, PRESETS,
                    MotorProblem, SpecError, example_spec)
from .optimizers import available
from .problem import _jsonable
from .requirements import OBJECTIVE_ALIASES, REQUIREMENTS_SCHEMA, spec_from_requirements
from .study import Study, describe_candidate, studies_root


class ToolError(ValueError):
    """Bad arguments or a request that cannot be served; the message is for the agent."""


_STUDY = {"type": "string", "description": "Study name (or path to the study folder)."}
_ROOT = {"type": "string", "description": "Folder that holds the studies. Default ./studies "
                                           "or $MOTORLAB_STUDIES."}
_RUN = {"type": "string", "description": "Run id such as '002_nsga2_seed0' or just '2'. "
                                         "Default: the latest run."}
_SPEC = {"type": "object", "description": "Study specification (see spec_help)."}


def _study(a) -> Study:
    try:
        return Study.open(a["study"], a.get("root"))
    except FileNotFoundError as exc:
        raise ToolError(str(exc)) from None


def _problem(a) -> MotorProblem:
    if "spec" in a:
        return MotorProblem(a["spec"])
    if "study" in a:
        return _study(a).problem()
    raise ToolError("give 'spec' or 'study'")


# ---------------------------------------------------------------------------
# tools
# ---------------------------------------------------------------------------
def t_requirements_schema(a):
    return {"schema": REQUIREMENTS_SCHEMA, "objective_names": {
        k: {"metric": m, "sense": s} for k, (m, s) in OBJECTIVE_ALIASES.items()},
        "example": {"torque_Nm": 0.6, "speed_rpm": 600, "v_dc": 24, "max_outer_diameter_mm": 63,
                    "max_stack_length_mm": 25, "rotor_type": "outer", "skill": "beginner",
                    "objectives": ["efficiency", "mass"]}}


def t_spec_from_requirements(a):
    return spec_from_requirements(a.get("requirements", a))


def t_spec_help(a):
    ex = D.evaluate(D.example_design("outrunner"))
    return {
        "format": MotorProblem.__module__ and __import__("motorlab.opt.motor", fromlist=["x"]).__doc__,
        "variable_types": {"real": "lo, hi, optional log", "integer": "lo, hi, optional step",
                           "choice": "values (ordered so neighbours are similar)",
                           "wire": "lo, hi in metres: catalogue wire diameters in that range"},
        "expression_functions": sorted(__import__("motorlab.opt.expr", fromlist=["x"]).FUNCTIONS),
        "presets": {
            "hand_winding": "slot fill, wire through the slot opening, strands in hand, wire "
                            "neither too thin nor too stiff, bend round the tooth",
            "thermal": "winding temperature at the operating point (or duty cycle) within its limit",
            "electrical": "operating point within the drive's voltage and current limits",
            "demagnetization": "worst-case magnet flux density above the knee with a margin",
            "saturation": "tooth and yoke flux densities within the validity of the analytic model"},
        "limits": DEFAULT_LIMITS, "prices": DEFAULT_PRICES,
        "metrics": sorted(k for k, v in ex.items() if isinstance(v, (int, float)) and not isinstance(v, bool)),
        "derived_metrics": DERIVED_METRICS,
        "examples": list(EXAMPLE_SPECS),
        "design_fields": "run `motorlab schema` for every design field",
    }


def t_example_spec(a):
    return {"spec": example_spec(a.get("kind", "outrunner_efficiency"))}


def t_algorithms(a):
    return {"algorithms": available(), "guidance": [
        "One objective, 100-300 evaluations: 'bayes' (most sample efficient; about 0.2-1 s of "
        "model fitting per evaluation on top of the motor model).",
        "One objective, 500+ evaluations: 'de' (robust) or 'cmaes' (faster on smooth problems).",
        "Two or three objectives: 'nsga2' with 600-3000 evaluations; 'bayes' (ParEGO) when only "
        "100-200 evaluations are affordable.",
        "Polish the continuous variables of a good design: 'gradient' with warm_start=true.",
        "Start any study with 'random' (50-100 evaluations) to see how much of the space is feasible.",
        "Chain runs in one study with warm_start=true: each run starts from the best designs so far.",
        "One evaluation takes 0.3-1 s per core; runs use all cores."]}


def t_validate_spec(a):
    problem = MotorProblem(a["spec"])
    out = {"valid": True, "problem": problem.to_dict(), "n_variables": problem.dim,
           "n_objectives": problem.n_obj, "n_constraints": problem.n_con}
    base = problem.base_values()
    start = base if base is not None else problem.space.decode(
        problem.space.snap([0.5] * problem.dim))
    ev = problem.evaluate(start)
    out["start_design"] = {"source": "base design" if base is not None else "centre of the ranges",
                           **describe_candidate(problem, ev)}
    n = int(a.get("n_samples", 0))
    if n > 0:
        problem.workers = min(os.cpu_count() or 1, 8)
        from . import parallel
        U = problem.space.sample(n, 0)
        problem.prefetch(U)
        evs = problem.evaluate_batch(U)
        parallel.close(problem)
        counts = {c.name: 0 for c in problem.constraints}
        for e in evs:
            if not e.failed:
                for c, g in zip(problem.constraints, e.g):
                    counts[c.name] += bool(g > problem.feasibility_tol)
        errors = {}
        for e in evs:
            if e.failed:
                errors[e.error] = errors.get(e.error, 0) + 1
        out["sample"] = {"n": n, "feasible": sum(e.feasible for e in evs),
                         "failed": sum(e.failed for e in evs),
                         "violations_per_constraint": counts, "failure_reasons": errors}
    return out


def t_evaluate(a):
    problem = _problem(a)
    values = a.get("variables")
    if values is None:
        values = problem.base_values()
        if values is None:
            raise ToolError("give 'variables' (the base design does not define all of them)")
    try:
        ev = problem.evaluate(values)
    except ValueError as exc:
        raise ToolError(str(exc)) from None
    out = describe_candidate(problem, ev)
    out["error"] = ev.error
    if a.get("all_metrics"):
        out["metrics"] = ev.metrics
    if not ev.failed and a.get("return_design", True):
        out["design"] = problem.build_design(ev.design)
    return out


def t_create_study(a):
    s = Study.create(a["spec"], a.get("root"), a.get("name"))
    return {"study": s.name, "path": str(s.path), "runs": [r["id"] for r in s.runs()]}


def t_list_studies(a):
    return {"root": str(studies_root(a.get("root"))), "studies": Study.list(a.get("root"))}


def t_run(a):
    s = _study(a)
    algo = a.get("algorithm") or ("nsga2" if len(s.spec["objectives"]) > 1 else "de")
    budget = int(a.get("budget", 300))
    if budget < 1:
        raise ToolError("budget must be at least 1")
    kw = dict(algorithm=algo, budget=budget, seed=int(a.get("seed", 0)),
              options=a.get("options") or {}, workers=a.get("workers"),
              warm_start=a.get("warm_start", False))
    if not a.get("background"):
        out = s.run(**kw)
        out["candidates"] = out["candidates"][: int(a.get("top", 5))]
        return out
    before = {r["id"] for r in s.runs()}
    cmd = [sys.executable, "-m", "motorlab.opt.cli", "_run", str(s.path), json.dumps(kw)]
    log = open(s.path / "background.log", "a")
    subprocess.Popen(cmd, stdout=log, stderr=log, start_new_session=True)
    import time
    for _ in range(100):
        new = [r["id"] for r in s.runs() if r["id"] not in before]
        if new:
            return {"study": s.name, "run": new[-1], "state": "running", "budget": budget,
                    "algorithm": algo, "hint": "poll 'status' until state is 'done', then 'results'"}
        time.sleep(0.1)
    raise ToolError(f"the background run did not start; see {s.path / 'background.log'}")


def t_status(a):
    s = _study(a)
    try:
        return s.status(a.get("run"))
    except FileNotFoundError as exc:
        raise ToolError(str(exc)) from None


def t_results(a):
    s = _study(a)
    try:
        out = s.results(a.get("run"), int(a.get("top", 10)), bool(a.get("all_runs", False)))
    except FileNotFoundError as exc:
        raise ToolError(str(exc)) from None
    if not a.get("include_designs", True):
        for c in out["candidates"]:
            c.pop("design", None)
    return out


def t_export_design(a):
    s = _study(a)
    return s.export(a.get("run"), int(a.get("candidate", 1)), a.get("path"),
                    bool(a.get("all_runs", False)))


def _candidate_values(a, s: Study) -> dict:
    if "variables" in a:
        return a["variables"]
    res = s.results(a.get("run"), max(int(a.get("candidate", 1)), 12), bool(a.get("all_runs", False)))
    i = int(a.get("candidate", 1))
    if not 1 <= i <= len(res["candidates"]):
        raise ToolError(f"candidate must be between 1 and {len(res['candidates'])}")
    return res["candidates"][i - 1]["variables"]


def t_sensitivity(a):
    from .optimizers.gradient import sensitivity
    if "study" in a:
        s = _study(a)
        problem, values = s.problem(), _candidate_values(a, s)
    else:
        problem = MotorProblem(a["spec"])
        values = a.get("variables") or problem.base_values()
        if values is None:
            raise ToolError("give 'variables'")
    out = sensitivity(problem, values, rel_step=float(a.get("rel_step", 0.01)))
    return {"variables": values, **out,
            "how_to_read": "'normalized' is the change of a metric when the variable moves across "
                           "its whole range (first-order estimate), so entries are comparable "
                           "between variables; 'derivatives' are in physical units."}


def fem_comparison(design: dict, metrics: dict, fem: dict) -> dict:
    """Analytic metrics of a design next to a ``MotorFEM.report`` of the same design."""
    op_t = metrics.get("op_torque_Nm")
    rows = {}

    def row(name, analytic, femv, unit):
        if analytic is None or femv is None:
            return
        rows[name] = {"analytic": analytic, "fem": femv, "unit": unit,
                      "fem_over_analytic": femv / analytic if analytic else None}
    load = fem.get("load") or {}
    row("torque_constant", metrics.get("kt_Nm_per_Apeak"), fem.get("kt_no_load_Nm_per_A_peak"), "N m/A")
    if load:
        drag = sum(metrics.get(f"op_loss_{k}_W", 0.0) for k in ("iron", "magnet", "rotor_iron",
                                                                "mechanical"))
        w = metrics["operating_speed_rpm"] * 3.141592653589793 / 30
        row("airgap_torque_at_operating_current", (op_t or 0.0) + (drag / w if w > 0 else 0.0),
            load.get("torque_mean"), "N m")
        row("torque_ripple", metrics.get("torque_ripple_pct"), load.get("torque_ripple_pct"), "%")
    row("cogging_torque_peak", metrics.get("cogging_torque_peak_Nm"),
        (fem.get("cogging") or {}).get("peak"), "N m")
    row("tooth_flux_density", metrics.get("B_tooth_T"),
        (fem.get("iron_flux_density_no_load") or {}).get("B_tooth"), "T")
    row("stator_iron_loss", metrics.get("op_loss_iron_W"), (fem.get("iron_loss") or {}).get("total_W"), "W")
    row("synchronous_inductance", metrics.get("L_sync_H"), (fem.get("inductances") or {}).get("L_sync"), "H")
    notes = []
    t = rows.get("airgap_torque_at_operating_current")
    if t and t["fem_over_analytic"] is not None:
        dev = t["fem_over_analytic"] - 1
        notes.append(f"FEM torque at the operating current is {100 * dev:+.1f} % relative to the analytic "
                     "model" + ("; the design needs correspondingly more current." if dev < -0.03 else "."))
    cog = (fem.get("cogging") or {}).get("peak")
    if cog is not None and op_t:
        share = 100 * cog / abs(op_t)
        notes.append(f"FEM cogging torque peak is {share:.0f} % of the rated torque"
                     + (": noticeable; add cogging or torque ripple as an objective or constraint, "
                        "or consider skew or a different magnet arc." if share > 5 else "."))
    c = rows.get("cogging_torque_peak")
    if c and c["fem_over_analytic"] and not 0.5 <= c["fem_over_analytic"] <= 2.0:
        notes.append("The analytic cogging estimate is off by more than a factor of two for this "
                     "design; trust the FEM value.")
    dm = fem.get("demagnetization") or {}
    if dm and not dm.get("safe", True):
        notes.append("FEM shows magnet regions below the knee at the operating current: demagnetization risk.")
    return {"comparison": rows, "demagnetization_safe_fem": dm.get("safe"), "notes": notes,
            "fem_converged": fem.get("converged")}


def t_fem_check(a):
    """Nonlinear 2-D FEM of one candidate at its operating current (about 100 s)."""
    from math import atan2, degrees, hypot
    if "design" in a:
        design = a["design"]
    else:
        s = _study(a)
        res = s.results(a.get("run"), max(int(a.get("candidate", 1)), 12), bool(a.get("all_runs", False)))
        i = int(a.get("candidate", 1))
        if not 1 <= i <= len(res["candidates"]) or not res["candidates"][i - 1].get("design"):
            raise ToolError(f"no buildable candidate {i}")
        design = res["candidates"][i - 1]["design"]
    metrics = D.evaluate(design)
    from ..fem import MotorFEM
    from ..fem.mesh import MeshParams
    machine, _, _ = D.load_design(design)
    i_d, i_q = metrics.get("op_i_d_A", 0.0), metrics.get("op_i_q_A", metrics.get("continuous_current_Apeak", 0.0))
    fem = MotorFEM(machine, mesh=MeshParams(refine=float(a.get("refine", 1.0)))).report(
        i_peak=hypot(i_d, i_q), gamma_deg=degrees(atan2(-i_d, i_q)),
        speed_rpm=metrics["operating_speed_rpm"], n_points=int(a.get("points", 72)))
    out = fem_comparison(design, metrics, fem)
    out["operating_current_A_peak"] = hypot(i_d, i_q)
    if a.get("full_report"):
        out["fem_report"] = fem
    return out


def t_replay(a):
    return _study(a).replay(a.get("run"))


def t_compare(a):
    s = _study(a)
    problem = s.problem()
    evals = s.evaluations(a.get("run"), bool(a.get("all_runs", False)))
    feas = [e for e in evals if e.feasible]
    metrics = a.get("metrics") or [o.metric for o in problem.objectives]
    rows = []
    for e in sorted(feas, key=lambda e: tuple(e.f))[: int(a.get("limit", 200))]:
        rows.append({"index": e.index, **{k: e.design[k] for k in e.design},
                     **{k: e.metrics.get(k) for k in metrics}})
    return {"study": s.name, "n_feasible": len(feas), "n_evals": len(evals), "columns":
            list(problem.space.names) + list(metrics), "rows": rows}


def _tool(fn, description, properties=None, required=()):
    return {"fn": fn, "description": description,
            "inputSchema": {"type": "object", "properties": properties or {},
                            "required": list(required)}}


TOOLS = {
    "requirements_schema": _tool(
        t_requirements_schema,
        "Fields, units and defaults of a motor requirement (torque, speed, voltage, size, ...)."),
    "spec_from_requirements": _tool(
        t_spec_from_requirements,
        "Turn requirements into a complete study specification with a robust geometry "
        "parametrisation, hand-winding limits and turns chosen from a no-load speed ratio. "
        "Returns the spec, the assumptions made and notes (read them).",
        {"requirements": {"type": "object", "description": "See requirements_schema."}},
        ["requirements"]),
    "spec_help": _tool(
        t_spec_help, "The study specification format, presets, limits, and every metric name "
                     "usable as objective or constraint."),
    "example_spec": _tool(
        t_example_spec, "A ready-made study specification to adapt.",
        {"kind": {"type": "string", "enum": list(EXAMPLE_SPECS)}}),
    "algorithms": _tool(t_algorithms, "Available optimizers and when to use which."),
    "validate_spec": _tool(
        t_validate_spec,
        "Check a specification and evaluate its starting design. With n_samples > 0 also "
        "evaluates a random sample and reports how often each constraint is violated "
        "(shows whether the problem is feasible at all before a long run).",
        {"spec": _SPEC, "n_samples": {"type": "integer", "default": 0}}, ["spec"]),
    "evaluate": _tool(
        t_evaluate,
        "Evaluate one design of a study or spec: objectives, constraints with margins, key "
        "metrics, the full design file.",
        {"study": _STUDY, "root": _ROOT, "spec": _SPEC,
         "variables": {"type": "object", "description": "Variable values by name. Default: the "
                                                        "base design."},
         "all_metrics": {"type": "boolean", "default": False}}),
    "create_study": _tool(
        t_create_study, "Store a specification as a study folder. Runs are recorded in it.",
        {"spec": _SPEC, "name": {"type": "string"}, "root": _ROOT}, ["spec"]),
    "list_studies": _tool(t_list_studies, "Studies on disk and their runs.", {"root": _ROOT}),
    "run": _tool(
        t_run,
        "Run an optimizer on a study and record every evaluation. Takes about 0.1-0.3 s per "
        "evaluation on 4+ cores; use background=true for more than a few hundred evaluations "
        "and poll 'status'.",
        {"study": _STUDY, "root": _ROOT,
         "algorithm": {"type": "string", "enum": sorted(available()),
                       "description": "Default: nsga2 for several objectives, de for one."},
         "budget": {"type": "integer", "default": 300, "description": "Number of design evaluations."},
         "seed": {"type": "integer", "default": 0},
         "options": {"type": "object", "description": "Optimizer options, e.g. {\"pop_size\": 40}."},
         "warm_start": {"type": "boolean", "default": False,
                        "description": "Start from the best designs of earlier runs of this study."},
         "background": {"type": "boolean", "default": False},
         "workers": {"type": "integer", "description": "Processes. Default: all cores (max 8)."},
         "top": {"type": "integer", "default": 5}}, ["study"]),
    "status": _tool(t_status, "State and progress of a run: evaluations done, feasible count, "
                              "best design so far.",
                    {"study": _STUDY, "root": _ROOT, "run": _RUN}, ["study"]),
    "results": _tool(
        t_results,
        "Candidates of a run (or of all runs): the best designs for one objective, or a spread of "
        "the Pareto front with the knee (best compromise) marked. Each has objectives, "
        "constraints with margins, key metrics, a rationale and the design file content.",
        {"study": _STUDY, "root": _ROOT, "run": _RUN,
         "top": {"type": "integer", "default": 10},
         "all_runs": {"type": "boolean", "default": False},
         "include_designs": {"type": "boolean", "default": True}}, ["study"]),
    "export_design": _tool(
        t_export_design,
        "Write the design file of a candidate (1-based position in 'results') for "
        "`motorlab evaluate`, `motorlab plan` and `motorlab build`.",
        {"study": _STUDY, "root": _ROOT, "run": _RUN, "candidate": {"type": "integer", "default": 1},
         "all_runs": {"type": "boolean", "default": False},
         "path": {"type": "string"}}, ["study"]),
    "sensitivity": _tool(
        t_sensitivity,
        "Finite-difference sensitivities of every objective and constraint to every variable "
        "around a design: which variables matter, which constraints are active.",
        {"study": _STUDY, "root": _ROOT, "run": _RUN, "spec": _SPEC,
         "candidate": {"type": "integer", "default": 1},
         "variables": {"type": "object"}, "rel_step": {"type": "number", "default": 0.01}}),
    "compare": _tool(
        t_compare, "Table of the feasible designs of a run with chosen metric columns.",
        {"study": _STUDY, "root": _ROOT, "run": _RUN, "all_runs": {"type": "boolean"},
         "metrics": {"type": "array", "items": {"type": "string"}},
         "limit": {"type": "integer", "default": 200}}, ["study"]),
    "fem_check": _tool(
        t_fem_check,
        "Verify one candidate with the nonlinear 2-D finite element solver at its operating "
        "current (about 100 s): torque, torque constant, cogging, ripple, flux densities and iron "
        "loss from FEM next to the analytic values, with notes. Do this for the design you intend "
        "to build; cogging torque in particular is only an estimate in the analytic model.",
        {"study": _STUDY, "root": _ROOT, "run": _RUN, "candidate": {"type": "integer", "default": 1},
         "all_runs": {"type": "boolean", "default": False},
         "design": {"type": "object", "description": "A design file content instead of a study candidate."},
         "refine": {"type": "number", "default": 1.0, "description": "Mesh refinement factor."},
         "points": {"type": "integer", "default": 72},
         "full_report": {"type": "boolean", "default": False}}),
    "replay": _tool(
        t_replay, "Re-execute a recorded run and verify that every design and objective value "
                  "is reproduced exactly.",
        {"study": _STUDY, "root": _ROOT, "run": _RUN}, ["study"]),
}


def describe() -> list[dict]:
    return [{"name": k, "description": v["description"], "inputSchema": v["inputSchema"]}
            for k, v in TOOLS.items()]


def call(name: str, args: dict | None = None) -> dict:
    """Run a tool.  Raises :class:`ToolError` (a ValueError) with a helpful message on bad input."""
    if name not in TOOLS:
        raise ToolError(f"unknown tool {name!r}; available: {sorted(TOOLS)}")
    args = dict(args or {})
    spec = TOOLS[name]["inputSchema"]
    unknown = set(args) - set(spec["properties"])
    if unknown and name != "spec_from_requirements":
        raise ToolError(f"{name}: unknown arguments {sorted(unknown)}; "
                        f"allowed: {sorted(spec['properties'])}")
    missing = [k for k in spec["required"] if k not in args]
    if missing and not (name == "spec_from_requirements" and args):
        raise ToolError(f"{name}: missing arguments {missing}")
    try:
        return _jsonable(TOOLS[name]["fn"](args))
    except ToolError:
        raise
    except (SpecError, D.DesignError, KeyError, FileNotFoundError, TypeError) as exc:
        raise ToolError(f"{type(exc).__name__}: {exc}") from None
