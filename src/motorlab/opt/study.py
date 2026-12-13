"""Reproducible study records.

A study is a folder::

    <root>/<name>/
        study.json                    the specification, its hash, when it was created
        runs/001_nsga2_seed0/
            run.json                  algorithm, budget, seed, options, warm-start designs,
                                      software versions, state, timing
            evaluations.jsonl         every evaluated design, appended as it is computed
            progress.json             live counters for a run in progress
            result.json               best design / Pareto front, per-iteration trace
            candidates/NN.json        ready-to-use design files of the selected candidates

Everything needed to repeat a run is in ``study.json`` and ``run.json``;
:meth:`Study.replay` re-executes a run and checks that every design and every
objective value comes out identical.
"""
from __future__ import annotations

import hashlib
import json
import os
import platform
import re
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from . import parallel
from .motor import MotorProblem, SpecError
from .optimizers import available, run as run_optimizer
from .problem import Evaluation, _jsonable, best_of, evaluation_from_dict, pareto_of, rank_key

DEFAULT_ROOT = "studies"


def studies_root(root=None) -> Path:
    return Path(root or os.environ.get("MOTORLAB_STUDIES") or DEFAULT_ROOT)


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _write_json(path: Path, obj) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(_jsonable(obj), indent=1))
    os.replace(tmp, path)


def _read_json(path: Path):
    return json.loads(Path(path).read_text())


def spec_hash(spec: dict) -> str:
    return hashlib.sha256(json.dumps(_jsonable(spec), sort_keys=True).encode()).hexdigest()


def environment() -> dict:
    import scipy
    from .. import __version__
    env = {"motorlab": __version__, "python": platform.python_version(),
           "numpy": np.__version__, "scipy": scipy.__version__, "platform": platform.platform()}
    try:
        here = Path(__file__).resolve().parent
        env["git_commit"] = subprocess.run(["git", "rev-parse", "HEAD"], cwd=here, text=True,
                                           capture_output=True, timeout=5).stdout.strip() or None
        dirty = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"], cwd=here,
                               text=True, capture_output=True, timeout=5).stdout.strip()
        env["git_dirty"] = bool(dirty)
    except Exception:
        env["git_commit"] = None
    return env


# ---------------------------------------------------------------------------
# candidate description
# ---------------------------------------------------------------------------
def describe_candidate(problem, ev: Evaluation) -> dict:
    """Objectives, the facts a builder needs, and how close each constraint is."""
    m = ev.metrics
    d = ev.to_dict(problem)
    cons = []
    for c, g in zip(problem.constraints, ev.g):
        v = m.get(c.metric)
        cons.append({"name": c.name, "metric": c.metric, "value": v, "op": c.op, "limit": c.limit,
                     "satisfied": bool(g <= problem.feasibility_tol),
                     "normalised_margin": None if not np.isfinite(g) else float(-g)})
    out = {"index": ev.index, "variables": d["design"], "objectives": d["objectives"],
           "feasible": ev.feasible, "violated": d["violated"], "constraints": cons}
    keys = ("turns_per_coil", "strands", "wire_diameter_mm", "insulated_fill", "kv_rpm_per_V",
            "op_efficiency", "op_T_winding_C", "continuous_torque_Nm", "peak_torque_Nm",
            "mass_active_total_kg", "outer_diameter_mm", "torque_ripple_pct",
            "cogging_torque_peak_Nm", "demag_margin_T", "B_tooth_T", "material_cost",
            "wire_length_m", "total_turns_wound", "cycle_efficiency", "cycle_T_winding_C")
    out["key_metrics"] = {k: m[k] for k in keys if k in m}
    out["warnings"] = m.get("warnings", [])
    out["rationale"] = _rationale(problem, ev, cons)
    return out


def _rationale(problem, ev: Evaluation, cons: list[dict]) -> str:
    if ev.failed:
        return f"Could not be evaluated: {ev.error}"
    m = ev.metrics
    parts = []
    objs = ", ".join(f"{o.name} {o.sign * v:.4g}" for o, v in zip(problem.objectives, ev.f))
    parts.append(objs)
    if "turns_per_coil" in m and "wire_diameter_mm" in m:
        n = int(m.get("strands", 1))
        wire = f"{n} x {m['wire_diameter_mm']:.3g} mm" if n > 1 else f"{m['wire_diameter_mm']:.3g} mm"
        parts.append(f"{int(m['turns_per_coil'])} turns per coil of {wire} wire, "
                     f"slot fill {m.get('insulated_fill', float('nan')):.2f}")
    if "op_T_winding_C" in m:
        parts.append(f"winding at {m['op_T_winding_C']:.0f} C at the operating point")
    if not ev.feasible:
        parts.append("violates: " + ", ".join(c["name"] for c in cons if not c["satisfied"]))
    else:
        tight = sorted((c for c in cons if c["normalised_margin"] is not None
                        and c["normalised_margin"] < 0.05), key=lambda c: c["normalised_margin"])
        if tight:
            parts.append("limited by " + ", ".join(c["name"] for c in tight[:3]))
    return "; ".join(parts) + "."


def select_candidates(problem, evals: list[Evaluation], top: int = 10) -> tuple[list[Evaluation], int | None]:
    """Designs worth showing: the best ``top`` (one objective) or a spread of the Pareto front.

    Returns the list and, for several objectives, the position of the knee
    (best compromise: closest to the ideal point after normalising the front).
    """
    feasible = [e for e in evals if e.feasible]
    if problem.n_obj == 1:
        pool = feasible or [e for e in evals if not e.failed] or list(evals)
        seen, out = set(), []
        for e in sorted(pool, key=rank_key):
            k = json.dumps(_jsonable(e.design), sort_keys=True)
            if k not in seen:
                seen.add(k)
                out.append(e)
            if len(out) >= top:
                break
        return out, None
    front = pareto_of(evals)
    if not front:
        pool = sorted((e for e in evals if not e.failed), key=lambda e: e.cv)[:top]
        return pool, None
    from .pareto import knee_point
    F = np.array([e.f for e in front])
    knee = int(knee_point(F)) if len(front) > 1 else 0
    if len(front) > top:
        idx = sorted(set(np.round(np.linspace(0, len(front) - 1, top)).astype(int).tolist()) | {knee})
        front, knee = [front[i] for i in idx], idx.index(knee)
    return front, knee


# ---------------------------------------------------------------------------
# study
# ---------------------------------------------------------------------------
class Study:
    def __init__(self, path):
        self.path = Path(path)
        if not (self.path / "study.json").exists():
            raise FileNotFoundError(f"no study at {self.path}")
        self.meta = _read_json(self.path / "study.json")
        self.spec = self.meta["spec"]
        self.name = self.meta["name"]

    # -- creation / lookup ----------------------------------------------------------
    @classmethod
    def create(cls, spec: dict, root=None, name: str | None = None, overwrite: bool = False) -> "Study":
        problem = MotorProblem(spec)              # validates
        name = name or spec.get("name") or "study"
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,80}", name):
            raise SpecError("study name must be letters, digits, '_', '-' or '.'")
        path = studies_root(root) / name
        if (path / "study.json").exists():
            old = _read_json(path / "study.json")
            if old["spec_sha256"] == spec_hash(spec):
                return cls(path)                  # same study: reuse it
            if not overwrite:
                raise SpecError(f"a different study named {name!r} already exists at {path}; "
                                "choose another name")
            for run in sorted((path / "runs").glob("*")) if (path / "runs").exists() else []:
                raise SpecError(f"study {name!r} has runs; refusing to overwrite its specification")
        (path / "runs").mkdir(parents=True, exist_ok=True)
        _write_json(path / "study.json", {"name": name, "created": _now(), "spec": spec,
                                          "spec_sha256": spec_hash(spec),
                                          "problem": problem.to_dict()})
        return cls(path)

    @classmethod
    def open(cls, name_or_path, root=None) -> "Study":
        p = Path(name_or_path)
        if (p / "study.json").exists():
            return cls(p)
        return cls(studies_root(root) / str(name_or_path))

    @staticmethod
    def list(root=None) -> list[dict]:
        out = []
        base = studies_root(root)
        for f in sorted(base.glob("*/study.json")) if base.exists() else []:
            s = Study(f.parent)
            out.append({"name": s.name, "path": str(s.path), "created": s.meta["created"],
                        "description": s.spec.get("description", ""),
                        "objectives": [o["metric"] for o in s.spec["objectives"]],
                        "runs": [r["id"] for r in s.runs()]})
        return out

    def problem(self, workers: int = 1) -> MotorProblem:
        return MotorProblem(self.spec, workers=workers)

    # -- runs -----------------------------------------------------------------------
    def runs(self) -> list[dict]:
        return [_read_json(f) for f in sorted((self.path / "runs").glob("*/run.json"))]

    def run_dir(self, run_id: str | None = None) -> Path:
        dirs = sorted(p.parent for p in (self.path / "runs").glob("*/run.json"))
        if not dirs:
            raise FileNotFoundError(f"study {self.name!r} has no runs yet")
        if run_id is None:
            return dirs[-1]
        for d in dirs:
            if d.name == str(run_id) or d.name.split("_")[0].lstrip("0") == str(run_id).lstrip("0"):
                return d
        raise FileNotFoundError(f"no run {run_id!r} in study {self.name!r}; "
                                f"runs: {[d.name for d in dirs]}")

    def evaluations(self, run_id: str | None = None, all_runs: bool = False) -> list[Evaluation]:
        dirs = ([p.parent for p in sorted((self.path / "runs").glob("*/run.json"))] if all_runs
                else [self.run_dir(run_id)])
        out = []
        for d in dirs:
            f = d / "evaluations.jsonl"
            if f.exists():
                for line in f.read_text().splitlines():
                    if line.strip():
                        out.append(evaluation_from_dict(json.loads(line)))
        if all_runs:
            for i, e in enumerate(out):
                e.index = i
        return out

    def _warm_designs(self, n: int) -> list[dict]:
        problem = self.problem()
        evals = self.evaluations(all_runs=True) if self.runs() else []
        picked, _ = select_candidates(problem, evals, n) if evals else ([], None)
        return [e.design for e in picked if not e.failed]

    def run(self, algorithm: str = "nsga2", budget: int = 200, seed: int = 0,
            options: dict | None = None, workers: int | None = None, warm_start=False,
            on_progress=None, _replay_of: dict | None = None) -> dict:
        """Run an optimizer and record everything.  Returns the run summary.

        ``warm_start=True`` seeds the optimizer with the best designs of the
        study's earlier runs (``initial`` for nsga2/de/bayes, ``x0`` for
        cmaes/gradient); a list of design-variable dicts does the same with
        explicit designs.
        """
        if algorithm not in available():
            raise SpecError(f"unknown algorithm {algorithm!r}; available: {sorted(available())}")
        options = dict(options or {})
        workers = int(workers if workers is not None else min(os.cpu_count() or 1, 8))
        problem = self.problem(workers=workers)
        if isinstance(warm_start, list):
            warm = warm_start
        else:
            warm = self._warm_designs(12) if warm_start else []
        run_options = dict(options)
        if warm and algorithm in ("nsga2", "de", "bayes") and "initial" not in run_options:
            run_options["initial"] = warm
        if warm and algorithm in ("cmaes", "gradient") and "x0" not in run_options:
            run_options["x0"] = warm[0]

        if _replay_of is None:
            n = len(list((self.path / "runs").glob("*/run.json"))) + 1
            rid = f"{n:03d}_{algorithm}_seed{seed}"
            rdir = self.path / "runs" / rid
            rdir.mkdir(parents=True)
            record = {"id": rid, "study": self.name, "algorithm": algorithm, "budget": int(budget),
                      "seed": int(seed), "options": options, "warm_start": warm,
                      "workers": workers, "state": "running", "started": _now(), "pid": os.getpid(),
                      "spec_sha256": self.meta["spec_sha256"], "environment": environment()}
            _write_json(rdir / "run.json", record)
            log = open(rdir / "evaluations.jsonl", "w")
        else:
            rdir, log, record = None, None, None

        t0 = time.time()
        state = {"n": 0, "feasible": 0, "failed": 0, "best": None, "last": 0.0}

        def on_eval(ev: Evaluation):
            state["n"] += 1
            state["feasible"] += ev.feasible
            state["failed"] += ev.failed
            if state["best"] is None or rank_key(ev) < rank_key(state["best"]):
                state["best"] = ev
            if log is not None:
                log.write(json.dumps(ev.to_dict(problem)) + "\n")
                log.flush()
            now = time.time()
            if now - state["last"] > 1.0 or state["n"] >= budget:
                state["last"] = now
                prog = self._progress(problem, state, budget, now - t0)
                if rdir is not None:
                    _write_json(rdir / "progress.json", prog)
                if on_progress is not None:
                    on_progress(prog)
        problem.on_evaluation = on_eval
        try:
            result = run_optimizer(problem, algorithm, budget, seed=seed, **run_options)
        except BaseException as exc:
            if record is not None:
                record.update(state="failed", finished=_now(), error=f"{type(exc).__name__}: {exc}")
                _write_json(rdir / "run.json", record)
                log.close()
            raise
        finally:
            parallel.close(problem)
        if _replay_of is not None:
            return {"result": result, "problem": problem}
        log.close()
        picked, knee = select_candidates(problem, result.evaluations, 12)
        cdir = rdir / "candidates"
        cdir.mkdir(exist_ok=True)
        cands = []
        for i, e in enumerate(picked):
            c = describe_candidate(problem, e)
            c["knee"] = (i == knee)
            if not e.failed:
                try:
                    _write_json(cdir / f"{i + 1:02d}.json", problem.build_design(e.design))
                    c["design_file"] = str(cdir / f"{i + 1:02d}.json")
                except ValueError:
                    pass
            cands.append(c)
        summary = {"n_evals": result.n_evals, "n_calls": result.n_calls,
                   "n_feasible": result.n_feasible,
                   "n_failed": sum(e.failed for e in result.evaluations),
                   "wall_time_s": time.time() - t0, "message": result.message,
                   "evaluations_per_s": result.n_evals / max(time.time() - t0, 1e-9)}
        _write_json(rdir / "result.json", {"run": rid, "summary": summary, "candidates": cands,
                                           "knee": knee, "trace": result.trace,
                                           "optimizer_options": result.options})
        _write_json(rdir / "progress.json", self._progress(problem, state, budget, time.time() - t0))
        record.update(state="done", finished=_now(), summary=summary)
        _write_json(rdir / "run.json", record)
        return {"study": self.name, "run": rid, "path": str(rdir), **summary,
                "candidates": cands, "knee": knee}

    @staticmethod
    def _progress(problem, state, budget, elapsed) -> dict:
        b = state["best"]
        return {"n_evals": state["n"], "budget": int(budget), "n_feasible": state["feasible"],
                "n_failed": state["failed"], "elapsed_s": elapsed,
                "best": None if b is None else {
                    "feasible": b.feasible,
                    "objectives": {o.name: o.sign * float(v) if np.isfinite(v) else None
                                   for o, v in zip(problem.objectives, b.f)},
                    "cv": b.cv if np.isfinite(b.cv) else None, "variables": b.design}}

    # -- reading ------------------------------------------------------------------------
    def status(self, run_id: str | None = None) -> dict:
        rdir = self.run_dir(run_id)
        rec = _read_json(rdir / "run.json")
        prog = _read_json(rdir / "progress.json") if (rdir / "progress.json").exists() else {}
        state = rec["state"]
        if state == "running" and not _pid_alive(rec.get("pid")):
            state = "interrupted"
        return {"study": self.name, "run": rec["id"], "state": state, "algorithm": rec["algorithm"],
                "budget": rec["budget"], "seed": rec["seed"], "started": rec["started"],
                "finished": rec.get("finished"), "error": rec.get("error"), "progress": prog}

    def results(self, run_id: str | None = None, top: int = 10, all_runs: bool = False) -> dict:
        """Ranked candidates (one objective) or the Pareto front, from one run or all runs."""
        problem = self.problem()
        evals = self.evaluations(run_id, all_runs)
        picked, knee = select_candidates(problem, evals, top)
        cands = []
        for i, e in enumerate(picked):
            c = describe_candidate(problem, e)
            c["knee"] = (i == knee)
            if not e.failed:
                try:
                    c["design"] = problem.build_design(e.design)
                except ValueError:
                    c["design"] = None
            cands.append(c)
        return {"study": self.name, "run": "all" if all_runs else self.run_dir(run_id).name,
                "n_evals": len(evals), "n_feasible": sum(e.feasible for e in evals),
                "objectives": [o.to_dict() for o in problem.objectives],
                "kind": "ranking" if problem.n_obj == 1 else "pareto_front",
                "knee": knee, "candidates": cands,
                "note": None if any(e.feasible for e in evals) else
                "No feasible design yet: the candidates are the least-violating ones. "
                "Run longer, relax a limit or enlarge the envelope."}

    def export(self, run_id: str | None = None, candidate: int = 1, path=None,
               all_runs: bool = False) -> dict:
        """Write the design file of a candidate (1-based position in ``results``)."""
        res = self.results(run_id, top=max(candidate, 12), all_runs=all_runs)
        if not 1 <= candidate <= len(res["candidates"]):
            raise SpecError(f"candidate must be between 1 and {len(res['candidates'])}")
        c = res["candidates"][candidate - 1]
        if c.get("design") is None:
            raise SpecError("this candidate has no buildable design")
        path = Path(path or self.path / f"design_{res['run']}_{candidate:02d}.json")
        path.parent.mkdir(parents=True, exist_ok=True)
        _write_json(path, c["design"])
        return {"design_file": str(path), "rationale": c["rationale"], "feasible": c["feasible"],
                "next": [f"motorlab evaluate {path}", f"motorlab plan {path}",
                         f"motorlab build {path} --out build/"]}

    def replay(self, run_id: str | None = None) -> dict:
        """Re-run a recorded run and compare every design and objective value with the record."""
        rdir = self.run_dir(run_id)
        rec = _read_json(rdir / "run.json")
        old = self.evaluations(rdir.name)
        out = self.run(rec["algorithm"], rec["budget"], rec["seed"], rec["options"],
                       workers=rec.get("workers"), warm_start=rec.get("warm_start") or False,
                       _replay_of=rec)
        new = out["result"].evaluations
        n = min(len(old), len(new))
        max_du = max((float(np.max(np.abs(a.u - b.u))) for a, b in zip(old, new)), default=0.0)
        diffs = [float(np.max(np.abs(a.f - b.f))) for a, b in zip(old, new)
                 if np.all(np.isfinite(a.f)) and np.all(np.isfinite(b.f))]
        same_fail = all(a.failed == b.failed for a, b in zip(old, new))
        max_df = max(diffs, default=0.0)
        env_now = environment()
        return {"study": self.name, "run": rec["id"], "n_recorded": len(old), "n_replayed": len(new),
                "identical": bool(len(old) == len(new) and max_du == 0.0 and max_df == 0.0 and same_fail),
                "max_design_difference": max_du, "max_objective_difference": max_df,
                "compared": n,
                "environment_changed": {k: [rec["environment"].get(k), env_now.get(k)]
                                        for k in env_now if rec["environment"].get(k) != env_now.get(k)}}


def _pid_alive(pid) -> bool:
    if not pid:
        return False
    try:
        os.kill(int(pid), 0)
    except (OSError, ValueError):
        return False
    return True
