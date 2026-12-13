"""Study records, the agent tool layer, the CLI and the MCP server."""
import io
import json
import time

import numpy as np
import pytest

import motorlab
from motorlab.opt import mcp_server, tools
from motorlab.opt.motor import SpecError
from motorlab.opt.study import Study, spec_hash

SPEC = {
    "name": "mini", "base_design": "outrunner",
    "variables": [{"path": "geometry.magnet_thickness", "type": "real", "lo": 0.0018, "hi": 0.0035},
                  {"path": "winding.turns_per_coil", "type": "integer", "lo": 16, "hi": 24}],
    "objectives": [{"metric": "op_efficiency", "sense": "max"}],
    "limits": {"max_fill": 0.62},
}
SPEC2 = {**SPEC, "name": "mini2",
         "objectives": [{"metric": "op_efficiency", "sense": "max"},
                        {"metric": "mass_active_total_kg", "sense": "min"}]}


@pytest.fixture(scope="module")
def root(tmp_path_factory):
    return str(tmp_path_factory.mktemp("studies"))


@pytest.fixture(scope="module")
def study(root):
    s = Study.create(SPEC, root)
    s.run("random", 8, seed=4, workers=1)
    return s


def test_study_folder_contents(study):
    meta = json.loads((study.path / "study.json").read_text())
    assert meta["spec"] == SPEC and meta["spec_sha256"] == spec_hash(SPEC)
    rdir = study.run_dir()
    assert rdir.name == "001_random_seed4"
    rec = json.loads((rdir / "run.json").read_text())
    assert rec["state"] == "done" and rec["budget"] == 8 and rec["seed"] == 4
    assert {"motorlab", "python", "numpy", "scipy", "git_commit"} <= set(rec["environment"])
    lines = (rdir / "evaluations.jsonl").read_text().splitlines()
    assert len(lines) == 8 == rec["summary"]["n_evals"]
    first = json.loads(lines[0])
    assert set(first["design"]) == {"magnet_thickness", "turns_per_coil"}
    assert first["objectives"]["op_efficiency"] == first["metrics"]["op_efficiency"]
    res = json.loads((rdir / "result.json").read_text())
    assert len(res["candidates"]) >= 1 and (rdir / "candidates" / "01.json").exists()


def test_results_are_ranked_and_the_design_file_reproduces_the_objective(study):
    res = study.results(top=5)
    assert res["kind"] == "ranking" and res["n_evals"] == 8
    effs = [c["objectives"]["op_efficiency"] for c in res["candidates"] if c["feasible"]]
    assert effs == sorted(effs, reverse=True) and len(effs) >= 1
    best = res["candidates"][0]
    assert "turns per coil" in best["rationale"] and best["design"]["winding"]["turns_per_coil"] == \
        best["variables"]["turns_per_coil"]
    assert motorlab.evaluate(best["design"])["op_efficiency"] == best["objectives"]["op_efficiency"]
    assert all({"name", "value", "limit", "satisfied", "normalised_margin"} <= set(c)
               for c in best["constraints"])


def test_export_writes_a_design_file(study, tmp_path):
    out = study.export(candidate=1, path=tmp_path / "best.json")
    d = json.loads((tmp_path / "best.json").read_text())
    assert d["machine_type"] == "spm" and "motorlab build" in " ".join(out["next"])
    with pytest.raises(SpecError):
        study.export(candidate=99)


def test_replay_reproduces_the_run_exactly(study):
    rep = study.replay()
    assert rep["identical"] and rep["n_recorded"] == rep["n_replayed"] == 8
    assert rep["max_design_difference"] == 0.0 and rep["max_objective_difference"] == 0.0
    assert len(study.runs()) == 1                       # a replay records nothing


def test_replay_detects_a_tampered_record(root):
    s = Study.create({**SPEC, "name": "tamper"}, root)
    s.run("random", 4, seed=1, workers=1)
    f = s.run_dir() / "evaluations.jsonl"
    lines = f.read_text().splitlines()
    rec = json.loads(lines[2])
    rec["f"][0] += 1e-6
    lines[2] = json.dumps(rec)
    f.write_text("\n".join(lines) + "\n")
    rep = s.replay()
    assert not rep["identical"] and rep["max_objective_difference"] == pytest.approx(1e-6, rel=1e-3)


def test_warm_start_is_recorded_and_used(study):
    out = study.run("de", 10, seed=0, workers=1, warm_start=True, options={"pop_size": 5})
    rec = json.loads((study.run_dir() / "run.json").read_text())
    assert rec["id"] == "002_de_seed0" and len(rec["warm_start"]) >= 1
    first = study.evaluations("001")
    best_before = max(e.metrics["op_efficiency"] for e in first if e.feasible)
    assert rec["warm_start"][0] in [e.design for e in first]
    assert out["candidates"][0]["objectives"]["op_efficiency"] >= best_before
    assert study.replay("002")["identical"]
    both = study.results(all_runs=True)
    assert both["run"] == "all" and both["n_evals"] == 18


def test_same_spec_reuses_the_study_and_a_different_one_is_refused(study, root):
    assert Study.create(SPEC, root).path == study.path
    with pytest.raises(SpecError, match="already exists"):
        Study.create({**SPEC, "limits": {"max_fill": 0.5}}, root)
    with pytest.raises(SpecError, match="name"):
        Study.create({**SPEC, "name": "../escape"}, root)


def test_pareto_results_mark_a_knee(root):
    s = Study.create(SPEC2, root)
    out = s.run("nsga2", 16, seed=0, workers=2, options={"pop_size": 8})
    res = s.results(top=6)
    assert res["kind"] == "pareto_front" and out["n_evals"] == 16
    c = res["candidates"]
    if len(c) > 1:
        assert sum(x["knee"] for x in c) == 1
        e = [x["objectives"]["op_efficiency"] for x in c]
        m = [x["objectives"]["mass_active_total_kg"] for x in c]
        order = np.argsort(e)
        assert np.all(np.diff(np.array(m)[order]) > 0)     # more efficient designs are heavier
    assert s.replay()["identical"]                       # parallel workers do not change results


# ---------------------------------------------------------------------------
# tools
# ---------------------------------------------------------------------------
def test_every_tool_has_a_schema_and_bad_calls_explain_themselves():
    for t in tools.describe():
        assert t["description"] and t["inputSchema"]["type"] == "object"
        json.dumps(t)
    with pytest.raises(tools.ToolError, match="unknown tool"):
        tools.call("nope")
    with pytest.raises(tools.ToolError, match="unknown arguments"):
        tools.call("status", {"study": "x", "colour": 1})
    with pytest.raises(tools.ToolError, match="missing arguments"):
        tools.call("run", {})
    with pytest.raises(tools.ToolError, match="no study"):
        tools.call("status", {"study": "does_not_exist", "root": "/tmp/none"})
    with pytest.raises(tools.ToolError, match="unknown specification"):
        tools.call("validate_spec", {"spec": {**SPEC, "zzz": 1}})


def test_information_tools_are_json_and_consistent():
    req = tools.call("requirements_schema")
    assert "torque_Nm" in req["schema"]["properties"] and req["example"]["v_dc"] == 24
    spec = tools.call("spec_from_requirements", {"requirements": req["example"]})["spec"]
    assert [o["metric"] for o in spec["objectives"]] == ["op_efficiency", "mass_active_total_kg"]
    help_ = tools.call("spec_help")
    assert "op_efficiency" in help_["metrics"] and "material_cost" in help_["derived_metrics"]
    algos = tools.call("algorithms")["algorithms"]
    assert set(algos) == {"random", "de", "cmaes", "gradient", "bayes", "nsga2"}
    assert tools.call("example_spec", {"kind": "outrunner_pareto"})["spec"]["name"] == "outrunner_pareto"


def test_tool_flow_validate_create_run_status_results_sensitivity(root, study):
    v = tools.call("validate_spec", {"spec": SPEC, "n_samples": 4})
    assert v["valid"] and v["start_design"]["source"] == "base design" and v["sample"]["n"] == 4
    assert v["start_design"]["objectives"]["op_efficiency"] == pytest.approx(
        motorlab.evaluate(motorlab.example_design("outrunner"))["op_efficiency"])
    assert tools.call("create_study", {"spec": SPEC, "root": root})["study"] == "mini"
    assert "mini" in [s["name"] for s in tools.call("list_studies", {"root": root})["studies"]]
    st = tools.call("status", {"study": "mini", "root": root, "run": "1"})
    assert st["state"] == "done" and st["progress"]["n_evals"] == 8
    res = tools.call("results", {"study": "mini", "root": root, "run": "1", "top": 3,
                                 "include_designs": False})
    assert len(res["candidates"]) <= 3 and "design" not in res["candidates"][0]
    ev = tools.call("evaluate", {"study": "mini", "root": root,
                                 "variables": res["candidates"][0]["variables"]})
    assert ev["objectives"] == res["candidates"][0]["objectives"]
    sens = tools.call("sensitivity", {"study": "mini", "root": root, "run": "1", "candidate": 1})
    d = sens["derivatives"]["op_efficiency"]
    assert set(d) == {"magnet_thickness", "turns_per_coil"} and all(np.isfinite(list(d.values())))
    table = tools.call("compare", {"study": "mini", "root": root, "run": "1",
                                   "metrics": ["op_efficiency", "kv_rpm_per_V"]})
    assert table["columns"][-1] == "kv_rpm_per_V" and len(table["rows"]) == table["n_feasible"]


def test_sensitivity_matches_a_manual_central_difference(root, study):
    vals = {"magnet_thickness": 0.0026, "turns_per_coil": 20}
    sens = tools.call("sensitivity", {"spec": SPEC, "variables": vals, "rel_step": 0.02})
    h = 0.02 * (0.0035 - 0.0018)
    p = study.problem()
    hi = p.evaluate({**vals, "magnet_thickness": 0.0026 + h}).metrics["op_efficiency"]
    lo = p.evaluate({**vals, "magnet_thickness": 0.0026 - h}).metrics["op_efficiency"]
    assert sens["derivatives"]["op_efficiency"]["magnet_thickness"] == pytest.approx(
        (hi - lo) / (2 * h), rel=1e-6)


def test_background_run_reports_progress_and_finishes(root):
    tools.call("create_study", {"spec": {**SPEC, "name": "bg"}, "root": root})
    out = tools.call("run", {"study": "bg", "root": root, "algorithm": "random", "budget": 6,
                             "background": True, "workers": 2})
    assert out["state"] == "running" and out["run"] == "001_random_seed0"
    for _ in range(240):
        st = tools.call("status", {"study": "bg", "root": root})
        if st["state"] != "running":
            break
        time.sleep(0.25)
    assert st["state"] == "done" and st["progress"]["n_evals"] == 6
    assert len(tools.call("results", {"study": "bg", "root": root})["candidates"]) >= 1


# ---------------------------------------------------------------------------
# MCP server and CLI
# ---------------------------------------------------------------------------
def _rpc(*msgs):
    out = io.StringIO()
    mcp_server.serve(io.StringIO("\n".join(json.dumps(m) if not isinstance(m, str) else m
                                           for m in msgs) + "\n"), out)
    return [json.loads(line) for line in out.getvalue().splitlines()]


def test_mcp_protocol(root, study):
    r = _rpc({"jsonrpc": "2.0", "id": 1, "method": "initialize",
              "params": {"protocolVersion": "2025-03-26", "capabilities": {}}},
             {"jsonrpc": "2.0", "method": "notifications/initialized"},
             {"jsonrpc": "2.0", "id": 2, "method": "tools/list"},
             {"jsonrpc": "2.0", "id": 3, "method": "tools/call",
              "params": {"name": "status", "arguments": {"study": "mini", "root": root, "run": "1"}}},
             {"jsonrpc": "2.0", "id": 4, "method": "tools/call",
              "params": {"name": "status", "arguments": {"study": "zzz", "root": root}}},
             {"jsonrpc": "2.0", "id": 5, "method": "resources/list"},
             "this is not json",
             {"jsonrpc": "2.0", "id": 6, "method": "ping"})
    assert [m.get("id") for m in r] == [1, 2, 3, 4, 5, None, 6]     # the notification got no reply
    assert r[0]["result"]["protocolVersion"] == "2025-03-26"
    assert r[0]["result"]["capabilities"] == {"tools": {"listChanged": False}}
    names = [t["name"] for t in r[1]["result"]["tools"]]
    assert names == list(tools.TOOLS) and all("inputSchema" in t for t in r[1]["result"]["tools"])
    ok = r[2]["result"]
    assert ok["isError"] is False and json.loads(ok["content"][0]["text"]) == ok["structuredContent"]
    assert ok["structuredContent"]["state"] == "done"
    assert r[3]["result"]["isError"] is True and "no study" in r[3]["result"]["content"][0]["text"]
    assert r[4]["error"]["code"] == -32601 and r[5]["error"]["code"] == -32700
    assert r[6]["result"] == {}


def test_cli(root, study, capsys, tmp_path):
    from motorlab.cli import main
    assert main(["opt", "tools"]) == 0
    assert [t["name"] for t in json.loads(capsys.readouterr().out)] == list(tools.TOOLS)
    assert main(["opt", "status", "study=mini", f"root={root}", "run=1"]) == 0
    assert json.loads(capsys.readouterr().out)["state"] == "done"
    assert main(["opt", "status", "study=missing", f"root={root}"]) == 2
    assert json.loads(capsys.readouterr().out)["error"] == "ToolError"
    assert main(["opt", "spec_from_requirements", "torque_Nm=0.6", "speed_rpm=600", "v_dc=24",
                 "max_outer_diameter_mm=63", "name=cli_demo"]) == 0
    f = tmp_path / "req.json"
    f.write_text(capsys.readouterr().out)
    assert main(["opt", "create_study", "--file", str(f), f"root={root}"]) == 0
    assert json.loads(capsys.readouterr().out)["study"] == "cli_demo"
    assert main(["opt", "export_design", "study=mini", f"root={root}", "run=1",
                 f"path={tmp_path / 'd.json'}"]) == 0
    capsys.readouterr()
    assert main(["evaluate", str(tmp_path / "d.json")]) == 0
    assert json.loads(capsys.readouterr().out)["op_efficiency"] > 0


def test_fem_comparison_table_and_notes():
    metrics = {"op_torque_Nm": 0.6, "operating_speed_rpm": 600.0, "kt_Nm_per_Apeak": 0.172,
               "op_loss_iron_W": 1.2, "op_loss_mechanical_W": 0.06, "torque_ripple_pct": 8.0,
               "cogging_torque_peak_Nm": 0.023, "B_tooth_T": 1.78, "L_sync_H": 6e-4}
    fem = {"kt_no_load_Nm_per_A_peak": 0.166, "load": {"torque_mean": 0.56, "torque_ripple_pct": 23.0},
           "cogging": {"peak": 0.067}, "iron_flux_density_no_load": {"B_tooth": 1.64},
           "iron_loss": {"total_W": 0.93}, "inductances": {"L_sync": 5e-4},
           "demagnetization": {"safe": False}, "converged": True}
    out = tools.fem_comparison({}, metrics, fem)
    c = out["comparison"]
    w = 600 * np.pi / 30
    assert c["airgap_torque_at_operating_current"]["analytic"] == pytest.approx(0.6 + 1.26 / w)
    assert c["cogging_torque_peak"]["fem_over_analytic"] == pytest.approx(0.067 / 0.023)
    assert c["torque_constant"]["fem_over_analytic"] == pytest.approx(0.166 / 0.172)
    text = " ".join(out["notes"])
    assert "more current" in text and "11 % of the rated torque" in text
    assert "factor of two" in text and "demagnetization risk" in text
    assert out["demagnetization_safe_fem"] is False
    quiet = tools.fem_comparison({}, metrics, {**fem, "load": {"torque_mean": 0.62},
                                               "cogging": {"peak": 0.02}, "demagnetization": {"safe": True}})
    assert len(quiet["notes"]) == 2 and "noticeable" not in " ".join(quiet["notes"])
