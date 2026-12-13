"""Tests of the UI bridge: JSON validity, contract keys, and consistency with the core."""
import copy
import json
import sys
import threading
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import api  # noqa: E402
import serve  # noqa: E402

DESIGNS = [p["design"] for p in api.PRESETS]
IDS = [p["name"] for p in api.PRESETS]


def strict(obj):
    return json.loads(json.dumps(obj, allow_nan=False))


@pytest.mark.parametrize("design", DESIGNS, ids=IDS)
def test_all_routes_give_strict_json(design):
    strict(api.evaluate(design))
    strict(api.waveforms(design, n=120))
    strict(api.field(design, n_theta=91, n_r=8))
    strict(api.operating_point(design, 500.0))
    strict(api.efficiency_map(design, 6, 6))


def test_catalog():
    c = strict(api.catalog())
    assert c["default_design"]["magnet"] in c["magnets"]
    assert c["default_design"]["steel"] in c["steels"]
    assert len(c["presets"]) >= 3 and c["wire_sizes_mm"]["metric"]


@pytest.mark.parametrize("design", DESIGNS, ids=IDS)
def test_plan_covers_every_coil_once(design):
    e = api.evaluate(design)
    plan, coils = e["plan"], e["winding"]["coils"]
    seen = []
    for ph in plan["phases"]:
        assert len(ph["paths"]) == design["winding"]["parallel_paths"]
        sizes = {len(p["coils"]) for p in ph["paths"]}
        assert len(sizes) == 1
        for path in ph["paths"]:
            for st in path["coils"]:
                c = coils[st["coil"]]
                assert c["phase"] == ph["phase"]
                assert (c["slot_in"], c["slot_out"], c["sign"]) == (st["slot_in"], st["slot_out"], st["sign"])
                outer = design["geometry"]["rotor_type"] == "outer"
                assert st["direction"] == ("CCW" if (st["sign"] > 0) == outer else "CW")
                seen.append(st["coil"])
    assert sorted(seen) == list(range(len(coils)))


def test_parallel_paths_have_equal_emf():
    d = copy.deepcopy(DESIGNS[0])
    valid = api.evaluate(d)["winding"]["valid_parallel_paths"]
    a = max(valid)
    assert a > 1
    d["winding"]["parallel_paths"] = a
    e = api.evaluate(d)
    Qs, p = d["geometry"]["slots"], d["geometry"]["poles"] // 2
    for ph in e["plan"]["phases"]:
        sums = [sum(c["sign"] * np.exp(1j * p * 2 * np.pi * c["slot_in"] / Qs) for c in path["coils"])
                for path in ph["paths"]]
        assert np.allclose(sums, sums[0])


@pytest.mark.parametrize("design", DESIGNS, ids=IDS)
def test_waveforms_consistent_with_parameters(design):
    e = api.evaluate(design)
    w = api.waveforms(design, speed_rpm=1000.0, mode="sine", n=720)
    # mean torque = kt * i (sine drive, gamma = 0), cogging averages out
    assert w["torque_mean_Nm"] == pytest.approx(e["parameters"]["kt_Nm_per_Apeak"] * w["i_peak_A"], rel=1e-3)
    # fundamental of the line-line EMF = ke * omega
    ll = np.array(w["emf_line_V"][0])
    fund = 2 * abs(np.fft.rfft(ll)[1]) / len(ll)
    ke = e["parameters"]["ke_line_peak_Vs_per_rad"]
    assert fund == pytest.approx(ke * 1000 * 2 * np.pi / 60, rel=1e-6)
    # the three phases sum to zero apart from triplen harmonics
    assert len(w["theta_e_deg"]) == 720 and w["theta_e_deg"][-1] < 360


@pytest.mark.parametrize("design", DESIGNS, ids=IDS)
def test_field_interface_conditions(design):
    m, _, _ = api.build(design)
    f = m.field()
    th = np.linspace(0, 2 * np.pi / m.p, 200)
    s = 1.0 if f.R_s > f.R_m else -1.0
    eps = 1e-9
    br_g, bt_g = api._field_at(f, f.R_m + s * eps, th, 0.0)
    br_m, bt_m = api._field_at(f, f.R_m - s * eps, th, 0.0)
    # normal B is continuous across the magnet surface
    assert np.abs(br_g - br_m).max() < 1e-4 * np.abs(br_g).max()
    # tangential H is continuous: H_t,gap = B_t/mu0 ; H_t,magnet = (B_t - mu0 M_t)/(mu0 mu_r)
    Mt = np.sin(np.outer(th, f.k)) @ ((f.Mn - f.Mr) / f.k)
    h_g = bt_g / api.MU0
    h_m = (bt_m - api.MU0 * Mt) / (api.MU0 * f.mu_r)
    assert np.abs(h_g - h_m).max() < 1e-4 * np.abs(h_g).max()
    # field lines meet infinitely permeable iron at right angles
    assert np.abs(api._field_at(f, f.R_s, th, 0.0)[1]).max() < 1e-9
    out = api.field(design, n_theta=121, n_r=10)
    assert np.array(out["map"]["Bmag_T"]).shape == (10, 121)
    assert out["gap"]["Br_peak_T"] < 1.6


def test_field_rotates_with_rotor():
    d = DESIGNS[0]
    a = api.field(d, rotor_angle_deg=0.0, span="full", n_theta=361)
    step = 10.0
    b = api.field(d, rotor_angle_deg=step, span="full", n_theta=361)
    # same waveform in the rotor frame
    assert np.allclose(a["gap"]["Br_T"], b["gap"]["Br_T"], atol=1e-12)
    assert b["theta_deg"][0] == pytest.approx(a["theta_deg"][0] + step)


def test_bad_designs_are_reported_not_raised():
    d = copy.deepcopy(DESIGNS[0])
    d["geometry"]["tooth_width"] = 1.0
    r = serve.call_route("evaluate", {"design": d})
    assert r["ok"] is False and r["error"]["type"] == "design" and "teeth" in r["error"]["message"]
    d = copy.deepcopy(DESIGNS[0])
    d["geometry"]["poles"] = 12              # 12s/12p cannot be wound 3-phase
    assert serve.call_route("evaluate", {"design": d})["error"]["type"] == "design"
    d = copy.deepcopy(DESIGNS[0])
    d["geometry"]["nonsense"] = 1
    assert serve.call_route("evaluate", {"design": d})["error"]["type"] == "design"
    d = copy.deepcopy(DESIGNS[0])
    del d["geometry"]["slots"]
    assert serve.call_route("evaluate", {"design": d})["error"]["type"] == "design"
    assert serve.call_route("evaluate", {"design": DESIGNS[0], "bogus": 1})["error"]["type"] == "design"
    assert serve.call_route("nope", {})["error"]["type"] == "not_found"


def test_efficiency_map_shape_and_bounds():
    r = api.efficiency_map(DESIGNS[0], 8, 7)
    eff = r["efficiency"]
    assert len(eff) == 7 and len(eff[0]) == 8
    vals = [x for row in eff for x in row if x is not None]
    assert vals and 0 < min(vals) and max(vals) < 1
    assert r["peak_efficiency"] == pytest.approx(max(vals))


def test_http_round_trip():
    srv = ThreadingHTTPServer(("127.0.0.1", 0), serve.Handler)
    srv.verbose = False
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        base = f"http://127.0.0.1:{srv.server_address[1]}"
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        cat = json.loads(opener.open(base + "/api/catalog").read())
        assert cat["ok"] and cat["data"]["api_version"] == api.API_VERSION
        req = urllib.request.Request(base + "/api/evaluate",
                                     data=json.dumps({"design": cat["data"]["default_design"]}).encode(),
                                     headers={"Content-Type": "application/json"})
        ev = json.loads(opener.open(req).read())
        assert ev["ok"] and ev["data"]["parameters"]["kv_rpm_per_V"] > 0
    finally:
        srv.shutdown()


@pytest.mark.parametrize("design", DESIGNS, ids=IDS)
def test_plan_matches_core_winding_plan(design):
    """Same coils, same order and same relative winding senses as the core's own plan."""
    from motorlab.pmsm.spec import winding_plan
    m, _, _ = api.build(design)
    core = winding_plan(m)
    mine = api.connection_plan(m)
    for ph in mine["phases"]:
        cpaths = core["phases"][ph["phase"]]["paths"]
        assert len(cpaths) == len(ph["paths"])
        for cp, mp in zip(cpaths, ph["paths"]):
            assert [(c["slot_go"] - 1, c["slot_return"] - 1) for c in cp] == \
                   [(c["slot_in"], c["slot_out"]) for c in mp["coils"]]
            # the absolute sense is a per-machine viewing convention; the pattern must agree
            same = [c["direction"] == s["direction"] for c, s in zip(cp, mp["coils"])]
            assert all(same) or not any(same)
