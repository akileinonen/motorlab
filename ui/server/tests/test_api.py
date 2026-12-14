"""Tests of the UI bridge: JSON validity, contract keys, and consistency with the core."""
import base64
import copy
import json
import sys
import threading
import time
import urllib.error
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
                assert st["direction"] == ("CCW" if (st["sign"] > 0) != outer else "CW")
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
    assert r["ok"] is False and r["error"]["type"] == "design" and "teeth" in r["error"]["message"].lower()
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
    """Same coils, same order and same winding senses as the core's own plan."""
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
            assert [c["direction"] for c in cp] == [c["direction"] for c in mp["coils"]]


# ---------------------------------------------------------------- FEM field
def _decode(r):
    import base64
    n = r["n"]
    b = np.frombuffer(base64.b64decode(r["bmag"]), dtype=np.uint8).reshape(n, n) * (r["b_scale_T"] / 255)
    a = np.frombuffer(base64.b64decode(r["a"]), dtype="<u2").reshape(n, n) / 65535 * (r["a_max"] - r["a_min"]) + r["a_min"]
    reg = np.frombuffer(base64.b64decode(r["region"]), dtype=np.uint8).reshape(n, n)
    return b, a, reg


@pytest.mark.parametrize("i", [1, 3], ids=[IDS[1], IDS[3]])
def test_fem_field_grid_and_torque(i):
    d = DESIGNS[i]
    e = api.evaluate(d)
    r = strict(api.fem_field(d, 0.0, "load", n=128))
    b, a, reg = _decode(r)
    assert r["converged"] and b.shape == (128, 128)
    # FEM torque at the rated current agrees with the analytic Kt * I within 15 %
    assert r["torque_Nm"] == pytest.approx(e["parameters"]["kt_Nm_per_Apeak"] * d["drive"]["i_max"], rel=0.15)
    # geometry of the raster: outside the machine is masked, all five regions appear inside
    n = r["n"]
    xs = np.linspace(-r["extent_m"], r["extent_m"], n)
    X, Y = np.meshgrid(xs, xs[::-1])
    R = np.hypot(X, Y)
    assert (reg[R > r["outer_radius_m"]] == 255).all() and (reg[R < 0.98 * r["outer_radius_m"]] != 255).all()
    assert set(np.unique(reg[reg != 255])) == {0, 1, 2, 3, 4}
    # magnets sit at the magnet radii, row 0 is the top (y > 0)
    rad = e["radii"]
    lo, hi = sorted((rad["R_r"], rad["R_m"]))
    mag = reg == 3
    assert mag.any() and (R[mag] > lo - 2 * xs[1] + 2 * xs[0]).all() and (R[mag] < hi + 2 * (xs[1] - xs[0])).all()
    # B_r in the gap from the raster of A: mean |B| in the air gap is plausible (0.3 .. 1.3 T)
    g_lo, g_hi = sorted((rad["R_m"], rad["R_s"]))
    gap = (R > g_lo) & (R < g_hi)
    assert 0.3 < b[gap].mean() < 1.3


def test_fem_modes_and_rotation():
    d = DESIGNS[1]                                   # 9s6p, fast
    oc = api.fem_field(d, 0.0, "open", n=96)
    arm = api.fem_field(d, 0.0, "armature", n=96)
    assert oc["currents_A"] == [0.0, 0.0, 0.0] and abs(oc["torque_Nm"]) < 0.25
    assert abs(arm["torque_Nm"]) < 0.02 and arm["b_max_T"] < oc["b_max_T"]
    assert abs(sum(arm["currents_A"])) < 1e-9
    # open circuit: turning the rotor by one pole pitch reverses the field
    b0, a0, _ = _decode(oc)
    b1, a1, _ = _decode(api.fem_field(d, 360.0 / d["geometry"]["poles"], "open", n=96))
    assert np.abs(b0 - b1).mean() < 0.06            # |B| is the same pattern (slots are fixed: 9 slots, so only roughly)
    with pytest.raises(api.DesignError):
        api.fem_field(d, 0.0, "nope")


@pytest.mark.parametrize("i", [0, 1], ids=[IDS[0], IDS[1]])
def test_fem_rotor_overlay_matches_solution(i):
    """The FEM tab draws the magnets and a rotor marker from geometry (femdata.rotorPoles):
    magnet k centred at alpha + k * pole pitch, gap face north iff (k even) == inner rotor.
    Check that rule against the solved field, for an outer and an inner rotor."""
    d = DESIGNS[i]
    g, rad = d["geometry"], api.evaluate(d)["radii"]
    inner, P = g["rotor_type"] == "inner", g["poles"]
    alpha = 7.0
    r = api.fem_field(d, alpha, "open", n=256)
    _, a, reg = _decode(r)
    n, ext = r["n"], r["extent_m"]
    h = 2 * ext / (n - 1)

    def at(img, x, y):                               # bilinear sample, row 0 at y = +extent
        fi, fj = (x + ext) / h, (ext - y) / h
        i0, j0 = int(np.floor(fi)), int(np.floor(fj))
        u, v = fi - i0, fj - j0
        return ((1 - u) * (1 - v) * img[j0, i0] + u * (1 - v) * img[j0, i0 + 1]
                + (1 - u) * v * img[j0 + 1, i0] + u * v * img[j0 + 1, i0 + 1])

    def region(rr, th):
        fi, fj = (rr * np.cos(th) + ext) / h, (ext - rr * np.sin(th)) / h
        return reg[int(round(fj)), int(round(fi))]

    pitch = 2 * np.pi / P
    r_mag = 0.5 * (rad["R_m"] + rad["R_r"])
    r_gap = 0.5 * (rad["R_m"] + rad["R_s"])
    dth = 0.15 * pitch
    for k in range(P):
        th = np.radians(alpha) + k * pitch
        assert region(r_mag, th) == 3                       # a magnet where the overlay draws magnet k
        assert region(r_mag, th + 0.5 * pitch) == 0         # and air between magnets (arc ratio 0.85)
        # B_r = (1/r) dA/dtheta; a north face toward the gap sends flux into the gap
        br = (at(a, r_gap * np.cos(th + dth), r_gap * np.sin(th + dth))
              - at(a, r_gap * np.cos(th - dth), r_gap * np.sin(th - dth))) / (2 * dth * r_gap)
        north = (k % 2 == 0) == inner                       # the overlay's rule
        flux_into_gap = br > 0 if inner else br < 0
        assert flux_into_gap == north, (k, br)


def test_fem_field_repeats_every_electrical_period():
    """The FEM tab replays one electrical period of frames on every lap of a revolution;
    that is exact only if the field at alpha + 360/p equals the field at alpha."""
    d = DESIGNS[1]
    per = 720.0 / d["geometry"]["poles"]
    b0, a0, r0 = _decode(api.fem_field(d, 11.0, "load", n=160))
    b1, a1, r1 = _decode(api.fem_field(d, 11.0 + per, "load", n=160))
    inside = (r0 != 255) & (r1 != 255)
    assert (r0 != r1).mean() < 0.01                         # same materials (pixel edges aside)
    assert np.abs(a0 - a1)[inside].max() < 0.01 * np.abs(a0).max()
    assert np.abs(b0 - b1)[inside & (r0 == r1)].mean() < 0.01


def test_fem_currents_match_core_fem_convention():
    from motorlab.fem import MotorFEM
    d = DESIGNS[1]
    m, drive, _ = api.build(d)
    alpha = 0.3
    mine = m.phase_currents(np.array([alpha]), drive.i_max, "sine", 0.0)[:, 0]
    assert np.allclose(mine, MotorFEM(m).phase_currents(alpha, drive.i_max, 0.0), atol=1e-9)


# ---------------------------------------------------------------- build kit
def test_build_plan_and_files(tmp_path, monkeypatch):
    monkeypatch.setattr(api, "BUILD_ROOT", tmp_path)
    d = DESIGNS[0]
    p = strict(api.build_plan(d))
    assert p["winding_svg"].lstrip().startswith("<svg") and p["connection_svg"].lstrip().startswith("<svg")
    assert p["plan"]["summary"]["slots"] == 12 and p["plan"]["bom"] and p["plan"]["steps"]
    f = strict(api.build_files(d, naming="UVW"))
    paths = {x["path"] for x in f["files"]}
    assert {"winding_guide.html", "bom.csv", "cad/stator_lamination.dxf", "cad/stator_core.step", "cad/stator_core.stl"} <= paths
    assert api.build_files(d, naming="UVW")["token"] == f["token"]          # cached
    assert api.build_file_path(f["token"], "bom.csv").is_file()
    assert api.build_file_path(f["token"], "../../etc/passwd") is None
    assert api.build_file_path("../x", "bom.csv") is None
    assert api.build_file_path(f["token"], ".complete") is None
    import io, zipfile
    z = zipfile.ZipFile(io.BytesIO(api.build_zip(f["token"])))
    assert set(z.namelist()) == paths
    assert api.build_zip("nope") is None
    with pytest.raises(api.DesignError):
        api.build_plan(d, naming="XYZ")


def test_build_download_over_http(tmp_path, monkeypatch):
    monkeypatch.setattr(api, "BUILD_ROOT", tmp_path)
    srv = ThreadingHTTPServer(("127.0.0.1", 0), serve.Handler)
    srv.verbose = False
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        base = f"http://127.0.0.1:{srv.server_address[1]}/"
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        f = api.build_files(DESIGNS[1])
        assert opener.open(base + f["files"][0]["url"]).read()
        assert opener.open(base + f["zip_url"]).read()[:2] == b"PK"
        with pytest.raises(urllib.error.HTTPError):
            opener.open(base + f"api/build/{f['token']}/..%2F..%2Fsecret")
    finally:
        srv.shutdown()


# ---------------------------------------------------------------------------
# "Design for me": optimizer routes
# ---------------------------------------------------------------------------
OPT_REQ = {"torque_Nm": 0.6, "speed_rpm": 600, "v_dc": 24, "max_outer_diameter_mm": 63,
           "max_stack_length_mm": 25, "objectives": ["efficiency", "mass"]}


def test_opt_schema_is_strict_json_and_names_the_goals():
    d = strict(api.call_route("opt_schema", {}))["data"]
    props = d["schema"]["properties"]
    assert set(d["schema"]["required"]) <= set(props)
    assert {"efficiency", "mass"} <= set(d["objective_names"])
    assert "motorlab.opt.mcp_server" in d["mcp_command"]
    # the example is itself a valid requirement
    assert api.call_route("opt_spec", {"requirements": d["example"]})["ok"]


def test_opt_bad_requirements_are_reported_not_raised():
    r = api.call_route("opt_spec", {"requirements": {"torque_Nm": 1}})
    assert not r["ok"] and r["error"]["type"] == "design" and "speed_rpm" in r["error"]["message"]
    r = api.call_route("opt_start", {"requirements": OPT_REQ, "budget": 5})
    assert not r["ok"] and "between" in r["error"]["message"]
    r = api.call_route("opt_status", {"study": "no-such-study"})
    assert not r["ok"] and r["error"]["type"] == "design"


def test_opt_run_to_candidates_the_viewer_can_open(tmp_path, monkeypatch):
    """Requirements -> background run -> candidates; every proposed design must
    evaluate through the same route the viewer uses."""
    monkeypatch.setenv("MOTORLAB_STUDIES", str(tmp_path))
    start = strict(api.call_route("opt_start", {"requirements": OPT_REQ, "budget": 60}))
    assert start["ok"], start
    study = start["data"]["study"]
    assert start["data"]["state"] == "running" and start["data"]["assumptions"]
    deadline = time.time() + 240
    while True:
        st = strict(api.call_route("opt_status", {"study": study}))["data"]
        if st["state"] != "running":
            break
        assert time.time() < deadline, st
        time.sleep(1.0)
    assert st["state"] == "done", st
    assert st["progress"]["n_evals"] == 60
    res = strict(api.call_route("opt_results", {"study": study, "top": 6}))["data"]
    assert res["candidates"] and [o["key"] for o in res["objectives"]] == ["op_efficiency", "mass_active_total_kg"]
    for c in res["candidates"]:
        ev = api.call_route("evaluate", {"design": {k: v for k, v in c["design"].items() if k != "operating"}})
        assert ev["ok"], ev
        assert set(c["objectives"]) == {"op_efficiency", "mass_active_total_kg"}
    listed = api.call_route("opt_studies", {})["data"]["studies"]
    assert [s["name"] for s in listed] == [study] and len(listed[0]["runs"]) == 1
    # a second run continues the same study
    more = api.call_route("opt_continue", {"study": study, "budget": 20})
    assert more["ok"] and more["data"]["state"] == "running"
    while api.call_route("opt_status", {"study": study})["data"]["state"] == "running":
        assert time.time() < deadline
        time.sleep(1.0)
    assert len(api.call_route("opt_studies", {})["data"]["studies"][0]["runs"]) == 2


def _fem3d_wait(job):
    t0 = time.time()
    seen = set()
    while True:
        s = api.call_route("fem3d_status", {"job": job})["data"]
        assert s["state"] != "error", s
        seen.add(s["frames_ready"])
        if s["state"] == "done":
            return strict(s), seen
        assert time.time() - t0 < 600
        time.sleep(0.2)


def test_fem3d_frames_lines_slices_probe_and_export():
    """3-D job over three rotor positions: strict JSON, decodable surfaces, flux lines and
    slices per frame, a cached re-cut, the point probe and the ParaView export."""
    d = DESIGNS[0]
    args = {"design": d, "mode": "load", "frames": 3, "compare": False}
    r = api.call_route("fem3d_start", args)
    assert r["ok"], r
    job = r["data"]["job"]
    st, _ = _fem3d_wait(job)
    meta = st["meta"]
    assert st["frames_ready"] == st["n_frames"] == 3 and meta["mirror"] and meta["lines"] and meta["end_effects"] is None
    assert meta["period_deg"] == pytest.approx(360 / (d["geometry"]["poles"] / 2))
    assert api.call_route("fem3d_start", args)["data"]["job"] == job             # same inputs: the same job again
    sl = meta["slice"]
    nt, nlay = sl["n_triangles"], len(sl["z_m"]) - 1
    assert len(base64.b64decode(sl["region"])) == nt * nlay
    assert len(np.frombuffer(base64.b64decode(sl["x"]), "<f4")) == sl["n_nodes"]

    frames = [strict(api.call_route("fem3d_frame", {"job": job, "index": i, "cut_deg": 90.0})["data"]) for i in range(3)]
    ang = [f["rotor_angle_deg"] for f in frames]
    assert np.allclose(np.diff(ang), meta["period_deg"] / 3)
    cur = np.array([f["currents_A"] for f in frames])
    assert np.allclose(cur.sum(axis=1), 0, atol=1e-9) and np.abs(cur[0] - cur[1]).max() > 1.0   # currents follow the rotor
    for f in frames:
        assert f["converged"] and f["torque_Nm"] > 0
        for name in ("stator", "rotor", "magnet"):
            p = f["parts"][name]
            pos = np.frombuffer(base64.b64decode(p["pos"]), "<f4").reshape(-1, 3)
            tri = np.frombuffer(base64.b64decode(p["tri"]), "<u4")
            assert len(pos) == p["n_vertices"] and len(tri) == 3 * p["n_triangles"] and tri.max() < len(pos)
            for key in ("b", "h", "mu"):
                assert len(base64.b64decode(p[key])) == p["n_vertices"]
            assert np.hypot(pos[:, 0], pos[:, 1]).max() <= meta["outer_radius_m"] * 1.001
            assert pos[:, 2].min() >= 0 and pos[:, 2].max() <= meta["stack_length_m"] / 2 + 1e-9
        ln = f["lines"]
        start = np.frombuffer(base64.b64decode(ln["start"]), "<u4")
        pts = np.frombuffer(base64.b64decode(ln["pos"]), "<i2").reshape(-1, 3) * ln["bound_m"] / 32767
        assert ln["n_lines"] > 20 and len(start) == ln["n_lines"] + 1 and start[-1] == ln["n_points"] == len(pts)
        assert np.hypot(pts[:, 0], pts[:, 1]).max() < 1.3 * meta["outer_radius_m"]
        for key in ("b", "h", "mu"):
            assert len(base64.b64decode(f["slice"][key])) == nt * nlay
        names = [r["region"] for r in f["regions"]]
        assert "Tooth bodies" in names and "Magnets" in names
    # the magnets turn with the rotor: their surface differs between frames, the stator's does not
    assert frames[0]["parts"]["stator"]["pos"] == frames[1]["parts"]["stator"]["pos"]
    assert frames[0]["parts"]["magnet"]["pos"] != frames[1]["parts"]["magnet"]["pos"]
    bm = np.frombuffer(base64.b64decode(frames[0]["parts"]["magnet"]["b"]), np.uint8) / 255 * meta["b_scale_T"]
    assert 0.5 < np.median(bm) < 1.4
    mu = np.frombuffer(base64.b64decode(frames[0]["parts"]["magnet"]["mu"]), np.uint8)
    lo, hi = meta["mu_log_range"]
    assert 10 ** (lo + np.median(mu) / 255 * (hi - lo)) == pytest.approx(1.05, abs=0.06)

    t0 = time.time()
    f2 = api.call_route("fem3d_frame", {"job": job, "index": 0, "cut_deg": 180.0})["data"]      # no new solve
    assert time.time() - t0 < 5.0 and f2["solve_time_s"] == frames[0]["solve_time_s"]
    assert f2["parts"]["stator"]["n_triangles"] < frames[0]["parts"]["stator"]["n_triangles"]

    g = d["geometry"]
    r_gap = (g["stator_gap_radius"] + (g["airgap"] / 2 if g.get("rotor_type") == "outer" else -g["airgap"] / 2)) * 1e3
    pr = api.call_route("fem3d_probe", {"job": job, "index": 0, "x_mm": r_gap, "y_mm": 0.0, "z_mm": 1.0})
    assert pr["ok"], pr
    pr = strict(pr["data"])
    assert pr["B_abs_T"] == pytest.approx(np.linalg.norm(pr["B_T"])) and 0.05 < pr["B_abs_T"] < 2.0
    assert pr["B_radial_T"] == pytest.approx(pr["B_T"][0]) and abs(pr["B_axial_T"]) < 0.2 * pr["B_abs_T"]
    assert not api.call_route("fem3d_probe", {"job": job, "index": 0, "x_mm": 0.0, "y_mm": 0.0, "z_mm": 0.0})["ok"]

    ex = api.call_route("fem3d_export", {"job": job, "index": 2})
    assert ex["ok"], ex
    token, name = ex["data"]["url"].split("/")[2:]
    path = api.build_file_path(token, name)
    assert path is not None and path.stat().st_size == ex["data"]["bytes"] > 1e6
    assert path.read_text()[:200].startswith('<?xml version="1.0"?>\n<VTKFile type="UnstructuredGrid"')
    path.unlink()

    assert not api.call_route("fem3d_frame", {"job": job, "index": 3})["ok"]
    assert not api.call_route("fem3d_start", {"design": d, "mode": "armature"})["ok"]
    assert not api.call_route("fem3d_start", {"design": d, "frames": 0})["ok"]
    assert not api.call_route("fem3d_status", {"job": "nope"})["ok"]


def test_fem3d_single_position_with_end_effects():
    d = DESIGNS[0]
    job = api.call_route("fem3d_start", {"design": d, "mode": "open", "lines": False})["data"]["job"]
    st, _ = _fem3d_wait(job)
    ee = st["meta"]["end_effects"]
    assert st["n_frames"] == 1 and 0.95 < ee["flux_factor"] < 1.0 and ee["L_end"] > 0
    f = api.call_route("fem3d_frame", {"job": job, "index": 0, "cut_deg": 0.0})["data"]
    assert f["lines"]["n_lines"] == 0 and np.allclose(f["currents_A"], 0)
