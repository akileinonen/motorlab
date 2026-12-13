"""Winding plan: polarity, direction, grouping, lengths and resistances are
checked against the simulator and against independent calculations."""
import itertools
import json
from math import cos, pi, sin, sqrt

import numpy as np
import pytest

from motorlab.buildkit import plan as B
from motorlab.buildkit.plan import BuildError, resolve, winding_plan
from motorlab.core.materials import ALPHA_CU, DENSITY_CU, rho_cu
from motorlab.winding.layout import Winding

from build_helpers import CASES, make_design


def all_coils(plan):
    return [c for ph in plan["phases"] for p in ph["paths"] for c in p["coils"]]


# ---------------------------------------------------------------- polarity
def test_plan_reproduces_the_simulator_conductor_matrix(design):
    """Start lead goes down its slot (current away, -1), finish comes up (+1):
    summed per phase and slot this must be exactly the simulator's C[ph, s]."""
    inp = resolve(design)
    plan = winding_plan(design)
    C = np.zeros((3, inp.winding.Qs), dtype=int)
    for ph in plan["phases"]:
        for p in ph["paths"]:
            for c in p["coils"]:
                C[ph["index"], c["finish_slot"] - 1] += 1
                C[ph["index"], c["start_slot"] - 1] -= 1
    np.testing.assert_array_equal(C, inp.winding.conductor_matrix())
    ids = [c["coil_index"] for c in all_coils(plan)]
    assert sorted(ids) == list(range(len(inp.winding.coils)))       # every coil exactly once


def test_cw_ccw_matches_a_turn_traced_in_3d(design):
    """Trace one turn as the guide describes it and look at it from the air gap."""
    inp = resolve(design)
    g = inp.geometry
    plan = winding_plan(design)
    Qs, R = inp.winding.Qs, g.R_slot_mid
    for c in all_coils(plan):
        a_s, a_f = 2 * pi * (c["start_slot"] - 1) / Qs, 2 * pi * (c["finish_slot"] - 1) / Qs
        s, f = np.array([R * cos(a_s), R * sin(a_s)]), np.array([R * cos(a_f), R * sin(a_f)])
        # lead end is z = +1 (towards the viewer); down the start slot, up the finish slot
        loop = np.array([[*s, 1.0], [*s, -1.0], [*f, -1.0], [*f, 1.0]])
        area = 0.5 * sum(np.cross(loop[i], loop[(i + 1) % 4]) for i in range(4))
        # coil axis: from the machine axis through the middle of the coil (short way round)
        mid = s + f
        radial = np.array([*(mid / np.linalg.norm(mid)), 0.0])
        # the viewer stands in the air gap: inside the stator for an inner rotor
        view = radial if g.rotor_type == "inner" else -radial     # direction the viewer looks
        ccw_for_viewer = np.dot(area, view) < 0                   # normal pointing at the viewer
        assert c["direction"] == ("CCW" if ccw_for_viewer else "CW")
        assert c["turns"] == inp.wspec.turns_per_coil


def test_phase_order_and_rotation_direction_match_flux_linkage(design):
    """Phase B must lag phase A by 120 deg electrical when the rotor turns the way the plan says."""
    inp = resolve(design)
    m = inp.machine
    plan = winding_plan(design)
    p = m.p
    alpha = np.linspace(0, 2 * pi / p, 360, endpoint=False)
    psi = m.flux_linkage(alpha)
    # fundamental phasors: psi = Re(P exp(-j p alpha))
    Pf = (psi * np.exp(1j * p * alpha)).mean(axis=1) * 2
    lag_b = np.angle(Pf[1] / Pf[0])          # +120 deg: B lags A for increasing alpha
    ccw = plan["connection"]["rotation"]["direction_from_lead_end"] == "counter-clockwise"
    assert abs(abs(lag_b) - 2 * pi / 3) < 1e-6
    assert (lag_b > 0) == ccw
    assert B.rotation_sense(inp.winding) == (1 if ccw else -1)


# ---------------------------------------------------------------- known schemes
def _variants(s):
    """All notations of the same physical winding: rotate, mirror, rename phases, flip all."""
    out = set()
    for perm in itertools.permutations("ABC"):
        m = {**dict(zip("ABC", perm)), **dict(zip("abc", (x.lower() for x in perm))), "-": "-"}
        t = "".join(m[c] for c in s)
        for u in (t, t.swapcase()):
            # looking from the other end reverses the tooth order and swaps CW with CCW
            for v in (u, u[::-1].swapcase()):
                for k in range(len(v)):
                    out.add(v[k:] + v[:k])
    return out


@pytest.mark.parametrize("case,reference", [
    ("12s14p_outer", "AabBCcaABbcC"),      # dLRK
    ("12s10p_inner", "AabBCcaABbcC"),
    ("12s14p_lrk", "A-b-C-a-B-c-"),        # LRK
    ("9s6p_outer", "ABCABCABC"),
    ("18s16p_outer", "AaABbBCcCAaABbBCcC"),
])
def test_scheme_is_the_published_one(case, reference):
    plan = winding_plan(CASES[case])
    assert plan["summary"]["scheme"] in _variants(reference)


def test_scheme_family_labels():
    assert winding_plan(CASES["12s14p_lrk"])["summary"]["family"].startswith("LRK")
    assert winding_plan(CASES["12s14p_outer"])["summary"]["family"].startswith("dLRK")
    assert "distributed" in winding_plan(CASES["36s4p_inner"])["summary"]["family"]
    assert winding_plan(CASES["12s14p_lrk"])["summary"]["wound_teeth"] == [1, 3, 5, 7, 9, 11]


# ---------------------------------------------------------------- parallel paths
@pytest.mark.parametrize("Qs,poles,layers", [(12, 10, 2), (12, 14, 2), (12, 8, 2), (24, 20, 2),
                                             (36, 4, 2), (24, 4, 1), (18, 16, 2), (36, 30, 2),
                                             (12, 14, 1), (27, 24, 2), (48, 8, 2)])
def test_parallel_paths_have_identical_emf_phasors(Qs, poles, layers):
    wd = Winding(Qs, poles, layers=layers)
    for a in wd.valid_parallel_paths():
        for ph in range(3):
            groups, kind = B.group_parallel_paths(wd, ph, a)
            assert sorted(i for g in groups for i in g) == [i for i, c in enumerate(wd.coils)
                                                            if c.phase == ph]
            sums = [sum(B.coil_phasor(wd, wd.coils[i]) for i in g) for g in groups]
            assert all(abs(s - sums[0]) < 1e-9 for s in sums)
            assert abs(sums[0]) * a == pytest.approx(
                abs(sum(B.coil_phasor(wd, c) for c in wd.coils if c.phase == ph)))
    bad = next(a for a in range(2, 50) if a not in wd.valid_parallel_paths())
    with pytest.raises(BuildError):
        B.group_parallel_paths(wd, 0, bad)


def test_adjacent_grouping_is_preferred_when_possible():
    wd = Winding(12, 10)
    groups, kind = B.group_parallel_paths(wd, 0, 2)
    assert kind == "adjacent"
    for g in groups:                                  # the two coils of a path are neighbours
        slots = sorted(wd.coils[i].slot_in for i in g)
        assert (slots[1] - slots[0]) % 12 in (1, 11)


def test_invalid_parallel_paths_rejected_by_the_design_loader():
    with pytest.raises(ValueError):
        winding_plan(make_design("inner", 12, 10, parallel_paths=3))


# ---------------------------------------------------------------- lengths, mass, resistance
@pytest.mark.parametrize("extra", [{}, {"parallel_paths": 2}, {"connection": "delta"},
                                   {"connection": "delta", "parallel_paths": 2, "strands": 3}])
def test_resistance_and_copper_match_the_simulator(design, extra):
    if extra.get("parallel_paths", 1) not in resolve(design).winding.valid_parallel_paths():
        pytest.skip("this slot/pole combination has no such parallel grouping")
    design["winding"].update(extra)
    inp = resolve(design)
    m, w = inp.machine, inp.wspec
    for T in (20.0, 75.0):
        plan = winding_plan(design, {"ambient_C": T})
        r = plan["resistance"]
        for v in r["phase_active_ohm"].values():
            assert v == pytest.approx(m.phase_resistance(T), rel=1e-12)
        k = 2.0 if w.connection == "star" else 2.0 / 3.0
        for v in r["line_to_line_active_ohm"].values():
            assert v == pytest.approx(k * m.phase_resistance(T), rel=1e-12)
            assert v == pytest.approx(2 * m.resistance_star(T), rel=1e-12)
        assert plan["checks"]["simulator"]["phase_resistance_ohm"] == pytest.approx(m.phase_resistance(T))
    plan = winding_plan(design)
    wire = plan["wire"]
    assert wire["mean_turn_length_mm"] == pytest.approx(m.mean_turn_length * 1e3, rel=1e-12)
    n_coils = len(inp.winding.coils)
    active_mass = n_coils * wire["length_per_coil_m"] * w.strands * pi * w.wire_diameter ** 2 / 4 * DENSITY_CU
    assert active_mass == pytest.approx(m.copper_mass, rel=1e-12)
    # the wire actually cut includes jumpers and leads, so it is a little more
    assert m.copper_mass * 1e3 < wire["copper_mass_g"] < 1.6 * m.copper_mass * 1e3 + 15
    total = sum(p["wire_length_m"] for ph in plan["phases"] for p in ph["paths"]) * w.strands
    assert wire["total_length_m"] == pytest.approx(total)
    assert wire["length_to_buy_m"] == pytest.approx(1.1 * total)
    assert wire["pieces_to_cut"] == 3 * w.parallel_paths * w.strands


def test_measured_resistance_adds_jumpers_and_leads_only(design):
    plan = winding_plan(design, {"lead_length": 0.2})
    inp = resolve(design)
    w = inp.wspec
    r_m = rho_cu(20.0) / (w.strands * pi * w.wire_diameter ** 2 / 4)
    for ph in plan["phases"]:
        for p in ph["paths"]:
            extra = sum(j["length_m"] for j in p["jumpers"]) + 0.4
            assert p["resistance_ohm"] - p["resistance_active_ohm"] == pytest.approx(r_m * extra)
            assert len(p["jumpers"]) == len(p["coils"]) - 1
            for j, (c0, c1) in zip(p["jumpers"], zip(p["coils"], p["coils"][1:])):
                assert (j["from"], j["to"]) == (c0["id"], c1["id"])
                assert (j["from_slot"], j["to_slot"]) == (c0["finish_slot"], c1["start_slot"])
                assert 0 <= j["slot_pitches"] <= inp.winding.Qs // 2


def _network_resistance(branches, a, b, n=3):
    """Resistance between nodes a and b by nodal analysis (independent of the formula)."""
    G = np.zeros((n, n))
    for i, j, r in branches:
        G[i, i] += 1 / r; G[j, j] += 1 / r; G[i, j] -= 1 / r; G[j, i] -= 1 / r
    keep = [k for k in range(n) if k != b]
    I = np.zeros(n); I[a] = 1.0
    v = np.linalg.solve(G[np.ix_(keep, keep)], I[keep])
    return v[keep.index(a)]


@pytest.mark.parametrize("conn", ["star", "delta"])
def test_line_to_line_values_by_nodal_analysis(conn):
    d = make_design("outer", 12, 14, connection=conn, parallel_paths=2)
    plan = winding_plan(d)
    R = list(plan["resistance"]["phase_ohm"].values())
    assert len({round(x, 9) for x in R}) > 1          # jumpers make the phases slightly unequal
    names = plan["summary"]["naming"]
    if conn == "star":
        branches = [(i, 3, R[i]) for i in range(3)]   # node 3 = star point
        n = 4
    else:   # read the topology from the plan: phase i runs from terminal i to where its end is joined
        term = {lead: t for t, tm in enumerate(plan["connection"]["terminals"]) for lead in tm["join"]}
        branches = []
        for i, ph in enumerate(plan["phases"]):
            starts = {term[p["start_lead"]] for p in ph["paths"]}
            ends = {term[p["end_lead"]] for p in ph["paths"]}
            assert len(starts) == len(ends) == 1 and starts != ends
            branches.append((starts.pop(), ends.pop(), R[i]))
        n = 3
    for i in range(3):
        j = (i + 1) % 3
        expect = _network_resistance(branches, i, j, n)
        assert plan["resistance"]["line_to_line_ohm"][f"{names[i]}-{names[j]}"] == pytest.approx(expect, rel=1e-12)


def test_temperature_table_uses_copper_coefficient():
    plan = winding_plan(make_design("outer", 12, 14), {"ambient_C": 25.0})
    r = plan["resistance"]
    for k, v in r["line_to_line_ohm"].items():
        r20 = r["at_other_temperatures"]["20"][k]
        assert v == pytest.approx(r20 * (1 + ALPHA_CU * 5.0))
        assert r["at_other_temperatures"]["40"][k] == pytest.approx(r20 * (1 + ALPHA_CU * 20.0))


# ---------------------------------------------------------------- connections
@pytest.mark.parametrize("conn,paths", [("star", 1), ("star", 2), ("delta", 1), ("delta", 2)])
def test_every_lead_is_connected_exactly_once(conn, paths):
    plan = winding_plan(make_design("inner", 12, 10, connection=conn, parallel_paths=paths))
    leads = [p[k] for ph in plan["phases"] for p in ph["paths"] for k in ("start_lead", "end_lead")]
    used = [l for t in plan["connection"]["terminals"] for l in t["join"]]
    used += [l for j in plan["connection"]["joints"] for l in j["join"]]
    assert sorted(used) == sorted(leads) and len(set(leads)) == 6 * paths
    if conn == "star":
        assert len(plan["connection"]["joints"][0]["join"]) == 3 * paths
        assert all(len(t["join"]) == paths for t in plan["connection"]["terminals"])
        assert all(l.endswith("-F") for l in plan["connection"]["joints"][0]["join"])
    else:
        assert plan["connection"]["joints"] == []
        for i, t in enumerate(plan["connection"]["terminals"]):
            assert len(t["join"]) == 2 * paths
            assert {l[0] for l in t["join"]} == {"ABC"[i], "ABC"[(i + 2) % 3]}


def test_naming_uvw_and_bad_options():
    plan = winding_plan(make_design("outer", 12, 14), {"naming": "UVW"})
    assert [t["terminal"] for t in plan["connection"]["terminals"]] == ["U", "V", "W"]
    assert {c["id"][0] for c in all_coils(plan)} == {"U", "V", "W"}
    assert set(plan["resistance"]["line_to_line_ohm"]) == {"U-V", "V-W", "W-U"}
    assert plan["connection"]["rotation"]["phase_order"] == "UVW"
    with pytest.raises(BuildError):
        winding_plan(make_design(), {"naming": "XYZ"})
    with pytest.raises(BuildError):
        winding_plan(make_design(), {"no_such_option": 1})
    with pytest.raises(BuildError):
        winding_plan({"machine_type": "induction", "geometry": {}, "winding": {}})
    with pytest.raises(BuildError):
        winding_plan({"machine_type": "spm"})


# ---------------------------------------------------------------- slot fill
def test_slot_fill_agrees_with_simulator(design):
    inp = resolve(design)
    m = inp.machine
    f = winding_plan(design)["slot_fill"]
    assert f["wires_per_slot"] == m.conductors_per_slot * inp.wspec.strands
    assert f["copper_fill"] == pytest.approx(m.copper_fill, rel=0.01)
    assert f["insulated_fill"] == pytest.approx(m.insulated_fill, rel=0.06)
    d_ins = winding_plan(design)["wire"]["insulated_diameter_mm"]
    assert f["insulated_fill"] == pytest.approx(
        f["wires_per_slot"] * pi * d_ins ** 2 / 4 / f["net_area_mm2"], rel=1e-12)
    assert f["net_area_mm2"] < f["slot_area_mm2"]


def test_slot_fill_verdict_levels_and_warnings():
    levels = []
    for turns in (5, 22, 27, 31, 40):
        plan = winding_plan(make_design("outer", 12, 14, turns_per_coil=turns))
        levels.append(plan["slot_fill"]["level"])
        if plan["slot_fill"]["level"] >= 3:
            assert any("Slot fill" in w for w in plan["warnings"])
    assert levels == sorted(levels) and levels[0] == 0 and levels[-1] == 4
    thick = winding_plan(make_design("outer", 12, 14, turns_per_coil=2, wire_diameter=2.4e-3,
                                     strands=1))
    assert not thick["slot_fill"]["wire_passes_slot_opening"]
    assert any("slot opening" in w for w in thick["warnings"])
    ump = winding_plan(make_design("outer", 9, 8, tooth_width=0.007))
    assert any("unbalanced magnetic pull" in w for w in ump["warnings"])


def test_layer_plan_arithmetic():
    plan = winding_plan(make_design("outer", 12, 14))
    lp, f = plan["slot_fill"]["layer_plan"], plan["slot_fill"]
    d = plan["wire"]["insulated_diameter_mm"]
    assert lp["turns_per_layer"] == int((11.0 - 0.4) // d)
    assert lp["layers"] == -(-40 // lp["turns_per_layer"])          # 20 turns x 2 strands
    assert lp["build_mm"] == pytest.approx(d * (1 + (lp["layers"] - 1) * sqrt(3) / 2))


# ---------------------------------------------------------------- BOM, steps, serialisation
def test_bom_quantities(design):
    inp = resolve(design)
    g = inp.geometry
    plan = winding_plan(design)
    bom = {b["item"]: b for b in plan["bom"]}
    assert bom["Magnets"]["quantity"] == g.poles
    assert bom["Slot liner"]["quantity"] == g.slots
    assert bom["Stator laminations"]["quantity"] == round(g.stack_length * 0.96 / 0.35e-3)
    assert bom["Enamelled copper wire"]["quantity"] == pytest.approx(plan["wire"]["length_to_buy_m"], abs=0.05)
    assert ("Phase separators" in bom) == (inp.wspec.layers == 2)
    steel_g = float(bom["Stator laminations"]["note"].split(";")[1].split("g")[0])
    assert steel_g == pytest.approx((inp.machine.masses()["teeth"] + inp.machine.masses()["stator_yoke"]) * 1e3, rel=0.012)


def test_plan_is_json_and_steps_cover_every_coil(design):
    plan = winding_plan(design)
    again = json.loads(json.dumps(plan))
    assert again["summary"] == plan["summary"]
    text = " ".join(i for s in plan["steps"] for i in s["items"])
    for c in all_coils(plan):
        assert f"Coil {c['id']} " in text
    kinds = [s["kind"] for s in plan["steps"]]
    assert kinds.count("wind") == 3 * plan["summary"]["parallel_paths"]
    assert "connect" in kinds and kinds.count("check") >= 2
    assert [s["n"] for s in plan["steps"]] == list(range(1, len(plan["steps"]) + 1))


def test_back_emf_check_value_matches_simulator_kv():
    d = make_design("outer", 12, 14)
    plan = winding_plan(d)
    sim = plan["checks"]["simulator"]
    m = resolve(d).machine
    # line-line rms at 1000 rpm from the line-line peak constant
    assert sim["back_emf_line_to_line_Vrms_per_1000rpm"] == pytest.approx(
        m.ke_line_peak() * 1000 * 2 * pi / 60 / sqrt(2))
    assert sim["electrical_frequency_Hz_per_1000rpm"] == pytest.approx(7 * 1000 / 60)
    assert sim["kv_rpm_per_V"] == pytest.approx(m.kv_rpm_per_volt())


def test_accepts_machine_object_and_json_path(tmp_path):
    d = make_design("inner", 12, 10)
    m = resolve(d).machine
    f = tmp_path / "my_motor.json"
    f.write_text(json.dumps(d))
    a, b, c = winding_plan(d), winding_plan(m), winding_plan(str(f))
    assert a["phases"] == b["phases"] == c["phases"]
    assert a["resistance"]["line_to_line_ohm"] == b["resistance"]["line_to_line_ohm"]
