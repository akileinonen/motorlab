"""Magnet wire, conductors, insulation and thermal helpers."""
import json
import math

import numpy as np
import pytest

import motorlab.materials as mat
from motorlab.materials import _wire_data as W


def test_awg_formula_and_roundtrip():
    assert mat.awg_to_mm(36) == pytest.approx(0.127)
    assert mat.awg_to_mm(10) == pytest.approx(2.588, abs=1e-3)
    assert mat.awg_to_mm(-3) == pytest.approx(11.684)                 # 0000 AWG = 0.46 in
    for g in (8, 20, 31, 44):
        assert mat.mm_to_awg(mat.awg_to_mm(g)) == pytest.approx(g)


@pytest.mark.parametrize("awg", sorted(W.MWS_BARE))
def test_awg_against_mws_table(awg):
    d_in, ohm_kft = W.MWS_BARE[awg]
    w = mat.awg_wire(awg)
    assert w.d_bare / 0.0254 == pytest.approx(d_in, abs=6e-5)         # table rounds to 0.0001 in
    r = mat.RHO_CU_20 / (math.pi * (d_in * 0.0254) ** 2 / 4) * 304.8  # table's own diameter
    assert r == pytest.approx(ohm_kft, rel=0.012)


@pytest.mark.parametrize("d,R", sorted(W.ELEKTRISOLA_R.items()))
def test_iec_resistance_against_elektrisola(d, R):
    # Elektrisola's nominal uses slightly better than IACS copper (58.5 MS/m)
    assert mat.iec_wire(d).resistance_per_m(20.0) == pytest.approx(R, rel=0.012)


def test_copper_temperature_law():
    assert mat.RHO_CU_20 == pytest.approx(1.7241e-8, rel=1e-4)
    assert mat.rho_cu(100.0) / mat.rho_cu(20.0) == pytest.approx((234.5 + 100) / (234.5 + 20), rel=2e-4)
    assert mat.ALUMINIUM.rho(20) / mat.COPPER.rho(20) == pytest.approx(1 / 0.61, rel=5e-3)


def test_tables_are_ordered_and_nested():
    for d, v in W.IEC.items():
        assert d < v[0] < v[1] < v[2] < v[3] < v[4] < v[5]
    inc = np.array([[v[k] - d for k in range(6)] for d, v in sorted(W.IEC.items())])
    assert np.all(np.diff(inc, axis=0) > -1e-9)       # insulation build grows with size
    for awg, builds in W.NEMA.items():
        bare = mat.awg_to_mm(awg) / 25.4
        prev = bare
        for b in ("single", "heavy", "triple"):
            if b in builds:
                lo, nom, hi = builds[b]
                assert prev < lo <= nom <= hi
                prev = lo


def test_wire_lookup_forms():
    a = mat.wire("AWG 20")
    assert (a.system, a.build) == ("awg", "heavy") and a.d_max == pytest.approx(0.0351 * 0.0254)
    assert mat.wire("20awg", "single").d_max == pytest.approx(0.0340 * 0.0254)
    b = mat.wire("0.5mm")
    assert (b.d_min, b.d_max) == pytest.approx((0.545e-3, 0.566e-3))
    assert mat.wire(0.5, "grade1").d_max == pytest.approx(0.544e-3)
    assert mat.wire(0.5, "grade3").d_max == pytest.approx(0.587e-3)
    assert mat.wire(b) is b
    assert mat.insulated_diameter_mm(0.5, 2) == pytest.approx(0.5555)
    lo, hi = mat.iec_overall_diameter_mm(0.53, 2)     # between 0.500 and 0.560
    assert 0.545 + 0.03 < lo < hi < 0.630
    with pytest.raises(ValueError):
        mat.wire("thick")
    with pytest.raises(KeyError):
        mat.awg_wire(10, "triple")


def test_wire_properties():
    w = mat.wire(1.0)
    assert w.area == pytest.approx(math.pi / 4 * 1e-6)
    assert w.resistance_per_m(20) == pytest.approx(0.021952, rel=1e-3)
    assert w.mass_per_m() == pytest.approx(8890 * w.area, rel=0.03)   # enamel adds < 3 %
    assert w.current_at(5.0) == pytest.approx(3.927, rel=1e-3)
    assert w.resistance_per_m(120) / w.resistance_per_m(20) == pytest.approx(1.393)


def test_skin_effect():
    assert mat.COPPER.skin_depth(50.0) == pytest.approx(9.35e-3, rel=5e-3)
    d = 1e-3
    assert mat.rac_over_rdc(d, 0.0) == 1.0
    # low-frequency series: 1 + (a/delta)^4 / 48
    x = 0.5 * d / mat.COPPER.skin_depth(2e3)
    assert mat.rac_over_rdc(d, 2e3) == pytest.approx(1 + x ** 4 / 48, rel=1e-5)
    # high-frequency limit: a/(2 delta) + 1/4
    x = 0.5 * 10e-3 / mat.COPPER.skin_depth(1e6)
    assert mat.rac_over_rdc(10e-3, 1e6) == pytest.approx(x / 2 + 0.25, rel=2e-3)
    w = mat.wire(d * 1e3)
    assert mat.COPPER.skin_depth(w.max_frequency_skin()) == pytest.approx(0.5 * d)


def test_selection_helpers():
    assert mat.nearest_wire(0.52).label == "0.500 mm"
    assert mat.nearest_wire(0.52, mode="up").label == "0.560 mm"
    assert mat.nearest_wire(0.81, "awg").label == "AWG 20"
    opts = mat.strands_for_area(1.0, "iec", max_strands=6, f=1000.0)
    assert abs(opts[0]["area_error"]) < 0.02 and "radius_over_skin_depth" in opts[0]
    w = mat.wire(0.5)
    n = mat.max_conductors(w, 50e-6, 0.6)
    fill = mat.slot_fill(n, w, 50e-6)
    assert fill["insulated"] <= 0.6 < mat.slot_fill(n + 1, w, 50e-6)["insulated"]
    assert fill["copper"] == pytest.approx(n * w.area / 50e-6)
    assert mat.PACKING_HEX == pytest.approx(0.9069, abs=1e-4)
    assert len(mat.wire_sizes("both")) > len(mat.wire_sizes("awg"))


def test_insulation():
    assert mat.thermal_class_temperature("F") == 155 and mat.thermal_class_temperature(180) == 180
    assert mat.thermal_life_hours(155, "F") == pytest.approx(20000)
    assert mat.thermal_life_hours(165, "F") == pytest.approx(10000)
    assert mat.thermal_life_hours(135, "class F") == pytest.approx(80000)
    assert mat.ENAMELS["PU155"].solderable and not mat.ENAMELS["PEI+PAI200"].solderable
    assert mat.SLOT_LINERS["Nomex410"].thermal_class == 220


def test_thermal_models():
    a = mat.air_properties(26.85)                     # 300 K reference values
    assert a["k"] == pytest.approx(0.0263, rel=0.01)
    assert a["mu"] == pytest.approx(1.846e-5, rel=0.005)
    assert a["rho"] == pytest.approx(1.177, rel=0.005)
    assert a["Pr"] == pytest.approx(0.707, rel=0.01)
    k = mat.winding_conductivity
    assert k(0.0, 390, 0.2) == pytest.approx(0.2) and k(1.0, 390, 0.2) == pytest.approx(390)
    assert k(0.5, 1e12, 0.2) == pytest.approx(0.2 * 1.5 / 0.5)        # (1+F)/(1-F) limit
    assert k(0.5, 0.2, 0.2) == pytest.approx(0.2)
    assert 0.2 < k(0.45, 390, 0.2) < mat.winding_axial_conductivity(0.45)
    assert mat.stack_normal_conductivity(1.0) == pytest.approx(28.0)
    assert mat.stack_normal_conductivity(0.95) == pytest.approx(1 / (0.95 / 28 + 0.05 / 0.2))


def test_catalog_is_json_and_fully_cited():
    c = mat.catalog()
    json.dumps(c)
    assert "M270-35A" in c["steels"] and "N42SH" in c["magnets"]
    for group in ("steels", "magnets"):
        for name, rec in c[group].items():
            assert rec["sources"], name
    for rec in c["thermal"].values():
        assert rec["source"] in mat.SOURCES
    for w in mat.list_wires("iec") + mat.list_wires("awg"):
        assert w.source in mat.SOURCES
    for s in mat.SOURCES.values():
        assert s.checked in ("fetched", "recalled", "derived")
        assert s.checked != "fetched" or (s.url and s.accessed)
    assert set(mat.catalog(detail=False)) >= {"steels", "magnets", "wires_awg"}
