"""Render the winding plan as a printable guide (Markdown and stand-alone HTML)."""
from __future__ import annotations

from html import escape

from .plan import resolve, winding_plan, _ohm


def _tables(plan: dict) -> dict:
    """All tables of the guide as (header, rows) of plain strings."""
    s, w, r, f = plan["summary"], plan["wire"], plan["resistance"], plan["slot_fill"]
    conc = s["concentrated"]
    t = {}
    t["summary"] = (["", ""], [
        ["Slots / poles", f"{s['slots']} / {s['poles']} ({s['rotor_type']} rotor)"],
        ["Winding", s["family"]],
        ["Scheme", s["scheme"] or f"coil span {s['coil_span_slots']} slots"],
        ["Turns per coil", f"{s['turns_per_coil']}"
         + (f", {s['strands_in_hand']} wires in hand" if s["strands_in_hand"] > 1 else "")],
        ["Wire", f"{w['bare_diameter_mm']:.3g} mm bare, {w['insulated_diameter_mm']:.3f} mm over "
                 f"enamel (about AWG {w['awg_equivalent']:g})"],
        ["Coils", f"{s['coils_total']} ({s['coils_per_phase']} per phase), "
                  f"{s['parallel_paths']} parallel path(s)"],
        ["Connection", s["connection"]],
        ["Series turns per phase", f"{s['series_turns_per_phase']:g}"],
        ["Winding factor", f"{s['winding_factor']:.4f}"],
        ["Rotation", f"phase order {plan['connection']['rotation']['phase_order']} turns the rotor "
                     f"{plan['connection']['rotation']['direction_from_lead_end']} (seen from the lead end)"],
    ])
    rows = []
    for ph in plan["phases"]:
        for p in ph["paths"]:
            for c in p["coils"]:
                rows.append([c["id"], str(p["path"]),
                             f"tooth {c['tooth']}" if conc else f"{c['slots'][0]} to {c['slots'][1]}",
                             c["direction"], str(c["turns"]), str(c["start_slot"]),
                             str(c["finish_slot"])])
    t["coils"] = (["Coil", "Path", "Tooth" if conc else "Slots", "Direction", "Turns",
                   "Start slot", "Finish slot"], rows)
    t["wire"] = (["", ""], [
        ["Mean turn length", f"{w['mean_turn_length_mm']:.1f} mm"],
        ["Wire per coil", f"{w['length_per_coil_m']:.2f} m"],
        ["Pieces to cut", f"{w['pieces_to_cut']} x {w['cut_length_per_path_m']:.2f} m"],
        ["Total wire in the motor", f"{w['total_length_m']:.1f} m, {w['copper_mass_g']:.0f} g copper"],
        ["Wire to buy", f"{w['length_to_buy_m']:.0f} m, {w['mass_to_buy_g']:.0f} g"],
    ])
    temps = list(r["at_other_temperatures"])
    t["resistance"] = (["Leads"] + [f"{x} C" for x in temps],
                       [[k] + [_ohm(r["at_other_temperatures"][x][k]) for x in temps]
                        for k in r["line_to_line_ohm"]])
    t["resistance_parts"] = (["", f"at {r['temperature_C']:g} C"], [
        ["One coil", _ohm(r["coil_ohm"])],
        ["One path including jumpers and leads", _ohm(r["path_ohm"])],
        ["One phase", _ohm(max(r["phase_ohm"].values()))],
        ["One phase, coils only (simulator value)", _ohm(max(r["phase_active_ohm"].values()))],
    ])
    t["faults"] = (["Reading", "Likely cause"], [[x["reading"], x["cause"]] for x in r["faults"]])
    lp = f["layer_plan"]
    t["fill"] = (["", ""], [
        ["Slot area", f"{f['slot_area_mm2']:.1f} mm2 ({f['net_area_mm2']:.1f} mm2 inside the liner)"],
        ["Wires per slot", f"{f['wires_per_slot']}"],
        ["Copper fill", f"{f['copper_fill']:.1%} of the bare slot"],
        ["Insulated wire fill", f"{f['insulated_fill']:.1%} of the lined slot"],
        ["Verdict", f["verdict"]],
        ["Layering", "n/a" if not lp["layers"] else
         f"about {lp['turns_per_layer']} wires per layer, {lp['layers']} layers, "
         f"{lp['build_mm']:.2f} mm thick ({lp['available_width_mm']:.2f} mm available)"],
        ["Slot opening", f"{f['slot_opening_mm']:.2f} mm, wire "
         + ("passes" if f["wire_passes_slot_opening"] else "does NOT pass")],
    ])
    t["bom"] = (["Item", "Qty", "Unit", "Specification", "Note"],
                [[b["item"], f"{b['quantity']:g}" if isinstance(b["quantity"], (int, float))
                  else str(b["quantity"]), b["unit"], b["spec"], b["note"]] for b in plan["bom"]])
    return t


def _md_table(header, rows) -> str:
    out = ["| " + " | ".join(h or " " for h in header) + " |",
           "|" + "|".join(" --- " for _ in header) + "|"]
    out += ["| " + " | ".join(c.replace("|", "/") for c in row) + " |" for row in rows]
    return "\n".join(out)


def guide_markdown(design, plan: dict | None = None, options=None, files: dict | None = None) -> str:
    inp = resolve(design)
    plan = plan or winding_plan(inp, options)
    t = _tables(plan)
    s = plan["summary"]
    o = [f"# Winding guide: {s['name']}", "", _md_table(*t["summary"]), ""]
    if plan["warnings"]:
        o += ["## Read this first", ""] + [f"- {x}" for x in plan["warnings"]] + [""]
    o += ["## Conventions", ""] + [f"- **{k.replace('_', ' ')}**: {v}"
                                   for k, v in plan["conventions"].items() if k != "indices"] + [""]
    o += ["## Winding diagram", "", "![winding diagram](winding_diagram.svg)", ""]
    o += ["## Steps", ""]
    for st in plan["steps"]:
        o.append(f"{st['n']}. **{st['title']}.** {st['text']}")
        o += [f"   - [ ] {i}" for i in st["items"]]
    o += ["", "## Connection diagram", "", "![connection diagram](connection_diagram.svg)", "",
          "## Coil table", "", _md_table(*t["coils"]), "",
          "## Wire", "", _md_table(*t["wire"]), "",
          "## Resistance check values", "",
          "Expected line-to-line resistance. " + plan["resistance"]["tolerance"] + ".", "",
          _md_table(*t["resistance"]), "", _md_table(*t["resistance_parts"]), "",
          _md_table(*t["faults"]), "",
          "## Slot fill", "", _md_table(*t["fill"]), "", plan["slot_fill"]["limits"] + ".", "",
          "## Bill of materials", "", _md_table(*t["bom"]), ""]
    if files:
        o += ["## CAD files", ""] + [f"- `{k}`: {v}" for k, v in files.items()] + [""]
    return "\n".join(o)


_CSS = """
body{font:15px/1.5 Helvetica,Arial,sans-serif;color:#1b1b1b;max-width:900px;margin:24px auto;padding:0 16px}
h1{font-size:26px;margin:0 0 12px} h2{font-size:19px;margin:28px 0 8px;border-bottom:2px solid #1b1b1b;padding-bottom:3px}
table{border-collapse:collapse;margin:8px 0 14px;width:100%} td,th{border:1px solid #b9bec5;padding:4px 8px;text-align:left;vertical-align:top;font-size:13.5px}
th{background:#eef0f3} .warn{border:2px solid #D55E00;padding:8px 14px;margin:12px 0;background:#fff6ef}
ol.steps{padding-left:22px} ol.steps>li{margin:10px 0} ul.todo{list-style:none;padding-left:4px;margin:6px 0}
ul.todo li{margin:5px 0;padding-left:26px;position:relative} ul.todo li:before{content:"";position:absolute;left:0;top:3px;width:14px;height:14px;border:1.5px solid #1b1b1b}
svg{max-width:100%;height:auto} .muted{color:#6b6b6b;font-size:13px} code{background:#eef0f3;padding:1px 4px}
@media print{body{margin:0;max-width:none} h2{break-after:avoid} table,li,svg{break-inside:avoid} .pb{break-before:page}}
"""


def _html_table(header, rows) -> str:
    h = "".join(f"<th>{escape(x)}</th>" for x in header) if any(header) else ""
    body = "".join("<tr>" + "".join(f"<td>{escape(c)}</td>" for c in row) + "</tr>" for row in rows)
    return f"<table>{'<tr>' + h + '</tr>' if h else ''}{body}</table>"


def guide_html(design, plan: dict | None = None, options=None, files: dict | None = None) -> str:
    """Self-contained printable HTML (diagrams inlined); print it from a browser."""
    from .diagram import winding_diagram_svg, connection_diagram_svg
    inp = resolve(design)
    plan = plan or winding_plan(inp, options)
    t = _tables(plan)
    s = plan["summary"]
    o = ["<!DOCTYPE html><html lang='en'><head><meta charset='utf-8'>",
         f"<title>Winding guide: {escape(s['name'])}</title><style>{_CSS}</style></head><body>",
         f"<h1>Winding guide: {escape(s['name'])}</h1>", _html_table(*t["summary"])]
    if plan["warnings"]:
        o.append("<div class='warn'><b>Read this first</b><ul>"
                 + "".join(f"<li>{escape(x)}</li>" for x in plan["warnings"]) + "</ul></div>")
    o.append("<h2>Conventions</h2><ul>" + "".join(
        f"<li><b>{escape(k.replace('_', ' '))}</b>: {escape(v)}</li>"
        for k, v in plan["conventions"].items() if k != "indices") + "</ul>")
    o.append("<h2 class='pb'>Winding diagram</h2>" + winding_diagram_svg(inp, plan))
    o.append("<h2 class='pb'>Steps</h2><ol class='steps'>")
    for st in plan["steps"]:
        o.append(f"<li><b>{escape(st['title'])}.</b> {escape(st['text'])}")
        if st["items"]:
            o.append("<ul class='todo'>" + "".join(f"<li>{escape(i)}</li>" for i in st["items"])
                     + "</ul>")
        o.append("</li>")
    o.append("</ol>")
    o.append("<h2 class='pb'>Connection diagram</h2>" + connection_diagram_svg(inp, plan))
    o.append("<h2>Coil table</h2>" + _html_table(*t["coils"]))
    o.append("<h2>Wire</h2>" + _html_table(*t["wire"]))
    o.append("<h2>Resistance check values</h2><p>Expected line-to-line resistance. "
             + escape(plan["resistance"]["tolerance"]) + ".</p>" + _html_table(*t["resistance"])
             + _html_table(*t["resistance_parts"]) + _html_table(*t["faults"]))
    o.append("<h2>Slot fill</h2>" + _html_table(*t["fill"])
             + f"<p class='muted'>{escape(plan['slot_fill']['limits'])}.</p>")
    o.append("<h2 class='pb'>Bill of materials</h2>" + _html_table(*t["bom"]))
    if files:
        o.append("<h2>CAD files</h2><ul>" + "".join(
            f"<li><code>{escape(k)}</code>: {escape(v)}</li>" for k, v in files.items()) + "</ul>")
    o.append("</body></html>")
    return "\n".join(o)
