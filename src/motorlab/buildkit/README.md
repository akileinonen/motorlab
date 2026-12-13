# motorlab.buildkit: from a design to a motor on the bench

Turns a design file into everything needed to build it by hand.

```bash
python -m motorlab.buildkit design.json --out my_motor/      # whole package
python -m motorlab.buildkit design.json                      # plan as JSON only
python -m motorlab.buildkit design.json --out my_motor/ --naming UVW --options '{"lead_length": 0.2}'
```

```python
from motorlab.buildkit import winding_plan, build_package
plan = winding_plan(design)            # dict, JSON file path or SPMMachine
manifest = build_package(design, "my_motor/")
```

## What comes out

| File | Content |
| --- | --- |
| `winding_guide.html` | printable step-by-step guide with both diagrams (print from a browser) |
| `winding_guide.md` | the same guide as Markdown |
| `winding_diagram.svg` | stator seen from the lead end: numbered slots, dot/cross polarity of every coil side, CW/CCW and turns per coil, start and end of every path |
| `connection_diagram.svg` | coil order per phase and parallel path, star point or delta joints |
| `bom.csv` | wire, laminations, magnets, insulation, consumables |
| `build.json` | all of the above as data (`plan`, `parts`, `magnet`, `files`) |
| `cad/stator_lamination.dxf`, `cad/rotor_lamination.dxf` | cutting profiles in mm, closed polylines with true arcs |
| `cad/magnet_fixture.dxf` | magnet spacing ring, also cuttable from acrylic |
| `cad/*.step`, `cad/*.stl` | stator core, rotor body with magnet seats, magnet fixture, coil former (core and cheeks), stator winding holder |

## Conventions

* View from the **lead end**. Slot 1 is at 3 o'clock, slots count counter-clockwise,
  tooth k lies between slot k and slot k+1. This is the simulator's frame
  (slot s at `2*pi*s/Qs`), with 1-based labels.
* CW / CCW is the winding sense **seen from the air gap**, looking at the tooth face.
  Scheme strings use the hobby notation: upper case clockwise, lower case
  counter-clockwise, `-` empty tooth (`AabBCcaABbcC` is the 12N14P dLRK winding).
* S is the start lead (goes down its slot away from you), F the finish lead.
  Positive current into a phase terminal flows towards you in the simulator's
  "go" slots, so the wound motor has exactly the polarity and phase order that
  was simulated. `plan["connection"]["rotation"]` says which way it turns.
* `slot_in`, `slot_out`, `coil_index` in the JSON are the simulator's 0-based
  indices; `slots`, `tooth`, `start_slot`, `finish_slot` are 1-based labels.

## Check values

* Resistance: `R_coil = rho(T) N l_turn / A`, same mean-turn model as
  `SPMMachine`, so `phase_active_ohm` equals `SPMMachine.phase_resistance`.
  `line_to_line_ohm` adds jumpers and leads and is what the meter should show
  (star `R_a + R_b`, delta `R_ab || (R_bc + R_ca)`).
* Slot fill: insulated wire area over the lined slot area, with the exact slot
  area of a parallel-sided tooth. Below 0.40 easy, to 0.50 comfortable, to 0.60
  tight, to 0.68 very tight, above that it will not go in by hand.
* Back-EMF per 1000 rpm, Kv and line-to-line inductance are taken from the simulator.

## Options (`BuildOptions`)

`naming` (ABC, UVW, RST), `lead_length`, `wire_allowance`, `ambient_C`,
`stator_bolt_holes` (count, pitch diameter mm, hole diameter mm),
`shaft_diameter_mm`, `rotor_rib_height_mm`, `magnet_block_width_mm` (rectangular
block magnets instead of arcs in the fixture), `fixture_clearance_mm`,
`fixture_wall_mm`, `fixture_height_mm`, `stl_tolerance_mm`.

## How it is verified

`tests/buildkit` (250 tests): profile areas against closed forms and a Monte
Carlo count; STEP files read back with Open CASCADE (valid closed solids, volume
and surface area to 1e-7); DXF read back with ezdxf (arc radii and centres, areas,
cut length); STL meshes watertight with the right volume; the plan's start and
finish slots reproduce the simulator's conductor matrix; CW/CCW checked by tracing
a turn in 3D; phase order checked against the simulated flux linkage; parallel
paths have identical EMF phasors; resistances equal the simulator's and the
line-to-line values are confirmed by nodal analysis; published LRK and dLRK
schemes are reproduced. Open CASCADE and ezdxf are optional
(`pip install cadquery-ocp ezdxf`); the exporters themselves need only numpy.

## Limits

Surface-PM radial-flux machines only. Laminations have sharp internal corners
and no kerf compensation (ask the cutting shop to compensate). A 3D-printed
stator or rotor carries no flux: the printed parts are for fit checks, jigs and
ironless prototypes. Skew is not applied to the stack.
