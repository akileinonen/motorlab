# motorlab

Electric motor design and simulation suite, built so an AI agent (or a script) can
drive it: one JSON design file in, one flat JSON of metrics out.

Status: surface-PM brushless machines (BLDC / PMSM, inner and outer rotor).
The architecture leaves room for induction, switched reluctance, brushed DC and
axial-flux machines (see "Adding a machine type").

## Quick start

```bash
pip install -e .[dev]
motorlab example outrunner > design.json      # a 12N14P hobby outrunner to start from
motorlab evaluate design.json                 # all metrics as JSON
motorlab plan design.json                     # how to wind it by hand
motorlab autowind design.json --kv 90         # pick turns + wire for a target Kv
motorlab map design.json --png map.png        # efficiency map
motorlab winding 12 14                        # winding layout and winding factors
motorlab combos --concentrated --min-kw 0.9   # survey slot/pole combinations
motorlab schema                               # every design field and metric key
pytest                                        # validation suite
```

```python
import motorlab
d = motorlab.example_design("outrunner")
d["geometry"]["magnet_thickness"] = 0.003
r = motorlab.evaluate(d)          # dict: continuous_torque_Nm, op_efficiency, B_tooth_T, warnings, feasible, ...
```

Every CLI command prints JSON; exit code 2 plus `{"error", "message"}` means the
design could not be built (geometry does not fit, winding impossible).

## Optimizing a design

`motorlab.opt` turns requirements into ranked, hand-windable designs: JSON study specifications,
six validated optimizers (Bayesian, differential evolution, CMA-ES, SLSQP, NSGA-II, sampling),
reproducible study records, and the same tools as Python calls, CLI and an MCP server for LLM agents.

```bash
motorlab opt spec_from_requirements torque_Nm=0.6 speed_rpm=600 v_dc=24 \
        max_outer_diameter_mm=63 name=demo > demo.json
motorlab opt create_study --file demo.json
motorlab opt run study=demo algorithm=nsga2 budget=800
motorlab opt results study=demo top=5
motorlab opt export_design study=demo candidate=1 path=best.json
claude mcp add motorlab -- python -m motorlab.opt.mcp_server      # for an LLM agent
```

See [docs/OPTIMIZATION.md](docs/OPTIMIZATION.md).

## Design file

SI units throughout (metres, amps, volts, tesla, kg, seconds; temperatures in C).

```json
{
  "machine_type": "spm",
  "geometry": {"slots": 12, "poles": 14, "rotor_type": "outer", "stator_gap_radius": 0.025,
               "airgap": 0.0007, "magnet_thickness": 0.0025, "magnet_arc_ratio": 0.85,
               "stack_length": 0.02, "tooth_width": 0.0055, "slot_depth": 0.01,
               "stator_yoke": 0.004, "rotor_yoke": 0.003, "slot_opening": 0.0022,
               "tooth_tip_height": 0.001, "magnetization": "radial", "skew_deg": 0},
  "winding": {"turns_per_coil": 20, "wire_diameter": 0.0005, "strands": 2, "layers": 2,
              "connection": "star", "parallel_paths": 1},
  "magnet": "N42SH", "steel": "M270-35A", "rotor_steel": "MildSteel",
  "drive": {"v_dc": 24, "i_max": 25, "control": "sine"},
  "thermal": {"ambient": 25, "h_conv": 40, "T_winding_max": 120},
  "rotor": {"back_iron": "solid", "magnet_segments_circumferential": 1, "magnet_segments_axial": 1},
  "operating": {"speed_rpm": 600, "torque_Nm": 0.6}
}
```

`stator_gap_radius` is the stator surface facing the air gap (bore radius for an
inner rotor, stator outer radius for an outrunner); everything else is stacked
radially from there. The optional `rotor` section describes how the rotor is built:
`back_iron` is `"solid"` (turned steel ring or can, the usual hobby outrunner) or
`"laminated"` (lamination data taken from `rotor_steel`), and each magnet pole can be
split into electrically insulated pieces around the circumference and along the stack.

## What is modelled

| Topic | Model | Module |
|---|---|---|
| Winding layout, winding factors, MMF harmonics | star of slots, exact Fourier sums | `winding/layout.py` |
| Magnet field | exact 2-D polar solution (Zhu-Howe), radial or parallel magnetisation | `pmsm/field.py` |
| Slotting | Carter coefficient for EMF | `pmsm/field.py` |
| Cogging torque, slotted field | exact subdomain (harmonic) model, ideal iron | `pmsm/subdomain.py` |
| Back-EMF, Kv, Kt, torque waveform (sine or six-step) | flux linkage from the conductor distribution | `pmsm/machine.py` |
| Inductance | all air-gap space harmonics + slot + end leakage | `pmsm/machine.py` |
| Saturation | magnetic-circuit flux factor + tooth-tip saturation | `pmsm/machine.py` |
| Losses | copper DC + proximity, stator iron (Bertotti, lamination thickness), magnet eddy with segmentation, solid or laminated rotor back-iron eddy, bearing/windage | `pmsm/performance.py` |
| Thermal | winding / iron / ambient network, continuous rating, time constant | `pmsm/performance.py` |
| Drive limits | dq model, MTPA, field weakening, torque-speed envelope, efficiency map | `pmsm/performance.py` |
| Demagnetisation | worst-case magnet flux density vs the knee at temperature | `pmsm/machine.py` |
| Winding you can build | wire fit, fill factor, coil-by-coil plan | `pmsm/spec.py` |
| Finite elements | nonlinear 2-D FEM, `motorlab fem design.json --current 10 --speed 1000` | `fem/` (docs/FEM.md) |
| 3-D finite elements | end effects, end inductance, magnet overhang, skew: `motorlab fem3d design.json --current 10 --overhang 0.002` | `fem3d/` (docs/FEM3D.md) |

Derivations: [docs/THEORY.md](docs/THEORY.md). Measured accuracy and known weak
spots: [docs/VALIDATION.md](docs/VALIDATION.md).

## Using it from an agent

1. `motorlab schema` lists design fields, metric keys and materials.
2. Change fields (`--set geometry.tooth_width=0.006` or edit the dict), call `evaluate`.
3. Read `feasible` and `warnings` first; they flag overfilled slots, saturation,
   demagnetisation risk, unreachable or overheating operating points.
4. Objectives and constraints are plain metric keys, e.g. maximise
   `continuous_torque_Nm / mass_active_total_kg` subject to `B_tooth_T <= 1.7`,
   `insulated_fill <= 0.55`, `demag_safe`.
5. `motorlab.pmsm.spec.design_winding(design, target_kv=...)` repairs the winding
   after a geometry change, so geometry can be the only free variables.
6. Confirm finalists with the FEM (`motorlab.fem`), especially when iron is saturated.
7. Run the 3-D FEM (`motorlab.fem3d`, about a minute) on the final design for end effects,
   end inductance, magnet overhang and skew.

## Conventions

* Slot `s` is centred at `2*pi*s/Qs`; tooth `s` lies between slots `s` and `s+1`.
* Rotor angle `alpha` is the position of a north-pole centre (mechanical rad).
* The stator is viewed from the +z end, theta counter-clockwise. A positive coil has
  +z current (towards the viewer, dot) in `slot_in` and returns in `slot_out`; it is
  CCW seen from inside the bore and CW seen from outside the stator.
* Flux linkage is right-handed, `psi = L (A_go - A_return)`; torque is positive in `+theta`.
* Electrical quantities in results refer to the equivalent star machine: peak
  line current, peak line-to-neutral voltage, amplitude-invariant dq frame.
* Kv is rpm per volt of peak line-to-line back-EMF.

## Adding a machine type

Register a loader and an evaluator in `motorlab.design.MACHINE_TYPES`
(`{"load": fn(design) -> (machine, drive, thermal), "evaluate": fn(design, detail) -> dict}`).
The winding module, materials, loss and thermal building blocks are shared.
