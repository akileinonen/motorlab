# motorlab UI

A browser interface for the motorlab simulator: a 3D view of the motor, a
parameter editor, a hand-winding guide and result plots.

## Run it

```bash
pip install -e .                 # once, from the repository root (numpy + scipy)
python ui/server/serve.py --open # http://127.0.0.1:8765
```

No Node is needed to run it: the built bundle is committed in
`ui/server/static`. The server is standard-library Python, binds to localhost
and calls the `motorlab` package for every number shown.

## What is in it

* **3D view** (`src/viewport`): lamination stack, teeth and slots to scale,
  magnets with N/S, rotor iron, and every coil in its phase color with an arrow
  for the direction of positive phase current. Section cut, explode, rotor
  angle, hover and click selection linked with the winding guide.
* **Parameters** (`src/panels`): every field of the design file, in mm, with
  live validation by the core, slot-fill and flux-density indicators and a
  slot/pole combination table.
* **Winding guide** (`src/winding`): radial and unrolled diagrams, a
  step-by-step table per phase and parallel path, lead names, star/delta
  joins, wire lengths, a tick-off checklist and a print layout.
* **Results** (`src/results`, `src/charts`): summary constants, back-EMF and
  harmonics, torque and cogging, air-gap field and field map, efficiency map
  with the torque-speed envelope, and a single operating point with losses,
  temperatures and demagnetisation margin.
* **Flux lines (FEM)** (`src/fem`): finite-element field of the cross-section
  from `motorlab.fem`, open circuit or under load, animated over rotation.
* **3D field** (`src/fem3d`): the 3D finite-element solution from
  `motorlab.fem3d`, at one rotor position or animated over one electrical
  period (every frame a full solve, as a background job with progress).
  Flux lines traced through the solution, the field on the motor cut open
  (B, H or permeability; solid or see-through), a slice across the shaft at
  any mesh layer including the air above the stack, a click probe for the
  field vector, per-region statistics that follow the frames, and a ParaView
  (.vtu) export of any frame. Also the flux and torque lost at the stack
  ends and the end inductance; magnet overhang is an input. Bridge routes
  `fem3d_start`, `fem3d_status`, `fem3d_frame`, `fem3d_probe`, `fem3d_export`.
* **Build files** (`src/build`): winding sheet, diagrams, bill of materials and
  DXF/STEP/STL downloads from `motorlab.buildkit`.
* **Design for me** (`src/designer`): say what the motor must do (torque,
  speed, voltage, size, goals) and `motorlab.opt` searches for designs in a
  background process. Progress, the trade-off chart, each proposal's limits
  and margins, and one click to open a proposal in the viewer. The same tools
  are offered to an AI assistant over MCP (`python -m motorlab.opt.mcp_server`);
  the tab shows the command and a ready prompt, and lists the assistant's
  searches when it runs from the same folder. Studies are stored in
  `./studies` (or `$MOTORLAB_STUDIES`).

## Using the window

- The three panes resize with the two splitters (drag, or focus one and press the arrow keys). `☰` hides the
  parameters, `⤢` on the 3D toolbar or beside the tabs maximizes that pane, Esc restores.
- On a small window the legend and the phase-current panel of the 3D view fold into the `Legend` and
  `Currents` buttons so they never cover the motor.
- Number boxes accept a decimal point or comma and step with the arrow keys (Shift for ten steps). Text
  that is not a usable value is marked and never reaches the model. Ctrl+Z / Ctrl+Shift+Z undo and redo.
- If the server stops, a banner says so, the last results stay on screen and the page reconnects by itself.
- While the inputs are not a valid motor, the results and the 3D view say that they still show the last
  valid design.
- `About` in the top bar explains units, numbering, winding direction and which results are analytic
  estimates and which come from the finite-element solver.

## Regression run

`npm run e2e` (set `MOTORLAB_URL` for another address, `MOTORLAB_DEMO=1` for the static preview) drives a
real browser through: the first-run hint and About, every result tab, run mode, layout checks at
1280x720 (toolbars, legend and current panel against the 3D stage), maximize and splitters, input
validation, undo and redo, Save and Open including broken files, eleven awkward designs, reload
persistence, a server outage and recovery, the five presets, keyboard focus, and it fails on any console
error or on `NaN` / `undefined` in the results.

## Conventions

* The design file is the core's canonical JSON (SI units); the UI shows mm.
* Slots, teeth and coils are numbered from 1, counter-clockwise seen from the
  lead end. Tooth *n* sits between slot *n* and slot *n+1*.
* Same convention as the core: the stator is drawn from the +z end; a coil
  with sign +1 carries positive phase current toward the viewer (dot) in its
  first slot and away (cross) in its second. "CW/CCW" is the winding sense seen
  from the air gap, looking along the radius at the tooth tip: a +1 coil is CCW
  for an inner rotor and CW for an outer rotor.

## Develop

```bash
cd ui
npm install
python server/serve.py &   # API on :8765
npm run dev                # Vite dev server, proxies /api
npm test                   # unit tests (geometry, profiles, winding steps, chart scales)
python -m pytest server/tests   # bridge tests
npm run build              # writes server/static
npm run e2e                # browser regression run against :8765 (about a minute), screenshots in e2e/out
python scripts/build_preview.py   # static web preview in ui/preview (Pyodide + precomputed fallback)
```

API: `GET /api/catalog`, `POST /api/{evaluate,waveforms,field,operating_point,efficiency_map,combos}`
with `{"design": {...}, ...options}`; see `server/api.py` and `src/types.ts`.
