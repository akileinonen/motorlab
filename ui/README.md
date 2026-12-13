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
  magnets with N/S, rotor iron, and every coil in its phase colour with an arrow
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

## Conventions

* The design file is the core's canonical JSON (SI units); the UI shows mm.
* Slots, teeth and coils are numbered from 1, counter-clockwise seen from the
  lead end. Tooth *n* sits between slot *n* and slot *n+1*.
* A coil with sign +1 carries positive phase current into the page (away from
  the lead end) in its first slot. "CW/CCW" is the winding sense seen from the
  air gap, looking along the radius at the tooth tip, so it depends on whether
  the gap is outside (outer rotor) or inside (inner rotor) the stator. Only the
  relative sense of the coils matters electrically.

## Develop

```bash
cd ui
npm install
python server/serve.py &   # API on :8765
npm run dev                # Vite dev server, proxies /api
npm test                   # unit tests (geometry, profiles, winding steps, chart scales)
python -m pytest server/tests   # bridge tests
npm run build              # writes server/static
npm run e2e                # browser smoke test against :8765, screenshots in e2e/out
python scripts/build_preview.py   # static web preview in ui/preview (Pyodide + precomputed fallback)
```

API: `GET /api/catalog`, `POST /api/{evaluate,waveforms,field,operating_point,efficiency_map,combos}`
with `{"design": {...}, ...options}`; see `server/api.py` and `src/types.ts`.
