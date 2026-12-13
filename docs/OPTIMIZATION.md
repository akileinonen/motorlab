# Design optimization

`motorlab.opt` lets an agent (or a person) go from requirements to a ranked set of
buildable designs. Everything is local Python: no network, no API key.

```
requirements ──► study specification ──► study folder ──► runs ──► candidates ──► design.json
 (torque, speed,   (variables, relations,   (recorded,      (optimizers)  (ranking or     (evaluate, plan,
  voltage, size)    objectives, limits)      reproducible)                Pareto front)    fem, build)
```

## Three ways to drive it

**Python** (what the web UI bridge uses): JSON-like dicts in, dicts out.

```python
from motorlab.opt import tools
req = {"torque_Nm": 0.6, "speed_rpm": 600, "v_dc": 24, "max_outer_diameter_mm": 63,
       "max_stack_length_mm": 25, "objectives": ["efficiency", "mass"]}
out = tools.call("spec_from_requirements", {"requirements": req})   # spec + assumptions + notes
tools.call("validate_spec", {"spec": out["spec"], "n_samples": 40}) # is it feasible at all?
tools.call("create_study", {"spec": out["spec"]})
tools.call("run", {"study": out["spec"]["name"], "algorithm": "nsga2", "budget": 800})
tools.call("results", {"study": out["spec"]["name"], "top": 8})
```

**Command line**: `motorlab opt <tool> key=value ...`, JSON on stdout, exit code 2 on a bad request.

```bash
motorlab opt tools                                   # every tool with its argument schema
motorlab opt spec_from_requirements torque_Nm=0.6 speed_rpm=600 v_dc=24 \
        max_outer_diameter_mm=63 name=demo > demo.json
motorlab opt create_study --file demo.json
motorlab opt run study=demo algorithm=nsga2 budget=800 background=true
motorlab opt status study=demo
motorlab opt results study=demo top=8
motorlab opt export_design study=demo candidate=1 path=best.json
motorlab build best.json --out build/                # winding guide, BOM, CAD
```

**MCP server** for LLM agents (stdio, no dependencies):

```bash
claude mcp add motorlab -- python -m motorlab.opt.mcp_server     # or the motorlab-mcp command
```

The server exposes the same tools and tells the agent the intended flow.

## Tools

| Tool | Purpose |
|---|---|
| `requirements_schema` | Requirement fields with units and defaults (build a form from it). |
| `spec_from_requirements` | Requirements to a complete study specification. Returns assumptions and notes. |
| `spec_help`, `example_spec` | The specification format, presets, limits, all metric names; ready-made examples. |
| `algorithms` | Optimizers and when to use which. |
| `validate_spec` | Checks a spec, evaluates the starting design, optionally samples the space and counts violations per constraint. |
| `evaluate` | One design: objectives, constraints with margins, key metrics, design file. |
| `create_study`, `list_studies` | Store a spec as a study folder; list studies. |
| `run` | Run an optimizer. `background=true` returns at once; poll `status`. `warm_start=true` continues from earlier runs. |
| `status` | Evaluations done, feasible count, best so far. |
| `results` | Ranked candidates (one objective) or a spread of the Pareto front with the knee marked; each with rationale and design. |
| `sensitivity` | d(metric)/d(variable) around a design for every objective and constraint. |
| `compare` | Table of feasible designs with chosen metric columns. |
| `fem_check` | Nonlinear 2-D FEM of a candidate at its operating current next to the analytic values (about 100 s). |
| `export_design` | Write a candidate's design file. |
| `replay` | Re-execute a recorded run and verify it reproduces exactly. |

A long run takes roughly one model evaluation per core per second (see "Speed").

## Study specification

A spec is plain JSON (full reference: `motorlab opt spec_help`):

```json
{
  "name": "outrunner_efficiency",
  "base_design": "outrunner",
  "variables": [
    {"path": "geometry.magnet_thickness", "type": "real", "lo": 0.0015, "hi": 0.004},
    {"name": "tooth_ratio", "type": "real", "lo": 0.35, "hi": 0.85},
    {"path": "winding.turns_per_coil", "type": "integer", "lo": 8, "hi": 45},
    {"path": "winding.wire_diameter", "type": "wire", "lo": 0.0003, "hi": 0.001},
    {"path": "magnet", "type": "choice", "values": ["N35SH", "N42SH"]}
  ],
  "assign": {
    "geometry.stator_gap_radius": "0.0312 - geometry.rotor_yoke - geometry.magnet_thickness - geometry.airgap",
    "geometry.tooth_width": "tooth_ratio * 2*pi*(geometry.stator_gap_radius - geometry.tooth_tip_height - geometry.slot_depth) / geometry.slots"
  },
  "auto_winding": {"max_fill": 0.5, "max_strands": 2},
  "metrics": {"copper_share": "op_loss_copper_dc_W / op_loss_total_W"},
  "objectives": [{"metric": "op_efficiency", "sense": "max"}],
  "constraints": [{"metric": "speed_margin", "op": ">=", "limit": 1.2}],
  "presets": ["hand_winding", "thermal", "electrical", "demagnetization", "saturation"],
  "limits": {"max_fill": 0.5}
}
```

* **Variables** write to a design path, or are free parameters (`name` only) used in `assign`.
  Types: `real` (optionally `log`), `integer`, `choice`, and `wire` (catalogue diameters in a range).
* **assign** holds geometry relations, evaluated in order after the variables are written. Use them
  to keep the envelope fixed and to express inner dimensions as ratios, so that nearly every
  sampled design has a valid geometry. Expressions are arithmetic only (parsed with `ast`,
  no code execution), with `min, max, sqrt, sin, ...`, `pi`, variable names and design paths.
* **auto_winding** fits the largest wire (and strands in hand) that the slot and slot opening
  allow. With `target_no_load_rpm` or `target_kv` (number or expression) it also picks the turns.
* **metrics** defines extra quantities from metrics, variables and design fields.
* **duty_cycle** (list of `speed_rpm`, `torque_Nm`, `weight`) adds `cycle_efficiency`,
  `cycle_T_winding_C` and friends: every point is solved at the temperatures produced by the
  time-averaged losses (valid when the cycle repeats faster than the thermal time constant).

### Constraint presets

| Preset | Constraints (default limit, override under `limits`) |
|---|---|
| `hand_winding` | slot fill ≤ 0.55 (`max_fill`); slot opening − insulated wire ≥ 0.2 mm; strands in hand ≤ 4; wire 0.2 to 1.25 mm; tooth width / wire diameter ≥ 4 |
| `thermal` | steady winding temperature at the operating point (or duty cycle) ≤ the design's `T_winding_max` |
| `electrical` | phase voltage and current at the operating point within the drive limits |
| `demagnetization` | worst-case magnet flux density at `i_max` and operating temperature ≥ knee + 0.1 T |
| `saturation` | tooth ≤ 1.8 T, stator yoke ≤ 1.7 T, rotor yoke ≤ 1.8 T (where the analytic model stays trustworthy) |

Constraints are normalised to `g ≤ 0` (`g = (value − limit)/scale`) and designs are compared with
Deb's feasibility rules: feasible beats infeasible, infeasible designs compare by total violation,
feasible ones by objective. A design that cannot be built at all is recorded as failed and ranked last.

## From requirements

`spec_from_requirements` fixes the outer diameter, expresses slot depth, yokes and tooth width as
ratios, lets the stack length vary up to the limit, sets the turns from a no-load-speed ratio
(1.1 to 2.2 times the rated speed) and fits the wire for the chosen skill level
(beginner: 45 % fill, two wires in hand; experienced: 55 %, four). It returns:

* `assumptions`: controller current limit if not given (three times the estimated rated current),
  cooling coefficient, air gap, slot/pole numbers.
* `notes`: warnings such as an air-gap shear stress beyond what the cooling sustains.

An agent should show both to the user before running.

## Optimizers

All work in the unit cube; integers and catalogue choices are equal-width bins, so every evaluated
design is buildable. All are implemented from the published algorithms and seeded (same seed, same run).

| Name | Algorithm | Use |
|---|---|---|
| `random` | Latin hypercube / Sobol sampling | first look, feasibility survey, baseline |
| `bayes` | Gaussian process (ARD Matérn 5/2, MAP hyperparameters), expected improvement × probability of feasibility, a failure classifier, ParEGO for several objectives | 50 to 300 evaluations |
| `de` | SHADE differential evolution (current-to-pbest/1, success-history adaptation, linear population reduction), feasibility-rule selection | robust global search, one objective |
| `cmaes` | (μ/μ_w, λ)-CMA-ES after Hansen's tutorial with active covariance update and IPOP restarts | smooth problems, one objective |
| `gradient` | multi-start SLSQP with finite-difference Jacobians (discrete variables held fixed) | polishing a good design |
| `nsga2` | NSGA-II with SBX, polynomial mutation, constrained domination | Pareto fronts |

### Validation on benchmark functions

Each optimizer is tested against problems with known optima (`tests/opt`, about 400 tests).
Measured with default settings over 10 seeds unless noted:

| Problem | Known optimum | Result |
|---|---|---|
| Branin | 0.397887 | `bayes`: median regret 1.8e-5 in 50 evaluations (random: 0.40). `de`/`cmaes`: 1e-8 in about 1070 / 300 evaluations |
| Hartmann 6-D | −3.322368 | `bayes`: median regret 1e-6 in 100 evaluations; 9 of 12 seeds global, 3 end in the second-best minimum (regret 0.119) |
| Rosenbrock 4-D | 0 | `gradient`: 1e-13 in 297 evaluations; `cmaes`: 1e-8 in about 1200; `de`: about 4900 |
| Rastrigin 4-D (multimodal) | 0 | `de` 10/10 seeds, `cmaes` with IPOP restarts 10/10 seeds |
| Rotated ellipsoid 10-D, condition 1e6 | 0 | `cmaes`: 1e-9 in about 4000 evaluations, same as the axis-parallel case (rotation invariance) |
| g06 (two active constraints) | −6961.8139 | `de`, `cmaes`: relative error < 1e-9, feasible. `gradient`: 3e-8 in 25 to 45 evaluations, KKT residual 1e-15. `bayes`: 1.4e-4 in 60 evaluations |
| Rosenbrock in a disk (optimum on the boundary) | 0 | all single-objective optimizers, 1e-4 to 1e-18 |
| Mixed integer quadratic | 2.5 (by enumeration) | `de`, `cmaes`, `bayes`, `nsga2`: exact integers in 10/10 seeds |
| ZDT1 / ZDT2 / ZDT3 | hypervolume 0.8767 / 0.5433 / 1.3318 | `nsga2`: ≥ 99.4 % / 99.6 % / 99.9 % of the exact hypervolume, IGD ≤ 3e-3 |
| DTLZ2, 3 objectives | 1.331 − π/6 | `nsga2`: 96.7 % of the exact hypervolume in 8000 evaluations |
| BNH, CONSTR (constrained fronts) | closed-form fronts | `nsga2`: 99.9 % / 98.9 % |
| ZDT1, 5 variables | 0.8767 | `bayes` (ParEGO): 97 to 98 % in 100 evaluations |

Supporting checks: the hypervolume code is exact (verified against closed forms, inclusion–exclusion
up to 5 objectives, Monte Carlo, and two independent algorithms agreeing to 1e-15); the GP marginal
likelihood gradient matches finite differences; finite-difference gradients show the expected
first/second-order error scaling; every optimizer beats random search at equal budget, respects its
budget, and repeats exactly for the same seed.

Known weak spots, stated plainly: `nsga2` is poor on g06-like thin feasible regions (use `de`);
`bayes` can settle in a good local optimum on strongly multimodal problems (run two seeds);
`gradient` does not move discrete variables.

### On the motor model itself

`tests/opt/test_motor.py` checks that the problem layer adds nothing wrong: metrics equal a direct
`motorlab.evaluate` of the built design, every derived metric is recomputed by hand, the envelope
stays fixed under the ratio parametrisation, a one-point duty cycle equals the operating point, and
(slow test) the optimizers are compared with a dense 17 × 17 brute-force grid of a two-variable,
constrained motor problem (continuous torque against magnet thickness and tooth width): the best
grid point gives 1.0706 N m, and `bayes` (45 evaluations), `gradient` (60), `cmaes` (150) and
`de` (300) all end between 1.0709 and 1.0717 N m, with the tooth flux-density limit active.

## Study records and reproducibility

```
studies/<name>/study.json                      specification + SHA-256
studies/<name>/runs/001_nsga2_seed0/run.json   algorithm, budget, seed, options, warm-start designs,
                                               versions (motorlab, git commit, numpy, scipy, python)
                              evaluations.jsonl  every design with all metrics, written as computed
                              progress.json      live counters
                              result.json        candidates with rationale, optimizer trace
                              candidates/NN.json design files
```

`replay` re-executes a run from `study.json` + `run.json` and reports whether every design and
objective value is identical (it also lists version differences since the recording). Parallel
evaluation does not affect results: models are computed in worker processes but logged in the
optimizer's order.

## Speed

One evaluation of the analytic model takes about a second on one core; runs use all cores
(`workers`). Plan budgets accordingly: 100 to 300 evaluations for `bayes`, 500+ for `de`/`cmaes`,
600 to 3000 for `nsga2`.

## Limits of what the optimizer can know

The optimizer is only as right as the model it queries (see `VALIDATION.md` for how far each output
can be trusted). The saturation preset exists to keep designs where the analytic model is valid.
Cogging torque and torque ripple are the weak outputs, so `fem_check` belongs at the end of every
study. Example, the 0.6 N m / 600 rpm / 24 V / 63 mm outrunner study (NSGA-II, 900 evaluations,
efficiency against mass), candidate with 82 % efficiency and 0.38 kg:

| Quantity | Analytic | FEM | FEM / analytic |
|---|---|---|---|
| Torque constant | 0.172 N m/A | 0.166 N m/A | 0.97 |
| Air-gap torque at the operating current (3.65 A) | 0.62 N m | 0.607 N m | 0.98 |
| Tooth flux density | 1.78 T | 1.64 T | 0.92 |
| Stator iron loss at 600 rpm | 1.23 W | 0.93 W | 0.75 |
| Cogging torque peak | 0.023 N m | 0.067 N m | 2.9 |
| Torque ripple | 8 % | 23 % | 2.7 |

Torque, flux and losses agree to a few percent (losses conservatively); cogging does not, and at
11 % of the rated torque it would be felt. The cause is tooth-tip saturation, which the ideal-iron
cogging model cannot see; `evaluate` reports it as `tooth_tip_flux_ratio` (above 1 the cogging and
ripple figures are flagged unreliable). A study where smoothness matters should carry cogging or
ripple as an objective together with `tooth_tip_flux_ratio <= 1` (`spec_from_requirements` adds
that constraint by itself) and still be closed with `fem_check`.
