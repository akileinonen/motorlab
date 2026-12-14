# 3-D field solver (`motorlab.fem3d`)

A 3-D nonlinear magnetostatic finite-element model of the whole active part:
lamination stack, magnets, air gap, the air beyond the stack ends and the end
turns.  It needs no external mesher and nothing beyond NumPy and SciPy
(`pip install motorlab[fast]` adds MKL Pardiso, which the timings below use).

Use it for the things the 2-D solver (`docs/FEM.md`) cannot see:

| Effect | What you get |
| --- | --- |
| Finite stack length | Flux lost at the stack ends, as a factor on the 2-D flux linkage and torque (`end_effects()["flux_factor"]`, `["torque_factor"]`). |
| End-winding and fringing inductance | `end_effects()["L_end"]`: inductance with ends minus the same model without ends. |
| Magnet overhang (or magnets shorter than the stack) | `MotorFEM3D(..., magnet_overhang=0.002)`; flux gain and the extra tooth flux density at the stack end. |
| Rotor skew | `MotorFEM3D(..., skew_deg=6.0)`; continuous skew, full-length model. |
| Axial flux in laminations | Anisotropic stack (in-plane nonlinear, axial nearly air); `axial_profile()` gives tooth B along z. |

```python
from motorlab.fem3d import MotorFEM3D, AxialMesh
from motorlab.fem import MeshParams

fem = MotorFEM3D(machine)                      # fast cross-section mesh, 11 axial levels
fem = MotorFEM3D(machine, MeshParams(), AxialMesh(refine=2), workers=4)   # finer
fem = MotorFEM3D(machine, magnet_overhang=0.002)   # magnets 2 mm longer per end
fem = MotorFEM3D(machine, skew_deg=6.0)            # rotor skewed 6 deg over the stack

rep = fem.report(i_peak=10.0, gamma_deg=0.0)   # everything below as one JSON dict
ee  = fem.end_effects(i_q=10.0)                # 3-D vs the same model without ends
oc  = fem.open_circuit(); cog = fem.cogging(); ld = fem.load(i_peak=10.0)
ind = fem.inductances(i_q=10.0)                # frozen permeability, 3-D
sol = fem.solve(alpha=0.01, currents=(5.0, -2.5, -2.5))
fem.iron_flux_densities(sol); fem.demagnetization(sol); fem.axial_profile(sol)
fem.field_surface(sol, cut=(0.0, 1.5708))      # closed surface of iron and magnets with |B|, for 3-D display
```

```
motorlab fem3d design.json --current 10 --overhang 0.002 [--skew 6] [--fine] [--axial-refine 2]
```

Conventions (angles, current signs, torque sign, result dicts) are those of the
2-D solver, and `open_circuit`, `cogging`, `load`, `dq_flux` are literally the
2-D routines running on 3-D solutions.  `MotorFEM3D(..., end_effects=False)`
is the same 3-D model with flux walls at the stack ends, i.e. the 2-D problem;
it is what `end_effects()` compares against, so that the difference is physics
and not discretisation.

## What is modelled

| Feature | How |
| --- | --- |
| Geometry | The 2-D body-fitted cross-section mesh of `motorlab.fem` (same tooth, slot and magnet shapes, same periodic sector) extruded along z. Magnets and rotor yoke may be longer or shorter than the stack. |
| Mesh | First-order tetrahedra: every prism of the extrusion is split into three. Axial levels are graded towards the stack end (`AxialMesh`); air above the end turns out to `pad` times the stack radius. |
| Symmetry | Periodic or antiperiodic sector in the angle; mirror plane at mid-stack (half length) unless the rotor is skewed. |
| Iron | Same B-H curve as the 2-D solver, inverted exactly. Lamination stack: homogenised nonlinear curve in the plane, linear `mu_z = 1/(k/mu_steel + (1-k)/mu0)` along the axis (`stacking=False` makes it isotropic). Rotor yoke solid (isotropic) by default. |
| Magnets | Linear recoil line with `Br(T)`, radial or parallel magnetisation. |
| Windings | Every coil is a closed loop: coil sides in the slots, an axial extension `end_clearance` (default `WindingSpec.end_extension`) and an end turn of height `end_height` (default coil-side area / slot depth) that carries the current around the tooth above the stack. Current is spread uniformly over that band. |
| Rotor motion | The 2-D sliding band, one ring of prisms per layer; any angle. |
| Skew | Each mesh layer of the rotor is shifted by a whole number of band cells; the band stays conforming. |
| Boundaries | `B.n = 0` on the outer cylinder, the top and (half models) the mirror plane; no boundary inside the machine. |

Not modelled: eddy currents (magnets, solid iron, laminations under axial
flux), the shaft and bearings, the real shape of hand-wound end turns (they are
a uniform band above the teeth; overlapping end turns of distributed windings
are superposed in the same band), stator skew, step skew, hysteresis.

## Mathematics

### Formulation

Magnetostatics: `curl H = J`, `div B = 0`, `B = B(H)`.  Write

    H = T0 - grad(phi)

where `T0` is any field with `curl T0 = J` (built below) and `phi` is a scalar.
Then `curl H = J` holds identically and the weak form of `div B = 0` is

    integral  B(T0 - grad phi) . grad w  dV = 0     for all test functions w,

with the natural boundary condition `B.n = 0`.  `phi` is piecewise linear on
tetrahedra (one unknown per node, against three per edge for a vector
potential), so `H` and `B` are constant per element.  The equation is the
stationarity condition of the magnetic coenergy

    Pi(phi; i, alpha) = integral w'(H) dV,     w'(H) = integral_0^H B . dH,

which is concave in `phi` for a monotone B-H curve: the solution is unique and
Newton's method with a line search always converges.  Two consequences are
used for outputs and tested to round-off:

* flux linkage `psi_k = dPi/di_k = integral B . T0_k dV` (`T0_k` for 1 A),
* torque `T = +dPi/dalpha` at fixed currents (virtual work, `Solution3D.torque_vw`).

`Solution3D.torque` is Arkkio's volume form of the Maxwell stress over the
band, `T = L_layer/(mu0 (r_o - r_i)) integral r B_r B_theta dS`, summed over
layers; with ends the air above the stack contributes through its own layers.

The 2-D solver uses the vector potential.  The two are complementary: for
linear materials on any mesh the vector potential under-estimates the stored
energy for given currents and the scalar potential over-estimates it, so the
two inductances bracket the exact one and the gap is an error bar (table
below).

### Winding field T0

For one coil of N turns and current i the current sheet in the band
`R_bot < r < R_top` is `J = curl(t r_hat)` with the stream function

    t(r, theta, z) = -N i r tt(r)/A * (u_go(theta) - u_ret(theta)) * g(z)

`tt(r)` is the slot half-angle at radius r, `A` the coil-side area, `u`
ramps from 0 to 1 across a coil side (so the density is uniform), and
`g(z)` is 1 in the stack and the clearance and falls linearly to 0 over the
end-turn height.  `curl(t r_hat) = (0, dt/dz, -(1/r) dt/dtheta)`: axial current
in the slots, tangential current in the end turn, divergence-free by
construction, total `N i` per side exactly.

`T0 = t r_hat` is projected on the lowest-order edge (Nedelec) space, i.e.
only its line integrals along mesh edges are used, by 4-point Gauss
quadrature.  A discrete field built from edge integrals has an exactly
representable curl, so the right-hand side contains no spurious sources.
Finally the gradient of a nodal potential `tau` (the radial integral of `t`,
closed form) is subtracted so that `T0` vanishes identically inside the stator
iron.  `H` is unchanged by this, but `phi` then stays small in iron and warm
starts between current values work (results agree to 12 digits with and
without).

### Materials and the nonlinear solve

`B = mu(|H|) H` in isotropic iron, `B = mu0 mu_r H + Br` in magnets, and in the
stack `B_plane = mu_p(|H_plane|) H_plane`, `B_z = mu_z H_z`.  The tangent
`dB/dH = a I + b q q^T + c z z^T` is exact.

The default iteration linearises in B rather than H ("B-update"): each step
solves the linear problem through the current point `(H*, B*)` of the curve,
then moves the point to the new B.  Because `H(B)` is convex this converges
quadratically without damping where plain Newton in H overshoots in saturated
teeth (7-9 iterations from a warm start, 10-13 cold, against 15-40).  If the
residual fails to drop four times in a row the solver falls back to Newton in
`phi` with an exact line search on the coenergy.  Convergence is declared on
the true residual, `|r| < 1e-8 |f|`.  Only iron elements are re-assembled per
iteration; the linear system is factorised by MKL Pardiso (nested dissection)
or SuperLU.

### Mesh

Each triangle of the cross-section and each axial layer make a prism, split
into three tetrahedra by the "lowest key" rule, which makes neighbouring
prisms agree on their shared face diagonal without any search.  The diagonal
direction alternates from layer to layer, which removes the left/right bias a
uniform split has (it showed up as a non-zero mean in the cogging torque).
Conformity is tested: every face belongs to one or two tetrahedra and the
volume is exact, at several rotor angles, with and without skew.

## Validation

`pytest tests/fem3d` (27 tests, about 2 min on 4 cores).  The references in `tests/fem3d/ref_*.py` share no code
with the solver.

| Test | Reference | Result |
| --- | --- | --- |
| Finite-length magnet ring between ideal iron cylinders, inner and outer rotor (20 mm ring in a 50 mm cavity) | Exact Fourier-Chebyshev series solution of the 3-D Laplace problem (itself checked against the Zhu-Howe 2-D solution to 1e-9) | Axial modes 0-3 of the gap flux, relative to the fundamental: 0.085 % (17k unknowns), 0.048 % (44k), 0.014 % (273k). All six modes: 0.43 %, 0.16 %, 0.03 %. Second-order convergence. |
| Field of one phase in air, including end turns | Biot-Savart integration of the same current distribution | 0.8-1.4 % in the gap, inside the coil and under the end turn; 2.4 % beside the end turn; about 7 % 2 mm above it (234k unknowns). |
| Long-stack limit, linear iron | 2-D solver, same cross-section mesh | PM flux ratio 0.99928 (fast mesh), 0.99990 (default), 0.999998 (refine 2). |
| Long-stack limit, nonlinear, 10 A | 2-D solver | flux +0.9 % and torque +0.8 % (fast mesh); +0.46 % and +0.45 % (default mesh). |
| Inductance bracket, linear | 2-D vector potential (lower bound) vs scalar potential (upper bound) | 0.484 / 0.518 mH (fast), 0.491 / 0.507 (default), 0.494 / 0.502 (refine 2). |
| Skew | Skew factor `sin(p g/2)/(p g/2)` on the fundamental flux | 6 deg: 0.9845 vs 0.9886; 3 deg: 0.9945 vs 0.9971 (8 layers; the remainder is the staircase approximation plus real end effects). |
| Energy identities | `T = dPi/dalpha` by finite difference, `psi = dPi/di`, `W' = L i^2/2`, reciprocity `L_ab = L_ba` | 8 digits, round-off, round-off, 1e-12. |
| Three torque estimates at one angle, 10 A (fast mesh) | each other | energy method 1.853 / 1.209 N m (inrunner / outrunner), Arkkio +0.5 % / +1.7 %, virtual work +4 % / +8 %. See the note on torque below. |

### Mesh convergence

Test machine of `tests/fem/fem_helpers.py` (12 slots, 10 poles, gap radius
25 mm, 30 mm stack), 10 A on the q axis.

| Cross-section mesh | Axial levels | Unknowns | Flux factor | Torque factor | L without ends | L with ends | L_end | Cogging peak |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| fast | 11 | 102,960 | 0.99453 | 0.99337 | 0.5416 mH | 0.6414 mH | 100 uH | 0.0485 N m |
| fast | 18 | 168,480 | 0.99384 | 0.99338 | 0.5416 | 0.6281 | 87 uH | 0.0494 |
| default | 11 | 237,600 | 0.99469 | 0.99371 | 0.5285 | 0.6257 | 97 uH | 0.0503 |
| default | 18 | 388,800 | 0.99397 | 0.99351 | 0.5285 | 0.6133 | 85 uH | 0.0517 |
| 2-D solver, fast / default | | | | | 0.5024 / 0.5100 | | | 0.0642 / 0.0598 |

`end_effects()` takes 38 s, 88 s, 122 s and 292 s on these four meshes
(two models, flux, torque and inductances each).

Read these as: flux and torque factors are converged to about 0.1 %; the
end inductance is an upper bound that still falls with axial refinement, so
quote it as a range.

## What the 3-D model shows (test machine)

Numbers from the fast mesh unless stated; all of them are differences between
two 3-D models on the same mesh.

* **End effect on PM flux and torque is small for this shape**: flux factor
  0.994, torque factor 0.993 at 30 mm stack.  The loss is equivalent to about
  0.16 mm of stack and the same in absolute terms for 15, 30 and 60 mm stacks,
  so it scales as 1/L: about 1.1 % at 15 mm.  The 20 mm example outrunner
  (12N14P) gives 0.993.
* **End inductance is much larger than the analytic estimate.**  The 3-D
  model gives 85-100 uH on top of 0.54 mH (16-18 %), nearly independent of
  stack length; the example outrunner gives 72 uH on top of 0.32 mH (22 %).
  The analytic model's `L_end` is 2.7 uH and 1.8 uH for the same machines.
  The analytic term only counts the end turn as a coil in air; the 3-D value
  also contains the armature flux that fringes out of the gap and the tooth
  ends at both stack faces, which for a magnetic gap of 3.7 mm on a 30 mm
  stack is the larger part.  The air-coil field itself is validated against
  Biot-Savart above, the fringing part by the magnet-ring test.  The value is
  an upper bound (scalar potential) and depends on the assumed end-turn
  position, so treat it as 70-100 uH until measured on a wound motor.  The
  consequence for design: electrical time constant and the field-weakening
  range are 15-20 % larger than the 2-D or analytic numbers say.
* **Magnet overhang pays.**  Test machine: +1.5 mm per end gives +5.2 % flux,
  +3 mm gives +8.9 %, magnets 1.5 mm shorter than the stack give -9.3 %.
  Example outrunner, +2 mm per end on a 20 mm stack: flux +9.5 % (factor
  1.087 against 0.993), torque at 10 A +10.4 %.
* **Overhang flux concentrates at the stack end.**  With 3 mm overhang the
  mean tooth flux density is 0.99 T at mid-stack and 1.27 T in the last
  layer (laminated).  With isotropic iron it would be 1.04 and 1.12 T: the
  laminations cannot spread the extra flux axially, so the end laminations
  saturate first.  The outrunner's tooth-end value goes from 0.99 to 1.21 T
  with 2 mm overhang, and its inductance drops 4 % from the added saturation.
* **Skew** reduces the fundamental as the skew
  factor predicts (table above); the 3-D model adds the interaction with end
  effects and saturation along the stack.

## Inspecting a solution (`motorlab.fem3d.post`)

```python
from motorlab.fem3d import post
fr = post.FieldFrame.from_solution(sol)          # compact copy of the element fields
post.region_stats(fem, fr)                       # mean, 99 % level and peak |B|, lowest mu_r per region
post.slice_values(fem, fr)                       # |B|, |H|, mu_r per mesh layer and cross-section triangle
post.write_vtu(fem, fr, "field.vtu")             # every tetrahedron with B, H, mu_r, region, for ParaView
smp = post.FieldSampler(fem, fr); B, ok = smp.B(points)          # field vector at any points
lines = post.trace_lines(smp, post.seed_points(fem, sol.alpha))  # flux lines
```

Statistics, slices and the export are the element values, unchanged.  The
point sampler and the flux lines need a continuous field, so they use nodal
values (volume-weighted mean of the elements around each node) interpolated
linearly in each prism of the extrusion.  Two things to know about that:

* Element values of B in iron scatter by about 0.08 T (median, test machine)
  between the three tetrahedra of one prism.  This is the price of a scalar
  potential with first-order elements: H is accurate, and B = mu H amplifies
  its noise where mu is large.  Averages over a region are unaffected (the
  flux linkage agrees with 2-D to 0.5 %), but a single element's value is
  not a reliable peak: use the 99 % level in `region_stats`.
* The nodal field smooths the jump of tangential B across an iron surface
  over one element and is not exactly divergence-free.  Flux lines are
  integrated with the midpoint rule from seeds in the air gap; all lines
  started at mid-stack return to within 3.5 % of the outer radius of their
  start and stay in the mirror plane to round-off (`tests/fem3d/test_fem3d_post.py`).
  Their spacing does not measure flux; their colour in the UI is |B|.
* A flux line ends where |B| falls below 0.2 % of the largest |B| at the seeds
  (`post.LINE_CUTOFF`, about 2 mT for a 1 T gap).  Without it, lines seeded
  just beyond the stack end were followed for up to 0.7 m through air at
  0.2-10 mT, as far as three stack lengths above the motor and back through
  the bore.  That field is part of the solution, but its direction there is
  set by the 6 mm outer mesh layers, the nodal averaging and the flux walls
  that close the air region, so the loops drew the truncated domain rather
  than the motor.  On the 36-slot 42-pole and 12-slot 14-pole presets
  the cutoff removes no line and opens no closed loop (a 0.5 % cutoff opened 6
  of 58), so fringing, end-turn and overhang leakage is all still drawn; it
  lowers the highest point reached from 36.5 to 26.3 mm (stack end 12.5 mm).  `trace_lines(..., cutoff=0)` traces everything.

The export holds one periodic sector and, for unskewed models, the upper half
of the length; the sliding band (one layer of air elements in the gap) is not
written.

## Speed

4-core cloud CPU, Pardiso, test machine, fast cross-section mesh with 11
axial levels: 102,960 unknowns, 547k tetrahedra.

| Step | Time |
| --- | --- |
| Build model (mesh, winding field, symbolic factorisation) | 1.9 s |
| One nonlinear solve, cold | 3.8 s (10-13 iterations) |
| One nonlinear solve, warm (next rotor angle) | 2.5 s (9 iterations) |
| One linear solve with frozen permeability | 0.7 s |
| `open_circuit` / `cogging` / `load`, 24 angles | 14.5 / 16.5 / 14.9 s |
| 72 angles, serial / 4 workers | 34-38 s / 22-25 s |
| `inductances` | 5.7 s |
| `end_effects` | 15 s |
| `report(i_peak=10)`, 4 workers | 75 s |
| 2-D `report`, same cross-section | 0.8 s |

Default cross-section mesh (237,600 unknowns): build 4.9 s, cold solve 12.3 s,
warm 7.2 s, peak memory 3.5 GB.  The factorisation itself is cheap at these
sizes (0.16 s at 103k unknowns); most of the time is assembly of the iron
elements and the field evaluation in NumPy, about ten of them per solve.

So a 3-D answer costs roughly 100 times the 2-D one.  The practical split:
optimise with the analytic model, check finalists in 2-D, and run the 3-D
model once per finalist for the end factors, overhang and skew.  Parallel
workers help less than in 2-D (1.5x on 4 cores) because the solves are
memory-bound.

GPU: not measured, there is none in the development container.  The linear
solve is under a third of the time and sparse direct factorisation at 100k
unknowns does not gain on a GPU; a GPU would only pay off with an iterative
solver on much larger meshes than a motor of this kind needs.

## Limitations to keep in mind

* **Which torque number to use.**  `torque_mean` from `load()` (flux linkage
  and energy over a sweep, the same method as the 2-D solver) is the accurate
  one and is what the validation above refers to.  The two single-angle
  estimates carry band-discretisation noise that repeats with the band cell
  angle: Arkkio (`Solution3D.torque`) about +-0.02 N m on both test machines
  (1-2 % of torque at 10 A), virtual work (`torque_vw`) about +-0.1 N m.
  Virtual work is the exact derivative of the discrete coenergy, but the
  coenergy has a sawtooth error of 1e-4 relative from the shearing band
  elements and differentiating that amplifies it.  It is kept as a
  consistency check for the solver, not as an output; at no load it does
  not read zero.
* Peak flux densities (`B_tooth_tip_max`, `B_max_iron`) are single corner
  elements and reach 2.5-3.4 T at saturated tooth-tip corners (2-D: 2.8 T on
  the example outrunner).  Read `B_tooth` and the yoke means for design.
* Cogging and torque ripple of a **skewed** model are not reliable: skew fixes
  the direction of the tetrahedron diagonals, which leaves mesh noise of about
  0.05 N m on the test machine, more than the cogging that survives skew.
  `report()` leaves them out for skewed models.  Mean torque and flux are
  fine.  Unskewed cogging is slightly lower than 2-D on the fast mesh
  (0.048 against 0.064 N m; 0.050 against 0.060 on the default mesh): use the
  2-D solver with a fine mesh for cogging and the 3-D factor for its scaling.
* Skew needs at least `skew / band cell angle` axial layers in the stack and
  the full length, so it is 2-4 times more expensive.
* The end turn is an idealised uniform band.  `end_clearance` and `end_height`
  set its position; measure your own winding and pass them for a better
  `L_end`.
* No eddy currents: axial flux entering laminations at an overhang induces
  in-plane eddy currents that this static model ignores (it lets the flux in
  through the small `mu_z` only).
* First-order elements: local peak flux densities in tooth tips are averaged
  over an element, as in the 2-D solver.
