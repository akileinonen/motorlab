# Finite-element field solver (`motorlab.fem`)

A 2-D nonlinear magnetostatic finite-element model of the machine cross-section.
It needs no external mesher and no dependencies beyond NumPy and SciPy.

Use it to confirm a design that the fast analytic model has found, and
whenever saturation, slotting or the exact tooth shape matters: cogging
torque, torque ripple, saturated torque, inductances under load, iron loss,
demagnetisation margin.

```python
from motorlab.pmsm.geometry import SPMGeometry
from motorlab.pmsm.machine import SPMMachine, WindingSpec
from motorlab.fem import MotorFEM, MeshParams

machine = SPMMachine(SPMGeometry(slots=12, poles=10, stator_gap_radius=0.025, airgap=0.0007,
                                 magnet_thickness=0.003, stack_length=0.03, tooth_width=0.0075,
                                 slot_depth=0.012, stator_yoke=0.006, rotor_yoke=0.005,
                                 slot_opening=0.002),
                     WindingSpec(turns_per_coil=20, wire_diameter=0.5e-3))
fem = MotorFEM(machine)                       # MeshParams(refine=1.5) for a finer mesh

oc  = fem.open_circuit()                      # psi(alpha), back-EMF constant and harmonics
cog = fem.cogging()                           # cogging torque over one period
ld  = fem.load(i_peak=10.0, gamma_deg=0.0)    # torque waveform, ripple, psi_d, psi_q
ind = fem.inductances(i_d=0.0, i_q=10.0)      # frozen-permeability L_d, L_q, L matrix
fe  = fem.iron_loss(speed_rpm=3000, i_peak=10.0)
dq  = fem.dq_flux(i_d=-5.0, i_q=10.0)         # one point of a flux map

sol = fem.solve(alpha=0.01, currents=(5.0, -2.5, -2.5))   # a single field solution
fem.iron_flux_densities(sol); fem.demagnetization(sol); fem.field_map(sol)   # JSON for plotting
```

All results are plain dicts of floats and NumPy arrays.  Angles are mechanical
radians, `alpha` is the position of a north-pole centre, slot `s` is centred at
`2 pi s / Qs`, a positive conductor carries current along +z, torque is the
torque on the rotor (positive counter-clockwise), currents are phase-winding
currents and `i_k = -I sin(theta_e,k + gamma)` so that `gamma = 0` is pure
q-axis current.

## What is modelled

| Feature | How |
| --- | --- |
| Geometry | Inner or outer rotor surface-PM machine from `SPMGeometry`: parallel-sided teeth, tooth tips, semi-closed or open slots, radial or parallel magnetisation, any magnet arc. |
| Mesh | First-order triangles on a body-fitted mapped polar grid. Tooth flanks, slot openings and magnet edges are grid lines, so they are represented exactly; arcs are chords. |
| Iron | Nonlinear B-H curve (any object with `nu_of_B2`), Newton-Raphson with exact tangent and line search. Lamination stacking factor by homogenisation. Optional linear iron. |
| Magnets | Linear recoil line with remanence `Br(T)` and `mu_r`. |
| Windings | Uniform current density per half slot from the winding layout; double- and single-layer, concentrated and distributed. |
| Symmetry | Smallest periodic or antiperiodic sector found automatically from slots, poles and winding. |
| Rotor motion | Sliding band in the air gap, re-triangulated for every rotor angle; any angle allowed. |
| Boundaries | A = 0 on circles in the air beyond both back irons (20 % of the outer radius outside, half the inner radius inside). |

Not modelled: end effects (the model is 2-D; end-winding inductance and
resistance come from the analytic model), skew, eddy currents in magnets and
solid rotor iron, hysteresis, irreversible demagnetisation (it is detected,
not simulated).

## Mathematics

**Field equation.** With `B = curl(A_z z)` and `H = nu(|B|^2) B - nu Br`,
Ampere's law in weak form is

    int nu grad A . grad w dS = int J w dS + int nu (Br_x dw/dy - Br_y dw/dx) dS

for every test function `w`, with `A = 0` on the outer boundaries and the
natural condition `H_t = 0` elsewhere.

**Discretisation.** On a triangle of area `D` with shape functions
`N_i = (a_i + b_i x + c_i y) / 2D`:

    S_ij = (b_i b_j + c_i c_j) / 4D        B^2 = a^T S a / D
    r_i  = nu (S a)_i - f_i                 residual
    J_ij = nu S_ij + (2 nu'/D) (S a)_i (S a)_j        nu' = d nu / d(B^2)

`J` is the exact derivative of `r`, so Newton converges quadratically. For a
monotone B-H curve the energy functional is strictly convex, so the solution
is unique and a backtracking line search on `|r|` always finds descent.
Convergence criterion: `|r| / |f| < 1e-8`.

**Lamination stack.** For in-plane flux the steel sheets and the insulation
between them share the same `H` and carry flux in parallel, so the
homogenised curve is `B_avg(H) = k B_steel(H) + (1 - k) mu0 H` with stacking
factor `k`. Iron loss is evaluated with the flux density in the steel,
`B_avg / k`.

**Periodicity.** Every element vertex carries a pair (dof, sign). On the far
sector boundary `A = sign * A(near boundary)` with sign = -1 for an
antiperiodic sector (odd number of poles). Sliding-band elements that reach
past the sector edge pick up `sign^wraps`.

**Sliding band.** Both bodies are meshed with the same number `N` of angular
grid lines. Next to each surface a transition layer moves the grid lines to
uniform spacing, so the two rings that bound the band are uniform. For rotor
angle `alpha` the band is triangulated between stator node `k` and the rotor
nodes nearest to it, always using the shorter diagonal. The rotor mesh stays
in the rotor frame: P1 element matrices are invariant under rotation, so only
the band elements need coordinates in a common frame. Rotor steps that are
whole multiples of the ring pitch give an identical band mesh.

**Flux linkage.** The current of phase `k` enters the load vector as
`i_k g_k`, where `g_k` integrates the shape functions against the turn
density of that phase. The flux linkage is the dual quantity

    psi_k = n_sectors * L * g_k . u

(turns times the region average of `A`, summed over coil sides). This makes
`psi . i` exactly the electrical work term of the discrete energy balance.

**Torque.** Three evaluations:

1. *Energy balance* (used for all sweeps). The lossless system obeys
   `dW = sum_k i_k dpsi_k - T dalpha`, hence along any sweep

       T = sum_k i_k dpsi_k/dalpha - dW/dalpha,    W = L int (int_0^B H . dB) dS

   with magnets contributing `nu |B - Br|^2 / 2`. The derivatives are taken
   spectrally over rotor steps that share one band mesh. Energy and flux
   linkage are integral quantities and converge with the square of the
   element size.
2. *Arkkio*: `T = L / (mu0 (r_o - r_i)) int r B_r B_theta dS` over the uniform
   gap layers and the band (the Maxwell stress averaged over radius).
3. *Coulomb virtual work*: `T = -dW/dalpha` at constant `A`, differentiating
   the band element energies analytically with respect to the rotor vertex
   positions.

Methods 2 and 3 use the local field, which is first-order accurate and is
disturbed by the field singularities at magnet corners and tooth-tip corners.
They agree with method 1 to about 1 % of rated torque and are reported as a
cross-check (`torque_arkkio`, `torque_vw`). `Solution.torque` of a single
solve is Arkkio's value; `fem.torque_energy(alpha, currents)` returns the
energy-balance value from two extra solves.

**Symmetry in time.** `open_circuit` and `load` solve one sixth of an
electrical period and reconstruct the rest from
`psi_b(theta) = psi_a(theta - 120 deg)` and `psi(theta + 180 deg) = -psi(theta)`,
which hold exactly for a balanced winding with sinusoidal currents.

**Inductances.** Frozen permeability: solve the nonlinear field at the
operating point, freeze every element's reluctivity, then solve the linear
problem with magnets off and unit currents. End-winding inductance is not
included.

**Iron loss.** For every stator iron element the radial and tangential
waveforms over an electrical period give

    eddy        p_e = k_e / (2 pi^2) * mean(|dB/dt|^2)                      [W/kg]
    hysteresis  p_h = k_h f (Bhat_r^alpha + Bhat_theta^alpha)

The eddy term is exact for any waveform, including rotating flux and all
harmonics. The hysteresis term uses the half peak-to-peak value of each
component and neglects minor loops. Coefficients come from the steel
(`k_h`, `alpha`, `k_e`). Rotor back-iron loss is not included.

## Validation

Every item below is an automated test in `tests/fem`.

| Check | Reference | Result |
| --- | --- | --- |
| Air-gap field of a slotless machine with ideal iron: inner and outer rotor, radial and parallel magnetisation, 2 to 10 poles, rotor at an arbitrary angle | exact solution (Zhu and Howe 1993, `pmsm/field.py`) | fundamental within 0.25 %, harmonics 3 to 7 within 0.8 % of the fundamental, phase included |
| Convergence of that field | exact solution | error falls 4x when the element size is halved (second order) |
| Torque on a stator current sheet | Lorentz force, `T = -pi L R_s^2 K B_1 cos(p alpha - beta)` | energy balance within 0.05 %; Arkkio and virtual work within 2 % |
| Nonlinear iron tube around a current-carrying tube, from linear to deep saturation | Ampere's law, `H = I / 2 pi r`, by quadrature | within 0.4 %, second-order convergence, quadratic Newton convergence |
| B-H handling | numerical derivative and integral of the curve | `d nu / d B^2` and energy density consistent; stacking-factor homogenisation exact |
| Periodic and antiperiodic sector against the full machine | full model | flux linkage, torque and energy equal to 7 digits or better |
| Rotation by one pole pitch with reversed currents | exact symmetry | field negated, same torque and energy |
| Linear machine, magnets off | `W = i . psi / 2`, superposition, reciprocity | to 9 digits |
| Mean torque under load | `1.5 p (psi_d i_q - psi_q i_d)` from the same sweep | to 9 digits (discrete energy balance) |
| d-axis position, Park transform | winding star of slots | `psi_q / psi_d < 1e-6` at no load |
| Iron-loss post-processing | `Steel.loss_density` for a uniform sinusoidal field | to 9 digits |
| Mesh areas | exact slot and magnet areas | within 0.03 % |
| Independent solver (`fem/polar.py`, polar grid with snapped geometry) on the same snapped dimensions | second FE code | flux linkage within 2 %, torque within 3 % |
| Analytic machine model on six layouts (12s10p, 12s14p outer rotor, 12s8p single layer, open slots, 24s4p distributed, 9s6p parallel magnets) | `SPMMachine` | PM flux linkage within 6 %, mean torque within 7 % (differences are saturation and slotting, which the FEM resolves) |

### Mesh convergence

Nonlinear iron, 10 A peak q-axis current. `refine` scales every element
length; unknowns are for one symmetry sector.

| Machine | refine | unknowns | PM flux linkage [mWb] | mean torque [N m] | Arkkio mean torque [N m] | torque ripple p-p [N m] | cogging peak [N m] |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 9s6p | 1.0 | 9600 | 25.575 | 1.1502 | 1.1548 | 0.575 | 0.307 |
| 9s6p | 1.4 | 17952 | 25.598 | 1.1512 | 1.1545 | 0.569 | 0.304 |
| 9s6p | 1.8 | 28560 | 25.610 | 1.1517 | 1.1540 | 0.557 | 0.300 |
| 9s6p | 2.6 | 59520 | 25.621 | 1.1523 | 1.1536 | 0.562 | 0.301 |
| 12s10p | 1.0 | 20880 | 24.450 | 1.8327 | 1.8277 | 0.117 | 0.060 |
| 12s10p | 1.5 | 28980 | 24.455 | 1.8330 | 1.8326 | 0.116 | 0.059 |

Flux linkage and mean torque change by less than 0.2 % from the default mesh
to one with six times the unknowns. Cogging torque and torque ripple, which
depend on the field near the tooth-tip and magnet corners, are converged to
about 2 to 3 %. The 9s6p test machine is deliberately saturated (2 T in the
rotor yoke); its cogging has a dominant second harmonic that disappears with
linear iron, where the waveform agrees with the analytic model. Both FE
solvers show this.

## Field map for plotting

`fem.field_map(sol, full_circle=False)` returns a JSON-serialisable dict in
the stator frame:

| Key | Content |
| --- | --- |
| `nodes` | `[[x, y], ...]` in metres |
| `triangles` | `[[i, j, k], ...]` node indices |
| `A` | vector potential per node [Wb/m]; contour lines of `A` are flux lines |
| `Bx`, `By`, `Bmag` | flux density per triangle [T] |
| `region` | per triangle: 0 air, 1 stator iron, 2 rotor iron, 3 magnet, 4 coil (`region_names`) |
| `alpha`, `currents`, `torque`, `flux_linkage`, `A_range`, `B_max` | scalars for labels and colour scales |
| `n_sectors`, `sector_sign`, `full_circle` | the modelled sector; rotate by `2 pi / n_sectors` and multiply `A`, `B` by `sector_sign` per step to tile the machine, or pass `full_circle=True` |

`fem.field_image(sol, n=320)` gives the same solution on an `n x n` pixel grid
(float32 `bmag` [T] and `a` [Wb/m], uint8 `region`, 255 outside the machine;
row 0 is the top). Each pixel takes the value of the element that contains it.

## Speed

Everything below is the same nonlinear finite-element solution; nothing is
interpolated from stored results. Measured on a 4-core cloud CPU with the
12-slot/10-pole test machine (20 880 unknowns), old solver = commit `fe6531d`.

| Task | Before | Now | Now, 4 workers | Fast mesh, 4 workers |
| --- | --- | --- | --- | --- |
| One cold nonlinear solve | 1.61 s | 0.20 s | 0.20 s | 0.07 s |
| Load sweep (72 points per period) | 12.4 s | 1.61 s | 0.77 s | 0.47 s |
| Cogging curve | 10.8 s | 1.25 s | 0.66 s | 0.23 s |
| `fem.report(...)` with speed (69 solves) | 68.2 s | 8.3 s | 4.7 s | 2.0 s |
| 3-D viewer field request (31 752 unknowns, 320 px) | 4.2 s | 0.23 to 0.42 s | same | 0.10 to 0.13 s |

Without `pypardiso` (SuperLU fallback) the middle column is 0.74 s, 5.6 s,
4.4 s and 32.8 s. All 90 numbers of the report agree between the old solver,
the Pardiso path, the SuperLU path and the parallel path to 2e-7 relative
(Newton tolerance); mean torque 1.832720 N m, ripple 0.11662 N m and cogging
peak 0.059793 N m are identical to the digits shown. `tests/fem/test_fem_speed.py`
keeps this true.

Where the time went and what changed:

* **Factorisation** was 77 % of a solve: SuperLU with its default column
  ordering. Now a sparse Cholesky from MKL Pardiso when the optional
  `pypardiso` package is installed (`pip install motorlab[fast]`), with the
  symbolic analysis reused across Newton iterations; otherwise SuperLU with a
  minimum-degree ordering of `A + A^T` (2.2x faster than before).
  `MOTORLAB_FEM_SOLVER=superlu` forces the fallback. Both are direct solvers.
* **Assembly** writes the six distinct entries of each symmetric element
  matrix into a sparsity pattern computed once per rotor angle.
* **B-H evaluation** returns H and dH/dB in one pass over the same PCHIP
  polynomials (equal to SciPy's evaluation to 1e-15).
* **Warm starts**: a solve starts from the previous solution when the rotor
  moved by at most 4.5 ring pitches (4 to 5 Newton iterations instead of 10;
  beyond that a cold start is quicker). The converged result is the same.
* **Parallel sweeps**: `MotorFEM(machine, workers=4)` or
  `MOTORLAB_FEM_WORKERS=4` (or `"auto"`) splits rotor-position sweeps over
  worker processes. Scripts need an `if __name__ == "__main__":` guard. The
  gain is about 2x on 4 cores because each chunk loses part of its warm starts.
* **Field image**: `fem.field_image(sol, n)` locates every pixel in its element
  exactly (65 ms for 320 x 320) instead of re-triangulating the node cloud (1.1 s).

### Fast preview mesh

`MeshParams.fast()` (ring aspect 3, bulk ratio 4, six ring steps per cogging
period) has 2.4 to 3.6 times fewer unknowns. It is the same solver on a coarser
grid, so it carries a larger discretisation error:

| Machine | Unknowns | Flux linkage | Mean torque | Ripple | Cogging peak |
| --- | --- | --- | --- | --- | --- |
| 12s10p | 20 880 to 8 880 | -0.17 % | -0.17 % | +9.7 % | +7.4 % |
| 9s6p | 9 600 to 4 356 | -0.37 % | -0.37 % | +4.5 % | +3.9 % |
| 24s4p | 8 064 to 3 360 | -0.17 % | -0.18 % | +3.9 % | +16 % |

Use it for interactive previews and early optimisation passes; use the default
mesh for cogging, ripple and any number you intend to rely on.

### GPU

A GPU does not help at this problem size. A 2-D model has 10 000 to 30 000
unknowns and its sparse Cholesky factorisation takes about 6 ms on one CPU
core, which is less than the cost of moving the matrix to a GPU and back;
GPU sparse direct solvers are built for far larger systems (3-D models). The remaining time is spread over many small array operations in
Newton iterations that must run one after another. No GPU path is included,
and none could be measured here (the build machine has no GPU). The useful
parallelism for this solver is across rotor positions and across design
candidates, which `workers` and the optimiser's own process pool provide.

`MeshParams(refine=...)` scales every element length; the default is
chosen so that integral results are converged to a few tenths of a percent.
