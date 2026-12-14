# Validation

What has been checked, how, and how far to trust each number. Run `pytest`
to reproduce (the FEM cross-checks are the slow part, about 25 s).

## Exact checks (analytic identities and published results)

| Check | Result |
|---|---|
| Winding factors of 21 known slot/pole combinations (12s10p 0.933, 9s8p 0.945, 24s22p 0.950, 36s4p 0.960, ...) | match to 4 digits |
| Harmonic winding factors of integer-slot windings vs closed-form k_d k_p | match to 1e-9 |
| Every feasible combination up to 48 slots / 52 poles: phases balanced, 120 deg apart, every slot filled | pass |
| Magnet field vs the published Zhu-Howe closed form (inner rotor, radial) | match to 1e-9 |
| Field solution: B_r and H_theta continuous at the magnet surface, H_theta = 0 on iron, Poisson equation in the magnet (finite differences) | pass, inner and outer rotor, radial and parallel, incl. the 2-pole special case |
| Thin-gap limit B = Br h_m / (h_m + g) | within 0.4 % at R/g = 1000 |
| 2-pole parallel-magnetised ring gives a pure sinusoid | harmonics below 1e-12 |
| Magnetisation Fourier coefficients vs numerical quadrature | match to 2e-4 |
| psi_m = N k_w 2 R L B_1 / p, mean torque = 3/2 p psi_m i_q, EMF = d(psi)/dt | exact |
| Magnetising inductance vs textbook 6 mu0 R L (N k_w)^2 / (pi p^2 g) | within 1 % (thin gap) |
| Slot permeance -> d/(3w) for a parallel slot; proximity-loss formula from first principles | exact |
| Star/delta equivalence, scaling with turns and parallel paths | exact |
| Power balance of the dq solver, voltage limit in field weakening, thermal energy balance | exact |
| Iron-loss model reproduces datasheet W/kg at 1.5 T, 50 Hz | exact |

## Analytic model vs nonlinear 2-D FEM

Three machines (25 mm bore radius, 1 mm gap, 3 mm N42 magnets, 30 mm stack).
The FEM is an independent method (vector potential on triangles); the analytic
model is evaluated on the FEM's grid-snapped geometry.

| Machine | PM flux linkage error | Mean torque at 10 A | Inductance (2-D) | Cogging peak, energy estimate / FEM | Saturated / linear flux, FEM / model |
|---|---|---|---|---|---|
| 12s/10p inner | 0.29 % | +0.24 % | -9.4 % | 2.0x | 0.944 / 0.958 |
| 12s/14p outer | 1.06 % | -1.24 % | -7.7 % | 2.1x | 0.952 / 0.950 |
| 9s/6p inner | 0.01 % | +0.71 % | -10.2 % | 1.4x | 0.851 / 0.898 |

Subdomain model (exact slotted field, ideal iron) against linear FEM:

| Machine | Cogging peak, subdomain / fine-mesh FEM | Slotted flux linkage error |
|---|---|---|
| 12s/10p inner | 0.0370 / 0.0387 N m (-4 %) | 0.04 % |
| 12s/14p outer | 0.0115 / 0.0099 N m (FEM at 1344 cells, not mesh-converged) | 0.06 % |
| 9s/6p inner | 0.1355 / 0.1407 N m (-4 %) | 0.12 % |

Also checked: vanishing slot openings reproduce the slotless solution, the
Maxwell-stress torque is independent of the integration radius to 1e-6, the
tangential field vanishes on the tooth faces, results are converged in the
number of harmonics.

Saturation changes cogging a lot and in either direction: nonlinear FEM gives
0.058 N m for the 12s/10p machine (ideal iron 0.039) and 0.037 N m for the
9s/6p machine with its saturated yoke (ideal iron 0.141). Confirm cogging of
saturated designs with nonlinear FEM.

Saturation correction over 11 geometries (thin and thick tooth tips, narrow
teeth, thin yokes, wide slot openings, 24s/22p): rms error 2.9 % of flux,
within 2 % for 8 of 11; the outliers are designs with a yoke above 1.9 T
(up to 7 %), which `evaluate` flags with a warning.

## 3-D FEM

`motorlab.fem3d` (scalar potential on tetrahedra) is validated in
`tests/fem3d` against an exact series solution for a finite-length magnet
ring (0.05 % at 44k unknowns), Biot-Savart integration of the winding with
end turns (about 1 % near the coil), the 2-D FEM in the long-stack limit
(0.5 % nonlinear on the default mesh) and the skew factor.  Its inductance is
an upper bound and the 2-D FEM's a lower bound.  Tables and mesh convergence
are in docs/FEM3D.md.

## How far to trust each output

| Output | Expected accuracy | Notes |
|---|---|---|
| Winding factors, layout, harmonics | exact | |
| Back-EMF constant, Kv, Kt (unsaturated iron) | under 0.5 % of 2-D FEM (exact slotted solution) | 3-D end effects lower it by about 0.16 mm of stack on the test machine (0.6 % at 30 mm, 1.1 % at 15 mm); magnet overhang raises it 5-9 % (3-D FEM, docs/FEM3D.md) |
| Same with saturation | 2-5 % | worse above ~1.9 T in a yoke |
| Phase resistance | 3-10 % | depends on how tightly the end turns are wound |
| Synchronous inductance | about 10 % low vs 2-D FEM, 20-30 % low vs 3-D FEM | the analytic end term only counts the end turn in air (2-3 uH on the test machines); the 3-D FEM finds 70-100 uH of end-turn plus stack-end fringing inductance (docs/FEM3D.md). Use `motorlab fem3d` when the electrical time constant or field weakening matters |
| Tooth / yoke flux density | about 10 % high in teeth | slot leakage relieves the teeth in reality |
| Cogging torque | about 5 % for unsaturated iron | exact ideal-iron solution; saturation can change it 2-4x either way (nonlinear FEM vs ideal iron: 0.80x on the example inrunner at tooth-tip flux ratio 1.04, 0.44x on the example outrunner at 1.95, 2.9x on an optimised 12s14p outrunner at 2.8; widening the slot opening does not reproduce this). `evaluate` reports `cogging_ripple_reliable` = false and a warning when the tips or teeth saturate; use `motorlab fem` then |
| Torque ripple | indicative | EMF harmonics x ideal currents + ideal-iron cogging |
| Iron loss | 20-40 % | build factor 1.6 is typical, measure if it matters |
| Magnet eddy loss | about 30-50 % | closed-form slab and skin formulas are exact (tested against the diffusion solution); the slot-ripple field driving the no-load part is within 6 % of a refined FEM (tests/core/test_rotor_losses.py); 3-D end paths are approximated |
| Solid rotor back-iron eddy loss | factor of 2 | half-space wave solution is exact, but the incremental permeability of DC-biased steel is uncertain; not yet checked against a transient FEM |
| Laminated rotor back-iron loss | 30-50 %, small in absolute terms | |
| Winding temperature | 10-20 K | dominated by the cooling coefficient you enter |
| Demagnetisation margin | screening, armature field within 6 % of FEM | all space harmonics, worst alignment; local corner effects not resolved |

## Not modelled yet

Eddy-current shielding between neighbouring magnet pieces and a conducting
retaining sleeve, 3-D end effects in the analytic model (the 3-D FEM has them), interior-PM rotors (reluctance torque),
PWM-induced losses, rotor eccentricity, mechanical stress and magnet retention,
transient thermal response beyond a single time constant.
