# motorlab validation suite

Independent checks of motorlab's maths.  Nothing under `validation/refs/`
imports motorlab's physics: every reference is either a published number, a
formula derived separately in the module docstring, or a brute-force numerical
solution of the field equations.

    pytest validation                 # fast set, about one minute
    pytest validation -m slow         # large-grid cases, several minutes
    pytest validation -m "slow or not slow"   # everything

Findings, open and closed, are listed in [FINDINGS.md](FINDINGS.md).  An open
finding gets a test marked `xfail(strict=True)`: the suite stays green while
it is open and turns red the moment the model is fixed, so the marker is
removed together with the fix and the test stays as a regression check.

## What is compared with what

| Area | motorlab | Independent reference | Tolerance |
|---|---|---|---|
| Winding factor, tooth-coil | `Winding.winding_factor` | Libert & Soulard 2004 / Cros & Viarouge 2002 tables (47 slot-pole combinations), Ishak 2006 (single layer), closed form `k_p k_d` | 3 decimals of the tables |
| Winding factor, distributed | `electrical_winding_factors` | textbook `k_d(h) k_p(h)`, harmonics 1 to 13; Prius 2004 stator | 1e-9 |
| MMF harmonics | `mmf_harmonics` | known 12s10p spectrum | 0.2 % |
| Harmonic leakage factor | `harmonic_leakage_factor` | real-space Parseval sum; Ponomarev 2013 table | 1 % |
| Magnetisation harmonics | `magnetization_harmonics` | numerical quadrature | 2e-5 |
| Slotless PM field | `slotless_field` | (a) vector-potential derivation, (b) Zhu et al. 1993 closed form, (c) finite-volume solve of the PDE, (d) thin-gap magnetic circuit | 3e-5, 1e-10, 0.5 %, 0.3 % |
| Carter coefficient | `carter_coefficient` | hand calculation; slotted field solve at q = 3 | 2e-5; 0.4 % |
| PM flux linkage, Kt | `psi_m`, `flux_linkage`, `kt_per_amp_peak` | slotted finite-volume field solve: flux from vector potential, torque from Maxwell stress | 0.5 to 1.5 % |
| Air-gap inductance | `inductances` | same field solve with slot currents; winding-function integral; textbook `L_m` | 3 %, 1 %, 0.3 % |
| Cogging torque | `cogging_torque` (subdomain) | Maxwell stress on the slotted field solve (cross-checked by energy method) | sign, shape, 8 % |
| Exact slotted flux linkage | `SubdomainModel.flux_linkage` | vector potential of the slotted field solve, whole waveform | 1 % |
| Demagnetisation field | `demag_check` | peak armature field inside the magnet from the field solve | 4 % |
| EMF harmonics 5, 7, 11 | `flux_linkage` | same field solve | 0.05 % of fundamental |
| R, wire, copper | `phase_resistance`, `awg_to_mm`, ... | hand calculation, IACS, ASTM B258, IEC 60317 | 0.1 % |
| dq operating point | `Performance.solve` | phasor calculation, power balance | 1e-9 |
| Losses | `LossModel` | hand calculation with the published formulas | 0.1 % |
| Steel, magnets | `STEELS`, `MAGNETS` | EN 10106 guarantees, NdFeB grade ranges | grade limits |
| Thermal network | `ThermalModel` | energy balance, slab conduction formula | 1e-9 |

## The reference field solver

`refs/polar_fv.py` solves the 2-D magnetostatic problem on a polar grid by the
finite-volume method: Ampere's law around the dual cell of every node, ideal
iron, magnets by their magnetisation, slots as real notches.  It was itself
checked against the analytic slotless field (0.1 %), and its torque is
computed two independent ways (Maxwell stress and energy derivative) that
agree within 3 %.  Its limits: ideal iron only (no saturation), notch-shaped
slots without tooth tips, 2-D.

## Not yet validated

* Saturation factor, iron loss in real geometry, thermal coefficients: need
  measured motors or the FEM solver with a nonlinear B-H curve.
* Interior-PM machines: `data/prius2004.json` holds the benchmark stub for
  the Toyota Prius 2004 motor (ORNL reports) for when an IPM model exists.
* End-winding inductance and 3-D effects.
