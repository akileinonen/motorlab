# Validation findings

Status of motorlab main at da6ead9 against the independent references in this
folder.  Reference = direct finite-volume field solution of the same slotted
geometry with ideal iron (`refs/polar_fv.py`) unless stated otherwise.
205 checks pass; 10 are marked as expected failures for the three open
findings below.

## Open

### M2  PM flux linkage 3 to 4 % low for 12s14p (about one slot per pole)  (medium)
`SPMMachine.psi_m`, hence Kv and Kt

| case | motorlab vs reference | without Carter correction |
|---|---|---|
| 12s14p outer, 25 % opening | -3.9 % | |
| 12s14p inner, 25 % | -3.3 % | +2.2 % |
| 12s8p, 12s10p, 9s6p, 6s4p | -0.3 to -0.8 % | |
| 36s4p (q = 3), 30 % and 50 % openings | +0.15 %, +0.4 % | +2.7 %, +11.6 % |

Carter's coefficient is excellent when a pole spans several slots, but applied
to the fundamental it over-corrects when slot pitch and pole pitch are
similar.  12N14P is the most common hobby outrunner, so Kv would come out
about 4 % high.  The fix is already in the repo: `SubdomainModel.flux_linkage`
matches the reference to 0.01 % on this machine (0.07 % on 12s8p, whole
waveform), but `psi_m`, Kv, Kt and the dq model still use the Carter route.
Tests: `test_pm_flux_linkage_12s14p_within_1p5pct` (xfail), `..._within_5pct` (ratchet).

### M3  Demagnetisation check underestimates the armature field  (medium, non-conservative)
`SPMMachine.armature_gap_flux_density` used by `demag_check`

Only the working space harmonic is used.  The peak armature field at mid
magnet thickness in the reference is higher: motorlab/reference = 0.83
(12s8p), 0.82 (9s6p), 0.76 (6s4p), 0.75 (12s10p).  For tooth-coil windings the
sub- and slot harmonics are as large as the working one.  Summing all
harmonics at the magnet radius (the data is already in `_magnet_harmonics`)
would close the gap.
Test: `test_demag_armature_field_is_not_underestimated`.

### W1  Harmonic leakage factor reads 2 to 8 % low  (low)
`Winding.harmonic_leakage_factor`

The series is cut at nu = 6*max(Qs, 2p) and terms below 1e-3 are dropped.
Exact values by Parseval in real space (which reproduce Ponomarev et al. 2013:
0.46, 0.97, 2.9, 1.2): 12s8p 0.462 vs 0.425, 12s10p 0.968 vs 0.910,
12s14p 2.858 vs 2.760, 9s8p 1.182 vs 1.115, 36s4p 0.0141 vs 0.0129.
`refs/winding_ref.harmonic_leakage_exact` is a closed, truncation-free form.
The inductance calculation itself sums to 40*Qs and is not affected.
Test: `test_harmonic_leakage_factor_exact`.

## Observations (no failing test)

* N1  With the Carter route the higher back-EMF harmonics are too large,
  because slot openings smooth the flux a tooth collects.  Relative to the
  fundamental, reference vs model: 12s8p 7th 0.36 % vs 0.60 %; 9s6p 5th 1.63 %
  vs 1.95 %, 7th 0.44 % vs 1.08 %; 6s4p 5th 1.69 % vs 2.11 %, 7th 0.08 % vs
  0.51 %.  THD and torque ripple come out pessimistic.  The subdomain flux
  linkage reproduces the reference harmonics (same fix as M2).
* N2  `power_in_W` includes the AC copper loss, which the R-L voltage equation
  does not, so terminal power 3/2(v.i) is smaller than `power_in_W` by exactly
  `copper_ac`.  Negligible in size, but the two definitions should agree.
* N3  Steel loss at 1.0 T, 50 Hz is about 10 % above the EN 10106 maximum for
  the built-in grades because the hysteresis exponent is fixed at 2.
* N4  Stale docstrings after the switch to right-handed flux linkage:
  `winding/layout.py` still says the go side of a positive coil is "into the
  page" and `layout_string` says upper case = into the page, while the machine
  model now treats a + conductor as current along +z (out of the page).  The
  maths is consistent; a person winding from the printed layout only needs all
  coils reversed together, which changes nothing, but the text should match.
* N5  docs/VALIDATION.md calls the demagnetisation check "conservative
  screening, fundamental armature field only"; per M3 it is the opposite of
  conservative.

## Closed

* M1  Cogging torque had the wrong sign and 2 to 4 times the amplitude
  (energy-method estimate, commit 0846b59).  Fixed on main by the subdomain
  model (06f7a7f).  Independently confirmed here: sign and shape correlation
  1.000, peak within 0 to 5 % of the finite-volume solution on all five
  geometries (12s8p 0.98, 9s6p 1.01, 6s4p 0.99, 12s10p 1.05, 12s14p outer 1.00).
* Slot leakage of trapezoidal slots used depth/(3 x mean width); main now
  integrates the permeance over the slot depth, which matches an independent
  quadrature to 1e-4.

## Verified (tests pass)

Winding factors for 47 double-layer and 9 single-layer slot/pole combinations
and distributed windings up to the 13th harmonic; MMF harmonic spectrum and
rotation directions; cogging torque and exact slotted flux linkage of the
subdomain model (five geometries); magnetisation harmonics (radial and parallel); slotless
field for inner and outer rotors including p = 1, by three independent routes;
Carter coefficient; PM flux linkage and d-axis position (five geometries);
torque constant against Maxwell stress (0.3 %); air-gap self and mutual
inductance including all space harmonics (2 %); magnetising inductance;
resistance; star/delta and parallel-path scaling; dq voltage equations, power
balance, field-weakening solution, voltage limits, six-step factors;
proximity-loss and magnet-loss formulas; steel and magnet data against
standards; thermal network balance.
