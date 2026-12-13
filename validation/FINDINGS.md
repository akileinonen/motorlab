# Validation findings

Status of motorlab main at 672b481 against the independent references in this
folder.  Reference = direct finite-volume field solution of the same slotted
geometry with ideal iron (`refs/polar_fv.py`) unless stated otherwise.
All 217 checks pass.  No findings are open.

## Observations (no failing test)

* N1  `power_in_W` includes the AC copper loss on top of terminal power
  3/2(v.i), because the dq voltage equation uses the DC resistance.  The owner
  keeps this deliberately and documents it.
* N2  Steel loss at 1.0 T, 50 Hz is about 10 % above the EN 10106 maximum for
  the built-in grades because the hysteresis exponent is fixed at 2.

## Closed

* M1  Cogging torque had the wrong sign and 2 to 4 times the amplitude
  (energy-method estimate, commit 0846b59).  Fixed on main by the subdomain
  model (06f7a7f).  Independently confirmed here: sign and shape correlation
  1.000, peak within 0 to 5 % of the finite-volume solution on all five
  geometries (12s8p 0.98, 9s6p 1.01, 6s4p 0.99, 12s10p 1.05, 12s14p outer 1.00).
* Slot leakage of trapezoidal slots used depth/(3 x mean width); main now
  integrates the permeance over the slot depth, which matches an independent
  quadrature to 1e-4.
* M2  PM flux linkage (Kv, Kt) was 3.3 to 3.9 % low for 12s14p because the
  Carter correction over-reduces the flux when slot pitch and pole pitch are
  similar (36s4p was within 0.4 %, other tooth-coil cases within 0.8 %).
  Fixed in 672b481: psi_m now comes from the exact slotted flux linkage.
  Confirmed: fundamental within 0.5 % on all five geometries, and the 5th, 7th
  and 11th EMF harmonics within 0.05 % of the fundamental (the Carter route
  had them up to 0.6 % too large).
* M3  The demagnetisation check used only the working harmonic of the armature
  field and read 17 to 25 % low (non-conservative).  Fixed in 672b481 with all
  space harmonics at mid magnet thickness.  Confirmed within 1.5 % of the
  reference peak on 12s8p, 9s6p and 6s4p.
* W1  The harmonic leakage factor read 2 to 8 % low (truncated series).  Fixed
  in 672b481 with a Parseval-exact form.  Confirmed within 1 % of the
  independent real-space value and of Ponomarev et al. 2013.
* Stale sign-convention docstrings in winding/layout.py: fixed in 7cfd98d.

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
