# Materials and wire library (`motorlab.materials`)

```python
from motorlab import materials as mat

steel = mat.get_steel("M270-35A")        # or "NO20", "Somaloy 700HR 3P", alias "M19-29G", "0.2mm"
steel.bh.H(1.5), steel.bh.B_of_H(2500)   # B-H curve, both directions
nu, dnu_dB2 = steel.nu_of_B2(B**2)       # for a Newton FEM solver
steel.loss_density(400, 1.2)             # W/kg, interpolated datasheet measurements
steel.loss_components(400, 1.2)          # hysteresis / classical / excess from the Bertotti fit

mag = mat.get_magnet("N42SH")
mag.Br(120), mag.Hcj(120), mag.B_of_H(-800e3, 120), mag.B_knee(150), mag.Br_after(-1.2e6, 150)

w = mat.wire("AWG 20")                   # NEMA heavy build; mat.wire(0.5) = 0.5 mm IEC grade 2
w.d_max, w.resistance_per_m(100), w.mass_per_m()
mat.strands_for_area(1.0, "iec", f=800)  # strands-in-hand options for 1 mm2 of copper
mat.catalog()                            # everything as JSON-serialisable data with sources
```

SI units throughout, temperatures in C. Objects expose the same attributes as
`motorlab.core.materials.Steel` / `Magnet`, so they can be used by the machine models and the FEM.

## What is in it

| Group | Contents | Source (see `sources.py`) | Status |
|---|---|---|---|
| Laminations 0.35/0.50 mm | M235-35A, M250-35A, M270-35A, M330-35A, M400-50A, M800-50A: B-H to 1.8 T, loss tables 50 Hz to 2.5 kHz | Cogent/SURA catalogue 2002 and SURA M250-35A sheet | fetched |
| Thin laminations | NO12, NO18, NO20 (0.127, 0.178, 0.20 mm): DC B-H, losses at 50/400/2500 Hz | Cogent thin NO catalogue | fetched |
| SMC | Somaloy 700 3P, 700HR 3P, 1000 3P, 700HR 5P, 130i 5P: B-H, losses 50 Hz to 2 kHz, Hoganas loss coefficients | Hoganas material data | fetched |
| NdFeB | 38 sintered grades N35 to N35AH: Br typ, Hcb/Hcj min, alpha, beta, T_max | Arnold catalogue | fetched |
| SmCo, ferrite | 6 SmCo grades, Ceramic 5/7/8 | MMPA 0100-00 | fetched; beta(Hcj), squareness, mu_r typical |
| Wire, AWG 8 to 44 | NEMA MW 1000 single/heavy (triple AWG 14 to 24) overall diameters | MWS, Elektrisola | fetched |
| Wire, IEC 0.05 to 0.50 mm | grade 1/2/3 overall diameters | Elektrisola (IEC 60317) | fetched |
| Wire, IEC 0.56 to 2.00 mm | grade 1/2/3 overall diameters | IEC 60317-0-1 | **recalled, unverified** |
| Copper, aluminium | resistivity, temperature coefficient, density | IEC 60028, IEC 60889 | recalled (standard constants) |
| Insulation | thermal classes, enamel types, slot liners | IEC 60085, datasheets | recalled, typical |
| Thermal | conductivity, heat capacity, density; air vs T | handbooks, datasheets | mostly recalled, typical |

"fetched" = transcribed from the cited document on 2026-12-13. "recalled" = entered from memory
of the cited standard or handbook and not re-read; check before relying on it for tight margins.

## Models

- **B-H curve** (`bh.py`): PCHIP H(B) through the datasheet points (C1, strictly monotone), then
  the 1/H law of approach to saturation `J = Js - c/(H - H0)`, matched in value and slope at the
  last point. dB/dH > mu0 everywhere and tends to mu0, so Newton iterations are well posed at any
  flux density. Energy and coenergy are analytic integrals of the same curve.
- **Iron loss** (`losses.py`): the measured table is the default (log-log interpolation). A
  Bertotti model `k_h f B^(alpha + beta B) + k_c f^2 B^2 + k_e f^1.5 B^1.5` is fitted per grade with
  the classical term fixed by thickness and resistivity; it reproduces the tables to about 8 % rms
  (15 % worst case at the main design points) and gives time-domain losses for any waveform.
- **Magnets** (`magnets.py`): straight recoil line plus an exponential knee with J(Hcj) = 0 exactly;
  knee field for a chosen irreversible loss, remanence after a demagnetising excursion, all vs T.
- **Wire** (`wire.py`): ASTM B258 AWG formula, IACS copper, exact Bessel skin-effect ratio,
  stock-size and strands-in-hand selection, slot fill.
- **Thermal** (`thermal.py`): Hashin-Shtrikman winding conductivity, Sutherland air properties.

## Known gaps

- No sourced B-H data for mild steel (rotor back iron of outrunners) or cobalt-iron yet.
- AK Steel M-19 is mapped to the equivalent EN grade M270-35A (alias `M19-29G`), not its own table.
- Loss tables are Epstein-frame values; cutting and stacking stresses in a built motor typically
  add 20 to 60 %, which the machine model should apply as a build factor.
- Datasheet values are typical, not guaranteed; `guaranteed_p15_50` holds the EN 10106 maximum.
