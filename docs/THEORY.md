# Theory

Notation: `Qs` slots, `2p` poles, `L` stack length, `R_s` stator bore radius,
`R_m` magnet surface, `R_r` rotor iron surface, `g` air gap, `h_m` magnet
thickness, `mu_r` magnet recoil permeability, `g' = g + h_m/mu_r`.

## 1. Winding (star of slots)

Coil `i` has its go side in slot `i` and return side in slot `i + y`. Its EMF
phasor for the working harmonic has the electrical angle `p * 2*pi*i/Qs`.
Phasors are sorted into six 60 degree belts centred on the phase axes
(A+, C-, B+, A-, C+, B-); a coil in a negative belt is reversed. Integer
arithmetic avoids rounding at belt edges. A balanced winding exists exactly
when `Qs / gcd(Qs, p)` is a multiple of 3. Single-layer windings use every
second coil (odd span, even slot count).

With the conductor matrix `C[ph, s]` (signed coil sides), all harmonic
quantities come from

    S[ph, nu] = sum_s C[ph, s] exp(-j nu theta_s)        k_w(nu) = |S| / (number of coil sides)

MMF harmonics: with balanced currents the three-phase sums
`S_a + S_b a* + S_c a` and `S_a + S_b a + S_c a*` (`a = exp(j 2pi/3)`) give the
backward and forward rotating components of order `nu`; the rotor sees them at
`|1 -+ nu/p|` times the electrical frequency.

## 2. Magnet field (slotless, exact)

Scalar potential, `H = -grad(phi)`, `B = mu0 mu_r H + mu0 M` in the magnet:

    laplace(phi) = 0                      (air gap)
    laplace(phi) = div(M) / mu_r          (magnet)

    M = sum_n [M_rn cos(k theta) r^ + M_tn sin(k theta) theta^],   k = n p, n odd
    div M = (1/r) sum_n (M_rn + k M_tn) cos(k theta)

Radial magnetisation: `M_rn = 2 (Br/mu0) alpha_p sinc(n pi alpha_p / 2)`.
Parallel: `M_rn, M_tn = (Br/mu0) alpha_p (A1 +- A2)`, `A1,2 = sinc((k +- 1) alpha_p pi / 2p)`.

Particular solution `M_n r / (mu_r (1 - k^2)) cos(k theta)` (and
`M_n/(2 mu_r) r ln r cos(theta)` for `k = 1`). Boundary conditions: `phi = 0`
on both iron surfaces; at `R_m` continuity of `phi` and of `B_r`. The two
interface equations are solved per harmonic. This is the Zhu-Howe (1993)
solution; the code path is the same for inner and outer rotors, and the
tests check it against the published closed form to 1e-9.

## 3. Slotting

Carter: `k_c = tau_s / (tau_s - gamma g')`,
`gamma = (4/pi) [u atan(u) - ln sqrt(1 + u^2)]`, `u = b_o / (2 g')`.
The bore of the equivalent slotless machine is moved out by `(k_c - 1) g'`.

Tooth-tip saturation: each tip overhang must carry
`B_gap (overhang + b_o/2)` per metre but can carry only `B_sat h_tip`
(`B_sat` at H = 30 kA/m). A share (0.6, calibrated on FEM) of the excess sees
the tip as air, which widens the effective slot opening in Carter's formula.

## 4. Flux linkage, EMF, torque

Teeth collect the flux of a whole slot pitch, so coil sides act at slot
centres. With `B_r = Re sum_k B_k exp(j k (theta - alpha))`:

    psi_ph(alpha) = -(N_c/a) L R Re sum_k (j B_k / k) conj(S[ph, k]) exp(-j k alpha)
    e_ph = omega_m dpsi/dalpha
    T(alpha) = sum_ph i_ph dpsi_ph/dalpha + T_cog(alpha)

Fundamental: `psi_m = N_ph k_w 2 R L B_1 / p`, `T = 3/2 p psi_m i_q`.

That Carter-based expression is kept as a cross-check
(`psi_coefficients_carter`). The flux linkage actually used comes from the
exact slotted solution of section 7 (slot constants `A0_j`), solved once at
20 C and scaled with `Br(T)`, the saturation factor and the tip-saturation
flux ratio.
Skew multiplies harmonic `k` by `sinc(k gamma_skew / 2)`.

## 5. Inductance

A current sheet `K_nu cos(nu theta)` on the bore of an annular gap with iron on
both sides gives `B_r(R_s) = mu0 K_nu G_nu`, `G_nu = (1 + x^(2 nu)) / (1 - x^(2 nu))`,
`x = R_inner / R_outer` (-> `R/(nu g)` for thin gaps). Then

    L_ab = (mu0 L / pi) (N_c/a)^2 sum_nu Re(S_a conj S_b) G_nu sinc^2(nu b_o / 2R) / nu

which contains the magnetising inductance and all harmonic (differential)
leakage. Slot leakage for a trapezoidal slot uniformly filled with current:
`lambda = int (A(y)/A)^2 / w(y) dy + h_tip / b_o`. End-turn inductance is a
circular-loop estimate. `L_sync = L_self - M`.

## 6. Saturation of teeth and yokes

One magnetic loop per pole: `s + F_iron(s B_lin) / F_gap = 1`,
`F_iron = H_t l_t + 2/3 (H_sy l_sy + H_ry l_ry)`; `s` scales the magnet flux.
The rotor yoke carries the flux leaving the rotor iron surface (this includes
magnet-to-magnet leakage, taken from the field solution inside the magnet).

## 7. Slotted field and cogging torque (subdomain model)

Exact 2-D solution for infinitely permeable iron, vector potential `A_z`
(`B_r = (1/r) dA/dtheta`, `B_theta = -dA/dr`), in three kinds of region
(`pmsm/subdomain.py`):

* magnet ring: `laplace(A) = -(mu0/r) sum_k (M_tk + k M_rk) sin(k(theta - alpha))`
* air gap: `laplace(A) = 0`, `A = [a u + b v] cos(k theta) + [c u + d v] sin(k theta)`
* each slot, modelled as a radial-sided slot of the opening's width down to the
  slot bottom `R_b`, with `H_r = 0` on its walls and `H_theta = 0` on its bottom:
  `A_j = A0_j + sum_m A_jm w_m(r) cos(F_m x)`, `F_m = m pi / beta`,
  `w_m = cosh(F_m ln(r/R_b)) / cosh(F_m ln(R_s/R_b))`

Magnet and gap unknowns are eliminated per harmonic (interface conditions at
`R_m`, `H_theta = 0` on the rotor iron), which leaves a relation on the bore
between `X = A(R_s)` and `Y = dA/dr(R_s)`: `Y_k = p_k X_k + q_k Gamma_k (sin k alpha | -cos k alpha)`.
On the bore `Y = 0` over the teeth and `A`, `H_theta` are continuous across
each opening. Galerkin projection removes the slot unknowns:

    Y = (2 / (pi beta)) G diag(w'_m) G^T X          (N - P) X = q Gamma

`G` holds the closed-form overlap integrals of slot modes and gap harmonics.
The matrix does not depend on rotor position: one LU factorisation, then one
back-substitution per position. Torque is the Maxwell stress in the gap,

    T = sgn (pi L r / mu0) sum_k k (A_ck A_sk' - A_sk A_ck')

which is independent of the radius `r` in an exact solution (tested). The
slot constants `A0_j` give the slotted flux linkage.

Limits: iron saturation is not included, and the widening of the slot behind
the tooth tips is ignored. The older co-energy estimate is kept as
`cogging_torque(..., method="energy")`.

## 8. Losses

* Copper: `3 I_rms^2 R(T)`; six-step blocks carry `pi^2/9` times the sine loss
  for the same fundamental.
* Proximity (round strands in the slot leakage field): `pi d^4 w^2 B^2 / (128 rho)`
  per metre, with `B^2` averaged over the slot depth (`B_top^2 / 3`).
* Iron: `k_h f B^alpha + k_e f^2 B^2` per kg in teeth and yoke, `k_e` from
  lamination thickness and resistivity, `k_h` from the datasheet loss at
  1.5 T / 50 Hz; a build factor (default 1.6) covers punching and rotational loss.
* Rotor eddy losses (magnets and back iron) are driven by every field wave that
  moves relative to the rotor. Two sources are summed (`LossModel._rotor_sources`):
  - armature space harmonics `nu != p` (and the backward ones), with bore
    amplitude from the winding MMF spectrum and rotor-frame frequency
    `omega_m |nu -+ p|`; they decay towards the rotor as the slotless
    harmonic solution prescribes;
  - slot-passing ripple of the magnet field itself (present at no load): the
    exact slotted field of the subdomain model is sampled on rotor-fixed points
    of the magnet surface over one slot pitch and Fourier-analysed in time
    (frequencies `h Qs omega_m`).
* Magnets: each wave of wavelength `lambda` induces eddy currents in a magnet
  piece of width `w` (the smaller of the piece width and `lambda/2` in the
  circumferential direction). A long slab in a uniform alternating field has
  `E = omega B x`, hence `p = w^2 omega^2 B^2 / (24 rho)` per volume. Two
  corrections: the finite axial length `l` of a piece (currents must close
  at the ends) by the factor `l^2 / (l^2 + w^2)`, and skin effect by
  `F(xi) = (3/xi)(sinh xi - sin xi)/(cosh xi - cos xi)`, `xi = w/delta`, the
  exact slab solution for an imposed mean flux density. Segmenting the magnets
  (`rotor.magnet_segments_circumferential / _axial`) enters through `w` and `l`.
* Solid rotor back iron: a travelling wave `B_n exp(j(omega t - beta x))` on a
  conducting half-space has `A = A0 exp(-gamma y)`, `gamma = sqrt(beta^2 + j omega mu sigma)`,
  and Poynting flux `P'' = omega B_n^2 Im(gamma) / (2 mu beta^2)` (limits:
  `sigma omega^2 B_n^2 / (4 beta^3)` resistance-limited, `omega B_n^2 / (2 mu beta^2 delta)`
  skin-limited). `mu` is the incremental permeability of the steel at its DC
  working point (slope of the B-H curve at 2/3 of the rotor-yoke flux density),
  since the ripple rides on the magnet flux. For armature waves the reaction of
  the eddy currents on the wave is included:
  `B_n = B_n,ideal / |1 + mu0 gamma / (mu beta) coth(nu ln(R_s/R_r))|`.
* Laminated rotor back iron (`rotor.back_iron = "laminated"`): the classical
  lamination eddy term `k_e f^2 B^2` of the rotor steel applied to the ripple
  flux in the layer `1/beta` the wave penetrates.
* Rotor losses heat the rotor (thermal node `R_rotor`) and raise the magnet
  temperature used for `Br` and the demagnetisation knee.
* Mechanical: bearing friction torque and cylinder windage.

## 9. Thermal

Nodes: winding, stator iron, ambient. Winding to iron: conduction inside the
coil (`q b^2 / 3k` mean rise of a slab with uniform heating), slot liner,
contact film. End windings convect to ambient directly; the iron convects from
the cooling surface. Copper resistance is iterated with temperature.

## 10. Operating points

    v_d = R i_d - w_e L i_q
    v_q = R i_q + w_e (L i_d + psi_m)

Voltage limit `0.95 V_dc / sqrt(3)` (space-vector PWM) or `0.95 * 2 V_dc / pi`
(six-step fundamental). For a torque demand `i_q` follows from `k_t` plus drag
losses; if the voltage limit is exceeded the smallest negative `i_d` on the
voltage circle is used (field weakening).

## 11. Demagnetisation

Minimum open-circuit flux density inside the magnet (central 85 % of the arc,
mid thickness) minus the peak armature field at the same radius, summed over
all space harmonics and maximised over position and current phase, compared with
the knee `Br(T) - 0.9 mu0 mu_r Hcj(T)`.
