# Drive and control simulation (`motorlab.drive`)

Time-domain simulation of a BLDC/PMSM together with its inverter, DC link,
controller and mechanical load. It takes the machine from the core model
(non-sinusoidal flux linkage, inductances, resistance, cogging, inertia) and
answers the questions a steady-state calculation cannot: current and torque
waveforms under six-step or FOC, start-up, speed and current loop behaviour,
field weakening, inverter losses, DC-link current and voltage, braking.

## Quick start

```python
from motorlab.drive.api import simulate

out = simulate("design.json", {
    "control": "foc", "mode": "speed", "speed_rpm": 1500,
    "load": {"torque": 0.3, "J": 1e-4},
    "pwm": "average",            # "switched" resolves every PWM edge
    "t_end": 0.3,
})
out["summary"]    # speed, torque, ripple, currents, all powers, efficiencies
out["analytic"]   # closed-form dq steady state at the same point, for comparison
```

Command line, JSON on stdout:

```
python -m motorlab.drive design.json speed_rpm=1500 load.torque=0.3 t_end=0.3
python -m motorlab.drive design.json control=six_step duty=0.8 pwm=switched waveforms=true
```

All configuration keys are listed in `motorlab/drive/api.py`. The object API
(`DriveMachine`, `Inverter`, `FOCController`, `SixStepController`,
`DriveSimulation`) gives full control; see the tests for examples.

| module | contents |
| --- | --- |
| `machine.py` | `DriveMachine`: R, L_d, L_q, L_0, flux-linkage Fourier series, cogging, J; star or delta; built with `from_spm(core_machine)` or `from_parameters(...)` |
| `sim.py` | hybrid phase-variable simulation, results and summaries |
| `dqmodel.py` | rotor-frame model, analytic steady state, MTPA / field-weakening operating point |
| `inverter.py` | leg model, device characteristics, switching energies, DC link |
| `control.py` | SVPWM/SPWM, FOC (current, torque, speed, MTPA, field weakening), six-step (Hall, ideal, sensorless) |
| `integrate.py` | Dormand-Prince 5(4) and Radau IIA integrators with event location |
| `api.py` | `simulate(design, config)` JSON entry point |

## Model

### Machine (phase variables)

Winding currents `j`, electrical angle `theta` (d-axis on winding A),
`lambda = L(theta) j + psi(theta)`:

    w = R j + d(lambda)/dt
    L_kl(theta) = [(L_d + L_q) cos(th_k - th_l) + (L_d - L_q) cos(th_k + th_l) + L_0] / 3,  th_k = theta - 2 pi k/3
    psi_a(theta) = Re sum_n Psi_n exp(j n theta),  psi_b(theta) = psi_a(theta - 120 deg), ...
    T = p [ 1/2 j' (dL/dtheta) j + j' (dpsi/dtheta) ] + T_cog(theta/p)

`L_abc = K^-1 diag(L_d, L_q, L_0) K` with the amplitude-invariant Park matrix,
so the dq model is recovered exactly. The back-EMF `omega_e dpsi/dtheta`
carries every harmonic of the core model, including triplen harmonics. The
energy balance `sum(w j) = R|j|^2 + d/dt(1/2 j'Lj) + T omega_m` holds
identically (tested to 2e-7 of the energy throughput).

Magnetic saturation under load is not modelled here: inductances and flux
linkage are those of the core model at the chosen temperatures (the core
model applies its open-circuit saturation factor to the flux linkage).
Iron and magnet losses are not part of the time-domain model; take them
from the core loss model at the simulated operating point.

### Connection and conduction

The inverter fixes the potentials `u` of conducting legs. Admissible currents
form a subspace `j = N z` (star: currents sum to zero, open legs carry none;
delta: no line current at open terminals) and all unknown potentials (star
point, floating terminals) are orthogonal to it:

    N' L N dz/dt = N' ( G u - R j - omega_e (L' j + psi') )     G = I (star), D' (delta)

Each leg is in one of three conduction states: path P (current out of the
leg), path N (current into the leg) or open. A path opens when its current
reaches zero; an open leg starts conducting when its floating potential
leaves the band between the two path voltages. Both are located as events on
the integrator's dense output. This represents freewheeling, the floating
phase in six-step, dead time, discontinuous conduction and diode
rectification exactly, without "off" resistances that would make the
equations stiff.

In a delta the triplen EMF harmonics drive a circulating current. The
phase-variable model has it (tested against `E_3 / |R + j 3 omega L_0|`);
terminal-side models cannot see it.

### Inverter and losses

Devices are piecewise linear (threshold + resistance) for switch and diode;
a MOSFET conducts in both directions through its channel when on. Conduction
loss is whatever the device drops dissipate in the simulated circuit. A
switching energy `E_ref (v_dc/v_ref)(|i|/i_ref)` is charged whenever the
load current is forced from a switch to the opposite diode (E_off) or from a
diode to the opposite switch (E_on + E_rr); soft commutations cost nothing.
With `pwm="average"` the same losses are applied as period averages, and
dead time as the equivalent voltage error `-sign(i) t_d f_sw v_dc`.

The DC link is either a stiff source or source resistance + capacitor, with
an optional one-way (diode-fed) supply and brake chopper.

### Control

Controllers are sampled at the PWM frequency and see only measurements.

* FOC: PI current loops tuned by pole-zero cancellation (`Kp = w_c L`,
  `Ki = w_c R`), decoupling feed-forward, one period of computation delay
  with angle compensation, vector voltage limit with anti-windup, MTPA,
  voltage-feedback field weakening, current limit, speed PI.
* Six-step: 120-degree commutation from Hall sensors (with optional
  placement error and phase advance), from the true angle, or sensorless
  from back-EMF zero crossings with align / ramp / hand-over start-up;
  duty, current or speed control; high-side PWM, complementary or not.

### Integration

The integrator is restarted at every switching instant and conduction
event, so each step sees a smooth right-hand side and the formal order
holds. `dopri5` (explicit, order 5) is the default; `radau5` (implicit,
order 5, L-stable) is for stiff cases such as a small link RC constant.
Window averages in `summary()` are exact differences of integrals carried as
ODE states, not quadratures of sampled waveforms.

## Validation

Every item is a test in `tests/drive/` (61 tests, about 100 s).

| check | reference | agreement |
| --- | --- | --- |
| integrator order | exact solution of the harmonic oscillator | observed order 5.02 (dopri5) and 5.00 (radau5); error estimator order 5 and 4 |
| Radau coefficients | collocation and quadrature conditions, `R(inf) = 0` | 1e-14 |
| stiff problem | Prothero-Robinson, lambda = -1e6 | 1e-7 in 11 steps |
| event location | zero crossing of cos t | 1e-9 s |
| R-L step, star / delta / one leg floating | exponential closed form | 2e-9 A |
| sinusoidal steady state, salient, star and delta | phasor solution of the dq equations | 7e-6 (limited by the 10 us voltage hold) |
| phase-variable vs dq model, EMF harmonics + saliency + cogging, free acceleration | independent dq formulation | 2e-4 on currents, 1e-5 on speed |
| delta circulating current | `E_3 / abs(R + j 3 w L_0)` | 1e-4 |
| energy balance, switched PWM | electrical and mechanical balances | 2e-7 |
| IGBT conduction loss, sinusoidal PWM | standard formula in M, cos(phi) | 1e-5 |
| switching loss | `f_sw E_tot (2 I/pi)` scaling | 2e-3 switched, 2e-5 averaged |
| dead-time voltage error | `-2 t_d f_sw v_dc` on a DC test | 2e-4 |
| freewheel time after turn-off | closed form with diode drops | 1e-7 relative |
| diode rectification onset | line-line EMF = v_dc + 2 V_f | bracketed within -2 % / +5 % |
| DC link | `v_dc = v_s - r i_dc`; capacitor energy = energy returned when braking | 2e-4; 1e-4 |
| FOC current loop | first order `1/w_c` plus 1.5 Ts delay | within one sample |
| FOC speed loop | `i_q = T / (1.5 p psi)`, `i_d = 0` | 2e-3 |
| field weakening | `i_d` on the voltage limit circle | 5e-4 (-23.57 A vs -23.56 A) |
| MTPA on a salient machine | analytic MTPA curve | 5e-3 |
| delta vs equivalent star under FOC | identical terminal behaviour | 1e-6 |
| ideal BLDC (trapezoidal EMF, six-step) | `i = (v_dc - 2E)/(2R)`, `T = 2 E i / w` | 1e-3 |
| six-step speed-torque line, sinusoidal EMF | mean EMF factor 3/pi | 3e-3 |
| sensorless six-step | same machine with Hall sensors | speed within 0.2 %, commutation within 8 degrees |
| core design through `simulate` | dq operating point and core torque constant | 5e-3 |

## Performance

Measured on one core with a 20 kHz controller: `pwm="average"` needs about
10 s of computing per simulated second, `pwm="switched"` about 25 s (six-step)
to 50 s (FOC, six edges per period). Use the averaged inverter in
optimisation loops and the switched one when ripple, dead time or
commutation details matter. `out["solver"]` reports steps, right-hand-side
evaluations and event counts.
