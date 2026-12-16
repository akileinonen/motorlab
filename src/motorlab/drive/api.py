"""One-call, JSON-in / JSON-out entry point for agents: ``simulate(design, config)``.

``design`` is a canonical motorlab design (dict or path, see
:mod:`motorlab.design`), a core machine object, or a :class:`DriveMachine`.
``config`` keys (all optional, SI units unless the name says otherwise)::

    control      "foc" | "six_step"          (default: from design["drive"]["control"])
    mode         foc: "speed" | "torque" | "current";  six_step: "duty" | "current" | "speed"
    speed_rpm    speed reference (mode "speed") or the fixed speed (fixed_speed=true)
    torque_Nm    torque reference (foc, mode "torque")
    i_d, i_q     current references (foc, mode "current")
    current_A    block-current reference (six_step, mode "current")
    duty         duty command -1..1 (six_step, mode "duty")
    v_dc, i_max  default from design["drive"]
    f_pwm        PWM / control frequency [Hz] (20000)
    pwm          "average" (fast, no ripple) | "switched" (every switching edge)
    modulation   "svpwm" | "spwm"
    field_weakening, fw_margin, mtpa, bandwidth_hz, speed_bandwidth_hz, accel_limit
    commutation  "hall" | "ideal" | "sensorless";  advance_deg, complementary, hall_error_deg
    fixed_speed  true: hold the speed (dynamometer test)
    initial_speed_rpm
    load         {"torque": Nm, "viscous": Nm s/rad, "fan": Nm s^2/rad^2, "J": kg m^2}
    inverter     {"device": "ideal" | "mosfet" | "igbt", ...device parameters..., "dead_time": s}
    bus          {"r_source": ohm, "capacitance": F, "regen": bool, "v_brake": V, "r_brake": ohm}
    T_winding, T_magnet   temperatures for resistance and magnet strength [C]
    t_end        simulated time [s];  t_avg: length of the averaging window at the end [s]
    method       "dopri5" | "radau5";  rtol
    waveforms    true to include decimated waveforms;  max_points

Returns ``{"machine": {...}, "summary": {...}, "analytic": {...}, "solver": {...},
"waveforms": {...}}`` where ``analytic`` is the closed-form dq steady state at
the simulated speed and torque, for comparison.
"""
from __future__ import annotations

from math import pi, sqrt

from .control import FOCController, SixStepController
from .dqmodel import DQModel
from .inverter import Inverter, Device, DCBus
from .machine import DriveMachine
from .sim import DriveSimulation, Load


def machine_from(design, T_winding: float = 20.0, T_magnet: float = 20.0, **kw):
    """(DriveMachine, drive-config dict) from a design dict/path, core machine or DriveMachine."""
    if isinstance(design, DriveMachine):
        return design, {}
    if hasattr(design, "psi_coefficients"):
        return DriveMachine.from_spm(design, T_winding, T_magnet, **kw), {}
    from ..design import load_design, _as_dict
    d = _as_dict(design)
    machine, drive, _thermal = load_design(d)
    return DriveMachine.from_spm(machine, T_winding, T_magnet, **kw), dict(d.get("drive", {}))


def _device(cfg: dict) -> Device:
    c = dict(cfg)
    kind = c.pop("device", "ideal")
    c.pop("dead_time", None)
    if kind == "ideal":
        return Device.ideal()
    if kind == "mosfet":
        return Device.mosfet(**c)
    if kind == "igbt":
        return Device.igbt(**c)
    raise ValueError("inverter.device must be 'ideal', 'mosfet' or 'igbt'")


def build(design, config: dict | None = None):
    """Construct (simulation, machine, config-with-defaults) without running it."""
    cfg = dict(config or {})
    m, ddrive = machine_from(design, cfg.get("T_winding", 20.0), cfg.get("T_magnet", 20.0))
    v_dc = cfg.get("v_dc", ddrive.get("v_dc", 24.0))
    i_max = cfg.get("i_max", ddrive.get("i_max", 10.0))
    control = cfg.get("control", {"sine": "foc", "six_step": "six_step"}.get(ddrive.get("control"), "foc"))
    f_pwm = cfg.get("f_pwm", 20e3)
    pwm = cfg.get("pwm", "average")
    load_cfg = dict(cfg.get("load", {}))
    load = Load(**load_cfg)
    J = m.J + load.J
    w_ref = cfg.get("speed_rpm", 0.0) * pi / 30
    common = {k: cfg[k] for k in ("bandwidth_hz", "speed_bandwidth_hz") if k in cfg}
    if control == "foc":
        mode = cfg.get("mode", "speed")
        extra = {k: cfg[k] for k in ("modulation", "field_weakening", "fw_margin", "mtpa",
                                     "accel_limit", "max_modulation") if k in cfg}
        ctrl = FOCController(m, f_pwm, mode=mode, speed_ref=w_ref, torque_ref=cfg.get("torque_Nm", 0.0),
                             id_ref=cfg.get("i_d", 0.0), iq_ref=cfg.get("i_q", 0.0), i_max=i_max,
                             pwm=pwm, J=J, **common, **extra)
    elif control == "six_step":
        mode = cfg.get("mode", "duty")
        extra = {k: cfg[k] for k in ("commutation", "advance_deg", "complementary", "hall_error_deg",
                                     "ramp_accel", "handover_speed", "align_time") if k in cfg}
        ctrl = SixStepController(m, f_pwm, mode=mode, duty=cfg.get("duty", 1.0),
                                 current_ref=cfg.get("current_A", 0.0), speed_ref=w_ref, i_max=i_max,
                                 pwm=pwm, J=J, **common, **extra)
    else:
        raise ValueError("control must be 'foc' or 'six_step'")
    icfg = dict(cfg.get("inverter", {}))
    bus = DCBus(v_source=v_dc, **cfg.get("bus", {}))
    inv = Inverter(device=_device(icfg), bus=bus, dead_time=icfg.get("dead_time", 0.0))
    fixed = bool(cfg.get("fixed_speed", False))
    w0 = cfg.get("initial_speed_rpm", cfg.get("speed_rpm", 0.0) if fixed else 0.0) * pi / 30
    sim = DriveSimulation(m, ctrl, inv, load, omega0=w0, fixed_speed=fixed,
                          method=cfg.get("method", "dopri5"), rtol=cfg.get("rtol", 1e-6))
    cfg.update(control=control, mode=mode, v_dc=v_dc, i_max=i_max, f_pwm=f_pwm, pwm=pwm)
    return sim, m, cfg


def simulate(design, config: dict | None = None) -> dict:
    """Run a drive simulation and return a JSON-serialisable result (see module docstring)."""
    sim, m, cfg = build(design, config)
    t_end = cfg.get("t_end", 0.2)
    res = sim.run(t_end)
    t_avg = min(cfg.get("t_avg", 0.2 * t_end), t_end)
    summary = res.summary(t_end - t_avg)
    out = {"machine": m.to_dict(), "config": {k: v for k, v in cfg.items() if not callable(v)},
           "summary": summary, "solver": dict(res.stats)}
    # closed-form steady state at the simulated operating point, for comparison
    dq = DQModel(m)
    w = summary["speed_rpm"] * pi / 30
    T = summary["torque_mean_Nm"]
    if cfg["control"] == "foc":
        k = (1 / sqrt(3) if cfg.get("modulation", "svpwm") == "svpwm" else 0.5)
        v_max = k * summary["v_dc_mean_V"] * (cfg.get("fw_margin", 0.95) if cfg.get("field_weakening", True) else 1.0)
        op = dq.operating_point(w, T, v_max, cfg["i_max"])
        out["analytic"] = {"model": "dq steady state (MTPA / voltage limit)", **op}
    else:
        ke = m.ke_line * 3 / pi
        out["analytic"] = {"model": "ideal block commutation, sinusoidal EMF mean over 60 deg",
                           "i_block": T / ke if ke else None,
                           "no_load_speed_rpm_at_full_duty": summary["v_dc_mean_V"] / ke * 30 / pi if ke else None}
    if cfg.get("waveforms", False):
        out["waveforms"] = res.to_dict(cfg.get("max_points", 2000), t_end - t_avg)
    return out
