"""Soft magnetic materials: electrical steel laminations and SMC.

Every grade is built from cited datasheet tables (``_steel_data.py``):
a B-H curve (:class:`~motorlab.materials.bh.BHCurve`), a measured loss table
(:class:`~motorlab.materials.losses.LossTable`) and Bertotti coefficients
fitted to that table.  Data are *typical* values; supplier and batch scatter
is several percent, and punching/laser-cutting stresses raise losses near cut
edges (not included).
"""
from __future__ import annotations

import math
from functools import cached_property

import numpy as np
from scipy.optimize import minimize_scalar

from . import _steel_data as D
from .bh import BHCurve, MU0
from .losses import (LossModel, LossTable, SMCLoss, classical_eddy_coefficient,
                     fit_loss_model, _out)

CP_STEEL = 460.0          # [J/kg/K], thermal_typ
K_LAM_IN_PLANE = 28.0     # [W/m/K]   cogent_thin_no
K_LAM_NORMAL = 0.37       # [W/m/K]   cogent_thin_no (through the stack)


def js_from_resistivity(resistivity: float) -> float:
    """Estimate saturation polarisation [T] of Fe-Si(-Al) steel from resistivity.

    Bozorth: rho ~ 13.25 + 11.3 * Si%  [micro-ohm cm]  and  Js ~ 2.158 - 0.048 * Si%.
    Only used to anchor the B-H extrapolation above the datasheet range.
    """
    si = max((resistivity * 1e8 - 13.25) / 11.3, 0.0)
    return 2.158 - 0.048 * si


class SoftMagnetic:
    """A soft magnetic material with B-H curve and loss data.

    Attribute names match ``motorlab.core.materials.Steel`` (name, thickness,
    resistivity, density, k_h, alpha, k_e, stacking, thermal_k, loss_density,
    H_of_B, nu_of_B2) so either object can be passed to the machine models.
    """

    def __init__(self, name, kind, thickness, resistivity, density, bh: BHCurve,
                 loss_table: LossTable | None = None, stacking=1.0, thermal_k=K_LAM_IN_PLANE,
                 thermal_k_normal=K_LAM_NORMAL, cp=CP_STEEL, yield_strength=None,
                 guaranteed_p15_50=None, smc_loss: SMCLoss | None = None,
                 sources=(), notes="", quality="typical"):
        self.name, self.kind = name, kind            # kind: lamination | smc
        self.thickness = thickness                   # [m] (0 for SMC)
        self.resistivity = resistivity               # [ohm m]
        self.density = density                       # [kg/m^3]
        self.bh = bh
        self.loss_table = loss_table
        self.stacking = stacking
        self.thermal_k, self.thermal_k_normal, self.cp = thermal_k, thermal_k_normal, cp
        self.yield_strength = yield_strength         # [Pa]
        self.guaranteed_p15_50 = guaranteed_p15_50   # EN 10106 max W/kg at 1.5 T, 50 Hz
        self.smc_loss = smc_loss
        self.sources, self.notes, self.quality = tuple(sources), notes, quality

    def __repr__(self):
        return f"SoftMagnetic({self.name!r}, {self.kind}, {self.thickness * 1e3:.3g} mm)"

    # -- B-H ---------------------------------------------------------------
    @property
    def Js(self):
        return self.bh.Js

    def H_of_B(self, B):
        """|H| [A/m] for flux density magnitude |B| [T]."""
        return _out(self.bh.H(np.abs(np.asarray(B, dtype=float))))

    def _bh_arrays(self):
        """(B, H) table arrays (same helper as ``core.materials.Steel``)."""
        return self.bh.B_table, self.bh.H_table

    def nu_of_B2(self, B2):
        """(nu, d nu/d B^2) for Newton-Raphson; see :meth:`BHCurve.nu_of_B2`."""
        return self.bh.nu_of_B2(B2)

    # -- losses ------------------------------------------------------------
    @property
    def k_classical(self) -> float:
        """Classical eddy coefficient pi^2 d^2/(6 rho rho_m) [W/kg/(Hz T)^2] (0 for SMC)."""
        return classical_eddy_coefficient(self.thickness, self.resistivity, self.density)

    @cached_property
    def loss_fit(self) -> LossModel:
        """Bertotti model fitted to the loss table, classical term fixed by geometry.

        Hysteresis exponent alpha + beta*B (laminations).
        Fitted for f <= 1 kHz, where skin effect in the sheet is small; at
        higher f the measured table (``model='table'``) is more accurate.
        SMC: k_c is free (particle eddy loss) and the excess term is omitted.
        """
        f, B, p = self.loss_table.points()
        m = f <= 1000.0
        if self.kind == "smc":
            return fit_loss_model(f[m], B[m], p[m], k_c=None, excess=False)
        multi = np.unique(f[m]).size > 1
        return fit_loss_model(f[m], B[m], p[m], k_c=self.k_classical, excess=multi,
                              variable_exponent=True)

    @cached_property
    def loss_fit_2term(self) -> LossModel:
        """Two-term model k_h f B^alpha + k_e f^2 B^2 with both terms free (f <= 1 kHz)."""
        f, B, p = self.loss_table.points()
        m = f <= 1000.0
        if np.unique(f[m]).size < 2:
            return fit_loss_model(f[m], B[m], p[m], k_c=self.k_classical, excess=False)
        return fit_loss_model(f[m], B[m], p[m], k_c=None, excess=False)

    # coefficients in the convention of motorlab.core.materials.Steel
    @property
    def k_h(self):
        return self.loss_fit_2term.k_h

    @property
    def alpha(self):
        return self.loss_fit_2term.alpha

    @property
    def k_e(self):
        return self.loss_fit_2term.k_c

    def loss_density(self, f, B, model: str = "table"):
        """Specific iron loss [W/kg], sinusoidal peak B [T] at f [Hz].

        model: ``'table'`` (interpolated datasheet measurements, default),
        ``'bertotti'`` (3-term fit, smooth, use for harmonics/waveforms) or
        ``'2term'``.  Grades with a single measured frequency (M800-50A) use
        the table at that frequency scaled by the fitted frequency dependence.
        """
        if model == "table":
            ft = self.loss_table.freqs
            if ft.size == 1:
                # one measured frequency: scale it with the fitted model's f-dependence
                lf = self.loss_fit
                den = np.asarray(lf.loss(ft[0], B))
                ratio = np.where(den > 0, np.asarray(lf.loss(f, B)) / np.where(den > 0, den, 1.0), 0.0)
                return _out(self.loss_table(ft[0], B) * ratio)
            return self.loss_table(f, B)
        if model == "bertotti":
            return self.loss_fit.loss(f, B)
        if model == "2term":
            return self.loss_fit_2term.loss(f, B)
        raise ValueError("model must be 'table', 'bertotti' or '2term'")

    def loss_components(self, f, B) -> dict:
        """Hysteresis / classical / excess split [W/kg] from the Bertotti fit."""
        return self.loss_fit.components(f, B)

    def to_dict(self) -> dict:
        lf = self.loss_fit
        return {
            "name": self.name, "kind": self.kind, "thickness_mm": self.thickness * 1e3,
            "resistivity_ohm_m": self.resistivity, "density_kg_m3": self.density,
            "stacking": self.stacking, "Js_T": self.Js,
            "B_at_H": {str(h): float(self.bh.B_of_H(h)) for h in (100, 1000, 2500, 5000, 10000)},
            "mu_r_max": float(self.bh.mu_r(np.linspace(0.05, 1.6, 200)).max()),
            "loss_W_kg": {f"{B}T_{f}Hz": float(self.loss_density(f, B))
                          for f, B in ((50, 1.0), (50, 1.5), (400, 1.0), (1000, 1.0))},
            "bertotti": {"k_h": lf.k_h, "alpha": lf.alpha, "beta": lf.beta, "k_c": lf.k_c, "k_e": lf.k_e,
                         "rms_rel_error": lf.rms_rel_error},
            "loss_table_frequencies_Hz": [float(x) for x in self.loss_table.freqs],
            "guaranteed_p15_50_W_kg": self.guaranteed_p15_50,
            "thermal_k_W_mK": self.thermal_k, "thermal_k_normal_W_mK": self.thermal_k_normal,
            "cp_J_kgK": self.cp, "quality": self.quality, "sources": list(self.sources),
            "notes": self.notes,
        }


# ---------------------------------------------------------------------------
# builders
# ---------------------------------------------------------------------------
def _sura(name) -> SoftMagnetic:
    t_mm, rho_ucm, dens, pmax, ys, src = D.SURA_PROPS[name]
    rows = D.SURA[name]
    J = np.array(D.J_SURA)
    H = np.array([r[1] for r in rows], float)
    B = J + MU0 * H
    rho = rho_ucm * 1e-8
    bh = BHCurve(np.r_[0.0, B], np.r_[0.0, H], js_from_resistivity(rho), name)
    table = {}
    for k, f in enumerate(D.F_SURA):
        col = [r[0] if k == 0 else r[k + 1] for r in rows]
        pts = [(b, p) for b, p in zip(B, col) if p is not None]
        if len(pts) >= 2:
            table[f] = tuple(np.array(a) for a in zip(*pts))
    return SoftMagnetic(
        name, "lamination", t_mm * 1e-3, rho, dens, bh, LossTable(table),
        stacking=0.95 if t_mm < 0.5 else 0.97, yield_strength=ys * 1e6, guaranteed_p15_50=pmax,
        sources=src + ("bozorth",),
        notes="B-H is the 50 Hz peak-H magnetising curve. Loss tables: unaged Epstein samples, "
              "mean of rolling and transverse directions. Stacking factor is a typical value.")


def _no(name) -> SoftMagnetic:
    J, H = np.array(D.J_NO), np.array(D.H_NO_DC, float)
    B = J + MU0 * H
    rho = D.NO_RESISTIVITY_UOHM_CM * 1e-8
    bh = BHCurve(np.r_[0.0, B], np.r_[0.0, H], js_from_resistivity(rho), name)
    table = {f: (B[:len(p)], np.array(p)) for f, p in D.NO[name].items()}
    t = D.NO_THICKNESS_MM[name] * 1e-3
    return SoftMagnetic(
        name, "lamination", t, rho, D.NO_DENSITY, bh, LossTable(table),
        stacking={"NO12": 0.90, "NO18": 0.92, "NO20": 0.93}[name], yield_strength=400e6,
        sources=("cogent_thin_no", "bozorth"),
        notes="DC magnetisation curve (shared by NO12/18/20 in the catalogue). Loss tables at "
              "50, 400, 2500 Hz. Stacking factor is a typical value.")


def _clean_tail(H, B, ratio=3.0):
    """Keep points while the chord dB/dH stays above ratio*mu0; return (kept, dropped)."""
    keep = [0]
    for i in range(1, len(H)):
        if (B[i] - B[keep[-1]]) / (H[i] - H[keep[-1]]) > ratio * MU0:
            keep.append(i)
        else:
            break
    n = keep[-1] + 1
    return (H[:n], B[:n]), (H[n:], B[n:])


def _smc(name) -> SoftMagnetic:
    d = D.SMC[name]
    H = np.array([0.0] + [h for h, _ in d["bh"]])
    B = np.array([0.0] + [b for _, b in d["bh"]])
    (Hk, Bk), (Ht, Bt) = _clean_tail(H, B)
    Jn = Bk[-1] - MU0 * Hk[-1]

    # Js: least-squares match of the 1/H approach law to the datasheet's high-field points
    def err(js):
        c = BHCurve(Bk, Hk, js, name)
        return float(np.sum((c.B_of_H(Ht) - Bt) ** 2))
    js = minimize_scalar(err, bounds=(Jn + 0.01, Jn + 0.6), method="bounded").x
    bh = BHCurve(Bk, Hk, float(js), name)
    Bl = np.array(sorted(d["loss"]))
    table = {f: (Bl, np.array([d["loss"][b][k] for b in Bl])) for k, f in enumerate(d["f"])}
    return SoftMagnetic(
        name, "smc", 0.0, d["resistivity_uohm_m"] * 1e-6, d["density"], bh, LossTable(table),
        stacking=1.0, thermal_k=d["thermal_k"], thermal_k_normal=d["thermal_k"], cp=450.0,
        yield_strength=None,
        smc_loss=SMCLoss(d["Kh"], d["Kep"], d["density"] / 1000.0, d["resistivity_uohm_m"]),
        sources=(d["source"],),
        notes=f"Isotropic powder composite; transverse rupture strength {d['trs_mpa']} MPa. "
              "Loss table measured on toroids (5 x 5 mm section); bulk eddy loss grows with "
              "part size, see smc_loss.loss(f, B, d_mm). B-H above ~50 kA/m follows a 1/H "
              "approach law with Js fitted to the datasheet's high-field points.")


_BUILDERS = {**{n: _sura for n in D.SURA}, **{n: _no for n in D.NO}, **{n: _smc for n in D.SMC}}
# Common names that map onto a tabulated grade (close equivalents, not identical products).
ALIASES = {
    "M19-29G": ("M270-35A", "ASTM A677 36F155 (M-19, 29 gauge, 0.36 mm) is the usual "
                "cross-reference of EN M270-35A; the SURA M270-35A data are used as a proxy."),
    "M-19": ("M270-35A", "see M19-29G"),
    "M15-29G": ("M250-35A", "ASTM 36F145 (M-15, 29 gauge) ~ EN M250-35A; proxy data."),
    "0.2mm": ("NO20", "generic 0.20 mm lamination -> Cogent NO20"),
    "0.35mm": ("M270-35A", "generic 0.35 mm lamination -> SURA M270-35A"),
    "0.5mm": ("M400-50A", "generic 0.50 mm lamination -> SURA M400-50A"),
    "SMC": ("Somaloy 700HR 3P", "generic SMC -> Somaloy 700HR 3P"),
}
_CACHE: dict[str, SoftMagnetic] = {}


def steel_names() -> list[str]:
    return list(_BUILDERS) + sorted(_CACHE.keys() - _BUILDERS.keys())


def register_steel(m: SoftMagnetic) -> None:
    _CACHE[m.name] = m


def get_steel(spec) -> SoftMagnetic:
    """Look up a soft magnetic material by name or alias (objects pass through)."""
    if isinstance(spec, SoftMagnetic):
        return spec
    name = ALIASES.get(spec, (spec,))[0]
    if name not in _CACHE:
        if name not in _BUILDERS:
            raise KeyError(f"unknown soft magnetic material '{spec}'. "
                           f"Known: {steel_names()}; aliases: {sorted(ALIASES)}")
        _CACHE[name] = _BUILDERS[name](name)
    return _CACHE[name]


def steel_from_tables(name, B, H, Js, thickness, resistivity, density, loss_table: dict,
                      **kw) -> SoftMagnetic:
    """Build a material from your own measurements or a supplier datasheet.

    ``B, H`` start at (0, 0); ``loss_table`` = {f_Hz: (B_array, W_per_kg_array)}.
    """
    return SoftMagnetic(name, kw.pop("kind", "lamination"), thickness, resistivity, density,
                        BHCurve(B, H, Js, name), LossTable(loss_table), **kw)
