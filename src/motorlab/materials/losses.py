"""Iron-loss models and fitting to datasheet loss tables.

Loss separation (Bertotti 1988), specific loss for sinusoidal flux density of
peak B [T] at frequency f [Hz]:

    p = k_h f B^(alpha + beta B)  +  k_c f^2 B^2  +  k_e f^1.5 B^1.5        [W/kg]
        hysteresis                    classical eddy    excess

The hysteresis exponent is allowed to vary linearly with B (beta = 0 gives
the plain Steinmetz term).  A constant exponent cannot follow measured
hysteresis loss from 0.1 T to saturation; cf. D. M. Ionel et al., "On the
variation with flux and frequency of the core loss coefficients in electrical
machines", IEEE Trans. Ind. Appl. 42(3), 658-667, 2006.

Classical eddy coefficient of a lamination of thickness d, resistivity rho,
mass density rho_m (uniform flux, no skin effect; from the 1-D diffusion
solution, mean eddy power  d^2 (dB/dt)^2 / (12 rho)  per volume):

    k_c = pi^2 d^2 / (6 rho rho_m).

For an arbitrary periodic waveform the eddy and excess terms are written in
the time domain so that they reduce to the above for a sinusoid:

    p_c = k_c / (2 pi^2) * <(dB/dt)^2>
    p_e = k_e / C_e * <|dB/dt|^1.5>,   C_e = (2 pi)^1.5 <|cos|^1.5> = 8.763363...

with <|cos|^1.5> = Gamma(5/4) / (sqrt(pi) Gamma(7/4)).  Hysteresis uses the
peak value of the waveform (minor loops are neglected).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, asdict

import numpy as np
from scipy.optimize import nnls, minimize, minimize_scalar

C_EXCESS = (2 * math.pi) ** 1.5 * math.gamma(1.25) / (math.sqrt(math.pi) * math.gamma(1.75))


def classical_eddy_coefficient(thickness: float, resistivity: float, density: float) -> float:
    """k_c = pi^2 d^2 / (6 rho rho_m)  [W/kg / (Hz^2 T^2)]; SI inputs."""
    return math.pi ** 2 * thickness ** 2 / (6.0 * resistivity * density)


def _out(x):
    x = np.asarray(x)
    return float(x) if x.ndim == 0 else x


@dataclass(frozen=True)
class LossModel:
    """Bertotti three-term loss model (set k_e = 0 for a two-term model)."""
    k_h: float
    alpha: float
    k_c: float
    k_e: float = 0.0
    beta: float = 0.0                     # hysteresis exponent = alpha + beta * B
    rms_rel_error: float = float("nan")   # of the fit, over the fitted points
    max_rel_error: float = float("nan")
    f_range: tuple = ()
    B_range: tuple = ()

    def components(self, f, B) -> dict:
        f = np.asarray(f, dtype=float)
        B = np.abs(np.asarray(B, dtype=float))
        return {"hysteresis": _out(self.k_h * f * B ** (self.alpha + self.beta * B)),
                "classical": _out(self.k_c * f ** 2 * B ** 2),
                "excess": _out(self.k_e * f ** 1.5 * B ** 1.5)}

    def loss(self, f, B):
        """Specific loss [W/kg] for sinusoidal peak B at frequency f."""
        c = self.components(f, B)
        return _out(np.asarray(c["hysteresis"]) + c["classical"] + c["excess"])

    def loss_waveform(self, B_samples, f: float) -> dict:
        """Loss [W/kg] for one period of an arbitrary waveform.

        ``B_samples``: uniformly spaced samples over exactly one fundamental
        period (endpoint excluded).  The time derivative is taken spectrally,
        so the result is exact for band-limited waveforms.
        """
        b = np.asarray(B_samples, dtype=float)
        n = b.size
        k = np.fft.rfftfreq(n, d=1.0 / n)
        dbdt = np.fft.irfft(1j * 2 * math.pi * f * k * np.fft.rfft(b), n)
        Bpk = 0.5 * (b.max() - b.min())
        out = {"hysteresis": self.k_h * f * Bpk ** (self.alpha + self.beta * Bpk),
               "classical": self.k_c / (2 * math.pi ** 2) * float(np.mean(dbdt ** 2)),
               "excess": self.k_e / C_EXCESS * float(np.mean(np.abs(dbdt) ** 1.5))}
        out["total"] = sum(out.values())
        return out

    def to_dict(self) -> dict:
        return asdict(self)


def fit_loss_model(f, B, p, k_c: float | None = None, excess: bool = True,
                   variable_exponent: bool = False, alpha_bounds=(1.0, 3.0)) -> LossModel:
    """Least-squares fit of the loss model to measured points.

    Minimises the sum of squared *relative* errors (so 50 Hz points count as
    much as kHz points).  For given exponent parameters the model is linear
    in the non-negative coefficients (solved by NNLS); the exponent
    parameters (alpha, and beta if ``variable_exponent``) are found by an
    outer search.  If ``k_c`` is given it is held fixed (physical classical
    eddy term) and only the hysteresis and excess terms are fitted.
    """
    f = np.asarray(f, float).ravel()
    B = np.asarray(B, float).ravel()
    p = np.asarray(p, float).ravel()
    if not (f.size == B.size == p.size) or f.size < 2:
        raise ValueError("need matching f, B, p arrays")
    fixed = np.zeros_like(p) if k_c is None else k_c * f ** 2 * B ** 2

    def solve(alpha, beta=0.0):
        cols = [f * B ** (alpha + beta * B)]
        if k_c is None:
            cols.append(f ** 2 * B ** 2)
        if excess:
            cols.append(f ** 1.5 * B ** 1.5)
        A = np.stack(cols, axis=1) / p[:, None]
        x, _ = nnls(A, 1.0 - fixed / p)
        r = A @ x + fixed / p - 1.0
        return x, r

    res = minimize_scalar(lambda a: float(np.sum(solve(a)[1] ** 2)), bounds=alpha_bounds,
                          method="bounded", options={"xatol": 1e-7})
    alpha, beta = float(res.x), 0.0
    if variable_exponent:
        def obj(v):
            if not alpha_bounds[0] <= v[0] <= alpha_bounds[1] or abs(v[1]) > 1.5:
                return 1e9
            return float(np.sum(solve(v[0], v[1])[1] ** 2))
        r2 = minimize(obj, [alpha, 0.0], method="Nelder-Mead",
                      options={"xatol": 1e-7, "fatol": 1e-14, "maxiter": 4000})
        alpha, beta = float(r2.x[0]), float(r2.x[1])
    x, r = solve(alpha, beta)
    x = list(map(float, x))
    kh = x.pop(0)
    kc = x.pop(0) if k_c is None else float(k_c)
    ke = x.pop(0) if excess else 0.0
    return LossModel(kh, alpha, kc, ke, beta, float(np.sqrt(np.mean(r ** 2))),
                     float(np.abs(r).max()), (float(f.min()), float(f.max())),
                     (float(B.min()), float(B.max())))


class LossTable:
    """Measured loss table p(f, B) with log-log interpolation.

    ``data``: {frequency_Hz: (B_array, p_array)}; frequencies may cover
    different B ranges (datasheets stop at lower B for high f).  Along B each
    curve is piecewise linear in (log B, log p) and extrapolated with its end
    slopes; between frequencies log p is linear in log f, and beyond the
    frequency range the local exponent of the outer pair is continued
    (limited to 1..2, the hysteresis and eddy limits).
    """

    def __init__(self, data: dict):
        if not data:
            raise ValueError("empty loss table")
        self.freqs = np.array(sorted(data), dtype=float)
        self._curves = []
        for fq in self.freqs:
            B, p = (np.asarray(a, float) for a in data[fq])
            if B.size < 2 or np.any(np.diff(B) <= 0) or np.any(np.diff(p) <= 0) or p[0] <= 0:
                raise ValueError(f"loss curve at {fq} Hz must be increasing with >= 2 points")
            self._curves.append((np.log(B), np.log(p)))
        self.B_max = {float(fq): float(np.exp(c[0][-1])) for fq, c in zip(self.freqs, self._curves)}

    @staticmethod
    def _curve(c, lb):
        x, y = c
        v = np.interp(lb, x, y)
        s0 = (y[1] - y[0]) / (x[1] - x[0])
        s1 = (y[-1] - y[-2]) / (x[-1] - x[-2])
        v = np.where(lb < x[0], y[0] + s0 * (lb - x[0]), v)
        return np.where(lb > x[-1], y[-1] + s1 * (lb - x[-1]), v)

    def points(self):
        """Flat arrays (f, B, p) of every tabulated point."""
        f = np.concatenate([np.full(c[0].size, fq) for fq, c in zip(self.freqs, self._curves)])
        B = np.exp(np.concatenate([c[0] for c in self._curves]))
        p = np.exp(np.concatenate([c[1] for c in self._curves]))
        return f, B, p

    def __call__(self, f, B):
        f = np.asarray(f, dtype=float)
        B = np.abs(np.asarray(B, dtype=float))
        f, B = np.broadcast_arrays(f, B)
        zero = (B <= 0) | (f <= 0)
        lb = np.log(np.where(zero, 1.0, B))
        lf = np.log(np.where(zero, 1.0, f))
        Y = np.stack([self._curve(c, lb) for c in self._curves])   # (nf, ...)
        lF = np.log(self.freqs)
        if self.freqs.size == 1:
            out = Y[0] + 1.0 * (lf - lF[0])        # single frequency: p ~ f assumed
        else:
            i = np.clip(np.searchsorted(lF, lf) - 1, 0, lF.size - 2)
            y0 = np.take_along_axis(Y, i[None], 0)[0]
            y1 = np.take_along_axis(Y, (i + 1)[None], 0)[0]
            slope = (y1 - y0) / (lF[i + 1] - lF[i])
            outside = (lf < lF[0]) | (lf > lF[-1])
            slope = np.where(outside, np.clip(slope, 1.0, 2.0), slope)
            base_f = np.where(lf > lF[-1], lF[i + 1], lF[i])
            base_y = np.where(lf > lF[-1], y1, y0)
            out = base_y + slope * (lf - base_f)
        return _out(np.where(zero, 0.0, np.exp(out)))


@dataclass(frozen=True)
class SMCLoss:
    """Hoganas loss model for soft magnetic composites (Somaloy data sheets).

        p = Kh f B^1.75 + Kep f^2 B^2 + B^2 f^2 d^2 / (1.8 rho res 1000)   [W/kg]

    f [Hz], B [T], d = smallest cross-section of the part [mm], rho = density
    [g/cm^3], res = resistivity [micro-ohm m].  The first two terms are
    particle-level hysteresis and eddy loss; the third is the bulk eddy
    current in the component, which depends on its size (pass d_mm = 0 to
    leave it out).
    """
    Kh: float
    Kep: float
    density_g_cm3: float
    resistivity_uohm_m: float

    def loss(self, f, B, d_mm: float = 0.0):
        f = np.asarray(f, float)
        B = np.abs(np.asarray(B, float))
        bulk = B ** 2 * f ** 2 * d_mm ** 2 / (1.8 * self.density_g_cm3 * self.resistivity_uohm_m * 1000.0)
        return _out(self.Kh * f * B ** 1.75 + self.Kep * f ** 2 * B ** 2 + bulk)
