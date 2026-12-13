"""Three-phase winding layout by the star-of-slots method.

Conventions
-----------
* Slot ``s`` is centred at mechanical angle ``2*pi*s/Qs``.
* Tooth ``s`` sits between slot ``s`` and slot ``s+1``.
* Coil ``i`` has its *go* side in slot ``i`` and its *return* side in slot
  ``i + span``; for a tooth-wound (concentrated) coil ``span = 1`` and coil
  ``i`` is wound around tooth ``i``.
* Viewing convention: the stator is seen from the +z end with theta increasing
  counter-clockwise.  The go side of a positive coil (sign = +1) carries
  current in +z, i.e. towards the viewer (dot); its return side carries
  current away from the viewer (cross).  This matches the field model, where
  a positive entry of the conductor matrix is a +z current and the flux
  linkage is psi = L (A_go - A_return).
* Consequence for winding direction: a positive coil is counter-clockwise when
  you look at its tooth from inside the bore (radially outward) and clockwise
  when you look at it from outside the stator (radially inward).  So seen from
  the air gap, sign +1 is CCW for an inner-rotor stator and CW for an
  outer-rotor stator.

The EMF phasor of coil ``i`` for the working harmonic (p pole pairs) has the
electrical angle ``p*2*pi*i/Qs``.  Phasors are sorted into six 60-degree
phase belts centred on the phase axes (A+, C-, B+, A-, C+, B-), which gives
the highest possible fundamental winding factor for a balanced winding.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property
from math import gcd, pi
import cmath

import numpy as np

PHASES = "ABC"
# belt index -> (phase index, sign); belts centred at 0,60,120,... degrees
_BELTS = [(0, +1), (2, -1), (1, +1), (0, -1), (2, +1), (1, -1)]


class WindingError(ValueError):
    """Raised when a slot/pole/layer combination cannot be wound balanced."""


@dataclass(frozen=True)
class Coil:
    phase: int      # 0, 1, 2
    sign: int       # +1 / -1 winding direction
    slot_in: int    # go side
    slot_out: int   # return side

    @property
    def phase_name(self) -> str:
        return PHASES[self.phase]


def lcm(a: int, b: int) -> int:
    return a * b // gcd(a, b)


def is_feasible(Qs: int, poles: int, layers: int = 2) -> bool:
    try:
        Winding(Qs, poles, layers=layers)
        return True
    except WindingError:
        return False


class Winding:
    """Balanced three-phase winding for ``Qs`` slots and ``poles`` poles.

    Parameters
    ----------
    Qs : number of stator slots
    poles : number of rotor poles (2p)
    layers : 2 (every tooth wound / two coil sides per slot) or
             1 (alternate teeth wound / one coil side per slot)
    coil_span : coil pitch in slots.  Default: nearest to the pole pitch,
             at least 1 (tooth coils for fractional-slot machines).
    """

    def __init__(self, Qs: int, poles: int, layers: int = 2, coil_span: int | None = None):
        if poles < 2 or poles % 2:
            raise WindingError("poles must be an even number >= 2")
        if Qs < 3 or Qs % 3:
            raise WindingError("slot count must be a multiple of 3 for a 3-phase winding")
        if layers not in (1, 2):
            raise WindingError("layers must be 1 or 2")
        self.Qs, self.poles, self.layers = int(Qs), int(poles), int(layers)
        self.p = poles // 2
        self.t = gcd(Qs, self.p)                      # machine periodicity
        if (Qs // self.t) % 3:
            raise WindingError(
                f"{Qs} slots / {poles} poles cannot give a balanced 3-phase winding "
                f"(Qs/gcd(Qs,p) = {Qs // self.t} is not a multiple of 3)")
        if coil_span is None:
            coil_span = max(1, int(round(Qs / poles)))
            if coil_span > 1 and coil_span * poles > Qs:
                coil_span = max(1, Qs // poles)     # prefer short pitch
            if layers == 1 and coil_span % 2 == 0:
                coil_span = max(1, coil_span - 1)
        if coil_span < 1 or coil_span >= Qs:
            raise WindingError("coil_span out of range")
        if layers == 1:
            if Qs % 2:
                raise WindingError("single-layer winding needs an even slot count")
            if coil_span % 2 == 0:
                raise WindingError("single-layer winding needs an odd coil span")
        self.coil_span = int(coil_span)
        self.coils = self._build()
        self._check_balance()

    # ------------------------------------------------------------------
    def _build(self) -> list[Coil]:
        Qs, p, y = self.Qs, self.p, self.coil_span
        step = 1 if self.layers == 2 else 2
        coils = []
        for i in range(0, Qs, step):
            n = (p * i) % Qs                        # angle in units of 360/Qs
            belt = ((12 * n + Qs) // (2 * Qs)) % 6  # floor((theta+30)/60)
            ph, sg = _BELTS[belt]
            coils.append(Coil(ph, sg, i, (i + y) % Qs))
        return coils

    def _check_balance(self) -> None:
        S = self.harmonic_sum(self.p)
        mag = np.abs(S)
        if mag.min() < 1e-9 or np.ptp(mag) > 1e-9 * mag.max():
            raise WindingError(f"{self.Qs}s/{self.poles}p {self.layers}-layer: unbalanced phases")
        d1 = cmath.phase(S[1] / S[0])
        d2 = cmath.phase(S[2] / S[0])
        if not (abs(abs(d1) - 2 * pi / 3) < 1e-9 and abs(d1 + d2) < 1e-9):
            raise WindingError(f"{self.Qs}s/{self.poles}p {self.layers}-layer: phases not 120 deg apart")
        C = self.conductor_matrix()
        if np.any(C.sum(axis=1) != 0):
            raise WindingError("go and return conductors do not balance")

    # ------------------------------------------------------------------
    @cached_property
    def _C(self) -> np.ndarray:
        C = np.zeros((3, self.Qs), dtype=int)
        for c in self.coils:
            C[c.phase, c.slot_in] += c.sign
            C[c.phase, c.slot_out] -= c.sign
        return C

    def conductor_matrix(self) -> np.ndarray:
        """Signed coil sides per phase and slot, shape (3, Qs), for 1 turn per coil."""
        return self._C.copy()

    @property
    def slot_angles(self) -> np.ndarray:
        return 2 * pi * np.arange(self.Qs) / self.Qs

    def harmonic_sum(self, nu) -> np.ndarray:
        """S[ph] = sum_s C[ph,s] exp(-j nu theta_s) for mechanical order ``nu``.

        ``nu`` may be an int (returns shape (3,)) or an array (returns (3, len)).
        """
        nu_arr = np.atleast_1d(np.asarray(nu))
        E = np.exp(-1j * np.outer(nu_arr, self.slot_angles))     # (n, Qs)
        S = self._C @ E.T                                         # (3, n)
        return S[:, 0] if np.isscalar(nu) or np.ndim(nu) == 0 else S

    @property
    def coils_per_phase(self) -> int:
        return len(self.coils) // 3

    def winding_factor(self, nu: int | None = None) -> float:
        """Winding factor for mechanical harmonic order ``nu`` (default: p)."""
        nu = self.p if nu is None else nu
        S = self.harmonic_sum(nu)
        return float(abs(S[0]) / (2 * self.coils_per_phase))

    def electrical_winding_factors(self, orders=(1, 3, 5, 7, 11, 13)) -> dict[int, float]:
        """Winding factors for EMF harmonics (multiples of the pole-pair number)."""
        return {int(h): self.winding_factor(h * self.p) for h in orders}

    # ------------------------------------------------------------------
    @property
    def q(self) -> float:
        """Slots per pole per phase."""
        return self.Qs / (3 * self.poles)

    @property
    def is_concentrated(self) -> bool:
        return self.coil_span == 1

    @property
    def cogging_periods_per_rev(self) -> int:
        return lcm(self.Qs, self.poles)

    @property
    def symmetry(self) -> int:
        """gcd(Qs, 2p): order of rotational symmetry of the radial force pattern.

        1 means unbalanced magnetic pull (rotor is pulled sideways), which is
        noisy and hard on bearings.
        """
        return gcd(self.Qs, self.poles)

    @property
    def max_parallel_paths(self) -> int:
        """Largest number of identical parallel paths per phase."""
        ok = [a for a in self.valid_parallel_paths()]
        return max(ok)

    def valid_parallel_paths(self) -> list[int]:
        """Numbers of parallel paths that give circulating-current-free groups."""
        n = self.coils_per_phase
        ph0 = [c for c in self.coils if c.phase == 0]
        ang = np.array([c.sign * np.exp(1j * self.p * 2 * pi * c.slot_in / self.Qs) for c in ph0])
        res = []
        for a in range(1, n + 1):
            if n % a:
                continue
            # greedy grouping: sort by phasor angle and deal round-robin
            order = np.argsort(np.round(np.angle(ang), 9), kind="stable")
            sums = [ang[order[k::a]].sum() for k in range(a)]
            if np.allclose(sums, sums[0], atol=1e-9):
                res.append(a)
        return res

    def mmf_harmonics(self, nu_max: int | None = None, threshold: float = 1e-3) -> list[dict]:
        """Space harmonics of the three-phase armature MMF.

        Returns a list of dicts with the mechanical order ``nu``, amplitude
        relative to the working harmonic, rotation direction (+1 with rotor,
        -1 against) and the frequency seen by the rotor in multiples of the
        electrical frequency.
        """
        nu_max = nu_max or 6 * max(self.Qs, self.poles)
        nus = np.arange(1, nu_max + 1)
        S = self.harmonic_sum(nus)
        a = np.exp(2j * pi / 3)
        fwd = np.abs(S[0] + S[1] * a + S[2] * np.conj(a)) / 3
        bwd = np.abs(S[0] + S[1] * np.conj(a) + S[2] * a) / 3
        ref = fwd[self.p - 1] / self.p
        out = []
        for i, nu in enumerate(nus):
            for amp, d in ((fwd[i], +1), (bwd[i], -1)):
                rel = amp / nu / ref
                if rel > threshold:
                    out.append({
                        "order": int(nu),
                        "relative_amplitude": float(rel),
                        "direction": d,
                        "rotor_frequency_per_fe": float(abs(1 - d * nu / self.p)),
                        "working": bool(nu == self.p and d == 1),
                    })
        return out

    def harmonic_leakage_factor(self) -> float:
        """sigma_d = (energy of all non-working MMF harmonics) / (working harmonic), flat gap.

        Exact, without truncating the harmonic series (Parseval): with point
        conductors the MMF is a staircase that is constant over each tooth, so
        its mean square is the mean of the squared tooth MMFs.  Averaged over
        time (two instants a quarter period apart suffice) and divided by the
        mean square of the working wave, (3/2 |S_p| / (pi p))^2 / 2.
        """
        C = self._C
        ms = 0.0
        for wt in (0.0, pi / 2):
            cur = np.cos(wt - 2 * pi * np.arange(3) / 3)
            F = np.cumsum(cur @ C)
            F = F - F.mean()
            ms += 0.5 * float(np.mean(F ** 2))
        Fp = 1.5 * abs(self.harmonic_sum(self.p)[0]) / (pi * self.p)
        return ms / (0.5 * Fp ** 2) - 1.0

    # ------------------------------------------------------------------
    def layout_string(self) -> str:
        """Compact per-slot description, e.g. ``A+|A-  A-|A+ ...`` style.

        Each slot lists the coil sides it contains; upper case = current towards
        the viewer (+z, dot), lower case = away from the viewer (cross), with
        the stator seen from the +z end.  For a 12s/10p double-layer
        winding this prints the familiar ``AaABbBCcC...`` pattern per tooth.
        """
        slots = [[] for _ in range(self.Qs)]
        for c in self.coils:
            L = PHASES[c.phase]
            slots[c.slot_in].append(L if c.sign > 0 else L.lower())
            slots[c.slot_out].append(L.lower() if c.sign > 0 else L)
        return " ".join("".join(s) if s else "-" for s in slots)

    def tooth_string(self) -> str:
        """For concentrated windings: coil sign per tooth (A = positive coil, a = negative, - = empty).

        A positive coil is CCW seen from inside the bore, CW seen from outside the stator.
        """
        if not self.is_concentrated:
            raise WindingError("tooth_string only applies to tooth-wound coils")
        t = ["-"] * self.Qs
        for c in self.coils:
            t[c.slot_in] = PHASES[c.phase] if c.sign > 0 else PHASES[c.phase].lower()
        return "".join(t)

    def to_dict(self) -> dict:
        return {
            "slots": self.Qs, "poles": self.poles, "layers": self.layers,
            "coil_span_slots": self.coil_span,
            "slots_per_pole_per_phase": self.q,
            "concentrated": self.is_concentrated,
            "winding_factor_fundamental": self.winding_factor(),
            "winding_factors_electrical": self.electrical_winding_factors(),
            "coils_per_phase": self.coils_per_phase,
            "valid_parallel_paths": self.valid_parallel_paths(),
            "cogging_periods_per_rev": self.cogging_periods_per_rev,
            "force_symmetry_gcd": self.symmetry,
            "unbalanced_magnetic_pull": self.symmetry == 1,
            "periodicity": self.t,
            "harmonic_leakage_factor": self.harmonic_leakage_factor(),
            "slot_layout": self.layout_string(),
            "tooth_layout": self.tooth_string() if self.is_concentrated else None,
            "coils": [{"phase": c.phase_name, "sign": c.sign,
                       "slot_in": c.slot_in, "slot_out": c.slot_out} for c in self.coils],
        }


def combo_table(slots=range(3, 37, 3), poles=range(2, 43, 2), layers: int = 2,
                min_kw: float = 0.0, concentrated_only: bool = False) -> list[dict]:
    """Survey slot/pole combinations.  Returns one dict per feasible combo."""
    rows = []
    for Q in slots:
        for P in poles:
            try:
                w = Winding(Q, P, layers=layers)
            except WindingError:
                continue
            if concentrated_only and not w.is_concentrated:
                continue
            kw = w.winding_factor()
            if kw < min_kw:
                continue
            rows.append({
                "slots": Q, "poles": P, "q": round(w.q, 4), "coil_span": w.coil_span,
                "kw1": round(kw, 4), "cogging_periods_per_rev": w.cogging_periods_per_rev,
                "force_symmetry_gcd": w.symmetry,
                "unbalanced_magnetic_pull": w.symmetry == 1,
                "harmonic_leakage_factor": round(w.harmonic_leakage_factor(), 3),
                "max_parallel_paths": w.max_parallel_paths,
            })
    return rows
