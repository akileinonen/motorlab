"""Shared fixtures for the validation suite.

Run with:  pytest validation            (fast set, about a minute)
           pytest validation -m slow    (large grids, several minutes)
"""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent))

from refs.cases import CASES, GRID          # noqa: E402
from refs import compare                     # noqa: E402

FAST = ["12s8p_inner", "9s6p_inner_parallel", "6s4p_inner_wide"]
SLOW = ["12s10p_inner", "12s14p_outer"]


def case_params():
    return [pytest.param(n, id=n) for n in FAST] + \
           [pytest.param(n, id=n, marks=pytest.mark.slow) for n in SLOW]


class Bench:
    """One geometry solved by both codes; reference results are cached."""

    def __init__(self, name):
        self.name = name
        self.case = CASES[name]
        self.ref = self.case.reference(GRID[name])
        self.ml = self.case.motorlab()
        self.C = self.ml.winding.conductor_matrix()
        self._cache = {}

    def _get(self, key, fn):
        if key not in self._cache:
            self._cache[key] = fn()
        return self._cache[key]

    def flux_linkage(self):
        return self._get("psi", lambda: compare.reference_flux_linkage(self.case, self.ref, self.C, n_pos=24))

    def cogging(self):
        return self._get("cog", lambda: compare.reference_cogging(self.case, self.ref, n_pos=20))

    def inductance(self):
        return self._get("L", lambda: compare.reference_inductance(self.case, self.ref, self.C))


_BENCH = {}


@pytest.fixture
def bench(request):
    name = request.param
    if name not in _BENCH:
        _BENCH[name] = Bench(name)
    return _BENCH[name]


def pytest_configure(config):
    config.addinivalue_line("markers", "slow: large-grid reference solves (minutes)")
    config.addinivalue_line("markers", "finding(id): documents an open discrepancy, see validation/FINDINGS.md")
