"""2-D finite-element field solvers.

* :class:`MotorFEM` - body-fitted mesh with a sliding band (the main solver)
* :class:`PolarFEM` - structured polar grid with snapped geometry (independent cross-check)
"""
from .core import BHCurve, LinearMaterial, Elements, solve_magnetostatic, MU0
from .mesh import MeshParams, MotorMesh, build_spm_mesh, find_symmetry, coil_side_weights
from .motor import MotorFEM, Solution

__all__ = ["MotorFEM", "Solution", "MeshParams", "MotorMesh", "build_spm_mesh", "find_symmetry",
           "coil_side_weights", "BHCurve", "LinearMaterial", "Elements", "solve_magnetostatic",
           "MU0", "PolarFEM"]


def __getattr__(name):
    if name == "PolarFEM":
        from .polar import PolarFEM
        return PolarFEM
    raise AttributeError(name)
