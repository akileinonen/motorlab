"""3-D finite-element field solver (magnetic scalar potential on tetrahedra).  See docs/FEM3D.md."""
from .core import HCurve, Material, Tets, solve_scalar_potential
from .mesh import AxialMesh, ExtrudedMesh, graded_levels
from .motor import MotorFEM3D, Solution3D

__all__ = ["MotorFEM3D", "Solution3D", "AxialMesh", "ExtrudedMesh", "graded_levels",
           "HCurve", "Material", "Tets", "solve_scalar_potential"]
