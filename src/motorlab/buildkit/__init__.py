"""Build outputs: everything needed to turn a design into a real motor.

* :func:`winding_plan` - coil-by-coil hand-winding plan, connections, wire
  length and mass, resistance check values, slot fill verdict, BOM.
* :func:`winding_diagram_svg`, :func:`connection_diagram_svg` - printable diagrams.
* :func:`guide_markdown`, :func:`guide_html` - the step-by-step guide.
* :mod:`motorlab.buildkit.parts`, :func:`write_dxf`, :func:`write_step`,
  :func:`write_stl` - lamination profiles and printable parts.
* :func:`build_package` - write all of it into one folder.

Command line: ``python -m motorlab.buildkit design.json --out build/``.
"""
from .plan import (BuildError, BuildOptions, Inputs, resolve, winding_plan,
                   group_parallel_paths, rotation_sense, airgap_direction,
                   scheme_string, exact_slot_area, mean_turn_length)
from .profile import Profile, Loop, Seg, ProfileError
from .parts import (Part, Body, stator_profile, rotor_profile, magnet_fixture_profile,
                    stator_part, rotor_part, magnet_fixture_part, coil_former_parts,
                    stator_holder_part, all_parts, magnet_dimensions, stator_area_exact)
from .dxf import write_dxf, dxf_text
from .step import write_step, step_text
from .mesh import write_stl, part_mesh, mesh_volume, mesh_is_watertight, triangulate
from .diagram import winding_diagram_svg, connection_diagram_svg, profile_svg
from .guide import guide_markdown, guide_html
from .package import build_package

__all__ = [n for n in dir() if not n.startswith("_")]
