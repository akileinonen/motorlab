"""motorlab - electric motor design and simulation suite for agent-driven optimisation."""
from .design import evaluate, load_design, example_design, DesignError, MACHINE_TYPES
from .winding.layout import Winding, WindingError, combo_table
from .pmsm.geometry import SPMGeometry
from .pmsm.machine import SPMMachine, WindingSpec
from .pmsm.performance import Performance, Drive, Thermal

__version__ = "0.1.0"
__all__ = ["evaluate", "load_design", "example_design", "DesignError", "MACHINE_TYPES",
           "Winding", "WindingError", "combo_table", "SPMGeometry", "SPMMachine",
           "WindingSpec", "Performance", "Drive", "Thermal"]
