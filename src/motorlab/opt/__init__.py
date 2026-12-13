"""Design optimization layer: spaces, problems, optimizers, studies and agent tools.

    from motorlab.opt import tools
    spec = tools.call("spec_from_requirements", {"requirements": {...}})["spec"]
    tools.call("create_study", {"spec": spec})
    tools.call("run", {"study": spec["name"], "algorithm": "nsga2", "budget": 800})
    tools.call("results", {"study": spec["name"]})

See docs/OPTIMIZATION.md.
"""
from .space import Space, Real, Integer, Choice
from .problem import Problem, Objective, Constraint, Evaluation, EvaluationError
from .result import Result
from .optimizers import run, available

__all__ = ["Space", "Real", "Integer", "Choice", "Problem", "Objective", "Constraint",
           "Evaluation", "EvaluationError", "Result", "run", "available"]
