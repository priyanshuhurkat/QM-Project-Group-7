"""Own CVRP heuristic engine (Group 7). Depends only on numpy and the standard library.

Solver API:  ``from cvrp.solve import solve, solve_file, Scenario, DEFAULT_BENCHMARK``
(cvrp.solve is not imported here so that ``python -m cvrp.solve`` runs cleanly).
"""
from .parser import Instance, VRPFormatError, parse_vrp, parse_vrp_bytes, parse_vrp_file, parse_vrp_text
from .validate import ValidationReport, validate_solution

__all__ = [
    "Instance", "VRPFormatError", "parse_vrp", "parse_vrp_bytes", "parse_vrp_file", "parse_vrp_text",
    "ValidationReport", "validate_solution",
]
