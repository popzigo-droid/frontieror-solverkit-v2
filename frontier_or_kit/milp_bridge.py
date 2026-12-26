"""Optional exact solver bridge for FrontierOR Main Track sandboxes.

Detects pre-installed open-source exact optimization libraries (highspy, scipy.optimize.milp,
ortools, pulp, pyomo, numpy) with ZERO mandatory dependencies and zero cold-start overhead.

Useful during Stage 1 / Stage 2 rapid adaptation when a problem admits an exact MILP / CP-SAT
model or hybrid matheuristic subproblem (e.g., set-covering route recombination or residual
bin-completion).
"""

from __future__ import annotations

import importlib.util
from typing import Any, Dict, List, Optional, Sequence, Tuple


CANDIDATE_PACKAGES: Tuple[str, ...] = (
    "numpy",
    "scipy",
    "pandas",
    "networkx",
    "highspy",
    "ortools",
    "pulp",
    "pyomo",
)


def detect_available_solvers() -> Dict[str, bool]:
    """Return availability flags for common FrontierOR Main Track packages without importing them."""
    return {pkg: importlib.util.find_spec(pkg) is not None for pkg in CANDIDATE_PACKAGES}


def solve_binary_set_cover_scipy(
    costs: Sequence[float],
    coverage_matrix: Sequence[Sequence[int]],
    time_limit_s: float = 5.0,
) -> Optional[Tuple[float, List[int]]]:
    """Solve min c^T x s.t. A x >= 1, x in {0, 1} using SciPy's bundled HiGHS MILP solver.

    Returns (objective_value, selected_column_indices) if optimal/feasible, else None.
    Gracefully returns None if SciPy/NumPy is unavailable or the instance times out.
    """
    if importlib.util.find_spec("scipy") is None or importlib.util.find_spec("numpy") is None:
        return None
    if not costs or not coverage_matrix:
        return None

    import numpy as np
    from scipy.optimize import Bounds, LinearConstraint, milp

    c = np.asarray(costs, dtype=float)
    A = np.asarray(coverage_matrix, dtype=float)
    n_rows, n_cols = A.shape
    if n_cols != len(c):
        raise ValueError("costs length must match coverage_matrix column count.")

    constraints = LinearConstraint(A, lb=np.ones(n_rows, dtype=float), ub=np.full(n_rows, np.inf))
    integrality = np.ones(n_cols, dtype=int)
    bounds = Bounds(lb=np.zeros(n_cols, dtype=float), ub=np.ones(n_cols, dtype=float))

    res = milp(
        c=c,
        integrality=integrality,
        bounds=bounds,
        constraints=constraints,
        options={"time_limit": max(0.1, float(time_limit_s))},
    )
    if res.x is None or not res.success and res.fun is None:
        return None
    selected = [int(j) for j, val in enumerate(res.x) if val > 0.5]
    return float(res.fun), selected
