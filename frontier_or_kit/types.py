"""Core data structures and protocols for FrontierOR SolverKit."""

from __future__ import annotations

from dataclasses import dataclass, field
import random
from typing import Any, Callable, Dict, List, Optional, Protocol, Sequence, Tuple


@dataclass(frozen=True)
class FeasibilityResult:
    """Outcome of an independent constraint verification check."""

    feasible: bool
    objective_value: float
    violations: Tuple[str, ...] = ()
    metrics: Dict[str, Any] = field(default_factory=dict)


@dataclass
class OperatorStats:
    """Runtime telemetry for a single destroy or repair operator."""

    name: str
    uses: int = 0
    best_hits: int = 0
    improve_hits: int = 0
    accept_hits: int = 0
    total_reward: float = 0.0
    weight: float = 1.0
    alpha: float = 1.0
    beta: float = 1.0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "uses": self.uses,
            "best_hits": self.best_hits,
            "improve_hits": self.improve_hits,
            "accept_hits": self.accept_hits,
            "total_reward": round(self.total_reward, 4),
            "weight": round(self.weight, 4),
            "mean_reward": round(self.total_reward / max(1, self.uses), 4),
        }


@dataclass
class SolverConfig:
    """Configuration for the ALNS + ILS + Simulated Annealing metaheuristic engine."""

    time_limit: float = 5.0
    max_iterations: int = 50_000
    seed: int = 42
    selector_mode: str = "ucb1"  # "ucb1" | "thompson" | "roulette"
    ucb_c: float = 1.35
    reaction_factor: float = 0.20
    segment_length: int = 25
    sa_initial_temp_factor: float = 0.035
    sa_cooling_rate: float = 0.9965
    sa_min_temp: float = 1e-6
    reheat_patience: int = 120
    reheat_multiplier: float = 3.0
    ils_stagnation_limit: int = 240
    destroy_min_frac: float = 0.10
    destroy_max_frac: float = 0.35
    local_search_prob: float = 0.65
    elite_pool_size: int = 5
    safety_margin: float = 0.05
    operator_prior_weights: Dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "time_limit": self.time_limit,
            "max_iterations": self.max_iterations,
            "seed": self.seed,
            "selector_mode": self.selector_mode,
            "ucb_c": round(self.ucb_c, 4),
            "reaction_factor": round(self.reaction_factor, 4),
            "segment_length": self.segment_length,
            "sa_initial_temp_factor": round(self.sa_initial_temp_factor, 5),
            "sa_cooling_rate": round(self.sa_cooling_rate, 6),
            "sa_min_temp": self.sa_min_temp,
            "reheat_patience": self.reheat_patience,
            "reheat_multiplier": round(self.reheat_multiplier, 3),
            "ils_stagnation_limit": self.ils_stagnation_limit,
            "destroy_min_frac": round(self.destroy_min_frac, 4),
            "destroy_max_frac": round(self.destroy_max_frac, 4),
            "local_search_prob": round(self.local_search_prob, 4),
            "elite_pool_size": self.elite_pool_size,
            "safety_margin": self.safety_margin,
            "operator_prior_weights": {
                k: round(v, 4) for k, v in self.operator_prior_weights.items()
            },
        }


@dataclass
class SearchResult:
    """Structured output returned by ALNSEngine.solve."""

    problem_name: str
    best_solution: Any
    best_objective: float
    initial_objective: float
    improvement_pct: float
    feasible: bool
    violations: Tuple[str, ...]
    iterations: int
    elapsed_seconds: float
    restarts: int
    reheats: int
    destroy_stats: List[Dict[str, Any]]
    repair_stats: List[Dict[str, Any]]
    history: List[Tuple[int, float, float]] = field(default_factory=list)
    metrics: Dict[str, Any] = field(default_factory=dict)

    def to_summary_dict(self) -> Dict[str, Any]:
        return {
            "problem_name": self.problem_name,
            "initial_objective": round(self.initial_objective, 6),
            "best_objective": round(self.best_objective, 6),
            "improvement_pct": round(self.improvement_pct, 3),
            "feasible": self.feasible,
            "violations": list(self.violations),
            "iterations": self.iterations,
            "elapsed_seconds": round(self.elapsed_seconds, 4),
            "restarts": self.restarts,
            "reheats": self.reheats,
            "metrics": self.metrics,
            "destroy_stats": self.destroy_stats,
            "repair_stats": self.repair_stats,
        }


DestroyOperator = Callable[[Any, float, random.Random], Tuple[Any, Any]]
RepairOperator = Callable[[Any, Any, random.Random], Any]
LocalSearchOperator = Callable[[Any, random.Random], Any]


class ProblemAdapter(Protocol):
    """Protocol implemented by every OR problem family solved by ALNSEngine."""

    name: str

    def initial_solution(self, rng: random.Random) -> Any:
        """Build a feasible baseline solution (typically a fast greedy heuristic)."""

    def clone_solution(self, solution: Any) -> Any:
        """Return an independent deep copy of a solution state."""

    def objective(self, solution: Any) -> float:
        """Compute primary minimization objective value."""

    def guidance_cost(self, solution: Any) -> float:
        """Compute smooth surrogate cost used internally to break objective ties."""

    def verify(self, solution: Any) -> FeasibilityResult:
        """Independently check all hard constraints and recompute exact objective."""

    def destroy_operators(self) -> Sequence[Tuple[str, DestroyOperator]]:
        """Named ruin operators: (solution, destroy_fraction, rng) -> (partial, removed)."""

    def repair_operators(self) -> Sequence[Tuple[str, RepairOperator]]:
        """Named recreate operators: (partial, removed, rng) -> complete_solution."""

    def local_search(self, solution: Any, rng: random.Random, deadline: float) -> Any:
        """Apply fast intensification moves (2-opt, Or-opt, Relocate, Swap, etc.)."""

    def perturb(self, solution: Any, rng: random.Random) -> Any:
        """Apply a strong ILS kick to escape deep local optima."""

    def serialize_solution(self, solution: Any) -> Dict[str, Any]:
        """Serialize a solution into JSON-compatible FrontierOR output dictionary."""

    def to_instance_dict(self) -> Dict[str, Any]:
        """Serialize problem instance to JSON-compatible dictionary."""
