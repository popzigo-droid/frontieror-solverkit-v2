"""FrontierOR SolverKit v2.0.0: High-Performance Agentic ALNS/Tabu/ILS OR Framework."""

from frontier_or_kit.alns import ALNSEngine, AdaptiveOperatorSelector
from frontier_or_kit.benchmarks import (
    BENCHMARK_REGISTRY,
    CVRPTWProblem,
    JSSPProblem,
    MDBPProblem,
    QAPProblem,
    build_benchmark_problem,
)
from frontier_or_kit.evolver import (
    AgenticAlgorithmEvolver,
    EvolutionConfig,
    EvolutionReport,
    HyperparameterGenome,
    LocalLLMBridge,
)
from frontier_or_kit.milp_bridge import (
    detect_available_solvers,
    solve_binary_set_cover_scipy,
)
from frontier_or_kit.types import (
    FeasibilityResult,
    OperatorStats,
    ProblemAdapter,
    SearchResult,
    SolverConfig,
)

__version__ = "2.0.0"

__all__ = [
    "__version__",
    "ALNSEngine",
    "AdaptiveOperatorSelector",
    "AgenticAlgorithmEvolver",
    "BENCHMARK_REGISTRY",
    "CVRPTWProblem",
    "EvolutionConfig",
    "EvolutionReport",
    "FeasibilityResult",
    "HyperparameterGenome",
    "JSSPProblem",
    "LocalLLMBridge",
    "MDBPProblem",
    "OperatorStats",
    "ProblemAdapter",
    "QAPProblem",
    "SearchResult",
    "SolverConfig",
    "build_benchmark_problem",
    "detect_available_solvers",
    "solve_binary_set_cover_scipy",
]
