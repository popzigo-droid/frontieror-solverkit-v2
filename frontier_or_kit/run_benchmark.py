"""CLI & JSON Report Runner for FrontierOR SolverKit built-in benchmarks."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import platform
import sys
import time
from typing import Any, Dict, List, Optional, Sequence

from frontier_or_kit.alns import ALNSEngine
from frontier_or_kit.benchmarks import BENCHMARK_REGISTRY, build_benchmark_problem
from frontier_or_kit.evolver import (
    AgenticAlgorithmEvolver,
    EvolutionConfig,
    HyperparameterGenome,
    LocalLLMBridge,
)
from frontier_or_kit.types import SolverConfig


DEFAULT_SPECS: Dict[str, Dict[str, Any]] = {
    "cvrptw": {"n_customers": 60, "seed": 101},
    "jssp": {"n_jobs": 12, "n_machines": 10, "seed": 202},
    "mdbp": {"n_items": 120, "n_dims": 3, "seed": 303},
    "qap": {"n": 36, "seed": 404},
}


def run_suite(
    problems: Sequence[str],
    time_limit: float = 2.0,
    selector: str = "ucb1",
    seed: int = 42,
    evolve: bool = False,
    evolve_gens: int = 2,
    evolve_pop: int = 5,
    evolve_eval_time: float = 0.25,
    llm_endpoint: Optional[str] = None,
) -> Dict[str, Any]:
    """Execute benchmark suite and return a structured JSON-serializable report."""
    suite_start = time.perf_counter()
    results: List[Dict[str, Any]] = []

    llm_bridge = LocalLLMBridge(endpoint_url=llm_endpoint) if llm_endpoint else None

    for slug in problems:
        spec = dict(DEFAULT_SPECS.get(slug, {"seed": seed}))
        inst_seed = int(spec.pop("seed", seed))
        problem = build_benchmark_problem(slug, seed=inst_seed, **spec)

        evolution_summary: Optional[Dict[str, Any]] = None
        genome = HyperparameterGenome(selector_mode=selector)

        if evolve:
            # Evolve on a separate training seed to prevent overfitting to the test instance.
            train_inst = build_benchmark_problem(slug, seed=inst_seed + 1000, **spec)
            evolver = AgenticAlgorithmEvolver(
                config=EvolutionConfig(
                    population_size=evolve_pop,
                    generations=evolve_gens,
                    eval_time_per_instance=evolve_eval_time,
                    seed=seed + inst_seed,
                ),
                llm_bridge=llm_bridge,
            )
            evo_report = evolver.evolve([train_inst])
            genome = evo_report.best_genome
            evolution_summary = evo_report.to_dict()

        cfg: SolverConfig = genome.to_solver_config(time_limit=time_limit, seed=seed)
        engine = ALNSEngine(cfg)
        search_res = engine.solve(problem)

        entry = search_res.to_summary_dict()
        entry["selector_mode"] = cfg.selector_mode
        if evolution_summary is not None:
            entry["evolution"] = evolution_summary
        results.append(entry)

    all_feasible = all(bool(r["feasible"]) and len(r["violations"]) == 0 for r in results)
    mean_imp = (
        sum(float(r["improvement_pct"]) for r in results) / len(results) if results else 0.0
    )

    return {
        "kit_version": "2.0.0",
        "python_version": platform.python_version(),
        "selector_mode": selector,
        "time_limit_per_problem": time_limit,
        "evolve_enabled": evolve,
        "all_feasible": all_feasible,
        "mean_improvement_pct": round(mean_imp, 3),
        "total_elapsed_seconds": round(time.perf_counter() - suite_start, 4),
        "benchmarks": results,
    }


def _print_table(report: Dict[str, Any]) -> None:
    print("=" * 92)
    print(
        f"FrontierOR SolverKit v{report['kit_version']} | Python {report['python_version']} "
        f"| Selector={report['selector_mode']} | Evolve={report['evolve_enabled']}"
    )
    print("=" * 92)
    header = (
        f"{'Problem':<10} {'Baseline':>12} {'ALNS+ILS':>12} {'Improv %':>10} "
        f"{'Feasible':>10} {'Iters':>8} {'Time(s)':>9}"
    )
    print(header)
    print("-" * 92)
    for row in report["benchmarks"]:
        status = "PASS (0)" if row["feasible"] and not row["violations"] else "FAIL"
        print(
            f"{row['problem_name']:<10} "
            f"{row['initial_objective']:>12.2f} "
            f"{row['best_objective']:>12.2f} "
            f"{row['improvement_pct']:>9.2f}% "
            f"{status:>10} "
            f"{row['iterations']:>8d} "
            f"{row['elapsed_seconds']:>9.3f}"
        )
    print("-" * 92)
    print(
        f"Summary: all_feasible={report['all_feasible']} | "
        f"mean_improvement={report['mean_improvement_pct']:.2f}% | "
        f"total_time={report['total_elapsed_seconds']:.3f}s"
    )
    print("=" * 92)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run FrontierOR SolverKit NP-hard OR benchmark suite."
    )
    parser.add_argument(
        "--problems",
        nargs="+",
        default=list(BENCHMARK_REGISTRY.keys()),
        choices=sorted(BENCHMARK_REGISTRY.keys()),
        help="Benchmark problem families to run.",
    )
    parser.add_argument(
        "--time-limit",
        type=float,
        default=2.0,
        help="Wall-clock time budget in seconds per benchmark problem.",
    )
    parser.add_argument(
        "--selector",
        default="ucb1",
        choices=["ucb1", "thompson", "roulette"],
        help="Adaptive operator selection policy.",
    )
    parser.add_argument("--seed", type=int, default=42, help="Deterministic RNG seed.")
    parser.add_argument(
        "--evolve",
        action="store_true",
        help="Run AgenticAlgorithmEvolver on a separate training instance prior to evaluation.",
    )
    parser.add_argument("--evolve-gens", type=int, default=2, help="Evolution generations.")
    parser.add_argument("--evolve-pop", type=int, default=5, help="Evolution population size.")
    parser.add_argument(
        "--evolve-eval-time",
        type=float,
        default=0.25,
        help="Per-evaluation time budget during evolution.",
    )
    parser.add_argument(
        "--llm-endpoint",
        type=str,
        default=None,
        help="Optional OpenAI-compatible/Ollama chat completions endpoint URL.",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Optional path to write JSON benchmark report.",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    report = run_suite(
        problems=args.problems,
        time_limit=args.time_limit,
        selector=args.selector,
        seed=args.seed,
        evolve=args.evolve,
        evolve_gens=args.evolve_gens,
        evolve_pop=args.evolve_pop,
        evolve_eval_time=args.evolve_eval_time,
        llm_endpoint=args.llm_endpoint,
    )
    _print_table(report)

    if args.output:
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    return 0 if report["all_feasible"] else 1


if __name__ == "__main__":
    sys.exit(main())
