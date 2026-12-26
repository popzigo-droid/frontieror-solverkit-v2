#!/usr/bin/env python3
"""FrontierOR Main Track Sandbox Entrypoint (v2.0.0).

Supports BOTH official FrontierOR Challenge contracts:
1. CLI execution inside isolated sandboxes:
       python solve.py --problem <slug> --instance <in.json> --output <out.json> --time-limit <sec>
2. Python starter-kit function API:
       from solve import solve
       solution_dict = solve(instance_dict, time_limit_s=30)

Runs strictly offline with zero mandatory external dependencies, enforces hard
wall-clock safety margins, performs independent feasibility verification before
writing JSON output, and uses atomic file writes to guarantee valid output.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import platform
import sys
import tempfile
from typing import Any, Dict, Optional, Sequence

from frontier_or_kit import __version__
from frontier_or_kit.alns import ALNSEngine
from frontier_or_kit.benchmarks import load_problem_from_dict
from frontier_or_kit.evolver import HyperparameterGenome
from frontier_or_kit.milp_bridge import detect_available_solvers
from frontier_or_kit.types import SolverConfig


def solve(
    instance: Dict[str, Any],
    time_limit_s: float = 30.0,
    problem_slug: Optional[str] = None,
    seed: int = 42,
    selector: str = "ucb1",
    genome: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Solve a supported FrontierOR instance dict and return verified solution JSON dict."""
    if not isinstance(instance, dict):
        raise ValueError("instance must be a JSON object (dict).")

    safe_limit = max(0.05, float(time_limit_s))
    safety_margin = min(1.0, max(0.01, safe_limit * 0.08))
    problem = load_problem_from_dict(instance, slug=problem_slug)

    if genome is not None:
        g = HyperparameterGenome.from_dict(genome)
        cfg = g.to_solver_config(time_limit=safe_limit, seed=seed)
        cfg.safety_margin = safety_margin
    else:
        cfg = SolverConfig(
            time_limit=safe_limit,
            seed=seed,
            selector_mode=selector,
            safety_margin=safety_margin,
        )

    engine = ALNSEngine(cfg)
    result = engine.solve(problem)

    payload = problem.serialize_solution(result.best_solution)
    payload["solver_metadata"] = {
        "kit_version": __version__,
        "selector_mode": cfg.selector_mode,
        "initial_objective": round(result.initial_objective, 6),
        "improvement_pct": round(result.improvement_pct, 3),
        "iterations": result.iterations,
        "restarts": result.restarts,
        "reheats": result.reheats,
        "elapsed_seconds": round(result.elapsed_seconds, 4),
    }
    return payload


def _atomic_write_json(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(payload, indent=2)
    fd, tmp_name = tempfile.mkstemp(prefix=".frontieror_", suffix=".tmp", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(text)
            fh.flush()
        os.replace(tmp_name, path)
    except Exception:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        path.write_text(text, encoding="utf-8")


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="FrontierOR Challenge Main Track sandbox solver entrypoint."
    )
    parser.add_argument("--problem", help="Problem slug (e.g. cvrptw, jssp, mdbp, qap).")
    parser.add_argument("--instance", help="Path to input instance JSON.")
    parser.add_argument("--output", help="Path to output solution JSON.")
    parser.add_argument("--time-limit", type=float, default=30.0, help="Wall-clock limit in seconds.")
    parser.add_argument(
        "--selector",
        default="ucb1",
        choices=["ucb1", "thompson", "roulette"],
        help="Adaptive operator selection mode.",
    )
    parser.add_argument("--seed", type=int, default=42, help="Deterministic RNG seed.")
    parser.add_argument(
        "--genome",
        default=None,
        help="Optional path to an evolved HyperparameterGenome JSON file.",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="Print runtime environment and optional solver availability, then exit 0.",
    )
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    if args.check:
        info = {
            "kit_version": __version__,
            "python_version": platform.python_version(),
            "optional_solvers": detect_available_solvers(),
        }
        print(json.dumps(info, indent=2))
        return 0

    if not args.problem or not args.instance or not args.output:
        sys.stderr.write("error: --problem, --instance, and --output are required unless --check is set.\n")
        return 1

    inst_path = Path(args.instance)
    out_path = Path(args.output)
    if not inst_path.exists():
        sys.stderr.write(f"error: instance file not found: {inst_path}\n")
        return 1

    raw_instance = json.loads(inst_path.read_text(encoding="utf-8"))
    genome_data = None
    if args.genome:
        genome_data = json.loads(Path(args.genome).read_text(encoding="utf-8"))

    payload = solve(
        instance=raw_instance,
        time_limit_s=args.time_limit,
        problem_slug=args.problem,
        seed=args.seed,
        selector=args.selector,
        genome=genome_data,
    )
    _atomic_write_json(out_path, payload)
    return 0 if payload.get("feasible", False) else 2


if __name__ == "__main__":
    sys.exit(main())
