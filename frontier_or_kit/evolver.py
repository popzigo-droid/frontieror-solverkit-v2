"""Agentic Algorithm Evolution Harness for FrontierOR SolverKit.

Provides:
1. HyperparameterGenome — evolvable configuration encoding selector policy,
   Simulated Annealing schedule, destroy intensity, ILS patience, and operator priors.
2. AgenticAlgorithmEvolver — deterministic UCB1/evolutionary auto-tuner that discovers
   high-performing solver genomes across training OR instances with zero external APIs.
3. LocalLLMBridge — optional stdlib HTTP bridge to any OpenAI-compatible or local Ollama
   endpoint for Stage 1 / Stage 2 agentic code & hyperparameter proposal generation
   (disabled by default; strictly offline-safe inside network-isolated sandboxes).
"""

from __future__ import annotations

from dataclasses import dataclass, field
import json
import math
import random
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple
import urllib.error
import urllib.request

from frontier_or_kit.alns import ALNSEngine
from frontier_or_kit.types import ProblemAdapter, SolverConfig


@dataclass
class HyperparameterGenome:
    """Evolvable solver genome controlling ALNS + ILS + SA dynamics and operator priors."""

    selector_mode: str = "ucb1"
    ucb_c: float = 1.35
    reaction_factor: float = 0.20
    segment_length: int = 25
    sa_initial_temp_factor: float = 0.035
    sa_cooling_rate: float = 0.9965
    reheat_patience: int = 110
    reheat_multiplier: float = 3.0
    ils_stagnation_limit: int = 220
    destroy_min_frac: float = 0.10
    destroy_max_frac: float = 0.35
    local_search_prob: float = 0.65
    operator_prior_weights: Dict[str, float] = field(default_factory=dict)

    def to_solver_config(self, time_limit: float, seed: int) -> SolverConfig:
        d_min = min(0.60, max(0.05, self.destroy_min_frac))
        d_max = min(0.75, max(d_min + 0.05, self.destroy_max_frac))
        return SolverConfig(
            time_limit=time_limit,
            seed=seed,
            selector_mode=self.selector_mode,
            ucb_c=self.ucb_c,
            reaction_factor=self.reaction_factor,
            segment_length=self.segment_length,
            sa_initial_temp_factor=self.sa_initial_temp_factor,
            sa_cooling_rate=self.sa_cooling_rate,
            reheat_patience=self.reheat_patience,
            reheat_multiplier=self.reheat_multiplier,
            ils_stagnation_limit=self.ils_stagnation_limit,
            destroy_min_frac=d_min,
            destroy_max_frac=d_max,
            local_search_prob=self.local_search_prob,
            operator_prior_weights=dict(self.operator_prior_weights),
        )

    def to_dict(self) -> Dict[str, Any]:
        return {
            "selector_mode": self.selector_mode,
            "ucb_c": round(self.ucb_c, 4),
            "reaction_factor": round(self.reaction_factor, 4),
            "segment_length": self.segment_length,
            "sa_initial_temp_factor": round(self.sa_initial_temp_factor, 5),
            "sa_cooling_rate": round(self.sa_cooling_rate, 6),
            "reheat_patience": self.reheat_patience,
            "reheat_multiplier": round(self.reheat_multiplier, 3),
            "ils_stagnation_limit": self.ils_stagnation_limit,
            "destroy_min_frac": round(self.destroy_min_frac, 4),
            "destroy_max_frac": round(self.destroy_max_frac, 4),
            "local_search_prob": round(self.local_search_prob, 4),
            "operator_prior_weights": {
                k: round(v, 4) for k, v in sorted(self.operator_prior_weights.items())
            },
        }

    def mutate(self, rng: random.Random, operator_names: Sequence[str]) -> "HyperparameterGenome":
        """Create a bounded mutated copy of this genome."""
        child = HyperparameterGenome(
            selector_mode=self.selector_mode,
            ucb_c=self.ucb_c,
            reaction_factor=self.reaction_factor,
            segment_length=self.segment_length,
            sa_initial_temp_factor=self.sa_initial_temp_factor,
            sa_cooling_rate=self.sa_cooling_rate,
            reheat_patience=self.reheat_patience,
            reheat_multiplier=self.reheat_multiplier,
            ils_stagnation_limit=self.ils_stagnation_limit,
            destroy_min_frac=self.destroy_min_frac,
            destroy_max_frac=self.destroy_max_frac,
            local_search_prob=self.local_search_prob,
            operator_prior_weights=dict(self.operator_prior_weights),
        )

        if rng.random() < 0.25:
            child.selector_mode = rng.choice(["ucb1", "thompson", "roulette"])
        if rng.random() < 0.45:
            child.ucb_c = min(3.0, max(0.25, child.ucb_c * math.exp(rng.gauss(0.0, 0.25))))
        if rng.random() < 0.35:
            child.reaction_factor = min(0.65, max(0.05, child.reaction_factor + rng.gauss(0.0, 0.08)))
        if rng.random() < 0.35:
            child.segment_length = max(10, min(80, int(round(child.segment_length + rng.randint(-8, 8)))))
        if rng.random() < 0.45:
            child.sa_initial_temp_factor = min(
                0.15, max(0.005, child.sa_initial_temp_factor * math.exp(rng.gauss(0.0, 0.35)))
            )
        if rng.random() < 0.40:
            # Mutate cooling rate in log(1-r) space for smooth control near 1.0.
            gap = max(1e-4, 1.0 - child.sa_cooling_rate)
            gap = min(0.04, max(0.0005, gap * math.exp(rng.gauss(0.0, 0.35))))
            child.sa_cooling_rate = 1.0 - gap
        if rng.random() < 0.35:
            child.reheat_patience = max(30, min(350, child.reheat_patience + rng.randint(-30, 30)))
        if rng.random() < 0.35:
            child.ils_stagnation_limit = max(
                60, min(600, child.ils_stagnation_limit + rng.randint(-50, 50))
            )
        if rng.random() < 0.45:
            child.destroy_min_frac = min(0.30, max(0.06, child.destroy_min_frac + rng.gauss(0.0, 0.04)))
            child.destroy_max_frac = min(
                0.60, max(child.destroy_min_frac + 0.08, child.destroy_max_frac + rng.gauss(0.0, 0.06))
            )
        if rng.random() < 0.40:
            child.local_search_prob = min(1.0, max(0.20, child.local_search_prob + rng.gauss(0.0, 0.15)))

        # Mutate operator prior weights so high-yield operators get preferred warm-starts.
        for name in operator_names:
            cur = child.operator_prior_weights.get(name, 1.0)
            if rng.random() < 0.40:
                cur = min(5.0, max(0.2, cur * math.exp(rng.gauss(0.0, 0.30))))
            child.operator_prior_weights[name] = cur

        return child

    @staticmethod
    def crossover(
        a: "HyperparameterGenome",
        b: "HyperparameterGenome",
        rng: random.Random,
        operator_names: Sequence[str],
    ) -> "HyperparameterGenome":
        """Uniform crossover combining two parent genomes."""
        priors: Dict[str, float] = {}
        for name in operator_names:
            wa = a.operator_prior_weights.get(name, 1.0)
            wb = b.operator_prior_weights.get(name, 1.0)
            priors[name] = 0.5 * (wa + wb) if rng.random() < 0.5 else (wa if rng.random() < 0.5 else wb)
        d_min = a.destroy_min_frac if rng.random() < 0.5 else b.destroy_min_frac
        d_max = a.destroy_max_frac if rng.random() < 0.5 else b.destroy_max_frac
        if d_max < d_min + 0.06:
            d_max = min(0.65, d_min + 0.10)
        return HyperparameterGenome(
            selector_mode=a.selector_mode if rng.random() < 0.5 else b.selector_mode,
            ucb_c=a.ucb_c if rng.random() < 0.5 else b.ucb_c,
            reaction_factor=a.reaction_factor if rng.random() < 0.5 else b.reaction_factor,
            segment_length=a.segment_length if rng.random() < 0.5 else b.segment_length,
            sa_initial_temp_factor=(
                a.sa_initial_temp_factor if rng.random() < 0.5 else b.sa_initial_temp_factor
            ),
            sa_cooling_rate=a.sa_cooling_rate if rng.random() < 0.5 else b.sa_cooling_rate,
            reheat_patience=a.reheat_patience if rng.random() < 0.5 else b.reheat_patience,
            reheat_multiplier=a.reheat_multiplier if rng.random() < 0.5 else b.reheat_multiplier,
            ils_stagnation_limit=(
                a.ils_stagnation_limit if rng.random() < 0.5 else b.ils_stagnation_limit
            ),
            destroy_min_frac=d_min,
            destroy_max_frac=d_max,
            local_search_prob=a.local_search_prob if rng.random() < 0.5 else b.local_search_prob,
            operator_prior_weights=priors,
        )

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "HyperparameterGenome":
        """Safely construct a genome from JSON, ignoring unknown metadata fields and clamping bounds."""
        valid = {
            "selector_mode",
            "ucb_c",
            "reaction_factor",
            "segment_length",
            "sa_initial_temp_factor",
            "sa_cooling_rate",
            "reheat_patience",
            "reheat_multiplier",
            "ils_stagnation_limit",
            "destroy_min_frac",
            "destroy_max_frac",
            "local_search_prob",
            "operator_prior_weights",
        }
        filtered = {k: v for k, v in data.items() if k in valid}
        if filtered.get("selector_mode") not in ("ucb1", "thompson", "roulette"):
            filtered["selector_mode"] = "ucb1"
        g = cls(**filtered)
        g.ucb_c = min(3.0, max(0.1, float(g.ucb_c)))
        g.reaction_factor = min(0.95, max(0.01, float(g.reaction_factor)))
        g.segment_length = max(5, min(200, int(g.segment_length)))
        g.sa_initial_temp_factor = min(0.25, max(0.001, float(g.sa_initial_temp_factor)))
        g.sa_cooling_rate = min(0.9999, max(0.85, float(g.sa_cooling_rate)))
        g.destroy_min_frac = min(0.60, max(0.05, float(g.destroy_min_frac)))
        g.destroy_max_frac = min(0.75, max(g.destroy_min_frac + 0.05, float(g.destroy_max_frac)))
        g.local_search_prob = min(1.0, max(0.0, float(g.local_search_prob)))
        return g


@dataclass
class EvolutionConfig:
    """Budget and population settings for AgenticAlgorithmEvolver."""

    population_size: int = 6
    generations: int = 3
    eval_time_per_instance: float = 0.25
    elite_count: int = 2
    seed: int = 777


@dataclass
class EvolutionReport:
    """Summary of an evolutionary meta-optimization run."""

    problem_name: str
    best_genome: HyperparameterGenome
    best_mean_improvement_pct: float
    default_mean_improvement_pct: float
    evaluations: int
    elapsed_seconds: float
    generation_trace: List[Dict[str, Any]]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "problem_name": self.problem_name,
            "default_mean_improvement_pct": round(self.default_mean_improvement_pct, 3),
            "best_mean_improvement_pct": round(self.best_mean_improvement_pct, 3),
            "evaluations": self.evaluations,
            "elapsed_seconds": round(self.elapsed_seconds, 4),
            "best_genome": self.best_genome.to_dict(),
            "generation_trace": self.generation_trace,
        }


class LocalLLMBridge:
    """Optional offline-safe HTTP bridge for OpenAI-compatible / Ollama local LLM servers.

    Never connects unless explicitly invoked by the caller with a configured endpoint URL.
    """

    def __init__(
        self,
        endpoint_url: Optional[str] = None,
        model: str = "qwen2.5-coder:14b",
        timeout_seconds: float = 15.0,
    ) -> None:
        self.endpoint_url = endpoint_url.strip() if endpoint_url else None
        self.model = model
        self.timeout_seconds = float(timeout_seconds)

    @property
    def enabled(self) -> bool:
        return bool(self.endpoint_url)

    def propose_genome_patch(
        self,
        problem_name: str,
        current_best: HyperparameterGenome,
        telemetry: Sequence[Dict[str, Any]],
    ) -> Optional[Dict[str, Any]]:
        """Request a JSON hyperparameter patch from an external/local LLM endpoint.

        Returns None cleanly on disabled bridge, network isolation, timeout, or parse failure.
        """
        if not self.enabled or not self.endpoint_url:
            return None

        prompt = (
            f"You are tuning an ALNS+ILS+SA solver for '{problem_name}'. "
            f"Current best genome: {json.dumps(current_best.to_dict())}. "
            f"Recent operator telemetry: {json.dumps(list(telemetry)[:8])}. "
            "Reply ONLY with a compact JSON object proposing bounded numeric overrides for "
            "ucb_c, sa_initial_temp_factor, destroy_min_frac, destroy_max_frac, local_search_prob."
        )
        payload = {
            "model": self.model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0.3,
        }
        req = urllib.request.Request(
            self.endpoint_url,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout_seconds) as resp:
                raw = resp.read().decode("utf-8", errors="replace")
            body = json.loads(raw)
            content = body["choices"][0]["message"]["content"]
            start = content.find("{")
            end = content.rfind("}")
            if start == -1 or end == -1 or end <= start:
                return None
            patch = json.loads(content[start : end + 1])
            return patch if isinstance(patch, dict) else None
        except (urllib.error.URLError, TimeoutError, ValueError, KeyError, OSError):
            return None


class AgenticAlgorithmEvolver:
    """Deterministic evolutionary meta-optimizer with UCB1 bandit screening and optional LLM bridge."""

    def __init__(
        self,
        config: Optional[EvolutionConfig] = None,
        llm_bridge: Optional[LocalLLMBridge] = None,
    ) -> None:
        self.config = config or EvolutionConfig()
        self.llm_bridge = llm_bridge

    def evolve(self, training_instances: Sequence[ProblemAdapter]) -> EvolutionReport:
        """Evolve optimal ALNS/ILS hyperparameters and operator priors on training instances."""
        if not training_instances:
            raise ValueError("AgenticAlgorithmEvolver requires at least one training instance.")

        t0 = time.perf_counter()
        cfg = self.config
        rng = random.Random(cfg.seed)
        lead = training_instances[0]
        operator_names = [n for n, _ in lead.destroy_operators()] + [
            n for n, _ in lead.repair_operators()
        ]

        # Seed initial population with diverse selector policies (UCB1, Thompson, Roulette).
        default_genome = HyperparameterGenome(
            selector_mode="ucb1",
            operator_prior_weights={name: 1.0 for name in operator_names},
        )
        population: List[HyperparameterGenome] = [
            default_genome,
            HyperparameterGenome(
                selector_mode="thompson",
                sa_initial_temp_factor=0.05,
                destroy_min_frac=0.12,
                destroy_max_frac=0.40,
                local_search_prob=0.75,
                operator_prior_weights={name: 1.0 for name in operator_names},
            ),
            HyperparameterGenome(
                selector_mode="roulette",
                reaction_factor=0.25,
                destroy_min_frac=0.08,
                destroy_max_frac=0.30,
                local_search_prob=0.80,
                operator_prior_weights={name: 1.0 for name in operator_names},
            ),
        ]
        while len(population) < cfg.population_size:
            parent = population[rng.randrange(len(population))]
            population.append(parent.mutate(rng, operator_names))

        evaluations = 0
        default_score = 0.0
        best_genome = default_genome
        best_score = -1e18
        trace: List[Dict[str, Any]] = []

        for gen in range(cfg.generations):
            scored: List[Tuple[float, HyperparameterGenome, List[Dict[str, Any]]]] = []
            for idx, genome in enumerate(population):
                imps: List[float] = []
                last_stats: List[Dict[str, Any]] = []
                for inst_idx, inst in enumerate(training_instances):
                    eval_seed = cfg.seed + gen * 1009 + inst_idx * 97
                    engine = ALNSEngine(
                        genome.to_solver_config(
                            time_limit=cfg.eval_time_per_instance,
                            seed=eval_seed,
                        )
                    )
                    res = engine.solve(inst)
                    evaluations += 1
                    imps.append(res.improvement_pct if res.feasible else -100.0)
                    last_stats = res.destroy_stats + res.repair_stats
                mean_imp = sum(imps) / len(imps)
                if gen == 0 and idx == 0:
                    default_score = mean_imp
                scored.append((mean_imp, genome, last_stats))

            scored.sort(key=lambda x: x[0], reverse=True)
            gen_best_score, gen_best_genome, gen_best_stats = scored[0]

            # Update operator priors directly from observed empirical operator reward (credit assignment).
            adapted_best = HyperparameterGenome(**{**gen_best_genome.__dict__})
            adapted_best.operator_prior_weights = dict(gen_best_genome.operator_prior_weights)
            for st in gen_best_stats:
                op_name = str(st["name"])
                mean_r = float(st.get("mean_reward", 0.0))
                adapted_best.operator_prior_weights[op_name] = min(
                    5.0, max(0.3, 0.6 + 2.5 * mean_r)
                )

            if gen_best_score > best_score:
                best_score = gen_best_score
                best_genome = adapted_best

            trace.append(
                {
                    "generation": gen + 1,
                    "best_improvement_pct": round(gen_best_score, 3),
                    "mean_improvement_pct": round(
                        sum(s for s, _, _ in scored) / len(scored), 3
                    ),
                    "best_selector": gen_best_genome.selector_mode,
                }
            )

            # Build next generation via elitism + crossover + mutation + optional LLM patch.
            elites = [g for _, g, _ in scored[: max(1, cfg.elite_count)]]
            next_pop: List[HyperparameterGenome] = [best_genome] + elites[1:]

            if self.llm_bridge and self.llm_bridge.enabled:
                patch = self.llm_bridge.propose_genome_patch(
                    lead.name, best_genome, gen_best_stats
                )
                if patch:
                    llm_child = best_genome.mutate(rng, operator_names)
                    bounds = {
                        "ucb_c": (0.10, 3.0),
                        "sa_initial_temp_factor": (0.001, 0.25),
                        "destroy_min_frac": (0.05, 0.55),
                        "destroy_max_frac": (0.12, 0.75),
                        "local_search_prob": (0.05, 1.0),
                    }
                    for key, (lo, hi) in bounds.items():
                        val = patch.get(key)
                        if isinstance(val, (int, float)) and math.isfinite(val):
                            setattr(llm_child, key, min(hi, max(lo, float(val))))
                    if llm_child.destroy_max_frac < llm_child.destroy_min_frac + 0.05:
                        llm_child.destroy_max_frac = min(0.75, llm_child.destroy_min_frac + 0.08)
                    next_pop.append(llm_child)

            while len(next_pop) < cfg.population_size:
                if len(elites) >= 2 and rng.random() < 0.45:
                    p1, p2 = rng.sample(elites, 2)
                    child = HyperparameterGenome.crossover(p1, p2, rng, operator_names).mutate(
                        rng, operator_names
                    )
                else:
                    parent = elites[rng.randrange(len(elites))]
                    child = parent.mutate(rng, operator_names)
                next_pop.append(child)
            population = next_pop[: cfg.population_size]

        return EvolutionReport(
            problem_name=lead.name,
            best_genome=best_genome,
            best_mean_improvement_pct=best_score,
            default_mean_improvement_pct=default_score,
            evaluations=evaluations,
            elapsed_seconds=time.perf_counter() - t0,
            generation_trace=trace,
        )
