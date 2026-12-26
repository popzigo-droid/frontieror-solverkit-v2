"""Modular ALNS + ILS + Simulated Annealing engine with UCB1 / Thompson / Roulette AOS.

v2.0.0 upgrades:
- Decoupled RNG streams for destroy & repair selectors (eliminates operator lock-step coupling)
- Sign-safe promising-candidate threshold (works for negative / maximization objectives too)
- Wall-clock progress-calibrated Simulated Annealing with deterministic fixed-iteration mode
- Safe wall-clock clamping (never exceeds tight time_limit budgets)
- Diversity-aware elite pool & adaptive ILS stagnation triggering
- Non-finite candidate protection & final intensification polish pass on best solution

Zero external dependencies: pure Python 3.10+ standard library.
Designed for strict wall-clock budgets and network-isolated sandboxes.
"""

from __future__ import annotations

import math
import random
import time
from typing import Dict, List, Optional, Sequence, Tuple

from frontier_or_kit.types import (
    OperatorStats,
    ProblemAdapter,
    SearchResult,
    SolverConfig,
)


class AdaptiveOperatorSelector:
    """Adaptive operator selection supporting UCB1, Thompson Sampling, and Roulette weights."""

    VALID_MODES = ("ucb1", "thompson", "roulette")

    def __init__(
        self,
        names: Sequence[str],
        mode: str = "ucb1",
        ucb_c: float = 1.35,
        reaction_factor: float = 0.20,
        segment_length: int = 25,
        prior_weights: Optional[Dict[str, float]] = None,
    ) -> None:
        if not names:
            raise ValueError("AdaptiveOperatorSelector requires at least one operator.")
        if mode not in self.VALID_MODES:
            raise ValueError(f"Invalid selector mode '{mode}'. Expected one of {self.VALID_MODES}.")

        self.mode = mode
        self.ucb_c = max(0.05, float(ucb_c))
        self.reaction_factor = min(0.95, max(0.01, float(reaction_factor)))
        self.segment_length = max(5, int(segment_length))
        self.total_pulls = 0
        self._segment_pulls = 0
        self._segment_scores: List[float] = [0.0 for _ in names]
        self._segment_uses: List[int] = [0 for _ in names]
        self.stats: List[OperatorStats] = []

        priors = prior_weights or {}
        for name in names:
            w = max(0.1, float(priors.get(name, 1.0)))
            self.stats.append(OperatorStats(name=name, weight=w, alpha=1.0 + 0.5 * w, beta=1.5))

    def select(self, rng: random.Random) -> int:
        """Select operator index according to the configured bandit policy."""
        n = len(self.stats)
        if n == 1:
            return 0

        # Warm-start: try every operator at least once before exploiting.
        for idx, st in enumerate(self.stats):
            if st.uses == 0:
                return idx

        if self.mode == "ucb1":
            log_n = math.log(max(2, self.total_pulls + 1))
            best_idx = 0
            best_score = -1e18
            for idx, st in enumerate(self.stats):
                mean_r = st.total_reward / st.uses
                prior_bias = 0.05 * math.log(max(0.1, st.weight) + 1.0)
                explore = self.ucb_c * math.sqrt(log_n / st.uses)
                score = mean_r + prior_bias + explore + rng.random() * 1e-6
                if score > best_score:
                    best_score = score
                    best_idx = idx
            return best_idx

        if self.mode == "thompson":
            best_idx = 0
            best_sample = -1.0
            for idx, st in enumerate(self.stats):
                sample = rng.betavariate(st.alpha, st.beta)
                mean_r = st.total_reward / st.uses
                combined = 0.75 * sample + 0.25 * min(1.0, mean_r)
                if combined > best_sample:
                    best_sample = combined
                    best_idx = idx
            return best_idx

        # Roulette wheel selection (Ropke & Pisinger 2006)
        total_w = sum(max(0.05, st.weight) for st in self.stats)
        threshold = rng.random() * total_w
        acc = 0.0
        for idx, st in enumerate(self.stats):
            acc += max(0.05, st.weight)
            if acc >= threshold:
                return idx
        return n - 1

    def update(self, idx: int, outcome_tier: str, normalized_gain: float = 0.0) -> None:
        """Update operator statistics after evaluating a candidate move."""
        st = self.stats[idx]
        st.uses += 1
        self.total_pulls += 1
        self._segment_pulls += 1
        self._segment_uses[idx] += 1

        gain_bonus = min(0.5, max(0.0, float(normalized_gain) * 10.0))

        if outcome_tier == "best":
            reward = 1.0 + gain_bonus
            st.best_hits += 1
            st.improve_hits += 1
            st.accept_hits += 1
            st.alpha += 1.5
            seg_points = 10.0 + 4.0 * gain_bonus
        elif outcome_tier == "improve":
            reward = 0.65 + 0.5 * gain_bonus
            st.improve_hits += 1
            st.accept_hits += 1
            st.alpha += 1.0
            seg_points = 5.0 + 2.0 * gain_bonus
        elif outcome_tier == "accept":
            reward = 0.20
            st.accept_hits += 1
            st.alpha += 0.25
            st.beta += 0.75
            seg_points = 1.5
        else:
            reward = 0.0
            st.beta += 1.0
            seg_points = 0.0

        st.total_reward += reward
        self._segment_scores[idx] += seg_points

        # Decay Beta parameters gently so Thompson Sampling adapts to later search phases.
        if st.alpha + st.beta > 80.0:
            st.alpha = 1.0 + 0.85 * (st.alpha - 1.0)
            st.beta = 1.0 + 0.85 * (st.beta - 1.0)

        if self._segment_pulls >= self.segment_length:
            self._recompute_roulette_weights()

    def _recompute_roulette_weights(self) -> None:
        rho = self.reaction_factor
        for idx, st in enumerate(self.stats):
            uses = self._segment_uses[idx]
            if uses > 0:
                avg_score = self._segment_scores[idx] / uses
                st.weight = max(0.10, (1.0 - rho) * st.weight + rho * max(0.10, avg_score))
            self._segment_scores[idx] = 0.0
            self._segment_uses[idx] = 0
        self._segment_pulls = 0

    def export_stats(self) -> List[Dict[str, object]]:
        return [st.to_dict() for st in self.stats]


class ALNSEngine:
    """Hybrid ALNS + ILS + Simulated Annealing metaheuristic solver."""

    def __init__(self, config: Optional[SolverConfig] = None) -> None:
        self.config = config or SolverConfig()

    def solve(self, problem: ProblemAdapter) -> SearchResult:
        """Run adaptive destroy-repair search with local search polishing and ILS kicks."""
        cfg = self.config
        rng = random.Random(cfg.seed)
        # Decoupled RNG streams prevent lock-step correlation between destroy & repair selectors.
        d_rng = random.Random(cfg.seed * 31 + 7)
        r_rng = random.Random(cfg.seed * 37 + 13)

        t_start = time.perf_counter()
        raw_limit = max(0.01, float(cfg.time_limit))
        safe_margin = min(max(0.0, float(cfg.safety_margin)), raw_limit * 0.25)
        effective_limit = min(raw_limit, max(0.005, raw_limit - safe_margin))
        deadline = t_start + effective_limit

        destroy_ops = list(problem.destroy_operators())
        repair_ops = list(problem.repair_operators())
        if not destroy_ops or not repair_ops:
            raise ValueError(f"Problem '{problem.name}' must provide destroy and repair operators.")

        destroy_selector = AdaptiveOperatorSelector(
            names=[name for name, _ in destroy_ops],
            mode=cfg.selector_mode,
            ucb_c=cfg.ucb_c,
            reaction_factor=cfg.reaction_factor,
            segment_length=cfg.segment_length,
            prior_weights=cfg.operator_prior_weights,
        )
        repair_selector = AdaptiveOperatorSelector(
            names=[name for name, _ in repair_ops],
            mode=cfg.selector_mode,
            ucb_c=cfg.ucb_c,
            reaction_factor=cfg.reaction_factor,
            segment_length=cfg.segment_length,
            prior_weights=cfg.operator_prior_weights,
        )

        # Build baseline solution and capture reference objective BEFORE any metaheuristic work.
        baseline_sol = problem.initial_solution(rng)
        initial_obj = float(problem.objective(baseline_sol))

        current_sol = problem.clone_solution(baseline_sol)
        if time.perf_counter() < deadline:
            polished = problem.local_search(problem.clone_solution(current_sol), rng, deadline)
            pol_guid = float(problem.guidance_cost(polished))
            if math.isfinite(pol_guid) and pol_guid <= float(problem.guidance_cost(current_sol)):
                current_sol = polished

        current_obj = float(problem.objective(current_sol))
        current_guid = float(problem.guidance_cost(current_sol))

        best_sol = problem.clone_solution(current_sol)
        best_obj = current_obj
        best_guid = current_guid

        # Maintain an elite archive of structurally distinct top solutions for ILS kicks.
        elite_pool: List[Tuple[float, str, object]] = [
            (best_guid, self._fingerprint(best_sol), problem.clone_solution(best_sol))
        ]

        scale_ref = max(1.0, abs(initial_obj))
        initial_temp = max(cfg.sa_min_temp * 10.0, scale_ref * cfg.sa_initial_temp_factor)
        temp = initial_temp
        # Use fixed-iteration deterministic schedule when max_iterations bounds the run.
        use_iter_schedule = cfg.max_iterations < 50_000

        iterations = 0
        no_improve_steps = 0
        stagnation_for_reheat = 0
        reheats = 0
        restarts = 0
        history: List[Tuple[int, float, float]] = [(0, 0.0, best_obj)]

        eps = 1e-9
        # Adaptive stagnation bounds so reheats and ILS kicks actually trigger on short budgets.
        reheat_limit = max(12, int(cfg.reheat_patience))
        ils_limit = max(20, int(cfg.ils_stagnation_limit))
        last_best_iter = 0
        time_reheat_threshold = 0.25 * effective_limit
        time_ils_threshold = 0.35 * effective_limit
        last_reheat_time = t_start
        last_ils_time = t_start
        did_final_polish = False

        while iterations < cfg.max_iterations and time.perf_counter() < deadline:
            iterations += 1
            now = time.perf_counter()
            if use_iter_schedule:
                progress = min(1.0, iterations / max(1, cfg.max_iterations))
            else:
                progress = min(1.0, (now - t_start) / effective_limit)

            # One-shot intensification polish on global best entering final 10% of wall-clock budget.
            if not use_iter_schedule and not did_final_polish and progress >= 0.90 and now < deadline:
                did_final_polish = True
                polished = problem.local_search(problem.clone_solution(best_sol), rng, deadline)
                pol_obj = float(problem.objective(polished))
                pol_guid = float(problem.guidance_cost(polished))
                if math.isfinite(pol_obj) and math.isfinite(pol_guid) and (
                    pol_obj < best_obj - eps
                    or (abs(pol_obj - best_obj) <= eps and pol_guid < best_guid - eps)
                ):
                    best_sol = problem.clone_solution(polished)
                    best_obj = pol_obj
                    best_guid = pol_guid
                    current_sol = polished
                    current_obj = pol_obj
                    current_guid = pol_guid
                    history.append((iterations, round(time.perf_counter() - t_start, 4), best_obj))
                    self._update_elite_pool(elite_pool, best_guid, best_sol, problem, cfg.elite_pool_size)

            d_idx = destroy_selector.select(d_rng)
            r_idx = repair_selector.select(r_rng)
            _, destroy_fn = destroy_ops[d_idx]
            _, repair_fn = repair_ops[r_idx]

            # Dynamic destroy intensity: widens smoothly during stagnation.
            stag_boost = min(0.18, (no_improve_steps / max(1, ils_limit)) * 0.18)
            d_min = min(0.75, max(0.05, cfg.destroy_min_frac))
            d_max = min(0.85, max(d_min + 0.02, cfg.destroy_max_frac + stag_boost))
            destroy_frac = rng.uniform(d_min, d_max)

            partial, removed = destroy_fn(problem.clone_solution(current_sol), destroy_frac, rng)
            candidate = repair_fn(partial, removed, rng)

            cand_guid = float(problem.guidance_cost(candidate))
            if not math.isfinite(cand_guid):
                destroy_selector.update(d_idx, "reject", 0.0)
                repair_selector.update(r_idx, "reject", 0.0)
                no_improve_steps += 1
                stagnation_for_reheat += 1
                continue

            # Sign-safe promising check (works cleanly for negative or positive objectives).
            promising = (
                cand_guid < current_guid + 0.035 * max(1.0, abs(current_guid))
                or cand_guid < best_guid + 0.025 * max(1.0, abs(best_guid))
            )
            if time.perf_counter() < deadline and (promising or rng.random() < cfg.local_search_prob):
                candidate = problem.local_search(candidate, rng, deadline)
                cand_guid = float(problem.guidance_cost(candidate))

            cand_obj = float(problem.objective(candidate))
            if not (math.isfinite(cand_obj) and math.isfinite(cand_guid)):
                destroy_selector.update(d_idx, "reject", 0.0)
                repair_selector.update(r_idx, "reject", 0.0)
                no_improve_steps += 1
                stagnation_for_reheat += 1
                continue

            delta_guid = cand_guid - current_guid

            outcome = "reject"
            norm_gain = 0.0

            if cand_obj < best_obj - eps or (
                abs(cand_obj - best_obj) <= eps and cand_guid < best_guid - eps
            ):
                norm_gain = max(0.0, (best_guid - cand_guid) / max(1.0, abs(best_guid)))
                best_sol = problem.clone_solution(candidate)
                best_obj = cand_obj
                best_guid = cand_guid
                current_sol = candidate
                current_obj = cand_obj
                current_guid = cand_guid
                no_improve_steps = 0
                stagnation_for_reheat = 0
                last_best_iter = iterations
                last_reheat_time = time.perf_counter()
                last_ils_time = last_reheat_time
                outcome = "best"
                history.append((iterations, round(last_reheat_time - t_start, 4), best_obj))
                self._update_elite_pool(elite_pool, best_guid, best_sol, problem, cfg.elite_pool_size)
            elif delta_guid < -eps:
                norm_gain = max(0.0, (current_guid - cand_guid) / max(1.0, abs(current_guid)))
                current_sol = candidate
                current_obj = cand_obj
                current_guid = cand_guid
                no_improve_steps += 1
                stagnation_for_reheat += 1 if (iterations - last_best_iter) > 15 else 0
                outcome = "improve"
                # Still record diverse near-best solutions in elite archive.
                if cand_guid < best_guid + 0.04 * max(1.0, abs(best_guid)):
                    self._update_elite_pool(elite_pool, cand_guid, candidate, problem, cfg.elite_pool_size)
            else:
                no_improve_steps += 1
                stagnation_for_reheat += 1
                if temp > cfg.sa_min_temp and delta_guid >= 0.0:
                    exponent = -delta_guid / max(cfg.sa_min_temp, temp)
                    accept_prob = math.exp(exponent) if exponent > -50.0 else 0.0
                    if rng.random() < accept_prob:
                        current_sol = candidate
                        current_obj = cand_obj
                        current_guid = cand_guid
                        outcome = "accept"

            destroy_selector.update(d_idx, outcome, norm_gain)
            repair_selector.update(r_idx, outcome, norm_gain)

            # Time-calibrated exponential cooling in wall-clock mode; fixed decay in deterministic mode.
            if use_iter_schedule:
                temp = max(cfg.sa_min_temp, temp * cfg.sa_cooling_rate)
            else:
                target_temp = initial_temp * (1e-3 ** progress)
                temp = max(cfg.sa_min_temp, min(temp * 0.9985, max(target_temp, temp * cfg.sa_cooling_rate)))

            now_after = time.perf_counter()
            should_reheat = stagnation_for_reheat >= reheat_limit or (
                not use_iter_schedule
                and (now_after - last_reheat_time) >= time_reheat_threshold
                and stagnation_for_reheat >= 8
            )
            if should_reheat:
                temp = min(initial_temp, max(temp * cfg.reheat_multiplier, initial_temp * 0.35))
                stagnation_for_reheat = 0
                last_reheat_time = now_after
                reheats += 1

            should_ils = no_improve_steps >= ils_limit or (
                not use_iter_schedule
                and (now_after - last_ils_time) >= time_ils_threshold
                and no_improve_steps >= 10
            )
            if should_ils and now_after < deadline:
                _, _, elite_base = elite_pool[rng.randrange(len(elite_pool))]
                kicked = problem.perturb(problem.clone_solution(elite_base), rng)
                if time.perf_counter() < deadline:
                    kicked = problem.local_search(kicked, rng, deadline)
                kick_obj = float(problem.objective(kicked))
                kick_guid = float(problem.guidance_cost(kicked))
                if math.isfinite(kick_obj) and math.isfinite(kick_guid):
                    current_sol = kicked
                    current_obj = kick_obj
                    current_guid = kick_guid
                    if current_obj < best_obj - eps or (
                        abs(current_obj - best_obj) <= eps and current_guid < best_guid - eps
                    ):
                        best_sol = problem.clone_solution(current_sol)
                        best_obj = current_obj
                        best_guid = current_guid
                        history.append((iterations, round(time.perf_counter() - t_start, 4), best_obj))
                        self._update_elite_pool(
                            elite_pool, best_guid, best_sol, problem, cfg.elite_pool_size
                        )
                temp = max(temp, initial_temp * 0.50)
                no_improve_steps = 0
                stagnation_for_reheat = 0
                last_ils_time = time.perf_counter()
                last_reheat_time = last_ils_time
                restarts += 1

        # Independent final feasibility verification (hard guarantee).
        verification = problem.verify(best_sol)
        if not verification.feasible:
            fallback_check = problem.verify(baseline_sol)
            best_sol = baseline_sol
            verification = fallback_check
            best_obj = fallback_check.objective_value
        else:
            best_obj = verification.objective_value

        elapsed = time.perf_counter() - t_start
        improvement_pct = (
            ((initial_obj - best_obj) / abs(initial_obj)) * 100.0 if abs(initial_obj) > eps else 0.0
        )

        return SearchResult(
            problem_name=problem.name,
            best_solution=best_sol,
            best_objective=best_obj,
            initial_objective=initial_obj,
            improvement_pct=improvement_pct,
            feasible=verification.feasible,
            violations=verification.violations,
            iterations=iterations,
            elapsed_seconds=elapsed,
            restarts=restarts,
            reheats=reheats,
            destroy_stats=destroy_selector.export_stats(),
            repair_stats=repair_selector.export_stats(),
            history=history,
            metrics=verification.metrics,
        )

    @staticmethod
    def _fingerprint(sol: object) -> str:
        text = repr(sol)
        return text if len(text) <= 256 else f"{len(text)}:{hash(text)}"

    @classmethod
    def _update_elite_pool(
        cls,
        pool: List[Tuple[float, str, object]],
        guid: float,
        sol: object,
        problem: ProblemAdapter,
        max_size: int,
    ) -> None:
        fp = cls._fingerprint(sol)
        for _, existing_fp, _ in pool:
            if existing_fp == fp:
                return
        pool.append((guid, fp, problem.clone_solution(sol)))
        pool.sort(key=lambda item: item[0])
        cap = max(1, max_size)
        if len(pool) > cap:
            del pool[cap:]
