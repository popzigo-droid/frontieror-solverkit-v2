"""Comprehensive unit, feasibility, determinism, evolution, and sandbox CLI test suite."""

from __future__ import annotations

import json
from pathlib import Path
import random
import subprocess
import sys
import tempfile
import unittest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from frontier_or_kit.alns import ALNSEngine, AdaptiveOperatorSelector
from frontier_or_kit.benchmarks import (
    CVRPTWProblem,
    JSSPProblem,
    MDBPProblem,
    QAPProblem,
    build_benchmark_problem,
    load_problem_from_dict,
)
from frontier_or_kit.evolver import (
    AgenticAlgorithmEvolver,
    EvolutionConfig,
    HyperparameterGenome,
    LocalLLMBridge,
)
from frontier_or_kit.run_benchmark import run_suite
from frontier_or_kit.types import SolverConfig


class TestAdaptiveOperatorSelector(unittest.TestCase):
    def test_01_ucb1_warm_starts_and_prefers_high_reward_operator(self) -> None:
        sel = AdaptiveOperatorSelector(["op_a", "op_b", "op_c"], mode="ucb1", ucb_c=0.4)
        rng = random.Random(11)
        first_three = []
        for _ in range(3):
            idx = sel.select(rng)
            first_three.append(idx)
            sel.update(idx, "best" if idx == 1 else "reject", 0.05 if idx == 1 else 0.0)
        self.assertEqual(sorted(first_three), [0, 1, 2])
        for _ in range(40):
            idx = sel.select(rng)
            sel.update(idx, "best" if idx == 1 else "reject", 0.05 if idx == 1 else 0.0)
        self.assertGreater(sel.stats[1].uses, sel.stats[0].uses)
        self.assertGreater(sel.stats[1].uses, sel.stats[2].uses)

    def test_02_thompson_mode_selects_and_updates_beta_parameters(self) -> None:
        sel = AdaptiveOperatorSelector(["op_0", "op_1"], mode="thompson")
        rng = random.Random(22)
        for _ in range(30):
            idx = sel.select(rng)
            sel.update(idx, "improve" if idx == 0 else "reject", 0.02)
        self.assertGreater(sel.stats[0].alpha, sel.stats[1].alpha)
        self.assertGreater(sel.stats[1].beta, sel.stats[0].beta)

    def test_03_roulette_mode_updates_segment_weights(self) -> None:
        sel = AdaptiveOperatorSelector(
            ["op_0", "op_1"], mode="roulette", segment_length=10, reaction_factor=0.4
        )
        rng = random.Random(33)
        for _ in range(35):
            idx = sel.select(rng)
            sel.update(idx, "best" if idx == 0 else "reject", 0.1)
        self.assertGreater(sel.stats[0].weight, sel.stats[1].weight)

    def test_04_invalid_selector_mode_raises(self) -> None:
        with self.assertRaises(ValueError):
            AdaptiveOperatorSelector(["a"], mode="invalid_mode")


class TestCVRPTWBenchmark(unittest.TestCase):
    def test_05_cvrptw_baseline_and_alns_improve_feasibly(self) -> None:
        prob = CVRPTWProblem.generate(n_customers=35, seed=105)
        res = ALNSEngine(SolverConfig(time_limit=0.8, seed=7, selector_mode="ucb1")).solve(prob)
        self.assertTrue(res.feasible, msg=f"Violations: {res.violations}")
        self.assertEqual(res.violations, ())
        self.assertLess(res.best_objective, res.initial_objective)
        self.assertGreater(res.improvement_pct, 5.0)

    def test_06_cvrptw_verifier_catches_capacity_and_missing_violations(self) -> None:
        prob = CVRPTWProblem.generate(n_customers=15, seed=106)
        # Put all customers in one route => guaranteed capacity & time window violations.
        bad_overload = [list(range(1, 16))]
        ver1 = prob.verify(bad_overload)
        self.assertFalse(ver1.feasible)
        self.assertTrue(any("capacity" in v or "due" in v for v in ver1.violations))

        # Missing customer + duplicate customer
        bad_dup = [[1, 1], [2, 3]]
        ver2 = prob.verify(bad_dup)
        self.assertFalse(ver2.feasible)
        self.assertTrue(any("Missing" in v for v in ver2.violations))
        self.assertTrue(any("Duplicate" in v for v in ver2.violations))


class TestJSSPBenchmark(unittest.TestCase):
    def test_07_jssp_baseline_and_alns_improve_feasibly(self) -> None:
        prob = JSSPProblem.generate(n_jobs=10, n_machines=8, seed=207)
        res = ALNSEngine(SolverConfig(time_limit=0.8, seed=9, selector_mode="thompson")).solve(prob)
        self.assertTrue(res.feasible, msg=f"Violations: {res.violations}")
        self.assertEqual(res.violations, ())
        self.assertLess(res.best_objective, res.initial_objective)
        self.assertGreater(res.improvement_pct, 2.0)

    def test_08_jssp_verifier_rejects_corrupted_job_counts(self) -> None:
        prob = JSSPProblem.generate(n_jobs=5, n_machines=4, seed=208)
        bad_seq = [0] * prob.n_ops
        ver = prob.verify(bad_seq)
        self.assertFalse(ver.feasible)
        self.assertGreater(len(ver.violations), 0)

    def test_09_jssp_schedule_json_has_no_machine_overlaps(self) -> None:
        prob = JSSPProblem.generate(n_jobs=6, n_machines=5, seed=209)
        res = ALNSEngine(SolverConfig(time_limit=0.4, seed=12)).solve(prob)
        payload = prob.serialize_solution(res.best_solution)
        self.assertTrue(payload["feasible"])
        self.assertEqual(len(payload["schedule"]), prob.n_ops)
        self.assertEqual(payload["objective_value"], max(op["end"] for op in payload["schedule"]))


class TestMDBPBenchmark(unittest.TestCase):
    def test_10_mdbp_baseline_and_alns_reduce_bin_count_feasibly(self) -> None:
        prob = MDBPProblem.generate(n_items=90, n_dims=3, seed=310)
        res = ALNSEngine(SolverConfig(time_limit=0.8, seed=14, selector_mode="ucb1")).solve(prob)
        self.assertTrue(res.feasible, msg=f"Violations: {res.violations}")
        self.assertEqual(res.violations, ())
        self.assertLess(res.best_objective, res.initial_objective)
        self.assertGreater(res.improvement_pct, 5.0)

    def test_11_mdbp_verifier_catches_dimension_overflow_and_missing_item(self) -> None:
        prob = MDBPProblem.generate(n_items=20, n_dims=3, seed=311)
        bad_overflow = [list(range(20))]
        ver1 = prob.verify(bad_overflow)
        self.assertFalse(ver1.feasible)
        self.assertTrue(any("capacity" in v for v in ver1.violations))

        bad_missing = [[i] for i in range(19)]
        ver2 = prob.verify(bad_missing)
        self.assertFalse(ver2.feasible)
        self.assertTrue(any("Missing" in v for v in ver2.violations))


class TestQAPBenchmark(unittest.TestCase):
    def test_12_qap_swap_delta_matches_exact_full_objective(self) -> None:
        # Test on both symmetric and asymmetric flow/distance matrices.
        rng = random.Random(412)
        n = 14
        flow = [[float(rng.randint(0, 20)) if i != j else 0.0 for j in range(n)] for i in range(n)]
        dist = [[float(rng.randint(1, 15)) if i != j else 0.0 for j in range(n)] for i in range(n)]
        prob = QAPProblem(flow=flow, dist=dist)
        perm = list(range(n))
        rng.shuffle(perm)
        base_obj = prob.objective(perm)
        for _ in range(50):
            i, j = rng.sample(range(n), 2)
            delta = prob.swap_delta(perm, i, j)
            cand = list(perm)
            cand[i], cand[j] = cand[j], cand[i]
            exact_delta = prob.objective(cand) - base_obj
            self.assertAlmostEqual(delta, exact_delta, places=6)

    def test_13_qap_baseline_and_alns_improve_feasibly(self) -> None:
        prob = QAPProblem.generate(n=24, seed=413)
        res = ALNSEngine(SolverConfig(time_limit=0.8, seed=19, selector_mode="roulette")).solve(prob)
        self.assertTrue(res.feasible, msg=f"Violations: {res.violations}")
        self.assertEqual(res.violations, ())
        self.assertLess(res.best_objective, res.initial_objective)
        self.assertGreater(res.improvement_pct, 10.0)

    def test_14_qap_verifier_rejects_non_bijection(self) -> None:
        prob = QAPProblem.generate(n=10, seed=414)
        ver = prob.verify([0, 0, 2, 3, 4, 5, 6, 7, 8, 9])
        self.assertFalse(ver.feasible)
        self.assertTrue(any("bijection" in v for v in ver.violations))


class TestDeterminismAndEngine(unittest.TestCase):
    def test_15_alns_fixed_iterations_is_deterministic_under_seed(self) -> None:
        prob = QAPProblem.generate(n=18, seed=515)
        cfg1 = SolverConfig(time_limit=10.0, max_iterations=45, seed=1234, selector_mode="ucb1")
        cfg2 = SolverConfig(time_limit=10.0, max_iterations=45, seed=1234, selector_mode="ucb1")
        r1 = ALNSEngine(cfg1).solve(prob)
        r2 = ALNSEngine(cfg2).solve(prob)
        self.assertEqual(r1.best_objective, r2.best_objective)
        self.assertEqual(r1.best_solution, r2.best_solution)
        self.assertEqual(r1.iterations, 45)
        self.assertEqual(r2.iterations, 45)

    def test_16_instance_json_round_trip_for_all_four_families(self) -> None:
        for slug in ("cvrptw", "jssp", "mdbp", "qap"):
            prob = build_benchmark_problem(slug, seed=616)
            data = prob.to_instance_dict()
            reloaded = load_problem_from_dict(data)
            self.assertEqual(reloaded.name, slug)
            rng = random.Random(1)
            sol = reloaded.initial_solution(rng)
            ver = reloaded.verify(sol)
            self.assertTrue(ver.feasible, msg=f"{slug} failed after round-trip: {ver.violations}")


class TestEvolverAndSandboxCLI(unittest.TestCase):
    def test_17_genome_mutation_and_crossover_stay_within_bounds(self) -> None:
        ops = ["d1", "d2", "r1", "r2"]
        rng = random.Random(717)
        g1 = HyperparameterGenome(operator_prior_weights={k: 1.0 for k in ops})
        g2 = g1.mutate(rng, ops)
        g3 = HyperparameterGenome.crossover(g1, g2, rng, ops)
        self.assertIn(g3.selector_mode, ("ucb1", "thompson", "roulette"))
        self.assertGreater(g3.destroy_max_frac, g3.destroy_min_frac)
        self.assertGreater(g3.sa_cooling_rate, 0.90)
        self.assertLess(g3.sa_cooling_rate, 1.0)

    def test_18_agentic_evolver_runs_and_returns_valid_genome(self) -> None:
        train_inst = QAPProblem.generate(n=18, seed=818)
        evolver = AgenticAlgorithmEvolver(
            config=EvolutionConfig(
                population_size=4, generations=2, eval_time_per_instance=0.15, seed=88
            )
        )
        report = evolver.evolve([train_inst])
        self.assertEqual(report.problem_name, "qap")
        self.assertEqual(report.evaluations, 8)
        self.assertGreater(report.best_mean_improvement_pct, 5.0)
        self.assertEqual(len(report.generation_trace), 2)

    def test_19_local_llm_bridge_is_offline_safe_when_disabled_or_unreachable(self) -> None:
        disabled = LocalLLMBridge(endpoint_url=None)
        self.assertFalse(disabled.enabled)
        self.assertIsNone(disabled.propose_genome_patch("qap", HyperparameterGenome(), []))

        unreachable = LocalLLMBridge(endpoint_url="http://127.0.0.1:1/v1/chat/completions", timeout_seconds=0.2)
        self.assertTrue(unreachable.enabled)
        self.assertIsNone(unreachable.propose_genome_patch("qap", HyperparameterGenome(), []))

    def test_20_sandbox_solve_py_cli_contract_end_to_end(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            for slug, gen_kwargs in (
                ("cvrptw", {"n_customers": 20}),
                ("jssp", {"n_jobs": 6, "n_machines": 5}),
                ("mdbp", {"n_items": 40, "n_dims": 3}),
                ("qap", {"n": 16}),
            ):
                prob = build_benchmark_problem(slug, seed=920, **gen_kwargs)
                in_file = tmp / f"{slug}_in.json"
                out_file = tmp / f"{slug}_out.json"
                in_file.write_text(json.dumps(prob.to_instance_dict()), encoding="utf-8")

                proc = subprocess.run(
                    [
                        sys.executable,
                        str(PROJECT_ROOT / "solve.py"),
                        "--problem",
                        slug,
                        "--instance",
                        str(in_file),
                        "--output",
                        str(out_file),
                        "--time-limit",
                        "0.5",
                        "--seed",
                        "42",
                    ],
                    capture_output=True,
                    text=True,
                    check=False,
                )
                self.assertEqual(proc.returncode, 0, msg=f"solve.py failed for {slug}: {proc.stderr}")
                self.assertTrue(out_file.exists())
                payload = json.loads(out_file.read_text(encoding="utf-8"))
                self.assertTrue(payload["feasible"])
                self.assertIsInstance(payload["objective_value"], (int, float))
                self.assertGreater(payload["solver_metadata"]["iterations"], 0)

    def test_21_benchmark_runner_produces_all_feasible_report(self) -> None:
        report = run_suite(
            problems=["cvrptw", "jssp", "mdbp", "qap"],
            time_limit=0.45,
            selector="ucb1",
            seed=42,
            evolve=False,
        )
        self.assertTrue(report["all_feasible"])
        self.assertEqual(len(report["benchmarks"]), 4)
        self.assertGreater(report["mean_improvement_pct"], 5.0)


class TestV2MathematicalCorrectnessAndEdgeCases(unittest.TestCase):
    def test_22_cvrptw_o1_insertion_matches_exact_route_check(self) -> None:
        prob = CVRPTWProblem.generate(n_customers=30, seed=122)
        rng = random.Random(122)
        routes = prob.initial_solution(rng)
        checked = 0
        for r in routes:
            meta = prob._build_meta(r)
            self.assertIsNotNone(meta)
            base_d = prob._route_feasible_distance(r)
            assert base_d is not None
            for cust in rng.sample(range(1, prob.n_customers + 1), 10):
                if cust in r:
                    continue
                for pos in range(len(r) + 1):
                    fast = prob._insert_delta_o1(r, meta, cust, pos)  # type: ignore[arg-type]
                    trial = r[:pos] + [cust] + r[pos:]
                    exact_d = prob._route_feasible_distance(trial)
                    if exact_d is None:
                        self.assertIsNone(fast, f"False positive insertion on cust={cust} pos={pos}")
                    else:
                        self.assertIsNotNone(fast, f"False negative insertion on cust={cust} pos={pos}")
                        self.assertAlmostEqual(fast, exact_d - base_d, places=6)  # type: ignore[arg-type]
                    checked += 1
        self.assertGreater(checked, 100)

    def test_23_qap_taillard_delta_matrix_exact_after_40_swaps_sym_and_asym(self) -> None:
        for symmetric in (True, False):
            rng = random.Random(223 if symmetric else 224)
            n = 16
            if symmetric:
                flow = [[0.0] * n for _ in range(n)]
                dist = [[0.0] * n for _ in range(n)]
                for i in range(n):
                    for j in range(i + 1, n):
                        f = float(rng.randint(0, 25))
                        d = float(rng.randint(1, 20))
                        flow[i][j] = flow[j][i] = f
                        dist[i][j] = dist[j][i] = d
            else:
                flow = [[float(rng.randint(0, 20)) for _ in range(n)] for _ in range(n)]
                dist = [[float(rng.randint(0, 20)) for _ in range(n)] for _ in range(n)]
            prob = QAPProblem(flow=flow, dist=dist)
            perm = list(range(n))
            rng.shuffle(perm)
            delta = prob._init_delta_matrix(perm)
            cur_obj = prob.objective(perm)
            for _ in range(40):
                i, j = rng.sample(range(n), 2)
                pred_d = delta[i][j]
                prob._apply_swap_and_update_delta(perm, delta, i, j)
                cur_obj += pred_d
                exact_obj = prob.objective(perm)
                self.assertAlmostEqual(cur_obj, exact_obj, places=5)
                # Spot-check full matrix accuracy on a random pair.
                a, b = rng.sample(range(n), 2)
                self.assertAlmostEqual(delta[a][b], prob.swap_delta(perm, a, b), places=5)

    def test_24_jssp_disjunctive_eval_matches_decode_and_roundtrips(self) -> None:
        prob = JSSPProblem.generate(n_jobs=8, n_machines=6, seed=224)
        rng = random.Random(224)
        seq = prob.initial_solution(rng)
        dec_ms, _, _ = prob._decode(seq, track_critical=False)
        mach_seq = prob._seq_to_mach_seq(seq)
        ev = prob._eval_disjunctive(mach_seq)
        self.assertIsNotNone(ev)
        cmax, r, _, _, _, _ = ev  # type: ignore[misc]
        self.assertEqual(cmax, dec_ms)
        rebuilt = prob._mach_seq_to_seq(mach_seq, r)
        ver = prob.verify(rebuilt)
        self.assertTrue(ver.feasible, msg=str(ver.violations))
        self.assertEqual(int(ver.objective_value), cmax)

    def test_25_tiny_edge_case_instances_never_crash_and_stay_feasible(self) -> None:
        tiny_cases = [
            CVRPTWProblem.generate(n_customers=2, seed=1),
            JSSPProblem.generate(n_jobs=2, n_machines=2, seed=2),
            MDBPProblem.generate(n_items=3, n_dims=3, seed=3),
            QAPProblem.generate(n=2, seed=4),
        ]
        for prob in tiny_cases:
            res = ALNSEngine(SolverConfig(time_limit=0.15, seed=7)).solve(prob)
            self.assertTrue(res.feasible, msg=f"{prob.name} failed tiny edge case: {res.violations}")

    def test_26_solve_api_check_and_safe_genome_loading(self) -> None:
        import solve as solve_mod

        prob = QAPProblem.generate(n=14, seed=226)
        payload = solve_mod.solve(
            prob.to_instance_dict(),
            time_limit_s=0.35,
            problem_slug="qap",
            seed=42,
            genome={"selector_mode": "invalid", "ucb_c": 99.0, "extra_meta": "ignored", "destroy_min_frac": 0.5, "destroy_max_frac": 0.2},
        )
        self.assertTrue(payload["feasible"])
        self.assertEqual(payload["solver_metadata"]["kit_version"], "2.0.0")
        self.assertEqual(payload["solver_metadata"]["selector_mode"], "ucb1")

        proc = subprocess.run(
            [sys.executable, str(PROJECT_ROOT / "solve.py"), "--check"],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0)
        info = json.loads(proc.stdout)
        self.assertEqual(info["kit_version"], "2.0.0")
        self.assertIn("optional_solvers", info)

    def test_27_milp_bridge_detects_solvers_and_solves_set_cover_if_scipy_present(self) -> None:
        from frontier_or_kit.milp_bridge import detect_available_solvers, solve_binary_set_cover_scipy

        avail = detect_available_solvers()
        self.assertIn("numpy", avail)
        self.assertIn("highspy", avail)
        if avail["scipy"] and avail["numpy"]:
            # Rows: {0,1,2}. Cols: {0,1} cost 2, {1,2} cost 2, {0,1,2} cost 3 -> optimal = 3.0 (col 2).
            res = solve_binary_set_cover_scipy(
                costs=[2.0, 2.0, 3.0],
                coverage_matrix=[
                    [1, 0, 1],
                    [1, 1, 1],
                    [0, 1, 1],
                ],
                time_limit_s=2.0,
            )
            self.assertIsNotNone(res)
            obj, cols = res  # type: ignore[misc]
            self.assertAlmostEqual(obj, 3.0, places=5)
            self.assertEqual(cols, [2])


if __name__ == "__main__":
    unittest.main(verbosity=2)
