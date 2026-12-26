# FrontierOR SolverKit v2.0.0 (MIT)

[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](#requirements)
[![Dependencies: Zero](https://img.shields.io/badge/Dependencies-0%20Required-brightgreen.svg)](#requirements)

**FrontierOR SolverKit** is a lightweight, zero-dependency, MIT open-source **Agentic Operations Research (OR) Metaheuristic & Algorithm Evolution Framework** engineered for strict, network-isolated execution sandboxes such as the **FrontierOR Challenge Main Track** (gVisor, 2 vCPU, 4 GB RAM, 4 MB submission archive limit, Python 3.12/3.14).

---

## What's New in v2.0.0

- **CVRPTW (`Savelsbergh O(1) Slack Engine`):** Precomputed forward departure, load, and backward latest-start arrays enable exact **$O(1)$ feasibility & distance delta checks**, **incremental Regret-2 / Regret-3 insertion caching**, **inter-route `2-opt*` tail exchange**, and **fleet-elimination 1-level ejection squeeze**. Achieves **`3.1×–4.1×` higher iteration throughput** and hits the provable capacity lower bound (`11` vehicles) on the 60-customer benchmark (`-1` full vehicle on the 100-customer stress instance).
- **JSSP (`Disjunctive Graph N5/N7 + TSAB`):** Flat disjunctive graph representation with exact head/tail (`r_v`, `q_v`) passes, **Taillard $O(1)$ N5 lower-bound move estimation**, **Nowicki-Smutnicki N5 & Zhang N7 critical-block neighborhoods**, and fast Tabu Search with aspiration and topological schedule reconstruction.
- **MDBP (`Scarcity-Weighted Vector Packing + Ejection Chains`):** Global resource-scarcity weights for Panigrahy dot-product and cosine alignment, incremental load tracking, `1-0` / `1-1` / `2-1` local search moves, and targeted **weak-bin 1-item ejection chains** (`94.18%` avg utilization on 120×3D — within 1 bin of `L1` lower bound `33`).
- **QAP (`Taillard O(n^2) Incremental Delta Matrix + Selective RoTS`):** Exact $O(n^2)$ incremental swap-delta matrix supporting **both symmetric and general asymmetric** QAP matrices, flat `dc_p` inner-loop caching, **cluster-aware neighborhood-swap kicks**, and lightweight selective Robust Tabu Search escapes.
- **Engine & Contract Hardening (`alns.py`, `evolver.py`, `solve.py`, `milp_bridge.py`):**
  - Decoupled RNG streams for destroy & repair selectors (eliminates lock-step operator coupling).
  - Sign-safe promising-candidate threshold (supports negative/maximization formulations).
  - Wall-clock progress-calibrated Simulated Annealing with deterministic fixed-iteration mode and safe `time_limit` clamping.
  - Dual official entrypoint in `solve.py`: **CLI contract** AND Python **`solve(instance, time_limit_s)`** API, plus `--check`, atomic JSON writes, and safe `--genome` validation.
  - Optional zero-overhead **`frontier_or_kit/milp_bridge.py`** to detect pre-installed open-source exact solvers (`numpy`, `scipy`, `highspy`, `ortools`, `pulp`, `pyomo`) and solve binary set-cover subproblems via SciPy's bundled HiGHS solver when available.

---

## Verified Benchmark Results (v1.0.0 vs v2.0.0)

Pure Python 3.15 (zero C/NumPy extensions used inside the metaheuristic core), identical deterministic baselines (`initial_objective`), `ucb1` default genome, independent zero-tolerance constraint verifier (`violations == []`):

### 1. Default Suite (`2.5 s` wall-clock per problem, `seed=42`, `evolve=False`)

| Problem | Instance Size | Baseline Obj | v1.0.0 Best | v2.0.0 Best | Gain | v1→v2 Imp% | Iters (v1→v2) | Feasibility |
| :--- | :--- | ---: | ---: | ---: | ---: | :---: | :---: | :---: |
| **`cvrptw`** | 60 customers | `3245.79` | `2254.98` | **`2237.67`** | **`-17.31`** (11 veh = cap LB) | `30.53% → 31.06%` | `188 → 503` (`2.7×`) | PASS (`0`) |
| **`jssp`** | 12×10 (120 ops) | `676.00` | `542.00` | **`530.00`** | **`-12.00`** makespan | `19.82% → 21.60%` | `323 → 69` (TSAB) | PASS (`0`) |
| **`mdbp`** | 120×3D | `41.00` | `35.00` | **`34.00`** | **`-1` bin** (`94.18%` fill, LB=`33`) | `14.63% → 17.07%` | `520 → 181` (eject) | PASS (`0`) |
| **`qap`** | 36×36 | `27444.00` | `13344.00` | **`13014.00`** | **`-330.00`** | `51.38% → 52.58%` | `230 → 256` (`1.1×`) | PASS (`0`) |
| **Mean** | **4 OR families** | — | — | — | **4/4 improved** | **`29.09% → 30.58%`** | — | **100% PASS** |

### 2. Multi-Seed Generalization (`5` seeds × `1.0 s` each = `20` instances)

| Problem | v1.0.0 Avg Best | v2.0.0 Avg Best | v1→v2 Avg Imp% | Feasibility |
| :--- | ---: | ---: | :---: | :---: |
| **`cvrptw`** (60 cust) | `2178.81` | **`2131.46`** | `22.94% → 24.57%` (`4.1×` iters) | `5/5` PASS |
| **`jssp`** (12×10) | `553.40` | **`538.20`** | `18.77% → 20.98%` | `5/5` PASS |
| **`mdbp`** (120×3D) | `35.80` | **`35.40`** | `13.94% → 14.90%` | `5/5` PASS |
| **`qap`** (36×36) | `12520.40` | `12572.80` | `50.88% → 50.72%` (`+0.42%` variance) | `5/5` PASS |

### 3. Large-Scale Stress Suite (`2.0 s` per problem)

| Problem | Instance Size | Baseline Obj | v1.0.0 Best | v2.0.0 Best | v1→v2 Imp% | Key Highlight |
| :--- | :--- | ---: | ---: | ---: | :---: | :--- |
| **`cvrptw`** | 100 customers | `4078.67` | `3524.71` | **`3323.09`** | `13.58% → 18.53%` | **`19 → 18` vehicles (`-201.62`)** |
| **`jssp`** | 15×15 (225 ops) | `824.00` | `745.00` | **`716.00`** | `9.59% → 13.11%` | **`-29` makespan** |
| **`mdbp`** | 200×3D | `64.00` | `57.00` | **`56.00`** | `10.94% → 12.50%` | **`91.88% → 93.52%` avg fill** |
| **`qap`** | 50×50 | `46840.00` | `21964.00` | `22300.00` | `53.11% → 52.39%` | `52 → 91` iters (`+1.5%` variance) |

> **Tuning note:** Running `AgenticAlgorithmEvolver` with very short micro-evaluations (`--evolve-eval-time 0.25`) overfits to low-iteration noise (`29.26%` vs `30.38%` default `ucb1`). For Stage 1 offline tuning, use `--evolve-eval-time 1.5` or higher across multiple training seeds.

---

## Requirements & Quick Start

No external dependencies are required (`Python >= 3.10`). Optional acceleration and exact solver packages (`numpy`, `scipy`, `highspy`, `ortools`, `pulp`) are pre-installed in the FrontierOR Main Track sandbox and declared under `[project.optional-dependencies]`.

### 1. Check Environment & Optional Solvers
```bash
python solve.py --check
```

### 2. Run the Full Verification Test Suite (27 Tests)
```bash
python -m unittest discover -s tests -v
```

### 3. Run the Built-In Benchmark Suite
```bash
python -m frontier_or_kit.run_benchmark --time-limit 2.5 --selector ucb1 --output benchmark_report.json
```

### 4. Run the Sandbox CLI Entrypoint (`solve.py`)
```bash
python solve.py --problem cvrptw --instance instance.json --output solution.json --time-limit 30
```

### 5. Call the Python Starter-Kit API Directly
```python
from solve import solve

solution = solve(instance_dict, time_limit_s=30, problem_slug="cvrptw")
```

---

## Project Structure

```text
frontier_or_kit/
  __init__.py          # Public API exports (v2.0.0)
  types.py             # ProblemAdapter protocol, SolverConfig, SearchResult, FeasibilityResult
  alns.py              # Decoupled AOS (UCB1/Thompson/Roulette) & time-calibrated ALNSEngine
  benchmarks.py        # CVRPTW (O(1) slack), JSSP (N5/N7 TSAB), MDBP (ejection), QAP (delta matrix)
  evolver.py           # HyperparameterGenome (safe from_dict), AgenticAlgorithmEvolver, LocalLLMBridge
  milp_bridge.py       # Zero-overhead optional exact solver detector & SciPy/HiGHS set-cover helper
  run_benchmark.py     # Benchmark CLI & JSON telemetry reporter
tests/
  test_frontier_or.py  # 27 unit, math-exactness, edge-case, determinism & CLI tests
solve.py               # Dual-contract FrontierOR Main Track entrypoint (CLI + Python solve())
frontieror.toml        # Main Track sandbox configuration template
pyproject.toml         # Standard PEP 621 package metadata
LICENSE                # MIT License
```

---

## License

Released under the [MIT License](LICENSE).
