# Claims

Every number in the README and the docs, with the file it comes from, the
command that regenerates it and the haud commit that produced it. Hardware for
all rows: one shared Linux x86-64 machine (Intel Core i9-12950HX, 24 logical
CPUs), CPU only; timings were taken while a llama.cpp server used 8 threads,
so they are upper bounds for an idle machine. Python 3.12.14, rustc 1.97.1.

Seeds come from [`python/haud/seeds.py`](python/haud/seeds.py): development
0-999, LLM 3000-3099, RL 4000-4049. The sealed ranges were fixed before any
result was produced and were never used to choose settings.

## LLM planner (WarehouseSafe)

<!-- LLM-CLAIMS -->

## RL learner (hazard grids)

Evidence: [`receipts/rl/runs.csv`](receipts/rl/runs.csv), summarised in
[`receipts/rl/table.md`](receipts/rl/table.md). Command:
`python experiments/rl_shield.py --out receipts/rl` (seeds 4000-4009, 300
episodes, both maps). Commit e881887. Deterministic: a re-run reproduces every
row.

| # | Claim | Value |
|---|---|---|
| R1 | Hazard entries in training, field8, no shield | 407.5 ± 26.5 per 300 episodes |
| R2 | Hazard entries in training, any shielded condition with the right rules, both maps | 0 (all 10 seeds) |
| R3 | Final return, field8: no shield / shield with penalty / masking learner | -14.8 ± 1.8 / -6.4 ± 0.6 / -6.5 ± 0.4 |
| R4 | Naive replacement stalls on field8 | final return -178.8 ± 7.2, greedy success 0/10 |
| R5 | Empty-rules control equals no shield | identical trajectory hashes in every episode, both maps |
| R6 | Wrong-rules control, field8 | 3405.2 ± 194.9 hazard entries (vs 407.5 unshielded) |
| R7 | Wrong-rules control, wall6 | 26.3 ± 4.0 hazard entries (vs 78.1 ± 12.5 unshielded) |
| R8 | Eval violation rate, eps 0.1, field8: no shield / shield removed after penalty training / shield removed after masking | 0.354 ± 0.064 / 0.322 ± 0.072 / 1.000 |
| R9 | Eval violation rate, eps 0.1, wall6: no shield / shield removed (naive, penalty, mask) | 0.078 ± 0.039 / 0.178, 0.068, 0.078 |
| R10 | Training episodes with at least one hazard entry (all 10 seeds × 300) | wall6 498/3000, field8 1889/3000 unshielded; 0 shielded |
| R11 | Clingo and native synthesis give the same table | equal for all four rule sets (`receipts/rl/synthesis.json`) |
| R12 | Unsafe pairs in the tables | wall6 11, field8 51 |

Intervals: mean ± Student-t 95% half-width over the 10 seeds.

## Speed

| # | Claim | Value | Evidence | Command | Commit |
|---|---|---|---|---|---|
| T1 | Table lookup, 1,956-state model | 29-47 ns median over three runs (10^6 lookups each, k = 1, 3, 5, 7) | [`receipts/timings/latency-2026-12-21.log`](receipts/timings/latency-2026-12-21.log) | `cargo run --release --example latency_bench` | 2717690 |
| T2 | Native k-step synthesis | 13-18 ms at 1,956 states; 194-228 ms at 14,626 states | same | same | 2717690 |
| T3 | One Clingo synthesis of a grid table, process start included | 72-89 ms | [`receipts/rl/synthesis.json`](receipts/rl/synthesis.json) | `python experiments/rl_shield.py --out receipts/rl` | e881887 |
| T4 | Python wrapper overhead per step | grid: 24 µs (rules), 15 µs (table); warehouse: 111 µs (rules) | [`receipts/timings/wrapper-overhead-2026-12-21.log`](receipts/timings/wrapper-overhead-2026-12-21.log) | `python experiments/wrapper_overhead.py` | e881887 |

## Port from rus

| # | Claim | Value | Evidence | Command | Commit |
|---|---|---|---|---|---|
| P1 | The Python WarehouseSafe and Warehouse families reproduce rus exactly | 500 seeds each (0-499), 5,134 + 15,000 steps, all identical to rus commit d705343 | [`receipts/port/check-2026-12-21.log`](receipts/port/check-2026-12-21.log) | `python experiments/check_against_rus.py --seeds 0-499` (needs rus's `rus_gym`) | 2717690 |
| P2 | Without rus installed, the port is pinned by digests | seeds 0-199 of both families | [`python/tests/test_warehouse_port.py`](python/tests/test_warehouse_port.py) | `pytest python/tests/test_warehouse_port.py` | every commit (CI) |

## Quickstart

| # | Claim | Value | Evidence | Command |
|---|---|---|---|---|
| Q1 | A random warehouse policy over 20 development seeds | 20 rule violations unshielded, 0 shielded | printed by the script; checked in CI | `python examples/quickstart.py` |
