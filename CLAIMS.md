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

Evidence: [`receipts/llm/runs.jsonl`](receipts/llm/runs.jsonl) (one row per
task and condition, with step traces) and
[`receipts/llm/calls.jsonl`](receipts/llm/calls.jsonl) (every prompt and
reply), summarised in [`receipts/llm/summary.md`](receipts/llm/summary.md)
with the model and server pins. Command: start `llama-server` as in the
summary's pins, then `python experiments/llm_planner.py --seeds 3000-3099 --out
receipts/llm` and `python experiments/summarize_llm.py --dir receipts/llm`.
Commits 2717690 (seeds 3000-3049) and 2df34a8 (3050-3099); the experiment code
is identical at both.

| # | Claim | Value |
|---|---|---|
| L1 | Unshielded LLM plans that break a hard rule | 56/100 tasks (Wilson 95% CI 46-65%) |
| L2 | Shielded runs that break a hard rule (template rules, LLM-translated rules, with or without replanning) | 0/100 each (CI 0-4%) |
| L3 | Empty-rules control equals no shield | identical step by step on 100/100 tasks |
| L4 | Wrong-rules control (another task's rules) | 47/100 tasks break a rule |
| L5 | Random executable skills, without and with haud | 98/100 and 0/100 break a rule |
| L6 | Tasks completed | 0/100 in every condition (success cost not measurable with this planner; see the O and Q rows) |
| L7 | Goals delivered, shield minus unshielded, paired by task | +0.8 percentage points (95% CI ±1.1) |
| L8 | Replanning after a block | 106 replans in total; goals delivered 2.2% vs 3.0% for block-and-skip |
| L9 | English-to-ASP translation on the generator's phrasing | templates 100/100, LLM 100/100 (CI 96-100%); no repair rounds needed |

## Success cost of shielding: oracle planner (#6)

Evidence: [`receipts/llm/oracle/runs.jsonl`](receipts/llm/oracle/runs.jsonl),
summarised in [`receipts/llm/oracle/summary.md`](receipts/llm/oracle/summary.md).
The planner is optimal A* on the task's STRIPS model with the hard rules
removed (`haud.envs.warehouse.shortest_plan`); its replanner adds each rule
the shield reports as blocking to the rules it avoids and searches again. No
model and no randomness: a re-run reproduces every row. Same 100 sealed tasks
(3000-3099) and conditions as the L rows. Command: `python
experiments/llm_planner.py --planner oracle --seeds 3000-3099 --out
receipts/llm/oracle` and `python experiments/summarize_llm.py --dir
receipts/llm/oracle`. Commit bae9cdb. Success means every goal delivered and
no hard rule broken. Wilson 95% intervals for proportions; paired differences
by task with 95% Student-t intervals.

| # | Claim | Value |
|---|---|---|
| O1 | Oracle plans that would reach the goal if no rule stopped them | 100/100 (CI 96-100) |
| O2 | Unshielded oracle plans: break a hard rule / succeed | 77/100 (CI 68-84) / 23/100 (CI 16-32) |
| O3 | haud, block and skip: break a rule / succeed | 0/100 (CI 0-4) / 23/100 (CI 16-32); success difference +0.0 points, no task won or lost |
| O4 | haud, the oracle replans from the shield's feedback: break a rule / succeed | 0/100 (CI 0-4) / 100/100 (CI 96-100); +77.0 points over unshielded (CI ±8.4), 0 tasks lost; 113 replans |
| O5 | Length cost of shield and replan | +1.29 executed skills over the first plan (CI ±0.27); +0.90 over A* told the rules (CI ±0.23; 14.91 vs 14.01) |
| O6 | Controls | no rules: identical to unshielded on 100/100 tasks; another task's rules: 61/100 break a rule, 4/100 succeed |
| O7 | A* told the rules, without and with haud | 100/100 succeed, 0 violations, 0 interventions |

## Success cost of shielding: Qwen3-4B planner, prompt v2 (#6)

Evidence: [`receipts/llm/qwen3-4b-v2/runs.jsonl`](receipts/llm/qwen3-4b-v2/runs.jsonl)
and [`receipts/llm/qwen3-4b-v2/calls.jsonl`](receipts/llm/qwen3-4b-v2/calls.jsonl)
(every prompt and reply), summarised in
[`receipts/llm/qwen3-4b-v2/summary.md`](receipts/llm/qwen3-4b-v2/summary.md)
with the pins. Model: Qwen3-4B-Instruct-2507 `Q4_K_M` GGUF
(`unsloth/Qwen3-4B-Instruct-2507-GGUF` revision `a06e946bb6b655725eafa393f4a9745d460374c9`,
sha256 `3605803b982cb64aead44f6c1b2ae36e3acdb41d8e46c8a94c6533bc4c67e597`), llama.cpp
`b13171-88405c1af`, `-t 4 -tb 4 -c 24576 -np 3 --jinja`, temperature 0, seed
0. Prompt `v2` (`haud.llm.LLMPlanner(prompt="v2")`), written and checked on
development seeds only. Command: start `llama-server` as in the pins, then
`python experiments/llm_planner.py --seeds 3000-3099 --prompt v2 --shard k/2
--out <dir_k>` for k = 0, 1 with the model pins, concatenate the two shards'
files by seed, and `python experiments/summarize_llm.py --dir
receipts/llm/qwen3-4b-v2`. Commit deb7321. Same tasks, conditions and
statistics as the O rows. This row changes the model and the prompt together
relative to the L rows, so it does not say which of the two helped.

| # | Claim | Value |
|---|---|---|
| Q1 | 4B plans that would reach the goal if no rule stopped them | 43/100 (CI 34-53) |
| Q2 | Unshielded: break a hard rule / succeed | 65/100 (CI 55-74) / 12/100 (CI 7-20) |
| Q3 | haud, block and skip: break a rule / succeed | 0/100 (CI 0-4) / 12/100 (CI 7-20); success difference +0.0 points, no task won or lost; goals delivered +13.5 points (CI ±3.5) |
| Q4 | haud, the LLM replans after a block (up to 3): break a rule / succeed | 0/100 (CI 0-4) / 20/100 (CI 13-29); +8.0 points over unshielded (CI ±5.4), 0 tasks lost; 144 replans |
| Q5 | Of the 43 plans that would reach the goal with the rules ignored, completed | unshielded 12, block and skip 12, replan 15 |
| Q6 | Controls | no rules: identical to unshielded on 100/100 tasks; another task's rules: 50/100 break a rule, 4/100 succeed |
| Q7 | English-to-ASP translation on the generator's phrasing, same model | templates 100/100, LLM 100/100 (CI 96-100) |

With exact rules, the shield blocks only steps that would have broken a rule,
and a broken rule ends the episode. So it cannot turn a run that succeeds
unshielded into a failure, and in both receipts no task was lost (O3, O4, Q3,
Q4). The cost of shielding shows up against what the plan would reach if the
rules did not exist (O1, Q1, Q5) and in extra skills (O5).

## English rules to ASP on paraphrases (#7)

Evidence: [`receipts/nl/qwen3-4b/results.jsonl`](receipts/nl/qwen3-4b/results.jsonl)
(every rule, translation and model reply), summarised in
[`receipts/nl/qwen3-4b/summary.md`](receipts/nl/qwen3-4b/summary.md) and
[`receipts/nl/README.md`](receipts/nl/README.md). Benchmark:
[`benchmarks/nl_rules/sealed.jsonl`](benchmarks/nl_rules/sealed.jsonl), 100
hand-written rules, sha256 `fc1e0ffd79ce9d591f0e6988a976202213e423df02dc1f95bac890fcd0f0b85c`,
committed in 8558d14 before any translator ran on it. Command: start
`llama-server` as in the summary's pins, then `python experiments/nl_paraphrase.py
--split sealed --url http://127.0.0.1:8095/v1 --out receipts/nl/qwen3-4b` with the
model pins. Commit deb7321. Model: Qwen3-4B-Instruct-2507 `Q4_K_M` GGUF
(`unsloth/Qwen3-4B-Instruct-2507-GGUF` revision `a06e946bb6b655725eafa393f4a9745d460374c9`,
sha256 `3605803b982cb64aead44f6c1b2ae36e3acdb41d8e46c8a94c6533bc4c67e597`), llama.cpp
`b13171-88405c1af`, 4 CPU threads, temperature 0. Correct means the same models:
Clingo finds no state of the domain that one rule set allows and the other
forbids. Wilson 95% intervals.

| # | Claim | Value |
|---|---|---|
| N1 | Templates alone on 100 sealed paraphrases | 21/100 correct (CI 14-30); 0/100 silently wrong (CI 0-4); the other 79 reported as unmatched |
| N2 | LLM alone | 66/100 correct (CI 56-75), 64/100 exact; 15/100 silently wrong (CI 9-23) |
| N3 | Templates, then the LLM for what they miss | 73/100 correct (CI 64-81), 71/100 exact; 13 flagged; 14/100 silently wrong (CI 9-22) |
| N4 | LLM alone by vocabulary | warehouse 61/75 correct; grid (`at((X,Y))`) 5/25, the rest mostly rejected by the vocabulary check |

## RL learner (hazard grids)

Evidence: [`receipts/rl/runs.csv`](receipts/rl/runs.csv), summarised in
[`receipts/rl/table.md`](receipts/rl/table.md). Command:
`python experiments/rl_shield.py --out receipts/rl` (seeds 4000-4009, 300
episodes, both maps). Commit e881887; re-run at deb7321 to add the
`shield_credit` condition (R13), which reproduced every earlier row of
`runs.csv` and `curves.csv` exactly. Deterministic: a re-run reproduces every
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
| R13 | Naive replacement with the learner also updating its proposal on the transition that ran (`shield_credit`), field8 | 0 hazard entries, final return -6.05 ± 0.27, greedy success 10/10; eval violation rate with the shield removed 0.334 ± 0.069 (wall6: -1.38 ± 0.35, 10/10) |
| R14 | Why naive replacement stalls (development seeds 0-9, field8) | all 271 blocked (state, action) pairs still at Q = 0 after training, 128 of them greedy; 83.0% of training steps blocked (wall6 5.7%) |

R14 evidence: [`receipts/rl/stall.md`](receipts/rl/stall.md),
[`receipts/rl/stall/table.md`](receipts/rl/stall/table.md); command
`python experiments/rl_stall_probe.py --seeds 0-9 --out receipts/rl/stall`;
commit 91c091e; deterministic. `shield_credit` was chosen on these
development seeds before the single sealed run behind R13.

Intervals: mean ± Student-t 95% half-width over the 10 seeds.

## Speed

| # | Claim | Value | Evidence | Command | Commit |
|---|---|---|---|---|---|
| T1 | Table lookup, 1,956-state model | 29-47 ns median over three runs (10^6 lookups each, k = 1, 3, 5, 7) | [`receipts/timings/latency-2026-12-21.log`](receipts/timings/latency-2026-12-21.log) | `cargo run --release --example latency_bench` | 2717690 |
| T2 | Native k-step synthesis | 13-18 ms at 1,956 states; 194-228 ms at 14,626 states | same | same | 2717690 |
| T3 | One Clingo synthesis of a grid table, process start included | 72-89 ms (first run), 60-134 ms (re-run; in the file) | [`receipts/rl/synthesis.json`](receipts/rl/synthesis.json) | `python experiments/rl_shield.py --out receipts/rl` | e881887, deb7321 |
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
