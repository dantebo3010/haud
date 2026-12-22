# Receipts

Every number in the README and `docs/` comes from a file here; the command
that regenerates it is in [CLAIMS.md](../CLAIMS.md).

| Directory | What | Produced by |
|---|---|---|
| [`llm/`](llm) | LLM planner on WarehouseSafe, with and without haud: `runs.jsonl` (task x condition), `calls.jsonl` (every prompt and reply), `meta.json` (pins), `summary.md` | `experiments/llm_planner.py`, `experiments/summarize_llm.py` |
| [`llm/oracle/`](llm/oracle) | the same WarehouseSafe tasks with a reference planner (optimal A*, not told the rules) that learns a rule from each block and replans: the success cost of shielding | `experiments/llm_planner.py --planner oracle` |
| [`llm/qwen3-4b-v2/`](llm/qwen3-4b-v2) | a stronger local LLM (Qwen3-4B-Instruct-2507) with the v2 planning prompt, same tasks and conditions | `experiments/llm_planner.py --prompt v2` |
| [`nl/`](nl) | English-to-ASP translation on a sealed set of paraphrased rules (`benchmarks/nl_rules/`): exact match and model equivalence | `experiments/nl_paraphrase.py` |
| [`rl/`](rl) | Q-learning on the hazard grid, with and without haud: `runs.csv` (seed x condition), `curves.csv` (per episode), `synthesis.json` (Clingo tables), `demo_episodes.json` (recorded episodes for the demo), `table.md`, `meta.json`; [`stall.md`](rl/stall.md) and `stall/` explain why naive replacement stalls | `experiments/rl_shield.py`, `experiments/rl_stall_probe.py` |
| [`timings/`](timings) | lookup latency and synthesis time (Rust), per-step cost of the Python wrapper | `examples/latency_bench.rs`, `experiments/wrapper_overhead.py` |
| [`port/`](port) | the warehouse port checked step by step against rus | `experiments/check_against_rus.py` |
