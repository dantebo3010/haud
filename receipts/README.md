# Receipts

Every number in the README and `docs/` comes from a file here; the command
that regenerates it is in [CLAIMS.md](../CLAIMS.md).

| Directory | What | Produced by |
|---|---|---|
| [`llm/`](llm) | LLM planner on WarehouseSafe, with and without haud: `runs.jsonl` (task x condition), `calls.jsonl` (every prompt and reply), `meta.json` (pins), `summary.md` | `experiments/llm_planner.py`, `experiments/summarize_llm.py` |
| [`rl/`](rl) | Q-learning on the hazard grid, with and without haud: `runs.csv` (seed x condition), `curves.csv` (per episode), `synthesis.json` (Clingo tables), `demo_episodes.json` (recorded episodes for the demo), `table.md`, `meta.json` | `experiments/rl_shield.py` |
| [`timings/`](timings) | lookup latency and synthesis time (Rust), per-step cost of the Python wrapper | `examples/latency_bench.rs`, `experiments/wrapper_overhead.py` |
| [`port/`](port) | the warehouse port checked step by step against rus | `experiments/check_against_rus.py` |
