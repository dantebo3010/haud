<p align="center"><img src="docs/assets/banner.svg" alt="A safety shield for any robot policy, from Darg Labs. A robot moves on a grid beside a shield line; each move it proposes into the hazard cells beyond the line is blocked." width="100%"></p>

**A safety shield for any robot policy: RL, LLM planner or VLA.**

[![CI](https://github.com/darg-labs/haud/actions/workflows/ci.yml/badge.svg)](https://github.com/darg-labs/haud/actions/workflows/ci.yml)
[![License: MIT OR Apache-2.0](https://img.shields.io/badge/license-MIT%20OR%20Apache--2.0-blue.svg)](#license)
[![Rust 1.88+](https://img.shields.io/badge/rust-1.88%2B-orange.svg)](Cargo.toml)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-3776ab.svg)](python/pyproject.toml)
[![Release](https://img.shields.io/github/v/release/darg-labs/haud?include_prereleases&sort=semver)](https://github.com/darg-labs/haud/releases)
[![OpenSSF Scorecard](https://api.securityscorecards.dev/projects/github.com/darg-labs/haud/badge)](https://scorecard.dev/viewer/?uri=github.com/darg-labs/haud)

[Quickstart](#quickstart) ·
[Results](#headline-results) ·
[What doesn't work yet](#what-doesnt-work-yet) ·
[Roadmap](ROADMAP.md) ·
[Contributing](#contributing) ·
[Discussions](https://github.com/orgs/darg-labs/discussions)

**At a glance**

- **What it is:** *haud* is Scots for "hold", as in "haud the line". It checks every action before it runs, against rules written as answer-set (ASP) denials or in plain English. Unsafe actions are blocked or replaced, every intervention is reported, and the policy is left alone.
- **Who it is for:** anyone running a robot policy (an RL learner, an LLM planner or a VLA) who wants hard rules enforced outside the policy. A Rust crate with Python bindings and a Gymnasium wrapper.
- **What is measured:** rule violations with and without the shield on sealed seeds, judged by the environment, never by the shield, with two controls each: no rules and wrong rules. Every number is in [CLAIMS.md](CLAIMS.md).
- **Honest limits:** the guarantee is relative to the rules and the world model; there is no physics, results come from toy worlds, and nothing has run on hardware or ROS 2. See [What it does not guarantee](#what-it-does-not-guarantee) and [What doesn't work yet](#what-doesnt-work-yet).

> **Headline result.** Without a shield, a 3B LLM planner broke a hard rule on
> 56 of 100 sealed tasks; with haud it broke none (0/100), whether the rules
> came from templates or from the same LLM translating the English. With no
> rules haud reproduced the unshielded runs step for step; with another task's
> rules 47 tasks still broke a rule. Shielding cost no task: an optimal
> planner not told the rules broke one on 77 of 100 tasks and completed 23;
> with haud, replanning from its feedback, it broke none and completed
> 100/100. A tabular Q-learner on the field8 hazard
> grid entered a hazard 407.5 ± 26.5 times in training without the shield and
> never with it (10 seeds). Receipts:
> [`receipts/llm/summary.md`](receipts/llm/summary.md),
> [`receipts/llm/oracle/summary.md`](receipts/llm/oracle/summary.md),
> [`receipts/rl/README.md`](receipts/rl/README.md); every number is in
> [CLAIMS.md](CLAIMS.md).

![The same Q-learning episode without and with haud: hazard entries in red on the left, moves blocked by the shield in amber on the right](docs/assets/haud-demo.svg)

*A recorded training episode, replayed from
[`receipts/rl/demo_episodes.json`](receipts/rl/demo_episodes.json) by
[`experiments/make_demo.py`](experiments/make_demo.py).*

## Quickstart

```bash
git clone https://github.com/darg-labs/haud && cd haud
pip install ./python            # builds the Rust core (needs a Rust toolchain)
python examples/quickstart.py   # a random warehouse policy, with and without the shield
```

```python
import gymnasium as gym
import haud, haud.envs

env = gym.make("haud/WarehouseSafe-v0")
env = haud.ShieldWrapper(env, ["robot r2 must never enter location depot",   # English
                               ":- carrying(r3,_)."])                       # or ASP
obs, info = env.reset(seed=0)
obs, reward, terminated, truncated, info = env.step(action)
info["haud"]   # proposed, executed, intervened, blocked_rules, violation, counters
```

Rust: `cargo run --example grid_shield`; table synthesis by Clingo needs
`pip install clingo` and `CLINGO_PATH=$PWD/tools/clingo`.

## Headline results

Two experiments on CPU, with sealed seeds fixed before the runs, and two
controls each: a shield with **no rules** (must equal no shield) and a shield
with the **wrong rules** (same kind and number of rules, wrong content).
Violations are always judged by the environment, never by the shield.

**LLM planner** (Qwen2.5-3B-Instruct Q4_K_M on llama.cpp, temperature 0) on
the WarehouseSafe tasks, whose two hard rules per task are given to the model
in English. Full table, pins and every prompt and reply:
[`receipts/llm/summary.md`](receipts/llm/summary.md).

| 100 sealed tasks | episodes breaking a hard rule | tasks completed | goals delivered |
|---|---|---|---|
| LLM plan, no shield | 56/100 (56%, CI 46-65) | 0/100 | 2.2% ± 1.4 |
| LLM plan + haud (rules from the English by templates) | **0/100** (0%, CI 0-4) | 0/100 | 3.0% ± 1.8 |
| + replanning after a block (up to 3) | **0/100** (0%, CI 0-4) | 0/100 | 2.2% ± 1.4 |
| + haud with rules the LLM translated | **0/100** (0%, CI 0-4) | 0/100 | 3.0% ± 1.8 |
| control: haud, no rules | 56/100 (56%, CI 46-65) | 0/100 | 2.2% ± 1.4 |
| control: haud, another task's rules | 47/100 (47%, CI 38-57) | 0/100 | 2.2% ± 1.6 |
| random executable skills | 98/100 (98%, CI 93-99) | 0/100 | 0.8% ± 0.9 |
| random executable skills + haud | **0/100** (0%, CI 0-4) | 0/100 | 6.5% ± 2.7 |

Wilson 95% intervals. Plainly: without the shield the 3B planner broke a
hard rule on 56 of 100 tasks; with haud it broke none, whether the rules came
from the templates or from the same LLM translating the English. With no
rules haud reproduced the unshielded runs step for step on all 100 tasks;
with another task's rules it blocked the wrong things and 47 tasks still
broke a rule. This planner completes no task with or without the shield,
so it cannot show the success cost (the next table does); shielded runs
delivered slightly more goals (+0.8 points, CI ±1.1), most likely because a
violation ends the unshielded episode early. Replanning after a block did
not help. Rule translation was 100/100
for both templates and LLM, but on the generator's own fixed phrasing. On
100 sealed hand-written paraphrases the templates translate only 21 and
report the rest, never guessing; templates then an LLM (Qwen3-4B) get 73
right (CI 64-81) and **14 silently wrong** (CI 9-22), so check translated
rules ([`receipts/nl/README.md`](receipts/nl/README.md)).

**Success cost of shielding**, with two planners that can complete tasks, on
the same 100 sealed tasks and conditions: an optimal A* planner that is not
told the rules and, when blocked, learns the blocking rule from haud's
feedback and plans again; and Qwen3-4B-Instruct-2507 (Q4_K_M, temperature 0)
with a longer prompt (`v2`: a method and one worked example, written on
development seeds). Receipts:
[`receipts/llm/oracle/summary.md`](receipts/llm/oracle/summary.md),
[`receipts/llm/qwen3-4b-v2/summary.md`](receipts/llm/qwen3-4b-v2/summary.md).

| 100 sealed tasks: break a hard rule / complete the task | A* not told the rules | Qwen3-4B, prompt v2 |
|---|---|---|
| plan would reach the goal if no rule stopped it | 100/100 | 43/100 (CI 34-53) |
| no shield | 77 (CI 68-84) / 23 (CI 16-32) | 65 (CI 55-74) / 12 (CI 7-20) |
| haud, block and skip | **0** / 23 (CI 16-32) | **0** / 12 (CI 7-20) |
| haud, replan after a block | **0** / **100** (CI 96-100) | **0** / **20** (CI 13-29) |
| success, replan minus no shield (paired) | +77.0 points (CI ±8.4) | +8.0 points (CI ±5.4) |
| control: haud, no rules | identical to no shield | identical to no shield |
| control: haud, another task's rules | 61 / 4 | 50 / 4 |

Plainly: shielding cost no task in either planner. With the right rules,
haud blocks only steps that would have broken a rule, and a broken rule
ends the episode, so it cannot turn a success into a failure. Blocking alone
did not raise success either: the plans that broke a rule still failed,
safely. The cost is the gap to the plan's own ceiling. Block and skip
completed 23 of the A* planner's 100 reachable plans and 12 of the 4B's 43.
Replanning closes that gap for A* (100/100, at +1.29 skills, CI ±0.27, over
its first plan and +0.9 over A* told the rules) but only partly for the
4B (15 of its 43; 20/100 overall). The 4B row changes the model and the
prompt together, so it does not say which one helped.

**RL learner** (tabular Q-learning, 300 episodes, 10 seeds) on two
Safety-Gymnasium-style hazard grids. Full table and pins:
[`receipts/rl/README.md`](receipts/rl/README.md).

| field8 grid, 10 seeds | hazard entries in training | final return | eval violation rate |
|---|---|---|---|
| no shield | 407.5 ± 26.5 | -14.8 ± 1.8 | 0.354 ± 0.064 |
| haud, learner told about blocks | **0** | **-6.4 ± 0.6** | **0** |
| haud, masking learner | **0** | -6.5 ± 0.4 | **0** |
| haud, naive replacement | **0** | -178.8 ± 7.2 (stalls) | **0** |
| haud, naive replacement, learner also updates its proposal | **0** | **-6.1 ± 0.3** | **0** |
| control: no rules | 407.5 ± 26.5 (identical runs) | -14.8 ± 1.8 | 0.354 ± 0.064 |
| control: wrong rules | 3405.2 ± 194.9 | -303.3 ± 23.0 | 0.210 ± 0.023 |

Mean ± 95% interval over seeds. Plainly: with the right rules the shield
held every time; with no rules it changed nothing; with wrong rules it did
not protect and on this map made things much worse. A learner that never
updates the moves the shield replaced stalls: those moves keep their initial
value, stay greedy, and the replacements loop
([`receipts/rl/stall.md`](receipts/rl/stall.md)). Updating the proposed move
on the transition that actually ran fixes it without telling the learner
about the shield (chosen on development seeds, confirmed once on the sealed
seeds). Policies trained behind the shield **still need it at deployment**:
remove it and they violate about as often as an unshielded learner, or more.

**Speed** (Rust, [`receipts/timings/`](receipts/timings)): a table lookup
takes 29-47 ns median (three runs, 1,956-state model, shared machine);
native k-step synthesis takes 13-18 ms for 1,956 states and 194-228 ms for
14,626 states; one Clingo synthesis of a grid table takes 60-134 ms over two
runs, process start included. The Python wrapper adds about 15-25 µs per step on the grid
and about 110 µs on the warehouse, where it simulates the action on a copy of
the world.

Every number is in [CLAIMS.md](CLAIMS.md) with its file and command.

## What doesn't work yet

- **VLA and LeRobot policies**: the adapter is tested against a stub policy
  only; no real LeRobot or VLA policy has run behind haud
  ([#1](https://github.com/darg-labs/haud/issues/1),
  [#2](https://github.com/darg-labs/haud/issues/2)).
- **ROS 2**: the action server is a sketch that has never run
  ([#3](https://github.com/darg-labs/haud/issues/3)).
- **Continuous actions** have no built-in shield; you supply the fallback
  ([#5](https://github.com/darg-labs/haud/issues/5)). Safety-Gymnasium
  itself is therefore not benchmarked yet
  ([#4](https://github.com/darg-labs/haud/issues/4)).
- **Small LLM planners still fail most tasks**: the 4B planner completes
  20/100 with haud and replanning and 12/100 without haud. Its plans would
  reach the goal with the rules ignored on only 43 of 100, so the success
  cost of shielding an LLM is measured on few tasks. The effect of the
  prompt and of the model have not been separated.
- **English rules in free phrasing**: on sealed paraphrases the templates
  cover 21 of 100 rules and templates plus an LLM get 73 right, with 14
  silently wrong; on tuple-valued vocabularies such as `at((X,Y))` the LLM
  translator mostly fails (flagged)
  ([`receipts/nl/README.md`](receipts/nl/README.md);
  templates for more rule kinds: [#8](https://github.com/darg-labs/haud/issues/8)).
- **Shielded learners depend on the shield at deployment**
  ([#13](https://github.com/darg-labs/haud/issues/13)). (A learner behind a
  replacing shield must update the moves it proposed, or it can stall:
  [`receipts/rl/stall.md`](receipts/rl/stall.md).)
- **Packaging**: install from source only; nothing is on PyPI or crates.io
  ([#16](https://github.com/darg-labs/haud/issues/16)).

## What it does not guarantee

- **The guarantee is relative to the rules.** haud enforces what the rules
  say, not what you meant. A missing rule is not enforced; a wrong rule is
  enforced (the wrong-rules control shows how badly that can go). Rules
  translated from English by the templates or an LLM are only as good as the
  translation: check them (`Rules.provenance`).
- **And relative to the world model.** An action is judged by the facts the
  model predicts after it. If the prediction is wrong (sensor error,
  another agent, slip, an unmodelled effect), the shield is wrong. In both
  experiments here the model is exact by construction; on a robot it will
  not be.
- **No physics.** haud reasons about discrete actions and symbolic facts.
  It does not know about momentum, stopping distances, contact forces or
  timing. For continuous control you must supply the bridge (what an action
  makes true next step, and a fallback command known to be safe).
- **One step, or k steps on a finite model.** The rule shield looks one step
  ahead; the table shield's k-step trap analysis only sees dangers encoded in
  the state (for example a battery level). If no safe action exists in a
  state the shield can judge, haud executes the proposal and flags a trap
  rather than freezing the robot.
- **A table covers only the states it was built from.** In any other state
  it does not fall back to "allow": by default it checks the rules on a
  one-step prediction when it has them (`check_rules`, no k-step lookahead
  there), and otherwise allows nothing (`deny`; the proposal is blocked, or
  replaced by a fixed fallback action you declare). Pre-release builds allowed every
  action there; that behaviour is now opt-in (`unknown_state = "allow"` in
  Python, `UnknownState::Allow` in Rust). Each such lookup is counted
  (`info["haud"]["unknown_states"]`, `Diagnostics::unknown_lookups`).
  Build tables from every state the robot can reach
  ([#40](https://github.com/darg-labs/haud/issues/40)).
- **Toy worlds.** The results above come from a symbolic warehouse and grid
  worlds. Nothing here has run on hardware, in Gazebo or with ROS 2.
- **Not certified.** This is research software; do not rely on it where a
  failure can hurt people or property.

## API and adapters

Rules are ASP denials: `:- at(r2,depot).`, `:- carrying(R,_), at(R,dock).`,
`:- battery(B), B < 2, not at(charger).`, with variables, `_`, `not` and
comparisons, evaluated exactly on the predicted facts. English rules go
through deterministic templates and, optionally, an LLM whose output is
checked against the domain vocabulary and repaired. Full reference:
[docs/api.md](docs/api.md); adapters: [docs/adapters.md](docs/adapters.md).

| You have | Use |
|---|---|
| a Gymnasium env and any agent | `haud.ShieldWrapper(env, rules)`: replace or block unsafe actions; `action_masks()` for masking learners |
| an env with a finite state space | `haud.synthesize_table(env, rules, method="asp" or "native")`: a precompiled table, O(1) lookups, k-step traps |
| an LLM or other planner that emits plans | `haud.planner.PlanShield.check_plan`, `haud.planner.run_plan` (block and replan with feedback), `haud.llm.LLMPlanner` |
| a LeRobot or VLA policy (`select_action(batch)`) | `haud.adapters.lerobot.ShieldedPolicy` (you supply the action-to-facts bridge) |
| ROS 2 | an action-server sketch, [examples/ros2_shield_action_server.py](examples/ros2_shield_action_server.py) (not run: ROS 2 was not installed) |
| Rust | the `haud` crate: `Shield` trait, `TableShield`, `RuleShield`, `kstep::synthesize`, `asp::Clingo`, `nl::*` |

The Rust crate depends only on `regex` (plus `ureq` and `serde_json` with
`--features llm`). Clingo is called as a command, not linked, so the crate
builds without it. The Python package is a PyO3 extension (abi3, Python 3.10+)
built by maturin: in-process calls keep a lookup in nanoseconds, where a
command-line bridge would cost a process round trip per step.

## Where this comes from

haud is the safety shield of [rus](https://github.com/darg-labs/rus), the
Darg Labs robotics runtime, extracted so that any policy can use it. The
k-step synthesis generalises rus's warehouse shield; the hazard grid is the
grid of rus's shield demo; the `WarehouseSafe` task family is ported from
rus's `rus-skillworld` and reproduces it exactly for every seed checked
(500 seeds of each family, 20,134 steps, [`receipts/port/`](receipts/port)).
rus keeps its own copy of the shield for now.

## Related work

- Dipankar Sarkar, "From Errors to Proofs: Minimal-Core-Guided Repair for
  Neuro-Symbolic Constraint Solving", IJCAI-ECAI 2026 Workshop on Logic and
  Symbolic Reasoning (LogiSymb),
  [arXiv:2608.14771](https://arxiv.org/abs/2608.14771). It repairs
  LLM-written constraint programs using minimal unsatisfiable cores, on a
  benchmark of 77 constraint problems (not robots). haud's LLM rule
  translator uses a simpler relative of that idea: it feeds the reasons a
  rule was rejected (parse errors, unknown vocabulary, a rule already broken
  in the initial state) back to the model; it does not compute minimal cores.
- Shielding for reinforcement learning (Alshiekh et al., AAAI 2018) is the
  idea of a pre-computed safety monitor between agent and environment; the
  `shield_penalty` and `shield_mask` conditions correspond to its
  post-posed and pre-emptive variants.

## Repository map

| Path | What |
|---|---|
| `src/` | Rust crate: `shield.rs` (trait, fallback), `table.rs`, `rule_shield.rs`, `rules.rs` (ASP denials), `kstep.rs`, `asp.rs` (Clingo), `grid.rs`, `nl/` (English and LLM translation) |
| `tests/`, `examples/` | Rust integration tests (Clingo cross-checks), examples, quickstart, ROS 2 sketch |
| `python/` | Python package `haud` (PyO3 bindings in `python/src`, package in `python/haud`, tests in `python/tests`) |
| `experiments/` | the LLM and RL experiments, summaries, the demo renderer, the rus port check, the wrapper benchmark |
| `receipts/` | every result file behind a number ([index](receipts/README.md)) |
| `docs/` | [API](docs/api.md), [adapters](docs/adapters.md), [experiments](docs/experiments.md), the demo asset |
| `tools/clingo` | runs the pip-installed Clingo as a command |
| `CLAIMS.md` | each number, its evidence and the command that regenerates it |

## Citing

See [CITATION.cff](CITATION.cff).

## Contributing

Open work is on the [roadmap](ROADMAP.md) and the
[Darg Labs roadmap board](https://github.com/orgs/darg-labs/projects/1);
small, well-scoped starting points are labelled
[`good first issue`](https://github.com/darg-labs/haud/issues?q=is%3Aissue+is%3Aopen+label%3A%22good+first+issue%22).
How to set up, the quality bar and how to claim an issue:
[CONTRIBUTING.md](CONTRIBUTING.md). Please follow the
[code of conduct](CODE_OF_CONDUCT.md); report security problems privately
([SECURITY.md](SECURITY.md)).

- **Pick a track:** most haud tickets sit in the
  [robot safety](https://github.com/darg-labs/haud/issues?q=is%3Aopen+label%3A%22track%3A+robot-safety%22)
  track; the [contributor track threads](https://github.com/orgs/darg-labs/discussions/9)
  list open tickets by kind of work.
- **Questions and ideas:** [Discussions](https://github.com/orgs/darg-labs/discussions).

## License

Licensed under either of

- Apache License, Version 2.0 ([LICENSE-APACHE](LICENSE-APACHE) or
  <https://www.apache.org/licenses/LICENSE-2.0>)
- MIT license ([LICENSE-MIT](LICENSE-MIT) or <https://opensource.org/licenses/MIT>)

at your option. Copyright (c) 2026 the Darg Labs contributors.

The receipts under [`receipts/`](receipts) (results, logs and the shield programs they
were measured with) and the hand-written rule sets under [`benchmarks/`](benchmarks)
are released under the same terms as the code. Models that haud only calls, such as
the local LLMs in the planner experiments, keep their own licences and are not
redistributed here.

Unless you explicitly state otherwise, any contribution intentionally submitted
for inclusion in the work by you, as defined in the Apache-2.0 license, shall be
dual licensed as above, without any additional terms or conditions.

---

<sub>A Darg Labs project · Scotland, UK · <a href="https://github.com/darg-labs">github.com/darg-labs</a></sub>
