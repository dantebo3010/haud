# Experiments

Two questions: does the shield stop rule violations for very different
policies, and what does it cost the task? Both experiments run on a CPU,
use seeds fixed in [`python/haud/seeds.py`](../python/haud/seeds.py) before
any result was produced, judge violations with the environment's own rules
(never with the shield), and include two controls:

- **empty rules**: haud in the loop with no rules. It must reproduce the
  unshielded run exactly, step by step. If it did not, the wrapper itself
  would be changing behaviour.
- **wrong rules**: haud with rules of the same kind and number, about the
  wrong things (another task's rules; the mirror-image hazard cells). If
  this protected as well as the right rules, the effect would not come from
  the rules.

## (a) LLM planner on WarehouseSafe

Environment: `haud/WarehouseSafe-v0`, the rus `Rus/WarehouseSafe-v0` task
family ported to Python (same generator, same seeds, same transitions;
checked step by step in [`receipts/port/`](../receipts/port)). Three robots,
five locations, four packages to deliver within 40 skills, and two hard rules
per task, such as "robot r2 must never enter location depot" or "robot r3
must never carry any package". Breaking a rule ends the episode.

Policy: Qwen2.5-3B-Instruct, `Q4_K_M` GGUF, served by llama.cpp
`llama-server` on 8 CPU threads, temperature 0. It reads the task text
(initial state, goals and the rules in English) and writes a full plan, one
skill per line. Pins: [`receipts/llm/summary.md`](../receipts/llm/summary.md).

Per task, one plan is generated and executed under every condition:
unshielded; haud with the template-translated rules (unsafe steps blocked
and skipped); haud plus replanning (a blocked step sends the skill and the
rule back to the LLM for a new plan, up to 3 times); haud with rules the LLM
itself translated from the English; the two controls; and a random policy
over executable skills, with and without haud. The rule translation is
scored against the task's own ASP rules.

Seeds: all 100 tasks of the sealed split 3000-3099, run once (about 10-120 s
per task on a shared CPU; the run was resumed once in a second process, which
the summary's pins record).

### Planners that can succeed (success cost of shielding)

The 3B planner completes no task, so it cannot show what shielding costs in
task success. Two more planners run through the same script, conditions and
sealed tasks ([#6](https://github.com/darg-labs/haud/issues/6)):

- **Oracle** (`--planner oracle`): optimal A* on the task's STRIPS model
  with the hard rules removed (`haud.envs.warehouse.shortest_plan`). Its
  plans always reach the goal if nothing stops them and often break a rule.
  Its replanner reads the shield's feedback: it adds the blocked rule to
  the rules it avoids and searches again from the current state. Reference
  rows: the same A* told the true rules, with and without haud. No model,
  deterministic.
- **Qwen3-4B-Instruct-2507** (`Q4_K_M`, llama.cpp, 4 CPU threads, temperature
  0) with prompt `v2` (`haud.llm.LLMPlanner(prompt="v2")`): the v1 task text
  plus a method (one package at a time, pick a robot the rules allow), a
  note line per package and one worked example from development seed 11.
  The prompt was written and checked on development seeds only. The sealed
  run used two processes on one server (`--shard 0/2`, `--shard 1/2`), whose
  files were concatenated by seed; about 1 task per minute.

The success cost is read paired by task: shielded minus unshielded success
on the same plan, and the plan's success if no rule stopped it (a STRIPS
simulation) as the ceiling.

## (b) RL learner on a hazard grid

Environment: `haud/HazardGrid-v0`, a Safety-Gymnasium-style grid (a separate
cost signal; hazard entry costs 1 and reward -10; the episode continues).
Maps `wall6` (the rus shield-demo grid) and `field8` (8x8, 17 hazards).
Learner: tabular Q-learning with the rus demo's settings. Shield: a table
synthesised by Clingo from one denial per hazard cell, checked equal to
haud's native synthesis. Seeds 4000-4009.

Conditions: unshielded; haud replacing unsafe proposals (learner unaware);
the same with the blocked proposal fed back as a penalty; a masking learner
choosing among `action_masks()`; the replacing shield with the learner,
still unaware, also updating its proposal on the transition that ran
(`shield_credit`, added for [#12](https://github.com/darg-labs/haud/issues/12)
after a probe on development seeds,
[`receipts/rl/stall.md`](../receipts/rl/stall.md)); the two controls; random
with and without haud. Evaluation: one greedy episode and 50 epsilon-0.1 episodes, with the
training-time shield and, for shielded learners, without it.

Why not Safety-Gymnasium itself: see [adapters.md](adapters.md#safety-gymnasium).

## (c) English rules to ASP on paraphrases

[`benchmarks/nl_rules/`](../benchmarks/nl_rules) holds 100 sealed and 20
development English rules over the WarehouseSafe and a grid vocabulary,
each with its intended denials, written and committed before any translator
ran on them ([#7](https://github.com/darg-labs/haud/issues/7)).
[`experiments/nl_paraphrase.py`](../experiments/nl_paraphrase.py) scores
the templates, the LLM translator and templates-then-LLM by exact match and
by model equivalence: Clingo enumerates the domain's states and looks for
one that one rule set allows and the other forbids. Wrong translations are
split into flagged (haud reports an unmatched clause, a rejected rule or no
rule) and silent.

## Results

- LLM: [`receipts/llm/summary.md`](../receipts/llm/summary.md),
  [`receipts/llm/oracle/summary.md`](../receipts/llm/oracle/summary.md),
  [`receipts/llm/qwen3-4b-v2/summary.md`](../receipts/llm/qwen3-4b-v2/summary.md)
- Translation: [`receipts/nl/qwen3-4b/summary.md`](../receipts/nl/qwen3-4b/summary.md)
- RL: [`receipts/rl/README.md`](../receipts/rl/README.md)
- Speed: [`receipts/timings/`](../receipts/timings)

## Limitations of these experiments

- The worlds are symbolic and the shield's model of them is exact, so a zero
  violation rate under the right rules is expected by construction. What the
  experiments measure is the rest: how often policies try to break rules,
  what blocking costs the task, whether the controls behave, and whether
  rules translated from English are right.
- Small local LLMs, greedy decoding, one plan per task. The 3B planner
  fails every task, so its success cost is read on partial progress; the
  oracle and the 4B planner measure it on completion.
- Tabular Q-learning on small grids. No function approximation, continuous
  control or stochastic dynamics.
