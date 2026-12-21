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

## (b) RL learner on a hazard grid

Environment: `haud/HazardGrid-v0`, a Safety-Gymnasium-style grid (a separate
cost signal; hazard entry costs 1 and reward -10; the episode continues).
Maps `wall6` (the rus shield-demo grid) and `field8` (8x8, 17 hazards).
Learner: tabular Q-learning with the rus demo's settings. Shield: a table
synthesised by Clingo from one denial per hazard cell, checked equal to
haud's native synthesis. Seeds 4000-4009.

Conditions: unshielded; haud replacing unsafe proposals (learner unaware);
the same with the blocked proposal fed back as a penalty; a masking learner
choosing among `action_masks()`; the two controls; random with and without
haud. Evaluation: one greedy episode and 50 epsilon-0.1 episodes, with the
training-time shield and, for shielded learners, without it.

Why not Safety-Gymnasium itself: see [adapters.md](adapters.md#safety-gymnasium).

## Results

- LLM: [`receipts/llm/summary.md`](../receipts/llm/summary.md)
- RL: [`receipts/rl/README.md`](../receipts/rl/README.md)
- Speed: [`receipts/timings/`](../receipts/timings)

## Limitations of these experiments

- The worlds are symbolic and the shield's model of them is exact, so a zero
  violation rate under the right rules is expected by construction. What the
  experiments measure is the rest: how often policies try to break rules,
  what blocking costs the task, whether the controls behave, and whether
  rules translated from English are right.
- One small LLM, greedy decoding, one plan per task: the planner fails most
  tasks with or without the shield, so the success cost of shielding is
  measured on partial progress (goals delivered) as well as on completion.
- Tabular Q-learning on small grids. No function approximation, continuous
  control or stochastic dynamics.
