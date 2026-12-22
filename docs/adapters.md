# Adapters: RL, LLM planners, VLAs, ROS 2

A shield needs the facts that hold now and the facts an action would make
true. Where those come from depends on the policy and the robot stack.

## Gymnasium environments (RL)

```python
import haud
env = haud.ShieldWrapper(env, rules)               # adapter picked automatically
env = haud.ShieldWrapper(env, rules, adapter=...)  # or given
```

| Adapter | Use when |
|---|---|
| `WorldAdapter` | `env.unwrapped.world` can `copy()`, `step(a)`, `facts()` (the ported warehouse, rus's skill world). Exact. |
| `ProtocolAdapter` | the env implements `haud_facts()` and `haud_predict(action)`. |
| `CallbackAdapter(n_actions, facts, predict)` | you have your own one-step model. |
| `TableAdapter(table, state_fn, facts_fn=None, predict_fn=None)` | a precompiled `TableShield` (from `synthesize_table`, Clingo or native); O(1). In a state the table does not cover it checks the rules through `predict_fn` or denies, per `table.unknown_state` ([api.md](api.md)). |

Two ways for a learner to live with a shield, and the experiment shows they
are not equivalent (see [experiments.md](experiments.md)):

- **Post-posed** (`on_unsafe="replace"`): the learner does not know; unsafe
  proposals are replaced. Simple, works with any policy, but a value-based
  learner that never updates its unsafe proposals keeps proposing them:
  their values stay at the initial value while every action that runs pays
  a step cost, and on field8 the replacements form loops it cannot leave
  ([`receipts/rl/stall.md`](../receipts/rl/stall.md)). Update the action the
  learner **proposed** as well as the one that ran: either on the
  transition that happened (`shield_credit`; the learner need not know
  about the shield), or towards a penalty (`shield_penalty`). With
  `info["haud"]`: `a = info["haud"]["proposed"]`, and if
  `info["haud"]["intervened"]`, apply your update to `(s, a)` too.
- **Pre-emptive** (`action_masks()`): the learner chooses among allowed
  actions only (sb3-contrib `MaskablePPO`, or your own masking).

Either way, **keep the shield at deployment**: policies trained behind a
shield did not learn to avoid what the shield always prevented.

## LLM planners

```python
from haud.planner import PlanShield, run_plan, parse_plan
check = PlanShield(rules).check_plan(env, plan)    # whole plan, simulated on a copy
env = haud.ShieldWrapper(env, rules, on_unsafe="block")
run = run_plan(env, plan, replan=my_planner_replan, max_replans=3)
```

`run_plan` executes step by step; a blocked step either is skipped or asks the
planner for a new plan, with the blocked skill and the rule as feedback.
`haud.llm.LLMPlanner` is a working example against any OpenAI-compatible
server (used in the headline experiment with llama.cpp).

## LeRobot and VLA policies

`haud.adapters.lerobot.ShieldedPolicy(policy, rules, to_facts, fallback)`
wraps any object with `select_action(batch)`. It does not import LeRobot.
You provide `to_facts(batch, action)` (what the commanded action would make
true: zones, speeds, contacts) and `fallback(batch, action)` (a command you
know is safe: hold, zero velocity). haud does no physics: the guarantee is
exactly as good as `to_facts`. Tested with a stub policy only; a real
LeRobot integration is [#1](https://github.com/darg-labs/haud/issues/1).

## ROS 2

[`examples/ros2_shield_action_server.py`](../examples/ros2_shield_action_server.py)
is a **sketch that has never run** (ROS 2 was not installed where it was
written). The pattern: a node exposes `/haud/execute_skill`, keeps the
current facts from a topic, predicts the facts after a requested skill with
the planner's own domain model, rejects goals that break a rule (logging the
rule) and forwards the rest to the real skill server. Testing it on a real
install is [#3](https://github.com/darg-labs/haud/issues/3).

## Safety-Gymnasium

`safety-gymnasium` 1.0.0 installs on CPU with Python 3.10 (MuJoCo 2.3.3
wheels) but not with Python 3.12, where MuJoCo 2.3.3 must be built from
source. Its tasks are continuous control; haud's shields judge discrete
actions through facts, so shielding them needs a discretisation or a
continuous one-step model, which haud does not have yet. The RL experiment
therefore uses a Safety-Gymnasium-style discrete hazard grid (separate cost
signal, hazards as rules). A Safety-Gymnasium row is [#4](https://github.com/darg-labs/haud/issues/4).
