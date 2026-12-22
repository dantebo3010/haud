# API

haud has the same model in Rust and Python: **rules** (ASP denials), a
**shield** built from them, and an **adapter** that tells the shield how to
read the world. The Rust crate is the engine; the Python package wraps it
(PyO3) and adds the Gymnasium wrapper and the policy adapters.

## Rules

A rule is an answer-set programming integrity constraint, `:- body.`: no
state may make the whole body true.

```prolog
:- at(r2,depot).                      % robot r2 never at the depot
:- carrying(r3,_).                    % robot r3 never carries anything
:- at(R1,L), at(R2,L), R1 != R2.      % no two robots in one place
:- battery(B), B < 2, not at(depot).  % battery floor away from the charger
:- holds(at((3,3)), T).               % time-indexed spelling, same rule as :- at((3,3)).
```

Atoms, `not`, comparisons (`< <= > >= = !=`), variables (upper case), `_`,
integers, tuples. Rules must be safe: every named variable in a `not` or a
comparison also occurs in a positive atom. Evaluation on a set of ground
facts is exact (a backtracking join, no solver call) and is what the shield
runs per step.

English rules are translated before use:

- **Templates** (deterministic, no model): "robot r2 must never enter location
  depot", "robot r3 must never carry any package", "never enter cell (3, 3)
  [while carrying a package]", "the battery must stay at least 2", "robots r1
  and r2 must never be at the same location", "never carry packages p1 and p2
  at the same time", "the arm must never hold block c". A sentence that
  matches no template is an error unless you pass a translator: haud never
  drops a rule silently.
- **LLM** (`haud::nl::LlmTranslator`, `haud.llm.LLMRuleTranslator`): any
  OpenAI-compatible chat model. Every rule it writes must parse, use only the
  domain's predicates and constants, and not already be broken in the initial
  state; failures go back to the model with the reason, for a fixed number of
  repair rounds, and anything still failing is reported, not used.

## Rust (`haud` crate)

| Item | What it is |
|---|---|
| `trait Shield` | `n_actions`, `is_safe(state, a)`; provided: `mask`, `safe_actions` (never empty: all actions in a trap), `is_trap`, `filter(state, proposed, &Fallback) -> Decision` |
| `Fallback` | `Block`, `FirstSafe`, `Prefer(order)`, `Fixed(action)` |
| `Decision` | `proposed`, `executed: Option<usize>`, `intervened` |
| `TableShield<S>` | each known state with its unsafe actions, in a hash map; O(1) lookup (one probe); `is_known`, `mark_known`, `unknown_lookups`, `diagnostics()` |
| `UnknownState` | what a table answers in a state it never enumerated: `Deny`, `CheckRules`, `Allow` (opt-in); `set_unknown_state`, `check_rules_with(predictor, rules)` |
| `RuleShield<P: Predictor>` | rules checked on a one-step prediction; `violated_rules(state, a)` |
| `AllowAll` | the empty-rules shield, for controls |
| `kstep::Model` | a finite deterministic model: `initial_states`, `n_actions`, `step`, `facts` |
| `kstep::synthesize(model, rules, k, Sweep)` | native k-step synthesis (bounded reachability + trap fixed point); unknown states denied |
| `kstep::synthesize_checked(model, rules, k, Sweep)` | the same, with the rules checked in unknown states (the model must be `Clone + Send + Sync + 'static`) |
| `kstep::synthesize_indexed(next, violates, k, Sweep)` | the same over indexed states |
| `asp::Clingo` | runs a Clingo 5 CLI (`CLINGO_PATH`); `solve`, `atoms` |
| `asp::synthesize_from_transitions` | k-step synthesis by Clingo (level encoding; equals `Sweep::Layered`) |
| `grid::GridModel` | the hazard grid: `direct_shield`, `kstep_shield`, `asp_shield` |
| `RuleSet`, `Rule`, `Facts` | parse and evaluate rules |
| `nl::translate_templates`, `nl::Vocabulary`, `nl::LlmTranslator`, `nl::Chat` | English to ASP |
| `nl::OpenAiChat` | HTTP client, behind the `llm` feature |
| `nl::match_denial` | maps time-indexed denials onto configuration templates (hazard cell, minimum battery, carry pair) |

Dependencies: `regex` (and `ureq`, `serde_json` with `--features llm`).
Clingo is a run-time tool, not a link-time dependency.

**States a table never enumerated.** A `TableShield` lists the unsafe
actions of the states it was built from, its known states. In any other
state, `UnknownState` decides:

- `CheckRules`, the default whenever the rules are at hand: the rules are
  checked on a one-step prediction, as `RuleShield` does (no k-step trap
  analysis there). Tables from `kstep::synthesize_checked` and the
  `grid::GridModel` builders carry this check. In Python, `synthesize_table`
  sets it when the env has `haud_predict`, and `ShieldWrapper` runs the check
  through the `TableAdapter`'s `predict_fn`.
- `Deny`, the default otherwise (`TableShield::new`, `from_unsafe`,
  `kstep::synthesize`, `asp::synthesize_from_transitions`, and in Python
  `TableShield(n)`, `synthesize_explicit`, `kstep_indexed`): no action is
  allowed. `filter` then returns the fallback only if it is
  `Fallback::Fixed`; otherwise it blocks. `ShieldWrapper` blocks the step, or
  runs `fallback` if it is an `int`. It never executes the proposal as a
  trap.
- `Allow`: every action, as pre-release builds did. Opt in with
  `set_unknown_state(UnknownState::Allow)` (Rust) or
  `table.unknown_state = "allow"` (Python), and only when every reachable
  state is known.

Each lookup in an unknown state is counted (`unknown_lookups()`, and in
`Diagnostics`; `mask` counts one per action). The wrapper adds
`info["haud"]["unknown_state"]` per step and the episode counter
`unknown_states`. A manual table knows only the states you insert pairs for
or mark known (`mark_known`, `extend_known`; `add_known` in Python).

**k-step semantics.** An action is unsafe if its successor breaks a rule or
is a *trap*: a state where every action is stuck (breaks a rule, loops back
to the same state, or enters a known trap) and at least one is actually
dangerous. Traps are iterated `k - 1` times. A dead end you can move around
in is not a trap; traps need a quantity that runs out (battery, deadline)
encoded in the state. `Sweep::InPlace` is the rus runtime's order;
`Sweep::Layered` matches the ASP encoding at every `k`. Both reach the same
fixed point.

## Python (`haud` package)

| Name | What it is |
|---|---|
| `ShieldWrapper(env, rules, *, adapter=None, on_unsafe="replace" \| "block", fallback="first_safe")` | Gymnasium wrapper; reports in `info["haud"]`; `action_masks()` for masking learners |
| `compile_rules(rules, translator=None, strict=True) -> Rules` | ASP and/or English; `Rules.asp`, `.provenance`, `.violations(facts)` |
| `RuleSet`, `TableShield` | native types; `TableShield.unknown_state` (`"deny"`, `"check_rules"`, `"allow"`), `is_known`, `add_known`, `unknown_lookups` |
| `synthesize_table(env, rules, k=1, method="native" \| "asp")` | table shield for an env with `explicit_model()` and `state_index()` |
| `synthesize_explicit(next, facts, rules, k, method)`, `kstep_indexed`, `grid_shield` | lower-level synthesis |
| `adapters.WorldAdapter`, `CallbackAdapter`, `ProtocolAdapter`, `TableAdapter`, `adapter_for` | how a shield reads an env |
| `planner.PlanShield.check_plan`, `planner.run_plan`, `planner.parse_plan` | plans from LLM planners |
| `llm.OpenAIChat`, `llm.LLMPlanner`, `llm.LLMRuleTranslator` | stdlib HTTP client, planner, translator |
| `adapters.lerobot.ShieldedPolicy` | wraps anything with `select_action(batch)` (LeRobot, VLA) |
| `envs`: `haud/WarehouseSafe-v0`, `haud/Warehouse-v0`, `haud/HazardGrid-v0` | test environments |

`info["haud"]` keys: `proposed`, `executed`, `intervened`, `blocked`, `trap`,
`blocked_rules`, `violation`, `violated_rules`, `env_violation`,
`unknown_state` (a table shield did not cover the state), and the episode
counters `interventions`, `violations`, `env_violations`, `unknown_states`.
`violation` is judged by the shield's own rules; `env_violation` by the
environment (`info["violation"]` or `info["cost"] > 0`), which also catches
rules the shield was never given.
