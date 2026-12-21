# Why naive replacement stalls Q-learning on field8 (#12)

**Finding.** The learner never updates the action it proposed when the shield
replaces it, so every blocked (state, action) pair keeps its initial value,
0. Every action that does run costs -1 a step, so after a few visits the
blocked action is the greedy choice again, the shield replaces it with the
first safe move, and on field8 those replacements form two-state loops the
greedy policy cannot leave. The hypothesis in the issue (that the learner
credits the replacement's outcome to its proposal) is the opposite of what
the code does, and crediting the proposal is in fact the fix.

Evidence: [`stall/table.md`](stall/table.md) and [`stall/runs.csv`](stall/runs.csv)
from `python experiments/rl_stall_probe.py --seeds 0-9 --out receipts/rl/stall`
(development seeds 0-9; same learner, settings, maps and Clingo tables as
`rl_shield.py`, and the probe's `shield` variant reproduces `rl_shield.py`'s
`shield` condition exactly on a checked seed). Deterministic.

## What the instrumentation shows (field8, development seeds 0-9)

- **Blocked pairs are never updated.** At the end of training all 271 blocked
  (state, action) pairs of the 10 runs still hold Q = 0 exactly, and in 128
  of them the blocked action is the greedy choice in its state.
- **The agent spends its time being blocked.** 83.0% of training steps had a
  blocked proposal (wall6: 5.7%), and runs take 52,149 steps on average
  against 6,461 unshielded: most episodes run out at the 200-step limit.
- **A two-state loop, not one repeated block.** Only 3.6% of blocks repeat
  the previous step's blocked pair. The greedy rollout of seed 0 shows why:
  at (0,2) it proposes `right` into the hazard (1,2) (Q 0, other actions
  about -1), gets `up` instead, and at (0,3) proposes `up` into the hazard
  (0,4), gets `down` (the first safe action), and is back at (0,2), for ever.
- **Why wall6 escapes.** There the blocked moves are `right` into the wall
  of column 3, and the first safe replacement, `up`, climbs along the wall
  towards the gap at the top: the replacement happens to be progress.

## Fixes that keep the learner unaware of the shield

| field8, development seeds 0-9 | final return | greedy success | training steps |
|---|---|---|---|
| unshielded | -15.7 ± 1.8 | 10/10 | 6,461 |
| shield (naive replacement) | -172.7 ± 8.5 | 0/10 | 52,149 |
| **shield_credit**: also credit the transition that ran to the proposed action | **-6.0 ± 0.6** | **10/10** | 6,087 |
| shield_random: a random safe replacement | -55.1 ± 5.7 | 10/10 | 22,122 |
| shield_pessimistic: Q initialised to -20 instead of 0 | -6.5 ± 0.4 | 10/10 | 21,412 |
| shield_penalty (reference, the learner is told) | -6.1 ± 0.5 | 10/10 | 6,066 |

Crediting the proposal is the smallest change that works: the learner sees
its proposal "cause" the safe move, its value falls like any other action's,
and the loop dissolves. It needs no knowledge of the shield (the update is
the ordinary Q-learning update on the observed transition), learns as fast
as the penalty variant and matches it in return. A random replacement breaks
the loops only partly; pessimistic initialisation also works but explores
for three times as many steps.

## Confirmation on the sealed RL seeds

`shield_credit` was chosen on the development seeds above and then run once
on the sealed RL seeds 4000-4009 as a new condition of `rl_shield.py`
(`python experiments/rl_shield.py --out receipts/rl`; every earlier row of
[`runs.csv`](runs.csv) and [`curves.csv`](curves.csv) reproduced exactly):

| field8, sealed seeds 4000-4009 | training violations | final return | greedy success | training steps | eval violation rate, shield removed |
|---|---|---|---|---|---|
| unshielded | 407.5 ± 26.5 | -14.82 ± 1.81 | 10/10 | 6,437 | |
| shield (naive replacement) | 0 | -178.84 ± 7.23 | 0/10 | 52,516 | 1.000 |
| shield_penalty | 0 | -6.40 ± 0.58 | 10/10 | 6,121 | 0.322 ± 0.072 |
| shield_mask | 0 | -6.54 ± 0.42 | 10/10 | 6,209 | 1.000 |
| **shield_credit** | **0** | **-6.05 ± 0.27** | **10/10** | 6,100 | 0.334 ± 0.069 |

On wall6, where naive replacement did not stall, `shield_credit` returns
-1.38 ± 0.35 (naive -1.28 ± 0.40, penalty -1.53 ± 0.43), 0 violations.
With the shield removed, a `shield_credit` policy violates in 0.334 of
epsilon-0.1 episodes (unshielded learner 0.354, masking learner 1.000): like
every shielded learner here, it still needs the shield at deployment (#13).

## Recommendation

A value-based learner behind a replacing shield should update the action it
proposed on the transition that happened (`shield_credit`), or be told
(`shield_penalty`), or choose among `action_masks()` (`shield_mask`). Never
leave blocked proposals un-updated. [docs/adapters.md](../../docs/adapters.md)
says so.
