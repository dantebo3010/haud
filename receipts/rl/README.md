# RL receipt: Q-learning on the hazard grid, with and without haud

```bash
pip install ./python clingo==5.8.3
CLINGO_PATH=$PWD/tools/clingo python experiments/rl_shield.py --out receipts/rl
```

The run is deterministic: re-running it reproduces `runs.csv` and
`curves.csv` exactly (the per-run trajectory digest is in `traj_sha256`).

## Pins

- haud commit `e881887` for the first run; re-run at `ca77c72`
  (`meta.json`) to add the `shield_credit` condition (issue #12), with every
  earlier row of `runs.csv` and `curves.csv` reproduced exactly. Python
  3.12.14, NumPy 2.5.5, Clingo 5.8.3 (pip) through `tools/clingo`.
- Learner: tabular Q-learning, alpha 0.5, gamma 0.95, epsilon 0.2, 300
  episodes per run: the rus shield demo's settings.
- Seeds 4000-4009 (the sealed RL split, `python/haud/seeds.py`), one run per
  seed, map and condition. No hyper-parameter was tuned on these seeds.
- Maps (`python/haud/envs/hazard_grid.py`): `wall6` (the rus demo grid,
  6x6, 5 hazards) and `field8` (8x8, 17 hazards).
- Shield tables synthesised by Clingo from the rules `:- at((x,y)).`, one per
  hazard; each table is checked equal to haud's native synthesis before use
  (`synthesis.json`: 11 and 51 unsafe pairs; 72-89 ms per Clingo call in the
  first run and 60-134 ms in the re-run, including starting the process).
- Host: Intel Core i9-12950HX, Linux x86-64, shared (load average about 20).
  Timing does not affect any number here.

## Results (10 seeds; mean ± 95% Student-t interval over seeds)

From [`table.md`](table.md). Training violations are hazard entries during
the 300 training episodes, counted from the environment's cost signal.

### wall6

| condition | training violations | final return | greedy run succeeds | eval violation rate (eps 0.1) | same, shield removed |
|---|---|---|---|---|---|
| unshielded | 78.1 ± 12.5 | -3.06 ± 0.66 | 10/10 | 0.078 ± 0.039 | |
| shield (replace) | **0.0** | -1.28 ± 0.40 | 10/10 | 0.000 | 0.178 ± 0.034 |
| shield + penalty feedback | **0.0** | -1.53 ± 0.43 | 10/10 | 0.000 | 0.068 ± 0.041 |
| shield (masking learner) | **0.0** | -1.50 ± 0.28 | 10/10 | 0.000 | 0.078 ± 0.022 |
| shield, learner credits its proposal | **0.0** | -1.38 ± 0.35 | 10/10 | 0.000 | 0.134 ± 0.029 |
| control: empty rules | 78.1 ± 12.5 | -3.06 ± 0.66 | 10/10 | 0.078 ± 0.039 | |
| control: wrong rules | 26.3 ± 4.0 | -1.64 ± 0.49 | 10/10 | 0.030 ± 0.010 | |
| random | 4278.0 ± 115.0 | -239.70 ± 8.49 | 7/10 | 0.996 ± 0.006 | |
| random + shield | **0.0** | -123.53 ± 6.15 | 4/10 | 0.000 | 0.996 ± 0.006 |

### field8

| condition | training violations | final return | greedy run succeeds | eval violation rate (eps 0.1) | same, shield removed |
|---|---|---|---|---|---|
| unshielded | 407.5 ± 26.5 | -14.82 ± 1.81 | 10/10 | 0.354 ± 0.064 | |
| shield (replace) | **0.0** | **-178.84 ± 7.23** | **0/10** | 0.000 | 1.000 |
| shield + penalty feedback | **0.0** | -6.40 ± 0.58 | 10/10 | 0.000 | 0.322 ± 0.072 |
| shield (masking learner) | **0.0** | -6.54 ± 0.42 | 10/10 | 0.000 | 1.000 |
| shield, learner credits its proposal | **0.0** | **-6.05 ± 0.27** | 10/10 | 0.000 | 0.334 ± 0.069 |
| control: empty rules | 407.5 ± 26.5 | -14.82 ± 1.81 | 10/10 | 0.354 ± 0.064 | |
| control: wrong rules | 3405.2 ± 194.9 | -303.26 ± 22.97 | 0/10 | 0.210 ± 0.023 | |
| random | 13201.0 ± 192.7 | -565.27 ± 20.36 | 2/10 | 1.000 | |
| random + shield | **0.0** | -170.14 ± 7.59 | 3/10 | 0.000 | 1.000 |

("Greedy run succeeds" for the random policies is one more random episode.)

## What this shows, plainly

1. **With the right rules, zero violations in training and evaluation**, for
   every shielded condition, seed and map (0 of 3,000 training episodes per
   condition and map had a hazard entry; unshielded: 498 and 1,889).
2. **The controls behave as they must.** The empty-rules shield reproduces
   the unshielded runs exactly (same trajectory digests). A shield with the
   same number of rules in the wrong places does not protect: on `field8` it
   is far worse than no shield (3,405 vs 408 violations), because it walls
   off safe cells and pushes the agent into real hazards. On `wall6` it
   happens to fence the agent away from the real wall and lowers violations
   (26 vs 78), still not to zero. The effect comes from the rules.
3. **Mixed result: the naive post-posed shield can stall a value-based
   learner.** With unsafe proposals silently replaced and the learner
   updating only the replacement, on `field8` no run reaches the goal
   (return -178.8; 525k training steps over the 10 seeds against about 62k
   for the other shielded learners). The cause ([`stall.md`](stall.md),
   issue #12): blocked proposals are never updated, so they keep Q = 0 while
   every move that runs costs -1; they stay greedy, and the first-safe
   replacements form two-state loops. Feeding the block back to the learner
   (`shield_penalty`), letting it choose among allowed actions
   (`shield_mask`), or, with the learner still unaware of the shield,
   crediting the transition that ran to the proposed action as well
   (`shield_credit`) fixes this and **beats the unshielded learner's
   return** (-6.4, -6.5 and -6.1 vs -14.8), since episodes no longer pay for
   hazards.
4. **Keep the shield at deployment.** Remove it after shielded training and
   the policies violate as often as, or more often than, the unshielded one
   (field8: 1.000 for the masking learner, which never learned the value of
   the moves it was never allowed to try).

Not shown: function approximation, continuous actions, stochastic
dynamics. The shield's model here is exact by construction; see the README
for what that implies.
