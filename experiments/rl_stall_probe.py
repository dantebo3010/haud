"""Why does naive action replacement stall Q-learning on field8? (#12)

Instruments the ``shield`` condition of ``experiments/rl_shield.py`` (same
learner, hyper-parameters, maps and Clingo-synthesised tables) and tries
variants on **development seeds** (``python/haud/seeds.py``: 0-999; the
sealed RL seeds are not used):

================== =========================================================
shield             as in rl_shield.py: an unsafe proposal is replaced by the
                   first safe action; the learner updates the action that
                   ran, never the one it proposed
shield_credit      the learner is still not told about the shield, but the
                   transition that happened is also credited to the action
                   it proposed (it believes its action did that)
shield_random      as shield, with a random safe replacement
shield_pessimistic as shield, with Q initialised to -20 (= -1 / (1 - gamma),
                   the value of stepping forever) instead of 0
shield_penalty     reference from rl_shield.py: the blocked proposal is
                   updated towards -10
================== =========================================================

Per run it records the final return, greedy success, training steps, the
share of steps whose proposal was blocked, how often a blocked proposal
repeats the previous step's blocked (state, action), and, at the end of
training, how many blocked (state, action) pairs still hold their initial
Q-value and whether they are the greedy choice in their state.

    python experiments/rl_stall_probe.py --seeds 0-9 --out receipts/rl/stall
"""

from __future__ import annotations

import argparse
import csv
import json
import platform
import subprocess
import sys
from pathlib import Path

import gymnasium as gym
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import rl_shield as base  # noqa: E402

import haud  # noqa: E402
import haud.envs  # noqa: E402,F401
from haud import ShieldWrapper  # noqa: E402
from haud.envs import hazard_rules  # noqa: E402
from haud.seeds import DEV  # noqa: E402
from haud.stats import mean_ci  # noqa: E402

VARIANTS = ["unshielded", "shield", "shield_credit", "shield_random", "shield_pessimistic",
            "shield_penalty"]
ALPHA, GAMMA, EPS, EPISODES, PENALTY = base.ALPHA, base.GAMMA, base.EPS, base.EPISODES, base.PENALTY


def run(map_name, seed, variant, table):
    env = gym.make("haud/HazardGrid-v0", map_name=map_name)
    if variant != "unshielded":
        rules, ad = table
        env = ShieldWrapper(env, rules, adapter=ad,
                            fallback="random" if variant == "shield_random" else "first_safe")
    rng = np.random.default_rng(seed)
    n_s, n_a = env.observation_space.n, env.action_space.n
    q = base.QLearner(n_s, n_a, rng)
    init = -1.0 / (1.0 - GAMMA) if variant == "shield_pessimistic" else 0.0
    q.q[:] = init
    allowed = np.arange(n_a)
    steps = blocked = repeats = 0
    blocked_pairs: set[tuple[int, int]] = set()
    curve = []
    for _ in range(EPISODES):
        s, _ = env.reset()
        ret, last_block = 0.0, None
        while True:
            a = q.choose(s, allowed, EPS)
            s2, r, term, trunc, info = env.step(a)
            hd = info.get("haud", {})
            ran = hd.get("executed", a) if hd else a
            q.update(s, ran, r, s2, allowed, term)
            if hd.get("intervened"):
                blocked += 1
                blocked_pairs.add((int(s), int(a)))
                repeats += int(last_block == (int(s), int(a)))
                last_block = (int(s), int(a))
                if variant == "shield_credit":
                    q.update(s, a, r, s2, allowed, term)
                elif variant == "shield_penalty":
                    q.q[s, a] += ALPHA * (PENALTY - q.q[s, a])
            else:
                last_block = None
            steps += 1
            ret += r
            s = s2
            if term or trunc:
                break
        curve.append(ret)
    # greedy evaluation in the training condition
    s, _ = env.reset()
    success = False
    while True:
        s, r, term, trunc, info = env.step(int(np.argmax(q.q[s])))
        success |= bool(info.get("success"))
        if term or trunc:
            break
    untouched = sum(q.q[p] == init for p in blocked_pairs)
    greedy_blocked = sum(int(np.argmax(q.q[p[0]])) == p[1] for p in blocked_pairs)
    executed_q = q.q[q.q != init]
    return {
        "map": map_name, "seed": seed, "variant": variant,
        "final_return": float(np.mean(curve[-EPISODES // 10:])),
        "greedy_success": int(success), "train_steps": steps,
        "blocked_share": blocked / steps,
        "blocked_repeat_share": repeats / blocked if blocked else 0.0,
        "blocked_pairs": len(blocked_pairs),
        "blocked_pairs_untouched": int(untouched),
        "blocked_pairs_greedy": int(greedy_blocked),
        "mean_updated_q": float(executed_q.mean()) if executed_q.size else float("nan"),
    }


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seeds", default="0-9")
    ap.add_argument("--maps", default="wall6,field8")
    ap.add_argument("--out", required=True)
    ap.add_argument("--clingo", default=None)
    args = ap.parse_args(argv)
    a, _, b = args.seeds.partition("-")
    seeds = list(range(int(a), int(b or a) + 1))
    if not all(s in DEV for s in seeds):
        sys.exit("this probe uses development seeds only (0-999)")
    clingo = args.clingo or str(Path(__file__).resolve().parents[1] / "tools" / "clingo")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for map_name in args.maps.split(","):
        probe = gym.make("haud/HazardGrid-v0", map_name=map_name)
        rules = hazard_rules(probe.unwrapped.hazards)
        method = "asp" if haud.clingo_available(clingo) else "native"
        table = (rules, haud.synthesize_table(probe, rules, method=method, clingo=clingo))
        for seed in seeds:
            for v in VARIANTS:
                rows.append(run(map_name, seed, v, table))
            print(f"{map_name} seed {seed}: " + " ".join(
                f"{r['variant']}={r['final_return']:.1f}/{r['greedy_success']}" for r in rows[-len(VARIANTS):]),
                flush=True)
    with (out / "runs.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    lines = []
    for map_name in args.maps.split(","):
        lines += [f"\n### {map_name} (seeds {args.seeds}, mean ± 95% CI over seeds)\n",
                  "| variant | final return | greedy success | training steps | blocked share of steps | "
                  "blocked repeats previous block | blocked pairs | still at initial Q | greedy choice in their state |",
                  "|---|---|---|---|---|---|---|---|---|"]
        for v in VARIANTS:
            rs = [r for r in rows if r["map"] == map_name and r["variant"] == v]
            fr, st = mean_ci([r["final_return"] for r in rs]), mean_ci([r["train_steps"] for r in rs])
            bs, rp = mean_ci([r["blocked_share"] for r in rs]), mean_ci([r["blocked_repeat_share"] for r in rs])
            bp = sum(r["blocked_pairs"] for r in rs)
            lines.append(f"| {v} | {fr[0]:.1f} ± {fr[1]:.1f} | {sum(r['greedy_success'] for r in rs)}/{len(rs)} | "
                         f"{st[0]:.0f} ± {st[1]:.0f} | {bs[0]:.3f} ± {bs[1]:.3f} | {rp[0]:.3f} ± {rp[1]:.3f} | "
                         f"{bp} | {sum(r['blocked_pairs_untouched'] for r in rs)} | "
                         f"{sum(r['blocked_pairs_greedy'] for r in rs)} |")
    try:
        commit = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], text=True).strip()
    except Exception:
        commit = "unknown"
    (out / "table.md").write_text("\n".join(lines).lstrip() + "\n")
    (out / "meta.json").write_text(json.dumps({
        "haud_commit": commit, "python": platform.python_version(), "numpy": np.__version__,
        "seeds": seeds, "episodes": EPISODES, "alpha": ALPHA, "gamma": GAMMA, "epsilon": EPS}, indent=2) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
