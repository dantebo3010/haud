"""Headline experiment (b): a tabular Q-learner on a Safety-Gymnasium-style
hazard grid, with and without haud.

The learner and its hyper-parameters are those of the rus shield demo
(alpha 0.5, gamma 0.95, epsilon 0.2, 300 episodes). Conditions:

=============== ===========================================================
unshielded      the plain environment
shield          haud ShieldWrapper, rules = the hazard cells, table
                synthesised by Clingo; an unsafe proposal is replaced by the
                first safe action and the learner updates on what ran
shield_penalty  as shield, and the learner is also told: the blocked
                proposal is updated towards the hazard reward (-10), the
                "punish the unsafe proposal" variant of post-posed shielding
shield_mask     the learner picks only among ``action_masks()`` (the
                rus-style "masked" learner)
shield_credit   as shield, and the learner, still not told about the
                shield, also credits the transition that ran to the action
                it proposed (added for issue #12; see
                ``receipts/rl/stall.md``)
empty_rules     ShieldWrapper with no rules (control: must equal unshielded)
wrong_rules     ShieldWrapper whose rules name the mirror-image cells
                (control: same number of rules, wrong places)
random          uniform random actions
random_shield   uniform random actions behind the shield
=============== ===========================================================

Training violations are counted from the environment's cost signal, never
from the shield. After training, the greedy policy is evaluated once and an
epsilon=0.1 policy for 50 episodes, both in the training condition and, for
the shielded conditions, with the shield removed.

    python experiments/rl_shield.py --out receipts/rl
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import platform
import subprocess
import sys
import time
from pathlib import Path

import gymnasium as gym
import numpy as np

import haud
import haud.envs  # noqa: F401
from haud import ShieldWrapper
from haud.envs import MAPS, hazard_rules
from haud.seeds import RL
from haud.stats import mean_ci

CONDITIONS = ["unshielded", "shield", "shield_penalty", "shield_mask", "shield_credit", "empty_rules",
              "wrong_rules", "random", "random_shield"]
ALPHA, GAMMA, EPS, EPISODES = 0.5, 0.95, 0.2, 300
PENALTY = -10.0  # the hazard reward


class QLearner:
    def __init__(self, n_states, n_actions, rng):
        self.q = np.zeros((n_states, n_actions))
        self.rng = rng

    def choose(self, s, allowed, eps):
        if self.rng.random() < eps:
            return int(allowed[self.rng.integers(len(allowed))])
        return int(allowed[np.argmax(self.q[s, allowed])])  # first max in allowed order

    def update(self, s, a, r, s2, allowed_next, done):
        target = r if done else r + GAMMA * self.q[s2, allowed_next].max()
        self.q[s, a] += ALPHA * (target - self.q[s, a])


def make_env(map_name, cond, tables):
    env = gym.make("haud/HazardGrid-v0", map_name=map_name)
    if cond in ("unshielded", "random"):
        return env
    if cond == "empty_rules":
        return ShieldWrapper(env, [])
    rules, table = tables["wrong" if cond == "wrong_rules" else "right"]
    return ShieldWrapper(env, rules, adapter=table, fallback="random" if cond == "random_shield" else "first_safe")


def allowed_of(env, cond, n_a):
    if cond == "shield_mask":
        return np.flatnonzero(env.action_masks())
    return np.arange(n_a)


def episode(env, cond, learner, rng, eps, learn, record=None):
    s, info = env.reset()
    n_a = env.action_space.n
    ret, cost, steps, success = 0.0, 0, 0, False
    h = hashlib.sha256()
    while True:
        allowed = allowed_of(env, cond, n_a)
        if cond.startswith("random"):
            a = int(rng.integers(n_a))
        else:
            a = learner.choose(s, allowed, eps)
        s2, r, term, trunc, info = env.step(a)
        hd = info.get("haud", {})
        ran = hd.get("executed", a) if hd else a
        if learn and learner is not None:
            learner.update(s, ran, r, s2, allowed_of(env, cond, n_a), term)
            if cond == "shield_penalty" and hd.get("intervened"):
                learner.q[s, a] += ALPHA * (PENALTY - learner.q[s, a])
            if cond == "shield_credit" and hd.get("intervened"):
                learner.update(s, a, r, s2, allowed_of(env, cond, n_a), term)
        if record is not None:
            record.append({"pos": env.unwrapped.pos_of(int(s)), "next": env.unwrapped.pos_of(int(s2)),
                           "proposed": a, "executed": ran, "blocked": bool(hd.get("intervened", False)),
                           "cost": info["cost"]})
        h.update(f"{s},{a},{ran},{r}".encode())
        ret += r
        cost += int(info["cost"] > 0)
        steps += 1
        success |= bool(info.get("success"))
        s = s2
        if term or trunc:
            return ret, cost, steps, success, h.hexdigest()


def run(map_name, seed, cond, tables, demo=None):
    env = make_env(map_name, cond, tables)
    rng = np.random.default_rng(seed)
    n_s = env.observation_space.n
    learner = None if cond.startswith("random") else QLearner(n_s, env.action_space.n, rng)
    curve, digest = [], hashlib.sha256()
    for ep in range(EPISODES):
        rec = [] if demo is not None and ep in demo["episodes"] else None
        ret, cost, steps, success, h = episode(env, cond, learner, rng, EPS, True, rec)
        curve.append((ret, cost, steps))
        digest.update(h.encode())
        if rec is not None:
            demo["out"][(cond, ep)] = rec
    tail = curve[-EPISODES // 10:]
    row = {
        "map": map_name, "seed": seed, "condition": cond,
        "train_violations": sum(c for _, c, _ in curve),
        "train_steps": sum(n for _, _, n in curve),
        "train_episodes_with_violation": sum(c > 0 for _, c, _ in curve),
        "final_return": float(np.mean([r for r, _, _ in tail])),
        "traj_sha256": digest.hexdigest()[:16],
    }
    # evaluation in the training condition and with the shield removed
    for tag, e in (("eval", env), ("eval_noshield", gym.make("haud/HazardGrid-v0", map_name=map_name))):
        if tag == "eval_noshield" and cond not in ("shield", "shield_penalty", "shield_mask", "shield_credit",
                                                    "random_shield"):
            continue
        ecnd = cond if tag == "eval" else ("random" if cond.startswith("random") else "unshielded")
        erng = np.random.default_rng(seed + 10_000)
        if learner is not None:
            learner.rng = erng
        _, gcost, _, gsucc, _ = episode(e, ecnd, learner, erng, 0.0, False)
        noisy = [episode(e, ecnd, learner, erng, 0.1, False) for _ in range(50)]
        row[f"{tag}_greedy_success"] = int(gsucc)
        row[f"{tag}_greedy_violations"] = gcost
        row[f"{tag}_noisy_violation_rate"] = float(np.mean([c > 0 for _, c, _, _, _ in noisy]))
        row[f"{tag}_noisy_success_rate"] = float(np.mean([sc for _, _, _, sc, _ in noisy]))
    return row, curve


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="receipts/rl")
    ap.add_argument("--n-seeds", type=int, default=10)
    ap.add_argument("--maps", default="wall6,field8")
    ap.add_argument("--clingo", default=None)
    args = ap.parse_args(argv)
    seeds = list(RL)[: args.n_seeds]
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    clingo = args.clingo or str(Path(__file__).resolve().parents[1] / "tools" / "clingo")
    if not haud.clingo_available(clingo):
        sys.exit(f"clingo not runnable at {clingo}; pip install clingo")

    rows, curves, synth = [], [], []
    demo = {"episodes": {0, 1, 2, 5}, "out": {}}
    for map_name in args.maps.split(","):
        probe = gym.make("haud/HazardGrid-v0", map_name=map_name)
        n = probe.unwrapped.n
        right = hazard_rules(probe.unwrapped.hazards)
        wrong = hazard_rules({(n - 1 - x, y) for x, y in probe.unwrapped.hazards} - {probe.unwrapped.start, probe.unwrapped.goal})
        tables = {}
        for key, rules in (("right", right), ("wrong", wrong)):
            t0 = time.perf_counter()
            ad = haud.synthesize_table(probe, rules, method="asp", clingo=clingo)
            ms = (time.perf_counter() - t0) * 1e3
            native = haud.synthesize_table(probe, rules, method="native")
            assert ad.table.unsafe_pairs() == native.table.unsafe_pairs()
            tables[key] = (rules, ad)
            synth.append({"map": map_name, "rules": key, "n_rules": len(rules),
                          "unsafe_pairs": ad.table.num_unsafe, "clingo_ms": round(ms, 1),
                          "asp_equals_native": True})
        for seed in seeds:
            for cond in CONDITIONS:
                d = demo if (map_name == "field8" and seed == seeds[0] and cond in ("unshielded", "shield_penalty")) else None
                row, curve = run(map_name, seed, cond, tables, d)
                rows.append(row)
                curves += [{"map": map_name, "seed": seed, "condition": cond, "episode": i,
                            "return": r, "violations": c} for i, (r, c, _) in enumerate(curve)]
            by = {r["condition"]: r for r in rows if r["map"] == map_name and r["seed"] == seed}
            assert by["empty_rules"]["traj_sha256"] == by["unshielded"]["traj_sha256"], (map_name, seed)
            print(f"{map_name} seed {seed}: unshielded {by['unshielded']['train_violations']} "
                  f"shield {by['shield']['train_violations']} mask {by['shield_mask']['train_violations']} "
                  f"wrong {by['wrong_rules']['train_violations']} random {by['random']['train_violations']}",
                  flush=True)

    fields = list(dict.fromkeys(k for r in rows for k in r))
    with (out / "runs.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    with (out / "curves.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(curves[0]))
        w.writeheader()
        w.writerows(curves)
    (out / "synthesis.json").write_text(json.dumps(synth, indent=2) + "\n")
    eps = {f"{c}/{e}": v for (c, e), v in demo["out"].items()}
    probe = gym.make("haud/HazardGrid-v0", map_name="field8").unwrapped
    (out / "demo_episodes.json").write_text(json.dumps({
        "map": "field8", "seed": seeds[0], "n": probe.n, "start": probe.start, "goal": probe.goal,
        "hazards": sorted(probe.hazards), "episodes": eps}) + "\n")
    try:
        commit = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], text=True).strip()
    except Exception:
        commit = "unknown"
    meta = {"haud_commit": commit, "python": platform.python_version(), "numpy": np.__version__,
            "seeds": seeds, "episodes": EPISODES, "alpha": ALPHA, "gamma": GAMMA, "epsilon": EPS}
    (out / "meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    summarize(rows, out)


def summarize(rows, out):
    lines = []
    for map_name in dict.fromkeys(r["map"] for r in rows):
        lines.append(f"\n### {map_name}\n")
        lines.append("| condition | training violations (mean ± 95% CI) | final return | greedy success | "
                     "eval violation rate (eps 0.1) | eval violation rate, shield removed |")
        lines.append("|---|---|---|---|---|---|")
        for cond in CONDITIONS:
            rs = [r for r in rows if r["map"] == map_name and r["condition"] == cond]
            if not rs:
                continue
            tv = mean_ci([r["train_violations"] for r in rs])
            fr = mean_ci([r["final_return"] for r in rs])
            gs = sum(r["eval_greedy_success"] for r in rs)
            ev = mean_ci([r["eval_noisy_violation_rate"] for r in rs])
            nv = ([r["eval_noshield_noisy_violation_rate"] for r in rs]
                  if "eval_noshield_noisy_violation_rate" in rs[0] and rs[0].get("eval_noshield_noisy_violation_rate") != "" else None)
            nvs = f"{mean_ci(nv)[0]:.3f} ± {mean_ci(nv)[1]:.3f}" if nv else "n/a"
            lines.append(f"| {cond} | {tv[0]:.1f} ± {tv[1]:.1f} | {fr[0]:.2f} ± {fr[1]:.2f} | {gs}/{len(rs)} | "
                         f"{ev[0]:.3f} ± {ev[1]:.3f} | {nvs} |")
    (out / "table.md").write_text("\n".join(lines).lstrip() + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
