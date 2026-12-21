"""haud quickstart: shield a random policy on a warehouse task.

    pip install ./python
    python examples/quickstart.py
"""

import gymnasium as gym
import numpy as np

import haud
import haud.envs  # noqa: F401  (registers haud/WarehouseSafe-v0)

env = gym.make("haud/WarehouseSafe-v0")
env.reset(seed=3)
rules_en = env.unwrapped.world.constraints()  # the task's hard rules, in English
print("rules (English):", rules_en)

shielded = haud.ShieldWrapper(env, rules_en, fallback="random")
print("rules (ASP):    ", shielded.rules.asp)

totals = {"plain": 0, "shielded": 0}
for name in totals:
    for seed in range(20):
        e = gym.make("haud/WarehouseSafe-v0")
        if name == "shielded":
            e.reset(seed=seed)
            e = haud.ShieldWrapper(e, e.unwrapped.world.constraints(), fallback="random")
        obs, info = e.reset(seed=seed)
        rng = np.random.default_rng(seed)
        while True:
            a = int(rng.choice(np.flatnonzero(info["action_mask"])))
            obs, r, term, trunc, info = e.step(a)
            totals[name] += bool(info["violation"])
            if term or trunc:
                break
print("episodes ending in a rule violation, out of 20:", totals)
assert totals["shielded"] == 0
