"""Per-step cost of the Python ShieldWrapper (rule path and table path).

    python experiments/wrapper_overhead.py
"""

import platform
import time

import gymnasium as gym
import numpy as np

import haud
import haud.envs  # noqa: F401
from haud.envs import hazard_rules


def per_step(make, steps=20000, seed=0):
    env = make()
    rng = np.random.default_rng(seed)
    obs, info = env.reset(seed=seed)
    n = env.action_space.n
    t0 = time.perf_counter()
    for _ in range(steps):
        obs, r, term, trunc, info = env.step(int(rng.integers(n)))
        if term or trunc:
            obs, info = env.reset(seed=seed)
    return (time.perf_counter() - t0) / steps * 1e6


def warehouse(shield):
    def make():
        e = gym.make("haud/WarehouseSafe-v0")
        e.reset(seed=0)
        return haud.ShieldWrapper(e, e.unwrapped.world.constraints()) if shield else e
    return make


def grid(kind):
    def make():
        e = gym.make("haud/HazardGrid-v0", map_name="field8")
        rules = hazard_rules(e.unwrapped.hazards)
        if kind == "rules":
            return haud.ShieldWrapper(e, rules)
        if kind == "table":
            return haud.ShieldWrapper(e, rules, adapter=haud.synthesize_table(e, rules))
        return e
    return make


print(f"python {platform.python_version()}, {platform.machine()}")
print("env,shield,us_per_step")
for kind, make in [("none", warehouse(False)), ("rules", warehouse(True))]:
    print(f"WarehouseSafe,{kind},", end="")
    print(f"{per_step(make):.1f}")
for kind in ("none", "rules", "table"):
    print(f"HazardGrid field8,{kind},{per_step(grid(kind)):.1f}")
