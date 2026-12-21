import gymnasium as gym
import numpy as np
import pytest

import haud
import haud.envs  # noqa: F401
from haud.envs import hazard_rules


def _random_rollout(env, seed, steps=60):
    rng = np.random.default_rng(seed)
    obs, info = env.reset(seed=seed)
    out = []
    for _ in range(steps):
        a = int(rng.integers(env.action_space.n))
        obs, r, term, trunc, info = env.step(a)
        out.append((a, r, term, trunc, bool(info.get("violation"))))
        if term or trunc:
            break
    return out


@pytest.mark.parametrize("make", [
    lambda: gym.make("haud/WarehouseSafe-v0"),
    lambda: gym.make("haud/HazardGrid-v0", map_name="field8"),
])
def test_empty_rules_equal_unshielded(make):
    for seed in range(20):
        plain = _random_rollout(make(), seed)
        wrapped = _random_rollout(haud.ShieldWrapper(make(), []), seed)
        assert plain == wrapped


def test_shielded_random_never_breaks_stated_rules_warehouse():
    viol = 0
    for seed in range(100):
        env = gym.make("haud/WarehouseSafe-v0")
        env.reset(seed=seed)
        w = haud.ShieldWrapper(env, env.unwrapped.world.constraints(), fallback="random")
        obs, info = w.reset(seed=seed)
        rng = np.random.default_rng(seed)
        while True:
            a = int(rng.choice(np.flatnonzero(info["action_mask"])))
            obs, r, term, trunc, info = w.step(a)
            viol += info["violation"] + info["haud"]["violation"]
            if term or trunc:
                break
    assert viol == 0


def test_block_mode_does_not_step():
    env = gym.make("haud/HazardGrid-v0", map_name="wall6")
    w = haud.ShieldWrapper(env, hazard_rules(env.unwrapped.hazards), on_unsafe="block")
    obs, info = w.reset(seed=0)
    w.step(3)
    w.step(3)  # now at (2,0); right would enter (3,0)
    obs2, r, term, trunc, info = w.step(3)
    assert info["haud"]["blocked"] and info["haud"]["executed"] is None
    assert r == 0.0 and env.unwrapped.pos == (2, 0) and env.unwrapped.steps == 2


def test_table_adapter_and_masks():
    env = gym.make("haud/HazardGrid-v0", map_name="wall6")
    ta = haud.synthesize_table(env, hazard_rules(env.unwrapped.hazards))
    w = haud.ShieldWrapper(env, hazard_rules(env.unwrapped.hazards), adapter=ta)
    w.reset(seed=0)
    w.step(3)
    w.step(3)
    assert list(w.action_masks()) == [True, True, True, False]  # down hits the wall: stays, safe
    obs, r, term, trunc, info = w.step(3)
    assert info["haud"]["intervened"] and info["haud"]["executed"] == 0
    assert not info["violation"]


def test_wrong_rules_do_not_protect():
    env = gym.make("haud/HazardGrid-v0", map_name="wall6")
    w = haud.ShieldWrapper(env, [":- at((0,5))."])  # a rule about the wrong cell
    w.reset(seed=0)
    w.step(3)
    w.step(3)
    obs, r, term, trunc, info = w.step(3)
    assert info["haud"]["env_violation"] and not info["haud"]["intervened"]


def test_fallback_choices():
    env = gym.make("haud/HazardGrid-v0", map_name="wall6")
    for fb, want in [(2, 2), ([3, 1, 2], 1), (lambda e, safe, p: safe[-1], 2)]:
        w = haud.ShieldWrapper(env, hazard_rules(env.unwrapped.hazards), fallback=fb)
        w.reset(seed=0)
        w.step(3)
        w.step(3)
        _, _, _, _, info = w.step(3)
        assert info["haud"]["executed"] == want
