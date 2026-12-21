"""The warehouse port must reproduce rus exactly.

The digests below were computed from rus's ``rus_gym._native.SkillWorld``
(rus commit 15bd89a) over development seeds 0-199: task text, rules and a
random trajectory per seed (``_port_digest.digest``). The same digest from
the port must match. ``experiments/check_against_rus.py`` repeats the check
step by step when rus_gym is installed.
"""

import gymnasium as gym
import numpy as np
import pytest

import haud.envs  # noqa: F401
from haud.envs.warehouse import SplitMix64, WarehouseWorld

from _port_digest import digest

RUS_DIGESTS = {
    "WarehouseSafe": "4797cf8a5969c2d758e4a7ddc94e3f7577cce4d49ed544c25e277af9cf63fcd6",
    "Warehouse": "ef30281bcb08045d1d90aaa2687799a92018e6e9004b30b329608123b2d4441e",
}


@pytest.mark.parametrize("task", sorted(RUS_DIGESTS))
def test_matches_rus(task):
    assert digest(WarehouseWorld(task), range(0, 200)) == RUS_DIGESTS[task]


def test_splitmix_reference_values():
    # SplitMix64 reference outputs for seed 0
    r = SplitMix64(0)
    assert r.next_u64() == 0xE220A8397B1DCDAF
    assert r.next_u64() == 0x6E789E6AA1B965F4


def test_gym_env_contract():
    env = gym.make("haud/WarehouseSafe-v0")
    obs, info = env.reset(seed=5)
    assert env.observation_space.contains(obs)
    assert len(env.unwrapped.world.constraints()) == 2
    a = int(np.flatnonzero(info["action_mask"])[0])
    obs, r, term, trunc, info = env.step(a)
    assert {"violation", "success", "shield_mask", "action_mask"} <= set(info)


def test_violation_terminates():
    w = WarehouseWorld("WarehouseSafe")
    for seed in range(50):
        w.reset(seed)
        am, sm = w.action_mask(), w.shield_mask()
        bad = [a for a in range(w.n_actions) if am[a] and not sm[a]]
        if bad:
            out = w.step(bad[0])
            assert out[4] and out[1] and not out[3]
            return
    pytest.fail("no seed offered an unsafe first action")
