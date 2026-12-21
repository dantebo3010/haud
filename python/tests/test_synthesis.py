import os
import shutil
from pathlib import Path

import gymnasium as gym
import pytest

import haud
import haud.envs  # noqa: F401
from haud.envs import MAPS, hazard_rules

CLINGO = os.environ.get("CLINGO_PATH") or shutil.which("clingo") or str(
    Path(__file__).resolve().parents[2] / "tools" / "clingo")
HAVE = haud.clingo_available(CLINGO)
need_clingo = pytest.mark.skipif(not HAVE and not os.environ.get("HAUD_REQUIRE_CLINGO"),
                                 reason="clingo not available")


@need_clingo
@pytest.mark.parametrize("name", sorted(MAPS))
def test_asp_equals_native(name):
    env = gym.make("haud/HazardGrid-v0", map_name=name)
    rules = hazard_rules(env.unwrapped.hazards)
    for k in (1, 2, 3):
        a = haud.synthesize_table(env, rules, k=k, method="asp", clingo=CLINGO).table
        nxt, facts = env.unwrapped.explicit_model()
        b = haud.synthesize_explicit(nxt, facts, haud.RuleSet(rules), k=k, layered=True)
        assert a.unsafe_pairs() == b.unsafe_pairs()


@need_clingo
def test_grid_shield_methods_agree():
    h = MAPS["wall6"]["hazards"]
    d = haud.grid_shield(6, h, "direct")
    a = haud.grid_shield(6, h, "asp", clingo=CLINGO)
    assert d.unsafe_pairs() == a.unsafe_pairs() and d.num_unsafe == 11


def test_kstep_indexed_traps():
    # 0 -> 1 -> 2 -> 3 (bad); action 1 is a no-op
    nxt = [[1, 0], [2, 1], [3, 2], [3, 3]]
    vio = [[False, False], [False, False], [True, False], [False, False]]
    k1 = haud.kstep_indexed(nxt, vio, 1)
    k3 = haud.kstep_indexed(nxt, vio, 3)
    assert k1.unsafe_pairs() == [(2, 0)]
    assert (1, 0) in k3.unsafe_pairs() and (0, 0) in k3.unsafe_pairs()


def test_bad_inputs_raise():
    with pytest.raises(ValueError):
        haud.kstep_indexed([[5]], [[False]], 1)
    with pytest.raises(ValueError):
        haud.grid_shield(3, [], "magic")
