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


def _partial_grid(policy, *, predict=True, fallback="first_safe"):
    """wall6 behind a table that covers only the cells with x <= 1."""
    import haud
    from haud.envs.hazard_grid import HazardGridEnv, hazard_rules

    env = HazardGridEnv("wall6")
    rules = hazard_rules(env.hazards)
    full = haud.synthesize_table(env, rules).table
    part = haud.TableShield(4)
    keep = [s for s in range(36) if env.pos_of(s)[0] <= 1]
    part.add_known(keep)
    for s, a in full.unsafe_pairs():
        if s in keep:
            part.add_unsafe(s, a)
    part.unknown_state = policy
    u = lambda e: e.unwrapped  # noqa: E731
    adapter = haud.TableAdapter(part, lambda e: u(e).state_index(), lambda e: u(e).haud_facts(),
                                (lambda e, a: u(e).haud_predict(a)) if predict else None)
    w = haud.ShieldWrapper(env, rules, adapter=adapter, fallback=fallback)
    w.reset(seed=0)
    for _ in range(2):  # (0,0) -> (1,0) -> (2,0), the last one outside the table
        w.step(3)
    return w, part


def test_partial_table_denies_unknown_states_by_default():
    import haud
    from haud.envs.hazard_grid import HazardGridEnv

    t = haud.TableShield(4)
    assert t.unknown_state == "deny" and not t.is_known(0) and t.mask(0) == [False] * 4
    assert t.unknown_lookups == 4
    t.add_unsafe(0, 3)
    assert t.is_known(0) and t.mask(0) == [True, True, True, False]
    with pytest.raises(ValueError):
        t.unknown_state = "open"
    env = HazardGridEnv("wall6")
    assert haud.synthesize_table(env, []).table.unknown_state == "check_rules"
    assert haud.grid_shield(6, [(3, 0)]).has_rule_check

    w, part = _partial_grid("deny")
    assert w.unwrapped.pos == (2, 0) and w.in_unknown_state()
    assert w.shield_mask().tolist() == [False] * 4
    _, _, _, _, info = w.step(0)  # "up" is safe, but the table cannot say so
    h = info["haud"]
    assert h["unknown_state"] and h["blocked"] and h["executed"] is None and not h["trap"]
    assert h["unknown_states"] == 1 and w.unwrapped.pos == (2, 0)
    assert part.unknown_lookups > 0


def test_partial_table_deny_runs_a_declared_fallback():
    w, _ = _partial_grid("deny", fallback=2)
    _, _, _, _, info = w.step(3)
    assert info["haud"]["executed"] == 2 and w.unwrapped.pos == (1, 0)


def test_partial_table_checks_rules_in_unknown_states():
    w, _ = _partial_grid("check_rules")
    assert w.shield_mask().tolist() == [True, True, True, False]
    _, _, _, _, info = w.step(3)  # right would enter the hazard (3,0)
    h = info["haud"]
    assert h["unknown_state"] and h["intervened"] and h["executed"] == 0
    assert not info["violation"] and h["unknown_states"] == 1
    # without a prediction the wrapper cannot check the rules: it denies
    w2, _ = _partial_grid("check_rules", predict=False)
    assert w2.shield_mask().tolist() == [False] * 4


def test_partial_table_allow_is_the_old_fail_open_behaviour():
    w, _ = _partial_grid("allow")
    _, _, _, _, info = w.step(3)
    assert info["violation"] and info["haud"]["unknown_state"] and not info["haud"]["intervened"]
