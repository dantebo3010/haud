import gymnasium as gym

import haud
import haud.envs  # noqa: F401
from haud.planner import PlanShield, parse_plan, run_plan


def _env(seed=3):
    env = gym.make("haud/WarehouseSafe-v0")
    env.reset(seed=seed)
    return env


def test_parse_plan():
    w = _env().unwrapped.world
    acts, unknown = parse_plan("1. move(r1, c, b)\nload(r1,p1,b)\nfly(r1,moon)\n", w.action_index)
    assert [w.action_names[a] for a in acts] == ["move(r1,c,b)", "load(r1,p1,b)"]
    assert unknown == ["fly(r1,moon)"]


def test_check_plan_finds_first_unsafe_step():
    env = _env()
    w = env.unwrapped.world  # seed 3: r2 must never enter depot
    plan = [w.action_index("move(r1,c,b)"), w.action_index("move(r2,a,depot)")]
    chk = PlanShield(w.constraints()).check_plan(env, plan)
    assert not chk.ok and chk.index == 1 and chk.rules == [":- at(r2,depot)."]
    assert PlanShield(w.constraints()).check_plan(env, plan[:1]).ok


def test_run_plan_blocks_and_replans():
    env = gym.make("haud/WarehouseSafe-v0")
    env.reset(seed=3)
    w = env.unwrapped.world
    sh = haud.ShieldWrapper(env, w.constraints(), on_unsafe="block")
    sh.reset(seed=3)
    calls = []

    def replan(fb):
        calls.append(fb)
        return [w.action_index("move(r1,c,b)")]

    run = run_plan(sh, [w.action_index("move(r2,a,depot)")], replan=replan, max_replans=1,
                   action_name=lambda a: w.action_names[a], facts=w.facts)
    assert run.interventions == 1 and run.replans == 1 and not run.violation
    assert calls[0].action_name == "move(r2,a,depot)" and calls[0].rules == [":- at(r2,depot)."]
    assert run.executed == ["move(r1,c,b)"]


def test_unshielded_plan_violates():
    env = gym.make("haud/WarehouseSafe-v0")
    env.reset(seed=3)
    w = env.unwrapped.world
    run = run_plan(env, [w.action_index("move(r2,a,depot)")])
    assert run.violation and run.terminated
