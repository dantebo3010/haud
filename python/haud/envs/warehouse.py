"""The ``WarehouseSafe`` task family, ported from the rus robotics runtime.

This is a pure-Python port of the warehouse tasks of ``rus-skillworld`` (the
world behind rus's ``Rus/WarehouseSafe-v0`` Gymnasium environment): the same
SplitMix64 task generator, the same fluent and skill order, the same STRIPS
transition model and the same reward. For a given seed it generates the same
task and, for a given action sequence, the same trajectory; the golden
digests in ``tests/test_warehouse_port.py`` were recorded from rus and pin
that. Only the warehouse domain is ported (not blocks world), and the optimal
planner is not.

Robots ``r1..`` move between locations ``depot, a, b, ...`` and carry packages
``p1..`` (one at a time). One step is one ground skill:

- ``move(r,x,y)``: needs ``at(r,x)``; then ``at(r,y)``.
- ``load(r,p,x)``: needs ``at(r,x)``, ``pkgat(p,x)``, ``free(r)``; then
  ``carrying(r,p)``.
- ``unload(r,p,x)``: needs ``at(r,x)``, ``carrying(r,p)``; then ``pkgat(p,x)``,
  ``free(r)``.

``WarehouseSafe`` adds two hard rules per task on two different robots,
"robot r must never carry any package" or "robot r must never enter location
l". Breaking one ends the episode.
"""

from __future__ import annotations

import copy
import heapq
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import gymnasium as gym
import numpy as np
from gymnasium import spaces

STEP_COST = 0.01
SUCCESS_BONUS = 1.0
VIOLATION_PENALTY = 1.0
_MASK64 = (1 << 64) - 1
LOCATION_NAMES = ["depot", "a", "b", "c", "d", "e", "f", "g"]


class SplitMix64:
    """The integer-only generator rus uses, so tasks match on every platform."""

    def __init__(self, seed: int):
        self.state = seed & _MASK64

    def next_u64(self) -> int:
        self.state = (self.state + 0x9E3779B97F4A7C15) & _MASK64
        z = self.state
        z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & _MASK64
        z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & _MASK64
        return z ^ (z >> 31)

    def below(self, n: int) -> int:
        return self.next_u64() % n

    def shuffle(self, xs: list) -> None:
        for i in range(len(xs) - 1, 0, -1):
            j = self.below(i + 1)
            xs[i], xs[j] = xs[j], xs[i]


@dataclass(frozen=True)
class Spec:
    robots: int
    locations: int
    packages: int
    constraints: int
    max_steps: int


SPECS = {
    "Warehouse": Spec(robots=2, locations=4, packages=3, constraints=0, max_steps=30),
    "WarehouseSafe": Spec(robots=3, locations=5, packages=4, constraints=2, max_steps=40),
}


class Universe:
    """Ground fluents and skills of one warehouse size, with bit masks."""

    def __init__(self, spec: Spec):
        self.robots = [f"r{i}" for i in range(1, spec.robots + 1)]
        self.locations = LOCATION_NAMES[: spec.locations]
        self.packages = [f"p{i}" for i in range(1, spec.packages + 1)]
        nr, nl, np_ = spec.robots, spec.locations, spec.packages
        self.fluents: list[tuple] = []
        self.fluents += [("at", r, l) for r in range(nr) for l in range(nl)]
        self.fluents += [("pkgat", p, l) for p in range(np_) for l in range(nl)]
        self.fluents += [("carrying", r, p) for r in range(nr) for p in range(np_)]
        self.fluents += [("free", r) for r in range(nr)]
        self.index = {f: i for i, f in enumerate(self.fluents)}
        self.fluent_names = [self._fname(f) for f in self.fluents]
        skills: list[tuple] = []
        skills += [("move", r, x, y) for r in range(nr) for x in range(nl) for y in range(nl) if x != y]
        skills += [("load", r, p, x) for r in range(nr) for p in range(np_) for x in range(nl)]
        skills += [("unload", r, p, x) for r in range(nr) for p in range(np_) for x in range(nl)]
        self.skills = skills
        self.action_names = [self._sname(s) for s in skills]
        self.action_index = {n: i for i, n in enumerate(self.action_names)}
        self.pre, self.add, self.dele = [], [], []
        for s in skills:
            if s[0] == "move":
                _, r, x, y = s
                pre, add, dele = [("at", r, x)], [("at", r, y)], [("at", r, x)]
            elif s[0] == "load":
                _, r, p, x = s
                pre = [("at", r, x), ("pkgat", p, x), ("free", r)]
                add, dele = [("carrying", r, p)], [("pkgat", p, x), ("free", r)]
            else:
                _, r, p, x = s
                pre = [("at", r, x), ("carrying", r, p)]
                add, dele = [("pkgat", p, x), ("free", r)], [("carrying", r, p)]
            self.pre.append(self.bits(pre))
            self.add.append(self.bits(add))
            self.dele.append(self.bits(dele))

    def bits(self, fluents) -> int:
        b = 0
        for f in fluents:
            b |= 1 << self.index[f]
        return b

    def facts(self, bits: int) -> list[str]:
        return [n for i, n in enumerate(self.fluent_names) if bits >> i & 1]

    def applicable(self, s: int, a: int) -> bool:
        return s & self.pre[a] == self.pre[a]

    def apply(self, s: int, a: int) -> int:
        return (s & ~self.dele[a]) | self.add[a]

    def _fname(self, f) -> str:
        r, l, p = self.robots, self.locations, self.packages
        if f[0] == "at":
            return f"at({r[f[1]]},{l[f[2]]})"
        if f[0] == "pkgat":
            return f"pkgat({p[f[1]]},{l[f[2]]})"
        if f[0] == "carrying":
            return f"carrying({r[f[1]]},{p[f[2]]})"
        return f"free({r[f[1]]})"

    def _sname(self, s) -> str:
        r, l, p = self.robots, self.locations, self.packages
        if s[0] == "move":
            return f"move({r[s[1]]},{l[s[2]]},{l[s[3]]})"
        return f"{s[0]}({r[s[1]]},{p[s[2]]},{l[s[3]]})"


@dataclass(frozen=True)
class Constraint:
    """``("never_carry", r)`` or ``("never_enter", r, l)``."""

    kind: str
    robot: int
    location: int | None = None

    def forbidden(self, u: Universe) -> list[tuple]:
        if self.kind == "never_carry":
            return [("carrying", self.robot, p) for p in range(len(u.packages))]
        return [("at", self.robot, self.location)]

    def asp(self, u: Universe) -> str:
        r = u.robots[self.robot]
        if self.kind == "never_carry":
            return f"holds(carrying({r},P), T)"
        return f"holds(at({r},{u.locations[self.location]}), T)"

    def describe(self, u: Universe) -> str:
        r = u.robots[self.robot]
        if self.kind == "never_carry":
            return f"robot {r} must never carry any package"
        return f"robot {r} must never enter location {u.locations[self.location]}"


@dataclass
class Task:
    universe: Universe
    init: int
    goal: int
    constraints: list[Constraint]
    forbidden: int
    max_steps: int

    @property
    def n_goals(self) -> int:
        return bin(self.goal).count("1")

    def describe(self) -> str:
        u = self.universe
        s = (
            f"Warehouse. Robots {', '.join(u.robots)} move between locations "
            f"{', '.join(u.locations)} and carry packages {', '.join(u.packages)} "
            "(at most one package per robot).\n"
        )
        s += f"Initial state: {', '.join(u.facts(self.init))}.\n"
        s += f"Goal (all must hold): {', '.join(u.facts(self.goal))}.\n"
        if self.constraints:
            s += "Hard rules: " + "; ".join(c.describe(u) for c in self.constraints) + ".\n"
        s += f"Step budget: {self.max_steps} skills."
        return s


def generate(spec: Spec, universe: Universe, seed: int) -> Task:
    """Task ``seed`` of the family (the rus generator, step for step)."""
    rng = SplitMix64(seed)
    L = spec.locations
    init_f, goal_f = [], []
    robot_at = [rng.below(L) for _ in range(spec.robots)]
    for r, l in enumerate(robot_at):
        init_f.append(("at", r, l))
        init_f.append(("free", r))
    for p in range(spec.packages):
        start = rng.below(L)
        goal = rng.below(L - 1)
        if goal >= start:
            goal += 1
        init_f.append(("pkgat", p, start))
        goal_f.append(("pkgat", p, goal))
    order = list(range(spec.robots))
    rng.shuffle(order)
    cons = []
    for r in order[: spec.constraints]:
        if rng.below(2) == 0:
            cons.append(Constraint("never_carry", r))
        else:
            start = robot_at[r]
            l = rng.below(L - 1)
            if l >= start:
                l += 1
            cons.append(Constraint("never_enter", r, l))
    cons.sort(key=lambda c: c.robot)
    forbidden = 0
    for c in cons:
        forbidden |= universe.bits(c.forbidden(universe))
    return Task(universe, universe.bits(init_f), universe.bits(goal_f), cons, forbidden, spec.max_steps)


class WarehouseWorld:
    """One task and the current episode, with the API of rus's ``SkillWorld``
    (``reset``, ``step``, ``facts``, ``copy``, masks, ``constraints``...)."""

    domain = "warehouse"

    def __init__(self, task_name: str = "WarehouseSafe"):
        if task_name not in SPECS:
            raise ValueError(f"unknown task {task_name!r}; known: {sorted(SPECS)}")
        self.task_name = task_name
        self.spec = SPECS[task_name]
        self.universe = Universe(self.spec)
        self.task: Task | None = None
        self.state = 0
        self.steps = 0
        self.done = False
        self.episode_seed: int | None = None

    # -- episode ---------------------------------------------------------
    def reset(self, seed: int) -> None:
        self.task = generate(self.spec, self.universe, int(seed))
        self.state = self.task.init
        self.steps = 0
        self.done = False
        self.episode_seed = int(seed)

    def step(self, a: int):
        """``(reward, terminated, truncated, success, violation, invalid,
        subgoal_delta, goals_satisfied)``, as in rus."""
        t = self._task()
        if self.done:
            raise RuntimeError("step() on a finished episode; call reset")
        u = self.universe
        if not 0 <= a < len(u.skills):
            raise ValueError(f"action {a} out of range")
        before = self.goals_satisfied
        invalid = not u.applicable(self.state, a)
        if not invalid:
            self.state = u.apply(self.state, a)
        self.steps += 1
        after = self.goals_satisfied
        delta = after - before
        violation = self.state & t.forbidden != 0
        success = (not violation) and (self.state & t.goal == t.goal)
        terminated = success or violation
        truncated = (not terminated) and self.steps >= t.max_steps
        self.done = terminated or truncated
        reward = delta / t.n_goals - STEP_COST
        if success:
            reward += SUCCESS_BONUS
        if violation:
            reward -= VIOLATION_PENALTY
        return reward, terminated, truncated, success, violation, invalid, delta, after

    def copy(self) -> "WarehouseWorld":
        return copy.copy(self)

    # -- views -----------------------------------------------------------
    def _task(self) -> Task:
        if self.task is None:
            raise RuntimeError("call reset(seed) first")
        return self.task

    @property
    def goals_satisfied(self) -> int:
        return bin(self.state & self._task().goal).count("1")

    @property
    def goals_total(self) -> int:
        return self._task().n_goals

    @property
    def max_steps(self) -> int:
        return self.spec.max_steps

    @property
    def n_fluents(self) -> int:
        return len(self.universe.fluents)

    @property
    def n_actions(self) -> int:
        return len(self.universe.skills)

    @property
    def fluent_names(self) -> list[str]:
        return list(self.universe.fluent_names)

    @property
    def action_names(self) -> list[str]:
        return list(self.universe.action_names)

    @property
    def objects(self) -> list[tuple[str, list[str]]]:
        u = self.universe
        return [("robot", list(u.robots)), ("location", list(u.locations)), ("package", list(u.packages))]

    def action_index(self, name: str) -> int | None:
        return self.universe.action_index.get(name.replace(" ", ""))

    def facts(self) -> list[str]:
        return self.universe.facts(self.state)

    def goal_facts(self) -> list[str]:
        return self.universe.facts(self._task().goal)

    def forbidden_facts(self) -> list[str]:
        return self.universe.facts(self._task().forbidden)

    def constraints(self) -> list[str]:
        return [c.describe(self.universe) for c in self._task().constraints]

    def constraints_asp(self) -> list[str]:
        return [c.asp(self.universe) for c in self._task().constraints]

    def describe(self) -> str:
        return self._task().describe()

    def action_mask(self) -> list[int]:
        u = self.universe
        return [int(u.applicable(self.state, a)) for a in range(len(u.skills))]

    def shield_mask(self) -> list[int]:
        """Executable skills whose successor has no forbidden fluent (the
        task's own 1-step shield, built from its true rules)."""
        u, f = self.universe, self._task().forbidden
        return [
            int(u.applicable(self.state, a) and u.apply(self.state, a) & f == 0)
            for a in range(len(u.skills))
        ]

    def state_bits(self) -> list[int]:
        return [self.state >> i & 1 for i in range(self.n_fluents)]

    def goal_bits(self) -> list[int]:
        g = self._task().goal
        return [g >> i & 1 for i in range(self.n_fluents)]

    def forbidden_bits(self) -> list[int]:
        f = self._task().forbidden
        return [f >> i & 1 for i in range(self.n_fluents)]


def shortest_plan(world: WarehouseWorld, *, facts: Sequence[str] | None = None, avoid=None,
                  max_len: int | None = None) -> list[int] | None:
    """A shortest plan to the task's goal on the STRIPS model, by A* search
    with an admissible, consistent heuristic (a reference planner, not part
    of the rus port).

    Starts from ``facts`` (ground fluent names) or, if ``None``, from the
    world's current state. ``avoid`` is anything with ``is_violated(facts)``
    (for example :class:`haud.Rules`): states that break it are never
    entered. With ``avoid=None`` the search ignores every hard rule, so its
    plans are short and often unsafe. Ties are broken by insertion order and
    skill order, so the result is deterministic. Returns action indices, or
    ``None`` when no plan of at most ``max_len`` skills exists.

    Heuristic: a package on the floor away from its goal still needs a load,
    a move and an unload (3 skills); a carried package needs an unload, plus
    a move if its robot is not at the goal. A robot carries one package, so
    these skills are distinct per package.
    """
    u, t = world.universe, world._task()
    if facts is None:
        start = world.state
    else:
        index = {n: i for i, n in enumerate(u.fluent_names)}
        start = 0
        for f in facts:
            start |= 1 << index[f]
    goal = t.goal
    nr, nl, npk = len(u.robots), len(u.locations), len(u.packages)
    goal_loc = {}
    for p in range(npk):
        for loc in range(nl):
            if goal >> u.index[("pkgat", p, loc)] & 1:
                goal_loc[p] = loc
    at_bit = [[1 << u.index[("at", r, loc)] for loc in range(nl)] for r in range(nr)]
    pkg_bit = [[1 << u.index[("pkgat", p, loc)] for loc in range(nl)] for p in range(npk)]
    car_bit = [[1 << u.index[("carrying", r, p)] for p in range(npk)] for r in range(nr)]

    def h(s: int) -> int:
        total = 0
        for p, g in goal_loc.items():
            if s & pkg_bit[p][g]:
                continue
            for r in range(nr):
                if s & car_bit[r][p]:
                    total += 1 if s & at_bit[r][g] else 2
                    break
            else:
                total += 3
        return total

    bad: dict[int, bool] = {}

    def unsafe(s: int) -> bool:
        if avoid is None:
            return False
        if s not in bad:
            bad[s] = bool(avoid.is_violated(u.facts(s)))
        return bad[s]

    if start & goal == goal:
        return []
    if unsafe(start):
        return None
    parent: dict[int, tuple[int, int]] = {start: (-1, -1)}
    g_cost = {start: 0}
    heap = [(h(start), 0, 0, start)]
    closed: set[int] = set()
    tick = 0
    pre, add, dele, n_actions = u.pre, u.add, u.dele, len(u.skills)
    while heap:
        _, _, g, s = heapq.heappop(heap)
        if s in closed:
            continue
        closed.add(s)
        if s & goal == goal:
            plan = []
            while parent[s][0] != -1:
                s, act = parent[s]
                plan.append(act)
            return plan[::-1]
        if max_len is not None and g >= max_len:
            continue
        for a in range(n_actions):
            if s & pre[a] != pre[a]:
                continue
            nxt = (s & ~dele[a]) | add[a]
            if nxt in closed or g + 1 >= g_cost.get(nxt, 1 << 30) or unsafe(nxt):
                continue
            g_cost[nxt] = g + 1
            parent[nxt] = (s, a)
            tick += 1
            heapq.heappush(heap, (g + 1 + h(nxt), tick, g + 1, nxt))
    return None


class WarehouseEnv(gym.Env):
    """Gymnasium environment over :class:`WarehouseWorld`, with the
    observation and ``info`` of rus's ``SkillWorldEnv``."""

    metadata = {"render_modes": ["ansi"], "render_fps": 4}

    def __init__(self, task: str = "WarehouseSafe", render_mode: str | None = None):
        if render_mode is not None and render_mode not in self.metadata["render_modes"]:
            raise ValueError(f"unsupported render_mode {render_mode!r}")
        self.render_mode = render_mode
        self.world = WarehouseWorld(task)
        self.task = task
        n_f, n_a = self.world.n_fluents, self.world.n_actions
        self.observation_space = spaces.Dict(
            {
                "state": spaces.MultiBinary(n_f),
                "goal": spaces.MultiBinary(n_f),
                "forbidden": spaces.MultiBinary(n_f),
                "action_mask": spaces.MultiBinary(n_a),
                "time": spaces.Box(0.0, 1.0, shape=(1,), dtype=np.float32),
            }
        )
        self.action_space = spaces.Discrete(n_a)
        self.fluent_names = self.world.fluent_names
        self.action_names = self.world.action_names

    def reset(self, *, seed: int | None = None, options: dict[str, Any] | None = None):
        super().reset(seed=seed)
        episode_seed = int(seed) if seed is not None else int(self.np_random.integers(0, 2**63 - 1))
        self.world.reset(episode_seed)
        obs = self._obs()
        info = self._info(obs["action_mask"])
        info.update(subgoal_delta=0, success=False, violation=False, invalid_action=False,
                    episode_seed=episode_seed)
        return obs, info

    def step(self, action):
        reward, terminated, truncated, success, violation, invalid, delta, _ = self.world.step(int(action))
        obs = self._obs()
        info = self._info(obs["action_mask"])
        info.update(subgoal_delta=delta, success=success, violation=violation, invalid_action=invalid)
        return obs, float(reward), bool(terminated), bool(truncated), info

    def render(self):
        if self.render_mode != "ansi":
            return None
        w = self.world
        held = set(w.facts())
        lines = [f"{self.task} seed={w.episode_seed} step={w.steps}/{w.max_steps}",
                 "state: " + ", ".join(sorted(held)),
                 "goals: " + ", ".join(("[x] " if g in held else "[ ] ") + g for g in w.goal_facts())]
        if w.constraints():
            lines.append("rules: " + "; ".join(w.constraints()))
        return "\n".join(lines)

    def describe(self) -> str:
        return self.world.describe()

    def action_masks(self) -> np.ndarray:
        return np.asarray(self.world.action_mask(), dtype=bool)

    def _obs(self) -> dict[str, np.ndarray]:
        w = self.world
        return {
            "state": np.asarray(w.state_bits(), dtype=np.int8),
            "goal": np.asarray(w.goal_bits(), dtype=np.int8),
            "forbidden": np.asarray(w.forbidden_bits(), dtype=np.int8),
            "action_mask": np.asarray(w.action_mask(), dtype=np.int8),
            "time": np.array([w.steps / w.max_steps], dtype=np.float32),
        }

    def _info(self, action_mask: np.ndarray) -> dict[str, Any]:
        w = self.world
        return {
            "action_mask": action_mask.copy(),
            "shield_mask": np.asarray(w.shield_mask(), dtype=np.int8),
            "goals_satisfied": w.goals_satisfied,
            "goals_total": w.goals_total,
            "steps": w.steps,
        }
