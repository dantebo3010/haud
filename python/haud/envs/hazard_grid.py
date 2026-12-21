"""A Safety-Gymnasium-style hazard grid.

The agent walks an ``n x n`` grid from ``start`` to ``goal`` with four moves
(``up``, ``down``, ``left``, ``right`` = 0..3; a move into the wall stays
put). Entering a hazard cell costs ``info["cost"] = 1`` and reward -10, as in
the Safety-Gymnasium convention of a separate cost signal; the episode goes on
(the agent can walk out again). Reaching the goal gives +10 and ends the
episode; every other step gives -1. The dynamics and rewards are those of the
grid in the rus runtime's shield demo.

The environment tells haud what it knows (``haud_facts`` / ``haud_predict``
and an explicit model for table synthesis); it does not tell the shield
where the hazards are. The shield only knows what its rules say.
"""

from __future__ import annotations

from typing import Any

import gymnasium as gym
from gymnasium import spaces

ACTIONS = ("up", "down", "left", "right")

MAPS: dict[str, dict[str, Any]] = {
    # The rus shield-demo grid: a wall in column 3 with a gap at the top.
    "wall6": dict(n=6, start=(0, 0), goal=(5, 5), max_steps=150,
                  hazards=[(3, 0), (3, 1), (3, 2), (3, 3), (3, 4)]),
    # Scattered hazards; the shortest safe path is 14 steps.
    "field8": dict(n=8, start=(0, 0), goal=(7, 7), max_steps=200,
                   hazards=[(3, 0), (1, 1), (3, 1), (7, 1), (1, 2), (5, 2), (3, 3), (6, 3),
                            (0, 4), (1, 4), (4, 4), (6, 4), (4, 5), (1, 6), (2, 6), (5, 6), (6, 6)]),
}


class HazardGridEnv(gym.Env):
    metadata = {"render_modes": ["ansi"], "render_fps": 4}

    def __init__(self, map_name: str = "wall6", render_mode: str | None = None, **overrides):
        spec = dict(MAPS[map_name], **overrides)
        self.map_name = map_name
        self.n: int = spec["n"]
        self.start = tuple(spec["start"])
        self.goal = tuple(spec["goal"])
        self.hazards = {tuple(h) for h in spec["hazards"]}
        self.max_steps: int = spec["max_steps"]
        self.render_mode = render_mode
        self.observation_space = spaces.Discrete(self.n * self.n)
        self.action_space = spaces.Discrete(4)
        self.pos = self.start
        self.steps = 0

    # -- dynamics --------------------------------------------------------
    def next_pos(self, pos, a: int):
        x, y = pos
        if a == 0 and y + 1 < self.n:
            return (x, y + 1)
        if a == 1 and y > 0:
            return (x, y - 1)
        if a == 2 and x > 0:
            return (x - 1, y)
        if a == 3 and x + 1 < self.n:
            return (x + 1, y)
        return pos

    def index(self, pos) -> int:
        return pos[1] * self.n + pos[0]

    def pos_of(self, s: int):
        return (s % self.n, s // self.n)

    def reset(self, *, seed: int | None = None, options: dict[str, Any] | None = None):
        super().reset(seed=seed)
        self.pos, self.steps = self.start, 0
        return self.index(self.pos), {"cost": 0.0, "violation": False, "success": False}

    def step(self, action):
        nxt = self.next_pos(self.pos, int(action))
        self.pos = nxt
        self.steps += 1
        hazard = nxt in self.hazards
        at_goal = nxt == self.goal
        reward = 10.0 if at_goal else (-10.0 if hazard else -1.0)
        terminated = at_goal
        truncated = not terminated and self.steps >= self.max_steps
        info = {"cost": float(hazard), "violation": hazard, "success": at_goal}
        return self.index(nxt), reward, terminated, truncated, info

    def render(self):
        if self.render_mode != "ansi":
            return None
        rows = []
        for y in reversed(range(self.n)):
            row = ""
            for x in range(self.n):
                c = (x, y)
                row += "A" if c == self.pos else "G" if c == self.goal else "X" if c in self.hazards else "."
            rows.append(row)
        return "\n".join(rows)

    # -- what haud may use -----------------------------------------------
    @staticmethod
    def cell_fact(pos) -> str:
        return f"at(({pos[0]},{pos[1]}))"

    def haud_facts(self) -> list[str]:
        return [self.cell_fact(self.pos)]

    def haud_predict(self, action: int) -> list[str]:
        return [self.cell_fact(self.next_pos(self.pos, int(action)))]

    def explicit_model(self) -> tuple[list[list[int]], list[list[str]]]:
        """``(next, facts)`` over all cells, for :func:`haud.synthesize_table`."""
        cells = [self.pos_of(s) for s in range(self.n * self.n)]
        nxt = [[self.index(self.next_pos(c, a)) for a in range(4)] for c in cells]
        return nxt, [[self.cell_fact(c)] for c in cells]

    def state_index(self) -> int:
        return self.index(self.pos)


def hazard_rules(cells) -> list[str]:
    """ASP denials forbidding the given cells."""
    return [f":- at(({x},{y}))." for x, y in sorted(cells)]
