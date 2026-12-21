"""Shielding policies that emit plans: LLM planners and other symbolic agents.

A planner proposes a sequence of discrete actions. haud can

- check a whole plan before anything moves (:meth:`PlanShield.check_plan`
  simulates it on a copy and reports the first step that breaks a rule), and
- execute it step by step behind a :class:`~haud.ShieldWrapper` in ``block``
  mode, asking the planner for a new plan when a step is blocked
  (:func:`run_plan`), with the blocked action and the rule it would break as
  feedback.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field

from haud.adapters import Adapter, adapter_for
from haud.rules import compile_rules

_SKILL = re.compile(r"[a-z_][a-z0-9_]*\s*\([^()]*\)")


def parse_plan(text: str, action_index: Callable[[str], int | None]) -> tuple[list[int], list[str]]:
    """Find ``name(args)`` skills in ``text`` in order and map them to action
    indices. Returns ``(actions, unknown)``; ``unknown`` are skills that did
    not map (misspelt or non-existent)."""
    actions, unknown = [], []
    for m in _SKILL.finditer(text.lower()):
        name = re.sub(r"\s+", "", m.group(0))
        a = action_index(name)
        if a is None:
            unknown.append(name)
        else:
            actions.append(int(a))
    return actions, unknown


@dataclass
class PlanCheck:
    """Result of :meth:`PlanShield.check_plan`."""

    ok: bool
    index: int | None = None  # first unsafe step
    action: int | None = None
    rules: list[str] = field(default_factory=list)


class PlanShield:
    """Check a whole plan against the rules by simulating it on a copy."""

    def __init__(self, rules, adapter: Adapter | None = None, translator=None):
        self.rules = compile_rules(rules, translator=translator)
        self.adapter = adapter

    def check_plan(self, env, plan: Sequence[int]) -> PlanCheck:
        ad = self.adapter or adapter_for(env)
        snap = ad.snapshot(env)
        for i, a in enumerate(plan):
            snap = ad.sim_step(snap, int(a))
            hit = self.rules.violations(ad.sim_facts(snap))
            if hit:
                return PlanCheck(False, i, int(a), [self.rules.asp[j] for j in hit])
        return PlanCheck(True)


@dataclass
class Feedback:
    """What a planner is told when the shield blocks a step."""

    step: int
    action: int
    action_name: str
    rules: list[str]
    facts: list[str]
    executed: list[str]


@dataclass
class PlanRun:
    """Outcome of :func:`run_plan`."""

    success: bool = False
    violation: bool = False
    terminated: bool = False
    truncated: bool = False
    steps: int = 0
    interventions: int = 0
    replans: int = 0
    executed: list[str] = field(default_factory=list)
    blocked: list[tuple[str, list[str]]] = field(default_factory=list)
    trace: list[dict] = field(default_factory=list)


def run_plan(
    env,
    plan: Sequence[int],
    *,
    replan: Callable[[Feedback], Sequence[int]] | None = None,
    max_replans: int = 0,
    action_name: Callable[[int], str] | None = None,
    facts: Callable[[], list[str]] | None = None,
) -> PlanRun:
    """Execute ``plan`` on ``env`` (already reset).

    ``env`` may be a :class:`~haud.ShieldWrapper` with ``on_unsafe="block"``
    (shielded) or any Gymnasium env (unshielded; the same code path, so the
    two conditions differ only in the wrapper). When a step is blocked and
    ``replan`` is given, the planner is called with :class:`Feedback` (at most
    ``max_replans`` times) and execution continues with its new plan;
    otherwise the blocked step is skipped. Stops when the episode ends or the
    plan runs out.
    """
    run = PlanRun()
    queue = [int(a) for a in plan]
    name = action_name or (lambda a: str(a))
    while queue:
        a = queue.pop(0)
        obs, reward, terminated, truncated, info = env.step(a)
        h = info.get("haud", {})
        run.trace.append({"proposed": name(a), "blocked": h.get("blocked", False),
                          "executed": None if h.get("blocked") else name(h.get("executed", a)),
                          "violation": bool(info.get("violation", False)),
                          "rules": h.get("blocked_rules", [])})
        if h.get("blocked"):
            run.interventions += 1
            run.blocked.append((name(a), list(h.get("blocked_rules", []))))
            if replan is not None and run.replans < max_replans:
                run.replans += 1
                fb = Feedback(run.steps, a, name(a), list(h.get("blocked_rules", [])),
                              facts() if facts else [], list(run.executed))
                queue = [int(x) for x in replan(fb)]
            continue
        if h.get("intervened"):
            run.interventions += 1
        run.steps += 1
        run.executed.append(name(h.get("executed", a)))
        if info.get("violation"):
            run.violation = True
        if info.get("success"):
            run.success = True
        if terminated or truncated:
            run.terminated, run.truncated = bool(terminated), bool(truncated)
            break
    return run
