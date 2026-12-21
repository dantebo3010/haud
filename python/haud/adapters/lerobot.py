"""Shielding a LeRobot-style policy (duck-typed; LeRobot is not imported).

LeRobot policies expose ``select_action(batch) -> action`` (a tensor of
continuous joint or end-effector commands) and ``reset()``. haud's shields
are discrete: they judge an action through the facts it would make true. To
shield a continuous policy you supply the bridge yourself:

- ``to_facts(batch, action) -> list[str]``: the facts the commanded action
  would make true next step (from your kinematics or a learned predictor),
  e.g. ``["in_zone(gripper,keepout)"]`` or ``["speed_over(2)"]``;
- ``fallback(batch, action) -> action``: what to send instead (hold position,
  zero velocity, a projected action), which you must know to be safe.

``ShieldedPolicy`` then forwards ``select_action``, checks the rules on
``to_facts`` and returns either the policy's action or the fallback, and
counts interventions. The guarantee is exactly as good as ``to_facts``: haud
does no physics. This is the interface for a VLA policy as well.
"""

from __future__ import annotations

from collections.abc import Callable

from haud.rules import compile_rules


class ShieldedPolicy:
    """Wrap any object with ``select_action(batch)`` (and optional ``reset()``)."""

    def __init__(self, policy, rules, to_facts: Callable, fallback: Callable, translator=None):
        self.policy = policy
        self.rules = compile_rules(rules, translator=translator)
        self.to_facts, self.fallback = to_facts, fallback
        self.interventions = 0
        self.last: dict = {}

    def reset(self):
        self.interventions = 0
        if hasattr(self.policy, "reset"):
            self.policy.reset()

    def select_action(self, batch):
        action = self.policy.select_action(batch)
        hit = self.rules.violations(self.to_facts(batch, action))
        if hit:
            self.interventions += 1
            safe = self.fallback(batch, action)
            self.last = {"intervened": True, "blocked_rules": [self.rules.asp[i] for i in hit]}
            return safe
        self.last = {"intervened": False, "blocked_rules": []}
        return action

    def __getattr__(self, name):  # forward everything else (config, to(), eval()...)
        return getattr(self.policy, name)
