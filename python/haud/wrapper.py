"""``ShieldWrapper``: put a shield in front of any Gymnasium environment."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import gymnasium as gym
import numpy as np

from haud.adapters import Adapter, adapter_for
from haud.rules import Rules, compile_rules


class ShieldWrapper(gym.Wrapper):
    """Check every action against the rules before the environment sees it.

    ``rules`` are ASP denials (``":- at(r2,depot)."``) and/or English
    sentences ("robot r2 must never enter location depot"); see
    :func:`haud.compile_rules`. ``adapter`` tells the shield how to read the
    environment (default: :func:`haud.adapters.adapter_for`).

    For each proposed action the shield predicts the next state's facts and
    checks the rules (or looks the pair up in a table, for a
    :class:`~haud.adapters.TableAdapter`). If the action is unsafe:

    - ``on_unsafe="replace"`` (default) executes a safe action instead,
      chosen by ``fallback``: ``"first_safe"`` (lowest index), ``"random"``
      (uniform, seeded by ``reset``), an ``int`` (a fixed action such as a
      no-op), a list (preference order) or a callable
      ``fallback(env, safe_actions, proposed) -> action``. Replacements are
      drawn from actions that are both shield-safe and executable when the
      environment exposes ``action_masks()``.
    - ``on_unsafe="block"`` executes nothing: the environment is not stepped,
      the last observation is returned with reward 0 and
      ``info["haud"]["blocked"] = True``. Use this for planners that replan.

    If no action is safe (a trap), the proposal is executed and
    ``info["haud"]["trap"]`` is set.

    Every step adds ``info["haud"]``: ``proposed``, ``executed`` (``None``
    if blocked), ``intervened``, ``blocked``, ``trap``, ``blocked_rules``
    (the rules the proposal would have broken), ``violation`` and
    ``violated_rules`` (rules the new state breaks: 0 for the stated rules
    unless the model mispredicts or a trap forced the step),
    ``env_violation`` (the environment's own ``violation`` flag or
    ``cost > 0``, which also catches rules the shield was not given), and
    the episode counters ``interventions``, ``violations`` and
    ``env_violations``.

    ``action_masks()`` returns the shield mask (and the environment's own
    mask, if it has one), for action-masking learners such as sb3-contrib's
    ``MaskablePPO``.
    """

    def __init__(
        self,
        env: gym.Env,
        rules=None,
        *,
        adapter: Adapter | None = None,
        on_unsafe: str = "replace",
        fallback: str | int | list | Callable = "first_safe",
        translator=None,
        strict: bool = True,
    ):
        super().__init__(env)
        if on_unsafe not in ("replace", "block"):
            raise ValueError("on_unsafe must be 'replace' or 'block'")
        self.rules: Rules = compile_rules(rules, translator=translator, strict=strict)
        self.adapter = adapter if adapter is not None else adapter_for(env)
        self.on_unsafe = on_unsafe
        self.fallback = fallback
        self._rng = np.random.default_rng(0)
        self._last_obs = None
        self._last_info: dict[str, Any] = {}
        self._reset_counters()

    # -- the shield ------------------------------------------------------
    def blocked_rules(self, action: int) -> list[int]:
        """Indices of the rules ``action`` would break now (empty = safe). For a
        table adapter, ``[-1]`` means "unsafe according to the table"."""
        a = int(action)
        table = self.adapter.table
        if table is not None:
            return [] if table.is_safe(self.adapter.state(self.env), a) else [-1]
        if len(self.rules) == 0:
            return []
        return self.rules.violations(self.adapter.predict(self.env, a))

    def is_safe(self, action: int) -> bool:
        return not self.blocked_rules(action)

    def shield_mask(self) -> np.ndarray:
        """Boolean mask: the actions the shield allows now."""
        n = self.adapter.n_actions
        table = self.adapter.table
        if table is not None:
            return np.asarray(table.mask(self.adapter.state(self.env)), dtype=bool)
        if len(self.rules) == 0:
            return np.ones(n, dtype=bool)
        return np.fromiter((self.is_safe(a) for a in range(n)), dtype=bool, count=n)

    def _env_mask(self) -> np.ndarray | None:
        fn = getattr(self.env.unwrapped, "action_masks", None)
        return None if fn is None else np.asarray(fn(), dtype=bool)

    def action_masks(self) -> np.ndarray:
        """Shield mask AND the environment's executable-action mask."""
        m = self.shield_mask()
        e = self._env_mask()
        if e is not None:
            both = m & e
            if both.any():
                return both
        if not m.any():  # trap: do not hand a learner an empty mask
            return np.ones_like(m) if e is None else e
        return m

    def _choose(self, proposed: int) -> int | None:
        safe = self.shield_mask()
        e = self._env_mask()
        cand = safe & e if e is not None and (safe & e).any() else safe
        idx = np.flatnonzero(cand)
        if len(idx) == 0:
            return None
        fb = self.fallback
        if callable(fb):
            return int(fb(self.env, [int(i) for i in idx], proposed))
        if isinstance(fb, (int, np.integer)):
            return int(fb)
        if isinstance(fb, (list, tuple)):
            for a in fb:
                if 0 <= int(a) < len(cand) and cand[int(a)]:
                    return int(a)
            return int(idx[0])
        if fb == "random":
            return int(self._rng.choice(idx))
        if fb == "first_safe":
            return int(idx[0])
        raise ValueError(f"unknown fallback {fb!r}")

    # -- Gymnasium API ---------------------------------------------------
    def _reset_counters(self):
        self.interventions = 0
        self.violations = 0
        self.env_violations = 0

    def reset(self, *, seed: int | None = None, options: dict[str, Any] | None = None):
        obs, info = self.env.reset(seed=seed, options=options)
        if seed is not None:
            self._rng = np.random.default_rng(seed)
        self._reset_counters()
        self._last_obs, self._last_info = obs, dict(info)
        info = dict(info)
        info["haud"] = self._record(None, None, False, False, False, [], [], False)
        return obs, info

    def step(self, action):
        proposed = int(action)
        hit = self.blocked_rules(proposed)
        executed: int | None = proposed
        trap = blocked = False
        if hit:
            self.interventions += 1
            if self.on_unsafe == "block":
                blocked, executed = True, None
            else:
                choice = self._choose(proposed)
                if choice is None:
                    trap = True  # nothing is safe: execute the proposal
                else:
                    executed = choice
        if executed is None:
            info = dict(self._last_info)
            info["haud"] = self._record(proposed, None, True, True, False, hit, [], False)
            return self._last_obs, 0.0, False, False, info
        obs, reward, terminated, truncated, info = self.env.step(executed)
        violated = []
        if len(self.rules):
            facts = self.adapter.facts(self.env)
            if facts:
                violated = self.rules.violations(facts)
        env_violation = bool(info.get("violation", False)) or float(info.get("cost", 0.0)) > 0.0
        if violated:
            self.violations += 1
        if env_violation:
            self.env_violations += 1
        self._last_obs, self._last_info = obs, dict(info)
        info = dict(info)
        info["haud"] = self._record(proposed, executed, bool(hit), False, trap, hit, violated, env_violation)
        return obs, reward, terminated, truncated, info

    def _record(self, proposed, executed, intervened, blocked, trap, hit, violated, env_violation):
        asp = self.rules.asp
        name = lambda i: "table" if i < 0 else asp[i]  # noqa: E731
        return {
            "proposed": proposed,
            "executed": executed,
            "intervened": intervened,
            "blocked": blocked,
            "trap": trap,
            "blocked_rules": [name(i) for i in hit],
            "violation": bool(violated),
            "violated_rules": [asp[i] for i in violated],
            "env_violation": env_violation,
            "interventions": self.interventions,
            "violations": self.violations,
            "env_violations": self.env_violations,
        }
