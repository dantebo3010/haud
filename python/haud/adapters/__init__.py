"""Adapters: how a shield sees an environment.

A shield needs two things from the world: the facts that hold now, and the
facts that would hold after an action (a one-step model). An adapter
provides them. Pick the one that matches what your environment can do:

- :class:`WorldAdapter`: the environment can copy its own state and step the
  copy (``env.unwrapped.world.copy()`` / ``.step(a)`` / ``.facts()``), as the
  ported warehouse and rus's skill world do. Exact, no extra model needed.
- :class:`CallbackAdapter`: you supply ``facts(env)`` and
  ``predict(env, action)`` yourself (your own dynamics model or simulator).
- :class:`ProtocolAdapter`: the environment implements ``haud_facts()`` and
  ``haud_predict(action)``.
- :class:`TableAdapter`: a precompiled :class:`haud.TableShield` plus a
  function that maps the environment to its integer state. O(1) lookups.

:func:`adapter_for` picks one automatically.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any


class Adapter:
    """Base class. ``n_actions`` and :meth:`facts` are required; a shield
    built from rules also needs :meth:`predict`; a table shield needs
    :meth:`state` (and uses ``table``)."""

    n_actions: int = 0
    table = None  # a TableShield, for table-backed adapters

    def facts(self, env) -> list[str]:  # pragma: no cover - interface
        raise NotImplementedError

    def predict(self, env, action: int) -> list[str]:  # pragma: no cover - interface
        raise NotImplementedError

    def state(self, env) -> int:  # pragma: no cover - interface
        raise NotImplementedError

    def action_name(self, env, action: int) -> str:
        return str(action)

    # Plan simulation (optional): copy the state, step the copy.
    def snapshot(self, env) -> Any:  # pragma: no cover - interface
        raise NotImplementedError(f"{type(self).__name__} cannot simulate plans")

    def sim_step(self, snap, action: int) -> Any:  # pragma: no cover - interface
        raise NotImplementedError

    def sim_facts(self, snap) -> list[str]:  # pragma: no cover - interface
        raise NotImplementedError


class WorldAdapter(Adapter):
    """For environments whose ``unwrapped.world`` has ``copy()``, ``step(a)``,
    ``facts()``, ``action_mask()`` and ``n_actions``. An inapplicable action
    changes nothing, so its prediction is the current facts."""

    def __init__(self, env):
        self.n_actions = int(env.unwrapped.world.n_actions)

    @staticmethod
    def _world(env):
        return env.unwrapped.world

    def facts(self, env) -> list[str]:
        return list(self._world(env).facts())

    def predict(self, env, action: int) -> list[str]:
        return self.sim_facts(self.sim_step(self.snapshot(env), action))

    def action_name(self, env, action: int) -> str:
        return self._world(env).action_names[action]

    def snapshot(self, env):
        return self._world(env).copy()

    def sim_step(self, snap, action: int):
        if not snap.done:
            snap.step(int(action))
        return snap

    def sim_facts(self, snap) -> list[str]:
        return list(snap.facts())


class CallbackAdapter(Adapter):
    """From callables: ``facts(env) -> facts`` and ``predict(env, a) -> facts``."""

    def __init__(self, n_actions: int, facts: Callable, predict: Callable,
                 action_name: Callable | None = None):
        self.n_actions = int(n_actions)
        self._facts, self._predict, self._name = facts, predict, action_name

    def facts(self, env) -> list[str]:
        return list(self._facts(env))

    def predict(self, env, action: int) -> list[str]:
        return list(self._predict(env, int(action)))

    def action_name(self, env, action: int) -> str:
        return self._name(action) if self._name else str(action)


class ProtocolAdapter(Adapter):
    """For environments that implement ``haud_facts()`` and
    ``haud_predict(action)`` (on ``env.unwrapped``)."""

    def __init__(self, env):
        self.n_actions = int(env.action_space.n)

    def facts(self, env) -> list[str]:
        return list(env.unwrapped.haud_facts())

    def predict(self, env, action: int) -> list[str]:
        return list(env.unwrapped.haud_predict(int(action)))


class TableAdapter(Adapter):
    """A precompiled table shield. ``state_fn(env) -> int`` gives the table's
    state index; ``facts_fn(env)`` (optional) lets the wrapper also report
    rule violations after each step; ``predict_fn(env, action)`` (optional)
    lets the wrapper check the rules in states the table does not cover, when
    ``table.unknown_state == "check_rules"``."""

    def __init__(self, table, state_fn: Callable, facts_fn: Callable | None = None,
                 predict_fn: Callable | None = None):
        self.table = table
        self.n_actions = int(table.n_actions)
        self._state, self._facts, self._predict = state_fn, facts_fn, predict_fn

    @property
    def can_predict(self) -> bool:
        return self._predict is not None

    def state(self, env) -> int:
        return int(self._state(env))

    def facts(self, env) -> list[str]:
        return list(self._facts(env)) if self._facts else []

    def predict(self, env, action: int) -> list[str]:
        if self._predict is None:
            raise NotImplementedError("TableAdapter was built without predict_fn")
        return list(self._predict(env, int(action)))


def adapter_for(env) -> Adapter:
    """Pick an adapter for ``env``: a ``haud_adapter()`` method if the env has
    one, else the world protocol, else the ``haud_facts``/``haud_predict``
    protocol. Raises ``TypeError`` if none applies."""
    u = env.unwrapped
    if hasattr(u, "haud_adapter"):
        return u.haud_adapter()
    w = getattr(u, "world", None)
    if w is not None and all(hasattr(w, m) for m in ("copy", "step", "facts", "n_actions")):
        return WorldAdapter(env)
    if hasattr(u, "haud_facts") and hasattr(u, "haud_predict"):
        return ProtocolAdapter(env)
    raise TypeError(
        f"no haud adapter for {type(u).__name__}: pass adapter=CallbackAdapter(...) "
        "or TableAdapter(...), or implement haud_facts()/haud_predict(action)"
    )


__all__ = [
    "Adapter", "CallbackAdapter", "ProtocolAdapter", "TableAdapter", "WorldAdapter",
    "adapter_for",
]
