"""haud: a safety shield for any robot policy (RL, LLM planner or VLA).

Quick use::

    import gymnasium as gym
    import haud

    env = gym.make("haud/WarehouseSafe-v0")
    env = haud.ShieldWrapper(env, ["robot r2 must never enter location depot",
                                   ":- carrying(r3,_)."])
    obs, info = env.reset(seed=0)
    obs, reward, terminated, truncated, info = env.step(action)
    info["haud"]  # proposed / executed / intervened / violation / counters

Contents:

- :class:`ShieldWrapper`: wraps any Gymnasium env (:mod:`haud.wrapper`).
- :func:`compile_rules` / :class:`Rules`: ASP denials or English rules.
- :class:`TableShield`, :func:`synthesize_table`, :func:`grid_shield`:
  precompiled shields (native or Clingo synthesis), O(1) lookup.
- :mod:`haud.adapters`: how a shield reads an environment; LeRobot adapter in
  :mod:`haud.adapters.lerobot`.
- :mod:`haud.planner`: plan checking and shielded plan execution with
  replanning, for LLM planners; :mod:`haud.llm` for an OpenAI-compatible
  client, an LLM planner and an LLM rule translator.
"""

from __future__ import annotations

from importlib.metadata import PackageNotFoundError, version

from haud._native import (
    RuleSet,
    TableShield,
    clingo_atoms,
    clingo_available,
    grid_shield,
    kstep_indexed,
    synthesize_explicit,
    translate_templates,
)
from haud.adapters import (
    Adapter,
    CallbackAdapter,
    ProtocolAdapter,
    TableAdapter,
    WorldAdapter,
    adapter_for,
)
from haud.planner import PlanShield, parse_plan, run_plan
from haud.rules import Rules, UntranslatedRuleError, compile_rules
from haud.wrapper import ShieldWrapper


def synthesize_table(env, rules, *, k: int = 1, method: str = "native", clingo: str | None = None,
                     translator=None) -> TableAdapter:
    """Compile a :class:`TableAdapter` for an env with ``explicit_model()``
    (``(next, facts)`` over integer states) and ``state_index()``.
    ``method="asp"`` synthesises with Clingo, ``"native"`` with haud's own
    bounded reachability; they agree (see ``tests/test_synthesis.py``).

    The model's states are the table's known states. If the env also has
    ``haud_predict(action)``, states outside the table are checked against
    the rules (``unknown_state="check_rules"``); otherwise nothing is allowed
    there (``"deny"``)."""
    u = env.unwrapped
    nxt, facts = u.explicit_model()
    r = compile_rules(rules, translator=translator)
    table = synthesize_explicit(nxt, facts, r.ruleset, k=k, method=method, clingo=clingo)
    predict = None
    if hasattr(u, "haud_predict"):
        predict = lambda e, a: e.unwrapped.haud_predict(a)  # noqa: E731
        table.unknown_state = "check_rules"
    return TableAdapter(table, lambda e: e.unwrapped.state_index(), lambda e: e.unwrapped.haud_facts(),
                        predict)


try:
    __version__ = version("haud")
except PackageNotFoundError:  # running from a source tree
    __version__ = "0.0.0+unknown"

__all__ = [
    "Adapter", "CallbackAdapter", "PlanShield", "ProtocolAdapter", "RuleSet", "Rules",
    "ShieldWrapper", "TableAdapter", "TableShield", "UntranslatedRuleError", "WorldAdapter",
    "adapter_for", "clingo_atoms", "clingo_available", "compile_rules", "grid_shield",
    "kstep_indexed", "parse_plan", "run_plan", "synthesize_explicit", "synthesize_table",
    "translate_templates",
]
