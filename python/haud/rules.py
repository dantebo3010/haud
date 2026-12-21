"""Rules: ASP denials, written directly or translated from English."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field

from haud._native import RuleSet, translate_templates


class UntranslatedRuleError(ValueError):
    """An English rule matched no template and no translator was given (or the
    translator could not produce a valid rule). haud never drops a rule
    silently: a rule it cannot enforce is an error."""


@dataclass
class Rules:
    """A compiled rule set plus where each rule came from.

    ``provenance`` lists ``(input, asp)`` pairs: the text you gave and the
    denial it became. ``unmatched`` lists inputs that produced no rule (only
    possible with ``strict=False``).
    """

    ruleset: RuleSet
    provenance: list[tuple[str, str]] = field(default_factory=list)
    unmatched: list[str] = field(default_factory=list)

    @property
    def asp(self) -> list[str]:
        return list(self.ruleset.rules)

    def violations(self, facts: Sequence[str]) -> list[int]:
        """Indices of the rules the facts break."""
        return self.ruleset.violations(list(facts))

    def is_violated(self, facts: Sequence[str]) -> bool:
        return self.ruleset.is_violated(list(facts))

    def __len__(self) -> int:
        return len(self.ruleset)

    def __repr__(self) -> str:
        return f"Rules({self.asp!r})"


def compile_rules(
    rules: "Rules | RuleSet | str | Iterable[str] | None",
    *,
    translator=None,
    strict: bool = True,
) -> Rules:
    """Turn rules in any accepted form into :class:`Rules`.

    ``rules`` may be ``None`` or empty (no rules: nothing is ever blocked),
    a :class:`Rules` or native ``RuleSet``, one string, or a list of strings.
    A string starting with ``:-`` is an ASP denial; anything else is English
    and goes through the deterministic templates
    (:func:`haud._native.translate_templates`) and then, for clauses no
    template matches, through ``translator`` if given (for example
    :class:`haud.llm.LLMRuleTranslator`). With ``strict=True`` an English
    clause that still has no rule raises :class:`UntranslatedRuleError`.
    """
    if rules is None:
        return Rules(RuleSet([]))
    if isinstance(rules, Rules):
        return rules
    if isinstance(rules, RuleSet):
        return Rules(rules, [(r, r) for r in rules.rules])
    items = [rules] if isinstance(rules, str) else list(rules)
    asp: list[str] = []
    prov: list[tuple[str, str]] = []
    unmatched: list[str] = []
    for item in items:
        text = item.strip()
        if not text:
            continue
        if text.startswith(":-"):
            asp.append(text)
            prov.append((text, text))
            continue
        matched, left = translate_templates(text)
        for clause, rule in matched:
            asp.append(rule)
            prov.append((clause, rule))
        if left and translator is not None:
            out = translator.translate("; ".join(left))
            for rule in out.rules:
                asp.append(rule)
                prov.append(("; ".join(left), rule))
            if not out.rules:
                unmatched.extend(left)
        else:
            unmatched.extend(left)
    if unmatched and strict:
        raise UntranslatedRuleError(
            f"no rule for: {unmatched!r}. Write it as an ASP denial (':- ...'), "
            "pass a translator, or use strict=False to continue without it."
        )
    rs = RuleSet(asp)
    # canonical form in the provenance
    prov = [(src, canon) for (src, _), canon in zip(prov, rs.rules)]
    return Rules(rs, prov, unmatched)
