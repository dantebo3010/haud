import pytest

import haud
from haud import RuleSet, UntranslatedRuleError, compile_rules


def test_asp_and_english_mix():
    r = compile_rules([":- holds(carrying(r3,P), T).", "robot r2 must never enter location depot"])
    assert r.asp == [":- carrying(r3,P).", ":- at(r2,depot)."]
    assert r.provenance[1] == ("robot r2 must never enter location depot", ":- at(r2,depot).")
    assert r.violations(["at(r2,depot)", "carrying(r3,p1)"]) == [0, 1]
    assert not r.is_violated(["at(r2,a)"])


def test_unknown_english_is_an_error_not_a_silent_drop():
    with pytest.raises(UntranslatedRuleError):
        compile_rules("be nice to the forklift drivers")
    r = compile_rules("be nice to the forklift drivers", strict=False)
    assert len(r) == 0 and r.unmatched


def test_empty_and_none():
    assert len(compile_rules(None)) == 0
    assert len(compile_rules([])) == 0


def test_syntax_errors_raise():
    with pytest.raises(ValueError):
        RuleSet([":- at(r1,"])
    with pytest.raises(ValueError):  # unsafe variable
        RuleSet([":- at(r1,a), not carrying(r1,P)."])


def test_join_and_comparison():
    r = RuleSet([":- at(R1,L), at(R2,L), R1 != R2.", ":- battery(B), B < 2."])
    assert r.violations(["at(r1,a)", "at(r2,a)"]) == [0]
    assert r.violations(["battery(1)"]) == [1]


def test_template_translation():
    rules, left = haud.translate_templates(
        "The robot must never enter cell (3, 3), and the battery must stay at least 2.")
    assert [a for _, a in rules] == [":- at((3,3)).", ":- battery(B), B < 2."]
    assert left == []
