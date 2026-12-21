from haud.adapters.lerobot import ShieldedPolicy
from haud.llm import ChatReply, LLMPlanner, LLMRuleTranslator
from haud.envs.warehouse import WarehouseWorld


class FakeChat:
    def __init__(self, replies):
        self.replies, self.seen = list(replies), []

    def complete(self, system, user):
        self.seen.append((system, user))
        return ChatReply(self.replies.pop(0), 0.0)


def _world():
    w = WarehouseWorld("WarehouseSafe")
    w.reset(3)
    return w


def test_llm_translator_checks_and_repairs():
    w = _world()
    chat = FakeChat([":- in(r2,depot).\n:- carrying(r3,_).", ":- at(r2,depot)."])
    tr = LLMRuleTranslator(chat, w.fluent_names, max_repairs=2, initial_facts=w.facts())
    out = tr.translate("; ".join(w.constraints()))
    assert out.rules == [":- carrying(r3,_).", ":- at(r2,depot)."]
    assert out.calls == 2 and "unknown predicate" in chat.seen[1][1]
    assert "at/2" in chat.seen[0][0]


def test_llm_translator_gives_up_and_reports():
    w = _world()
    chat = FakeChat([":- at(r2,a).", ":- at(r2,a)."])  # r2 starts at a: broken at t=0
    out = LLMRuleTranslator(chat, w.fluent_names, 1, w.facts()).translate("x")
    assert out.rules == [] and len(out.rejected) == 1 and out.calls == 2


def test_llm_planner_parses_and_logs():
    w = _world()
    p = LLMPlanner(FakeChat(["move(r1,c,b)\nload(r1,p1,b)"]), w.action_index)
    acts = p.plan(w.describe())
    assert [w.action_names[a] for a in acts] == ["move(r1,c,b)", "load(r1,p1,b)"]
    assert p.log[0]["n_actions"] == 2


class Policy:
    def __init__(self):
        self.calls = 0

    def select_action(self, batch):
        self.calls += 1
        return batch["cmd"]

    config = "cfg"


def test_lerobot_style_wrapper():
    sp = ShieldedPolicy(Policy(), [":- speed(S), S > 2."],
                        to_facts=lambda b, a: [f"speed({a})"], fallback=lambda b, a: 0)
    assert sp.select_action({"cmd": 1}) == 1
    assert sp.select_action({"cmd": 5}) == 0
    assert sp.interventions == 1 and sp.last["blocked_rules"] == [":- speed(S), S > 2."]
    assert sp.config == "cfg"


def test_llm_planner_v2_parses_only_skill_lines():
    w = _world()
    reply = ("# p1: at b, goal c; use r1, now at c\nmove(r1,c,b)\nload(r1,p1,b)\n\n"
             "Skills executed so far: move(r2,a,depot).\nAll done.")
    chat = FakeChat([reply])
    p = LLMPlanner(chat, w.action_index, prompt="v2")
    acts = p.plan(w.describe())
    assert [w.action_names[a] for a in acts] == ["move(r1,c,b)", "load(r1,p1,b)"]
    assert "Example" in chat.seen[0][1] and chat.seen[0][1].rstrip().endswith("Write the full plan.")
    v1 = FakeChat(["move(r1,c,b)"])
    LLMPlanner(v1, w.action_index).plan(w.describe())
    assert v1.seen[0][1].startswith(w.describe())
