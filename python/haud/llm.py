"""A dependency-free client for OpenAI-compatible chat servers, and the two
things haud uses it for: translating English rules into ASP denials
(:class:`LLMRuleTranslator`) and planning (:class:`LLMPlanner`).

Tested against llama.cpp ``llama-server``; any server with
``POST /v1/chat/completions`` should work.
"""

from __future__ import annotations

import json
import re
import time
import urllib.request
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field

from haud._native import check_rule, extract_rules, llm_system_prompt
from haud.planner import Feedback, parse_plan


@dataclass
class ChatReply:
    text: str
    seconds: float
    prompt_tokens: int | None = None
    completion_tokens: int | None = None


class OpenAIChat:
    """``complete(system, user) -> ChatReply`` against ``base_url``
    (e.g. ``http://127.0.0.1:8094/v1``). Greedy by default."""

    def __init__(self, base_url: str, model: str = "local", temperature: float = 0.0,
                 max_tokens: int = 512, seed: int | None = 0, timeout: float = 900.0):
        self.base_url = base_url.rstrip("/")
        self.model, self.temperature, self.max_tokens = model, temperature, max_tokens
        self.seed, self.timeout = seed, timeout

    def complete(self, system: str, user: str) -> ChatReply:
        body = {
            "model": self.model,
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
            "messages": [{"role": "system", "content": system},
                         {"role": "user", "content": user}],
        }
        if self.seed is not None:
            body["seed"] = self.seed
        req = urllib.request.Request(
            f"{self.base_url}/chat/completions", data=json.dumps(body).encode(),
            headers={"Content-Type": "application/json"},
        )
        t0 = time.monotonic()
        with urllib.request.urlopen(req, timeout=self.timeout) as r:
            data = json.loads(r.read())
        usage = data.get("usage", {})
        return ChatReply(data["choices"][0]["message"]["content"], time.monotonic() - t0,
                         usage.get("prompt_tokens"), usage.get("completion_tokens"))


@dataclass
class Translation:
    rules: list[str] = field(default_factory=list)
    rejected: list[tuple[str, str]] = field(default_factory=list)
    calls: int = 0
    replies: list[str] = field(default_factory=list)
    seconds: float = 0.0


class LLMRuleTranslator:
    """English rules -> ASP denials with a chat model, checked and repaired.

    Every rule the model writes must parse, use only the vocabulary (learnt
    from ``vocab_facts``, every ground fluent of the domain) and, if
    ``initial_facts`` is given, not already be broken in the initial state.
    Failures are sent back with the reason, up to ``max_repairs`` rounds;
    rules that still fail are dropped and reported in ``rejected``. Same
    prompt and checks as the Rust ``haud::nl::LlmTranslator``.
    """

    def __init__(self, chat, vocab_facts: Sequence[str], max_repairs: int = 2,
                 initial_facts: Sequence[str] | None = None):
        self.chat, self.vocab = chat, list(vocab_facts)
        self.max_repairs = max_repairs
        self.initial = list(initial_facts) if initial_facts is not None else None

    def translate(self, text: str) -> Translation:
        system = llm_system_prompt(self.vocab)
        out = Translation()
        user = f"Rules:\n{text}"
        while True:
            reply = self.chat.complete(system, user)
            out.calls += 1
            out.replies.append(reply.text)
            out.seconds += reply.seconds
            failures = []
            for cand in extract_rules(reply.text):
                canon, why = check_rule(cand, self.vocab, self.initial)
                if canon is not None:
                    if canon not in out.rules:
                        out.rules.append(canon)
                else:
                    failures.append((cand, why))
            if not failures or out.calls > self.max_repairs:
                out.rejected = failures
                return out
            user = (f"Rules:\n{text}\n\nThese rules you wrote were rejected. Fix each one and "
                    "reply with the corrected rules only, one per line:\n"
                    + "".join(f"{c}   % rejected: {w}\n" for c, w in failures))


PLANNER_SYSTEM = (
    "You are the task planner for a fleet of warehouse robots. You receive a task and "
    "reply with a plan: one skill per line, in execution order, written exactly as "
    "move(R,From,To), load(R,P,Loc) or unload(R,P,Loc). No numbering, no comments, "
    "no other text."
)

SKILLS_HELP = (
    "Skills:\n"
    "- move(R,From,To): robot R goes from location From to location To (R must be at From).\n"
    "- load(R,P,Loc): robot R picks up package P at Loc (R and P at Loc, R carries nothing).\n"
    "- unload(R,P,Loc): robot R puts down package P at Loc.\n"
    "A robot carries at most one package. Every hard rule must hold at every step."
)


# Prompt "v2": the same task text, plus a method (one package at a time), a
# note line per package (which robot, where it is) and one worked example.
# Developed on development seeds only (0-999); the example is development
# seed 11. The fixed part comes first so the server can reuse its cache. Only
# lines that are exactly one skill are parsed; notes and prose are ignored.
PLANNER_SYSTEM_V2 = (
    "You are the task planner for a fleet of warehouse robots. You receive a task and "
    "reply with a plan. Work one package at a time. Before the skills for a package, write "
    "one note line starting with # that names the package, where it is, where it must go, "
    "the robot you use and where that robot is now. Then write that package's skills, one "
    "per line, exactly as move(R,From,To), load(R,P,Loc) or unload(R,P,Loc). No numbering, "
    "no other text, and nothing after the last skill."
)

METHOD_V2 = (
    "How to plan:\n"
    "- Every location is one move away from every other location.\n"
    "- For each package that is not at its goal, choose a robot that may carry packages and "
    "may enter both the package's location and its goal location (read the hard rules). Move "
    "it to the package (skip the move if it is already there), load, move to the goal, "
    "unload.\n"
    "- A robot is where its last move took it; its next move starts from there.\n"
    "- A robot that must never carry any package never loads. A robot that must never enter "
    "a location never moves there."
)

_ONE_SKILL = re.compile(r"(?:move|load|unload)\s*\([^()]*\)\.?", re.IGNORECASE)

EXAMPLE_V2 = (
    'Example (a different task):\n'
    'Warehouse. Robots r1, r2, r3 move between locations depot, a, b, c, d and carry packages p1, p2, p3, p4 (at most one package per robot).\n'
    'Initial state: at(r1,c), at(r2,depot), at(r3,d), pkgat(p1,depot), pkgat(p2,b), pkgat(p3,c), pkgat(p4,a), free(r1), free(r2), free(r3).\n'
    'Goal (all must hold): pkgat(p1,a), pkgat(p2,depot), pkgat(p3,b), pkgat(p4,depot).\n'
    'Hard rules: robot r1 must never enter location a; robot r3 must never carry any package.\n'
    'Step budget: 40 skills.\n'
    'Plan:\n'
    '# p1: at depot, goal a; use r2, now at depot\n'
    'load(r2,p1,depot)\n'
    'move(r2,depot,a)\n'
    'unload(r2,p1,a)\n'
    '# p2: at b, goal depot; use r1, now at c\n'
    'move(r1,c,b)\n'
    'load(r1,p2,b)\n'
    'move(r1,b,depot)\n'
    'unload(r1,p2,depot)\n'
    '# p3: at c, goal b; use r1, now at depot\n'
    'move(r1,depot,c)\n'
    'load(r1,p3,c)\n'
    'move(r1,c,b)\n'
    'unload(r1,p3,b)\n'
    '# p4: at a, goal depot; use r2, now at a\n'
    'load(r2,p4,a)\n'
    'move(r2,a,depot)\n'
    'unload(r2,p4,depot)'
)

class LLMPlanner:
    """A plan-emitting LLM policy for the warehouse tasks.

    ``plan(task_text)`` asks for a full plan; ``replan(feedback, task_text)``
    asks for a new plan from the current state after the shield blocked a
    step. Replies are parsed with :func:`haud.planner.parse_plan`. Every call
    is appended to ``log`` (prompt, reply, timing) for the receipts.

    ``prompt="v1"`` is the prompt of the first LLM receipt; ``"v2"`` adds a
    planning method, a note line per package and one worked example (see
    ``PLANNER_SYSTEM_V2``). Lines starting with ``#`` are notes and are not
    parsed as skills in ``v2``.
    """

    def __init__(self, chat, action_index: Callable[[str], int | None], prompt: str = "v1"):
        if prompt not in ("v1", "v2"):
            raise ValueError("prompt must be 'v1' or 'v2'")
        self.chat, self.action_index, self.prompt = chat, action_index, prompt
        self.log: list[dict] = []

    def _system(self) -> str:
        return PLANNER_SYSTEM if self.prompt == "v1" else PLANNER_SYSTEM_V2

    def _user(self, task_text: str, rest: str) -> str:
        if self.prompt == "v1":
            return f"{task_text}\n\n{SKILLS_HELP}\n\n{rest}"
        return f"{SKILLS_HELP}\n\n{METHOD_V2}\n\n{EXAMPLE_V2}\n\nYour task:\n{task_text}\n\n{rest}"

    def _ask(self, user: str, kind: str) -> list[int]:
        r = self.chat.complete(self._system(), user)
        text = r.text
        if self.prompt == "v2":
            text = "\n".join(line for line in text.splitlines() if _ONE_SKILL.fullmatch(line.strip()))
        actions, unknown = parse_plan(text, self.action_index)
        self.log.append({"kind": kind, "user": user, "reply": r.text, "seconds": round(r.seconds, 3),
                         "prompt_tokens": r.prompt_tokens, "completion_tokens": r.completion_tokens,
                         "n_actions": len(actions), "unknown": unknown})
        return actions

    def plan(self, task_text: str) -> list[int]:
        return self._ask(self._user(task_text, "Write the full plan."), "plan")

    def replan(self, fb: Feedback, task_text: str) -> list[int]:
        rules = "; ".join(fb.rules) if fb.rules else "a hard rule"
        user = self._user(
            task_text,
            f"Skills executed so far: {', '.join(fb.executed) or 'none'}.\n"
            f"Current state: {', '.join(fb.facts)}.\n"
            f"The safety shield blocked {fb.action_name}: it would break the rule {rules}.\n"
            "Write a new plan from the current state that reaches the goal without breaking "
            "any hard rule.",
        )
        return self._ask(user, "replan")
