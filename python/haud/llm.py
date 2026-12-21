"""A dependency-free client for OpenAI-compatible chat servers, and the two
things haud uses it for: translating English rules into ASP denials
(:class:`LLMRuleTranslator`) and planning (:class:`LLMPlanner`).

Tested against llama.cpp ``llama-server``; any server with
``POST /v1/chat/completions`` should work.
"""

from __future__ import annotations

import json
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


class LLMPlanner:
    """A plan-emitting LLM policy for the warehouse tasks.

    ``plan(task_text)`` asks for a full plan; ``replan(feedback, task_text)``
    asks for a new plan from the current state after the shield blocked a
    step. Replies are parsed with :func:`haud.planner.parse_plan`. Every call
    is appended to ``log`` (prompt, reply, timing) for the receipts.
    """

    def __init__(self, chat, action_index: Callable[[str], int | None]):
        self.chat, self.action_index = chat, action_index
        self.log: list[dict] = []

    def _ask(self, user: str, kind: str) -> list[int]:
        r = self.chat.complete(PLANNER_SYSTEM, user)
        actions, unknown = parse_plan(r.text, self.action_index)
        self.log.append({"kind": kind, "user": user, "reply": r.text, "seconds": round(r.seconds, 3),
                         "prompt_tokens": r.prompt_tokens, "completion_tokens": r.completion_tokens,
                         "n_actions": len(actions), "unknown": unknown})
        return actions

    def plan(self, task_text: str) -> list[int]:
        return self._ask(f"{task_text}\n\n{SKILLS_HELP}\n\nWrite the full plan.", "plan")

    def replan(self, fb: Feedback, task_text: str) -> list[int]:
        rules = "; ".join(fb.rules) if fb.rules else "a hard rule"
        user = (
            f"{task_text}\n\n{SKILLS_HELP}\n\n"
            f"Skills executed so far: {', '.join(fb.executed) or 'none'}.\n"
            f"Current state: {', '.join(fb.facts)}.\n"
            f"The safety shield blocked {fb.action_name}: it would break the rule {rules}.\n"
            "Write a new plan from the current state that reaches the goal without breaking "
            "any hard rule."
        )
        return self._ask(user, "replan")
