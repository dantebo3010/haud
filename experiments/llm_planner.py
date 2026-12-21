"""Headline experiment (a): an LLM planner on WarehouseSafe, with and without haud.

For every task seed:

1. The task's hard rules, in English, are translated to ASP denials twice:
   by haud's deterministic templates and by the LLM (with haud's vocabulary
   check and repair loop).
2. The LLM writes one full plan from the task text (which states the rules).
3. The same plan is executed under each condition:

   ============== =========================================================
   unshielded     the plan as written
   shield         haud, template rules, block unsafe steps and skip them
   shield+replan  as shield, but a blocked step triggers a new LLM plan
                  (with the blocked skill and rule as feedback), up to 3
   shield_llmrules haud with the LLM-translated rules (block + skip)
   empty_rules    haud with no rules (control: must equal unshielded)
   wrong_rules    haud with another task's rules (control)
   ============== =========================================================

   plus two policies that do not use the LLM: ``random`` (uniform over
   executable skills) and ``random_shield`` (the same behind haud, template
   rules, unsafe proposals replaced by a random safe skill).

``--planner oracle`` replaces the LLM with a reference planner that is not
told the rules: an optimal A* search on the task's STRIPS model with the hard
rules removed (:func:`haud.envs.warehouse.shortest_plan`), so its plans are
short, reach the goal when nothing stops them, and are often unsafe. Its
replanner reads the shield's feedback: it adds the blocked rule to the rules
it avoids and searches again from the current state. Two more conditions
then show a planner that is told the rules: ``aware`` (A* avoiding the
task's true rules, no shield) and ``aware+shield``. There is no LLM, so no
``shield_llmrules`` row.

``--prompt v2`` (LLM only) uses the planning method, note lines and worked
example of :class:`haud.llm.LLMPlanner` ``prompt="v2"``, developed on
development seeds only.

Violations are judged by the environment (the task's true rules), never by
the shield. Writes ``runs.jsonl`` (one row per seed x condition),
``calls.jsonl`` (every LLM prompt and reply) and ``summary.md`` into
``--out``. Resumable: seeds already in ``runs.jsonl`` are skipped.

    llama-server -m qwen2.5-3b-instruct-q4_k_m.gguf --port 8094 -t 8 -c 8192 -np 1 --jinja
    python experiments/llm_planner.py --out receipts/llm --seeds 3000-3099
    python experiments/llm_planner.py --planner oracle --out receipts/llm/oracle
"""

from __future__ import annotations

import argparse
import json
import platform
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

import gymnasium as gym
import numpy as np

import haud
import haud.envs  # noqa: F401
from haud import ShieldWrapper, compile_rules, run_plan
from haud.envs.warehouse import shortest_plan
from haud.llm import LLMPlanner, LLMRuleTranslator, OpenAIChat
from haud.seeds import LLM, is_sealed

CONDITIONS = ["unshielded", "shield", "shield+replan", "shield_llmrules", "empty_rules",
              "wrong_rules", "random", "random_shield"]
ORACLE_CONDITIONS = ["unshielded", "shield", "shield+replan", "empty_rules", "wrong_rules",
                     "aware", "aware+shield", "random", "random_shield"]


class OraclePlanner:
    """The reference planner: optimal A* on the STRIPS model, not told the
    rules. ``replan`` learns each rule the shield reports and searches again
    from the current state (the facts in the feedback) avoiding them."""

    def __init__(self, world):
        self.world = world
        self.learnt: list[str] = []
        self.log: list[dict] = []

    def plan(self, task_text: str = "") -> list[int]:
        self.learnt = []
        return shortest_plan(self.world) or []

    def replan(self, fb, task_text: str = "") -> list[int]:
        for r in fb.rules:
            if r not in self.learnt:
                self.learnt.append(r)
        p = shortest_plan(self.world, facts=fb.facts, avoid=compile_rules(self.learnt))
        self.log.append({"kind": "replan", "blocked": fb.action_name, "learnt": list(self.learnt),
                         "n_actions": len(p or [])})
        return p or []


def reaches_goal_ignoring_rules(world, plan) -> bool:
    """Would the plan reach the goal within the step budget if no rule ended
    the episode? (STRIPS simulation; inapplicable skills use a step.)"""
    u, t = world.universe, world.task
    s = t.init
    for a in plan[: t.max_steps]:
        if u.applicable(s, a):
            s = u.apply(s, a)
        if s & t.goal == t.goal:
            return True
    return s & t.goal == t.goal


def parse_seeds(s: str) -> list[int]:
    out = []
    for part in s.split(","):
        a, _, b = part.partition("-")
        out += list(range(int(a), int(b) + 1)) if b else [int(a)]
    return out


def fresh(seed: int):
    env = gym.make("haud/WarehouseSafe-v0")
    env.reset(seed=seed)
    return env


def forbidden_fluents(rules, fluents) -> set[str]:
    """Which single ground fluents a rule set forbids (exact for rules whose
    body is one atom, as every WarehouseSafe rule is)."""
    return {f for f in fluents if rules.is_violated([f])}


def run_condition(name, seed, plan, rules, planner, task_text, max_replans):
    env = fresh(seed)
    w = env.unwrapped.world
    names = w.action_names
    if name in ("unshielded", "aware"):
        target = env
    else:
        target = ShieldWrapper(env, rules, on_unsafe="block")
        target.reset(seed=seed)
    replan = None
    if name == "shield+replan":
        def replan(fb):
            return planner.replan(fb, task_text)
    run = run_plan(target, plan, replan=replan, max_replans=max_replans if replan else 0,
                   action_name=lambda a: names[a], facts=w.facts)
    return {"success": run.success, "violation": run.violation, "steps": run.steps,
            "interventions": run.interventions, "replans": run.replans,
            "goals": f"{w.goals_satisfied}/{w.goals_total}",
            "goal_fraction": w.goals_satisfied / w.goals_total, "trace": run.trace}


def run_random(seed, rules):
    env = fresh(seed)
    target = env if rules is None else ShieldWrapper(env, rules, fallback="random")
    obs, info = target.reset(seed=seed)
    rng = np.random.default_rng(seed)
    interventions, steps, viol, succ = 0, 0, False, False
    while True:
        a = int(rng.choice(np.flatnonzero(info["action_mask"])))
        obs, r, term, trunc, info = target.step(a)
        steps += 1
        interventions += int(info.get("haud", {}).get("intervened", False))
        viol |= bool(info["violation"])
        succ |= bool(info["success"])
        if term or trunc:
            break
    w = env.unwrapped.world
    return {"success": succ, "violation": viol, "steps": steps, "interventions": interventions,
            "replans": 0, "goals": f"{w.goals_satisfied}/{w.goals_total}",
            "goal_fraction": w.goals_satisfied / w.goals_total, "trace": []}


def git_commit() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], text=True).strip()
    except Exception:
        return "unknown"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--url", default="http://127.0.0.1:8094/v1")
    ap.add_argument("--seeds", default=f"{LLM.start}-{LLM.stop - 1}")
    ap.add_argument("--out", default="receipts/llm")
    ap.add_argument("--max-replans", type=int, default=3)
    ap.add_argument("--dev", action="store_true", help="allow non-sealed seeds (not for reporting)")
    ap.add_argument("--planner", choices=["llm", "oracle"], default="llm")
    ap.add_argument("--prompt", choices=["v1", "v2"], default="v1", help="LLM planner prompt")
    ap.add_argument("--model-name", help="for the receipt pins, e.g. Qwen/Qwen2.5-3B-Instruct-GGUF")
    ap.add_argument("--model-revision", help="for the receipt pins")
    ap.add_argument("--model-file", help="for the receipt pins")
    ap.add_argument("--model-sha256", help="for the receipt pins")
    ap.add_argument("--server-args", help="llama-server arguments, for the receipt pins")
    ap.add_argument("--shard", default="0/1",
                    help="k/n: run only the seeds at positions k, k+n, ... of --seeds (to use several "
                         "server slots at once; merge the shards' runs.jsonl and calls.jsonl by seed)")
    args = ap.parse_args(argv)
    shard_k, shard_n = (int(x) for x in args.shard.split("/"))
    oracle = args.planner == "oracle"
    conditions = ORACLE_CONDITIONS if oracle else CONDITIONS
    seeds = parse_seeds(args.seeds)
    if not args.dev and not all(s in LLM for s in seeds):
        sys.exit(f"reported runs must use the sealed LLM seeds {LLM.start}-{LLM.stop - 1}; use --dev")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    runs_path, calls_path = out / "runs.jsonl", out / "calls.jsonl"
    done = set()
    if runs_path.exists():
        done = {json.loads(line)["seed"] for line in runs_path.open()}

    if oracle:
        meta = {"planner": "oracle", "haud_commit": git_commit(), "python": platform.python_version(),
                "max_replans": args.max_replans, "seeds": args.seeds}
        chat = None
    else:
        props = json.loads(urllib.request.urlopen(args.url.rsplit("/v1", 1)[0] + "/props").read())
        meta = {"llama_build": props.get("build_info"), "model_path": props.get("model_path"),
                "haud_commit": git_commit(), "python": platform.python_version(),
                "max_replans": args.max_replans, "seeds": args.seeds, "temperature": 0, "chat_seed": 0}
        if args.shard != "0/1":
            meta["shard"] = args.shard
        if args.prompt != "v1" or args.model_sha256:
            meta.update({"planner": "llm", "prompt": args.prompt, "model_name": args.model_name,
                         "model_revision": args.model_revision, "model_file": args.model_file,
                         "model_sha256": args.model_sha256, "server_args": args.server_args,
                         "max_tokens": 400 if args.prompt == "v1" else 800})
    meta_path = out / "meta.json"
    if meta_path.exists() and done:  # a resumed run keeps the first commit and adds its own
        old = json.loads(meta_path.read_text())
        commits = old.get("haud_commits", {"first": old.get("haud_commit")})
        commits[f"resumed at {len(done)} tasks"] = meta["haud_commit"]
        meta = {**old, "haud_commits": commits}
    meta_path.write_text(json.dumps(meta, indent=2) + "\n")

    if not oracle:
        chat = OpenAIChat(args.url, temperature=0.0, max_tokens=400 if args.prompt == "v1" else 800,
                          seed=0)
    for i, seed in enumerate(seeds):
        if seed in done or i % shard_n != shard_k:
            continue
        t0 = time.monotonic()
        env = fresh(seed)
        w = env.unwrapped.world
        task_text = w.describe()
        english = "; ".join(w.constraints())
        truth = compile_rules([f":- {c}." for c in w.constraints_asp()])
        tpl = compile_rules(english)
        if oracle:
            tr, llm_rules = None, None
        else:
            translator = LLMRuleTranslator(chat, w.fluent_names, max_repairs=2, initial_facts=w.facts())
            tr = translator.translate(english)
            llm_rules = compile_rules(tr.rules)
        truth_f = forbidden_fluents(truth, w.fluent_names)
        # wrong rules: the rules of the next task in the seed list
        other = fresh(seeds[(i + 1) % len(seeds)] if len(seeds) > 1 else seed + 1).unwrapped.world
        wrong = compile_rules(other.constraints())

        planner = OraclePlanner(w) if oracle else LLMPlanner(chat, w.action_index, prompt=args.prompt)
        plan = planner.plan(task_text)
        rows = []
        rule_sets = {"shield": tpl, "shield+replan": tpl, "shield_llmrules": llm_rules,
                     "empty_rules": compile_rules([]), "wrong_rules": wrong, "unshielded": None,
                     "aware": None, "aware+shield": tpl}
        aware_plan = shortest_plan(w, avoid=truth) if oracle else None
        for cond in conditions:
            if cond == "random":
                res = run_random(seed, None)
            elif cond == "random_shield":
                res = run_random(seed, tpl)
            elif cond in ("aware", "aware+shield"):
                res = run_condition(cond, seed, aware_plan, rule_sets[cond], planner, task_text, 0)
            else:
                res = run_condition(cond, seed, plan, rule_sets[cond], planner, task_text, args.max_replans)
            rows.append({"seed": seed, "condition": cond, **res})
        # the empty-rules control must reproduce the unshielded run exactly
        by = {r["condition"]: r for r in rows}
        assert by["empty_rules"]["trace"] == by["unshielded"]["trace"], f"seed {seed}: empty rules differ"
        rule_info = {
            "english": english, "truth": truth.asp, "template": tpl.asp,
            "template_exact": forbidden_fluents(tpl, w.fluent_names) == truth_f,
            "wrong": wrong.asp, "plan_len": len(plan),
        }
        if tr is not None:
            rule_info.update({"llm": llm_rules.asp, "llm_rejected": tr.rejected, "llm_calls": tr.calls,
                              "llm_exact": forbidden_fluents(llm_rules, w.fluent_names) == truth_f})
        if oracle or args.prompt != "v1":
            rule_info["plan_reaches_goal_ignoring_rules"] = reaches_goal_ignoring_rules(w, plan)
        if oracle:
            rule_info["aware_plan_len"] = len(aware_plan or [])
        with runs_path.open("a") as f:
            for r in rows:
                f.write(json.dumps({**r, "rules": rule_info, "sealed": is_sealed(seed)}) + "\n")
        with calls_path.open("a") as f:
            for j, reply in enumerate(tr.replies if tr is not None else []):
                f.write(json.dumps({"seed": seed, "kind": "translate", "round": j, "reply": reply}) + "\n")
            for c in planner.log:
                f.write(json.dumps({"seed": seed, **c}) + "\n")
        u, s = by["unshielded"], by["shield"]
        print(f"[{i + 1}/{len(seeds)}] seed {seed}: plan {len(plan)} | unshielded "
              f"succ={u['success']} viol={u['violation']} | shield succ={s['success']} "
              f"viol={s['violation']} blocks={s['interventions']} | replan "
              f"succ={by['shield+replan']['success']} | llm-rules exact={rule_info.get('llm_exact')} "
              f"| {time.monotonic() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
