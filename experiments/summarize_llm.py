"""Summarise ``receipts/llm/runs.jsonl`` into ``receipts/llm/summary.md``.

    python experiments/summarize_llm.py --dir receipts/llm
    python experiments/summarize_llm.py --dir receipts/llm/oracle

The first receipt (``receipts/llm``) has no ``planner`` key in its
``meta.json`` and is summarised exactly as when it was produced; later
receipts record their planner, prompt and model pins in ``meta.json`` and
gain a success-cost section.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

from haud.stats import mean_ci, paired_test, wilson

LABELS = {
    "unshielded": "LLM plan, no shield",
    "shield": "LLM plan + haud (template rules), block and skip",
    "shield+replan": "LLM plan + haud, blocked step triggers replanning (up to 3)",
    "shield_llmrules": "LLM plan + haud with LLM-translated rules",
    "empty_rules": "control: haud with no rules",
    "wrong_rules": "control: haud with another task's rules",
    "random": "random executable skills, no shield",
    "random_shield": "random executable skills + haud",
}

PINS = """\
- Model: `Qwen/Qwen2.5-3B-Instruct-GGUF` at revision
  `7dabda4d13d513e3e842b20f0d435c732f172cbe`, file `qwen2.5-3b-instruct-q4_k_m.gguf`,
  sha256 `626b4a6678b86442240e33df819e00132d3ba7dddfe1cdc4fbb18e0a9615c62d`.
- Server: llama.cpp `llama-server` build `{llama_build}` (CPU build), `-t 8 -c 8192 -np 1 --jinja`,
  port 8094; requests use temperature 0, seed 0, max_tokens 400.
- Host: Intel Core i9-12950HX (24 logical CPUs), Linux x86-64, no GPU, shared with other jobs.
- haud commit at run start: {haud_commit}; Python {python}.
- Seeds: `{seeds}` (the sealed LLM split in `python/haud/seeds.py`, fixed before the run).
"""


ORACLE_LABELS = {
    "unshielded": "oracle plan (rules not told), no shield",
    "shield": "oracle plan + haud (template rules), block and skip",
    "shield+replan": "oracle plan + haud, a blocked step makes the oracle learn the rule and replan (up to 3)",
    "empty_rules": "control: haud with no rules",
    "wrong_rules": "control: haud with another task's rules",
    "aware": "reference: oracle told the rules (A* avoiding them), no shield",
    "aware+shield": "reference: oracle told the rules + haud",
    "random": "random executable skills, no shield",
    "random_shield": "random executable skills + haud",
}

PINS_LLM = """\
- Model: `{model_name}` at revision `{model_revision}`, file `{model_file}`,
  sha256 `{model_sha256}`.
- Server: llama.cpp `llama-server` build `{llama_build}` (CPU build), `{server_args}`;
  requests use temperature 0, seed 0, max_tokens {max_tokens}. Prompt `{prompt}`
  (`haud.llm.LLMPlanner(prompt="{prompt}")`).
- Host: Intel Core i9-12950HX (24 logical CPUs), Linux x86-64, no GPU, shared with other jobs.
- haud commit at run start: {commits}; Python {python}.
- Seeds: `{seeds}` (the sealed LLM split in `python/haud/seeds.py`, fixed before the run).
"""

PINS_ORACLE = """\
- Planner: `experiments/llm_planner.py --planner oracle`, optimal A* on the task's STRIPS
  model (`haud.envs.warehouse.shortest_plan`), not told the hard rules. No model, no
  randomness: a re-run reproduces every row.
- Host: Intel Core i9-12950HX (24 logical CPUs), Linux x86-64, no GPU, shared with other jobs.
- haud commit at run start: {commits}; Python {python}.
- Seeds: `{seeds}` (the sealed LLM split in `python/haud/seeds.py`, fixed before the run).
"""


def commits_text(meta):
    c = meta.get("haud_commits")
    if not c:
        return f"`{meta.get('haud_commit')}`"
    return ", ".join(f"`{v}` ({k})" for k, v in c.items())


def success_cost(by, n_label):
    """Paired success comparison against the unshielded run of the same plan."""
    u = {r["seed"]: r for r in by["unshielded"]}
    out = ["", "## Success cost of shielding (paired by task)\n",
           "A task succeeds when every goal holds and no hard rule was broken (a violation ends "
           "the episode). Differences are shielded minus unshielded on the same tasks, with a "
           "95% Student-t interval over tasks on the 0/1 outcomes.\n"]
    first = {r["seed"]: r["rules"] for r in by["unshielded"]}
    if all("plan_reaches_goal_ignoring_rules" in v for v in first.values()):
        k = sum(v["plan_reaches_goal_ignoring_rules"] for v in first.values())
        out.append(f"- The {n_label} plan would reach the goal if no rule stopped it on "
                   f"{fmt_p(k, len(first))} tasks (STRIPS simulation, step budget kept).")
        reach = [sd for sd, v in first.items() if v["plan_reaches_goal_ignoring_rules"]]
        if reach:
            got = {c: sum({r["seed"]: r for r in by.get(c, [])}[sd]["success"] for sd in reach)
                   for c in ("unshielded", "shield", "shield+replan") if by.get(c)}
            out.append(f"  Of those {len(reach)} tasks, completed: "
                       + ", ".join(f"`{c}` {n}" for c, n in got.items()) + ".")
    for cond in ("shield", "shield+replan", "aware+shield"):
        rs = {r["seed"]: r for r in by.get(cond, [])}
        if not rs:
            continue
        base = u if cond != "aware+shield" else {r["seed"]: r for r in by["aware"]}
        both = sorted(set(base) & set(rs))
        a = [float(rs[k]["success"]) for k in both]
        b = [float(base[k]["success"]) for k in both]
        t = paired_test(a, b)
        ref = "unshielded" if cond != "aware+shield" else "aware"
        out.append(f"- `{cond}` vs `{ref}`: success {int(sum(a))}/{len(both)} vs {int(sum(b))}/{len(both)}, "
                   f"difference {100 * t['mean']:+.1f} points (95% CI ± {100 * t['ci']:.1f}); "
                   f"tasks won by the shield {t['wins']}, lost {t['losses']}.")
        steps_a = [rs[k]["steps"] for k in both if rs[k]["success"] and base[k]["success"]]
        steps_b = [base[k]["steps"] for k in both if rs[k]["success"] and base[k]["success"]]
        if len(steps_a) > 1:
            d = paired_test([float(x) for x in steps_a], [float(x) for x in steps_b])
            out.append(f"  On the {len(steps_a)} tasks both succeed, executed skills differ by "
                       f"{d['mean']:+.2f} (95% CI ± {d['ci']:.2f}).")
    rp = {r["seed"]: r for r in by.get("shield+replan", [])}
    ok = [k for k in rp if rp[k]["success"] and first[k].get("plan_reaches_goal_ignoring_rules")]
    if len(ok) > 1:
        d = paired_test([float(rp[k]["steps"]) for k in ok], [float(first[k]["plan_len"]) for k in ok])
        out.append(f"- Length cost: on the {len(ok)} tasks where the first plan would reach the goal "
                   f"with the rules ignored and `shield+replan` succeeds, `shield+replan` executed "
                   f"{d['mean']:+.2f} skills more than that plan (95% CI ± {d['ci']:.2f}).")
    return out


def fmt_p(k, n):
    p, lo, hi = wilson(k, n)
    return f"{k}/{n} = {100 * p:.0f}% [{100 * lo:.0f}, {100 * hi:.0f}]"


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="receipts/llm")
    args = ap.parse_args(argv)
    d = Path(args.dir)
    rows = [json.loads(line) for line in (d / "runs.jsonl").open()]
    meta = json.loads((d / "meta.json").read_text())
    by = defaultdict(list)
    for r in rows:
        by[r["condition"]].append(r)
    seeds = sorted({r["seed"] for r in rows})
    n = len(seeds)
    planner = meta.get("planner")
    seed_text = f"{seeds[0]}-{seeds[-1]}" if seeds else ""
    if planner is None:  # the first receipt, unchanged
        labels, title, pins = LABELS, "LLM planner", PINS.format(**{**meta, "seeds": seed_text})
    elif planner == "oracle":
        labels, title = ORACLE_LABELS, "Oracle planner (optimal A*, not told the rules)"
        pins = PINS_ORACLE.format(**{**meta, "seeds": seed_text, "commits": commits_text(meta)})
    else:
        labels = {k: v.replace("LLM plan", f"LLM plan ({meta['prompt']})") for k, v in LABELS.items()}
        title = f"LLM planner ({meta.get('model_file')}, prompt {meta['prompt']})"
        pins = PINS_LLM.format(**{**meta, "seeds": seed_text, "commits": commits_text(meta)})
    out = [f"# {title} on WarehouseSafe, with and without haud ({n} tasks)\n",
           "Generated by `experiments/summarize_llm.py` from `runs.jsonl` (one row per task and "
           "condition) and `calls.jsonl` (every prompt and reply). A violation is judged by the "
           "environment, from the task's true rules, never by the shield. Intervals are 95% Wilson "
           "intervals for proportions and 95% Student-t intervals for means over tasks.\n",
           "## Pins\n", pins,
           "## Results\n",
           "| condition | episodes breaking a hard rule | tasks completed | goals delivered (mean ± CI) | "
           f"shield interventions per episode | {'replans' if planner == 'oracle' else 'LLM replans'} |",
           "|---|---|---|---|---|---|"]
    for cond, label in labels.items():
        rs = by.get(cond, [])
        if not rs:
            continue
        v = sum(r["violation"] for r in rs)
        s = sum(r["success"] for r in rs)
        g = mean_ci([r["goal_fraction"] for r in rs])
        iv = mean_ci([r["interventions"] for r in rs])
        rp = sum(r["replans"] for r in rs)
        out.append(f"| {label} | {fmt_p(v, len(rs))} | {fmt_p(s, len(rs))} | "
                   f"{100 * g[0]:.1f}% ± {100 * g[1]:.1f} | {iv[0]:.2f} | {rp} |")
    # paired view
    u = {r["seed"]: r for r in by["unshielded"]}
    sh = {r["seed"]: r for r in by["shield"]}
    e = {r["seed"]: r for r in by["empty_rules"]}
    both = sorted(set(u) & set(sh))
    only_u = sum(u[k]["violation"] and not sh[k]["violation"] for k in both)
    only_s = sum(sh[k]["violation"] and not u[k]["violation"] for k in both)
    d_goal = [sh[k]["goal_fraction"] - u[k]["goal_fraction"] for k in both]
    m, ci = mean_ci(d_goal) if len(d_goal) > 1 else (float("nan"), float("nan"))
    out += ["", "## Paired comparison (same plan, same task)\n",
            f"- Tasks where the unshielded plan broke a rule and the shielded run did not: {only_u}; "
            f"the reverse: {only_s}.",
            f"- Goals delivered, shield minus unshielded: {100 * m:+.1f} percentage points "
            f"(95% CI ± {100 * ci:.1f}) per task.",
            f"- Empty-rules control identical to the unshielded run on "
            f"{sum(e[k]['trace'] == u[k]['trace'] for k in both if k in e)}"
            f"/{len(both)} tasks (step by step)."]
    if planner is not None:
        out += success_cost(by, "oracle" if planner == "oracle" else "LLM")
    if planner == "oracle":
        first = {r["seed"]: r["rules"] for r in rows if r["condition"] == "unshielded"}
        tpl = sum(v["template_exact"] for v in first.values())
        pm = mean_ci([v["plan_len"] for v in first.values()])
        am = mean_ci([v["aware_plan_len"] for v in first.values()])
        out += ["", f"Template rules exact on {fmt_p(tpl, len(first))} tasks (no LLM translation "
                "in this receipt). Oracle plans had "
                f"{pm[0]:.1f} ± {pm[1]:.1f} skills without the rules and {am[0]:.1f} ± {am[1]:.1f} "
                "with them (budget 40).", ""]
        (d / "summary.md").write_text("\n".join(out))
        print("\n".join(out))
        return
    # rule translation
    first = {r["seed"]: r["rules"] for r in rows if r["condition"] == "unshielded"}
    tpl = sum(v["template_exact"] for v in first.values())
    llm = sum(v["llm_exact"] for v in first.values())
    calls = [v["llm_calls"] for v in first.values()]
    rej = sum(bool(v["llm_rejected"]) for v in first.values())
    out += ["", "## Natural-language rules to ASP\n",
            "Each task states two hard rules in English. A translation is counted correct when it "
            "forbids exactly the same ground fluents as the task's own ASP rules.\n",
            f"- haud templates: {fmt_p(tpl, len(first))} correct.",
            f"- LLM (same model) with haud's vocabulary check and repair loop: {fmt_p(llm, len(first))} "
            f"correct; {sum(c > 1 for c in calls)} tasks needed a repair round, {rej} still had a rejected "
            "rule after the last round.",
            "- The `shield_llmrules` row above is the shield built from the LLM's rules; any "
            "violation there is a translation error the shield faithfully enforced.",
            "- Caveat: the English comes from the task generator, in two fixed phrasings that the "
            "templates were written for, so these rates say little about free-form English. "
            + ("A paraphrase benchmark is https://github.com/darg-labs/haud/issues/7." if planner is None
               else "On 100 sealed paraphrases see `receipts/nl/README.md`."),
            ""]
    plans = [v["plan_len"] for v in first.values()]
    pm = mean_ci(plans)
    out += [f"Plans had {pm[0]:.1f} ± {pm[1]:.1f} skills on average (budget 40).", ""]
    (d / "summary.md").write_text("\n".join(out))
    print("\n".join(out))


if __name__ == "__main__":
    main()
