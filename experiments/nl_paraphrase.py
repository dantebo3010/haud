"""Score English-to-ASP rule translation on hand-written paraphrases (#7).

Reads ``benchmarks/nl_rules/{dev,sealed}.jsonl`` (English rule, domain,
intended ASP denials) and translates every rule three ways:

=============== ==========================================================
templates       haud's deterministic templates alone
llm             the LLM translator alone (haud's vocabulary check and
                repair loop, up to 2 repair rounds)
templates+llm   ``compile_rules(text, translator=llm, strict=False)``:
                templates first, the LLM only for clauses they miss
=============== ==========================================================

Each translation is scored twice:

- **exact**: the same set of canonical denials as the intended ones;
- **equivalent**: the same models. Clingo enumerates the domain's state
  space (every consistent assignment of the domain's fluents) and searches
  for a state that one rule set allows and the other forbids; if there is
  none, the allowed states (the answer sets of state space + rules) are the
  same for both. ``:- not free(r3).`` and ``:- carrying(r3,_).`` are
  equivalent but not an exact match.

and classified as ``correct`` (equivalent), ``flagged`` (not equivalent,
but haud reports a problem: an English clause no template matched, a rule
the LLM's checks rejected, or no rule at all) or ``silent`` (not
equivalent and nothing reported: the dangerous case). For a rule the
vocabulary cannot express the intended set is empty, so producing no rule is
correct.

Writes ``results.jsonl`` (every item, system, rule and model reply),
``meta.json`` and ``summary.md`` into ``--out``.

    python experiments/nl_paraphrase.py --split dev --no-llm --out /tmp/nl
    llama-server -m <model.gguf> --port 8094 -t 4 -c 8192 -np 1 --jinja
    python experiments/nl_paraphrase.py --split sealed --url http://127.0.0.1:8094/v1 \\
        --out receipts/nl/<model> --model-name ... --model-sha256 ...
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import subprocess
import sys
import urllib.request
from collections import Counter, defaultdict
from pathlib import Path

import clingo

from haud import RuleSet, compile_rules, translate_templates
from haud.envs.warehouse import WarehouseWorld
from haud.llm import LLMRuleTranslator, OpenAIChat
from haud.stats import wilson

ROOT = Path(__file__).resolve().parent.parent
SYSTEMS = ["templates", "llm", "templates+llm"]

STATE_SPACE = {
    "warehouse": """
haud_robot(r1;r2;r3). haud_loc(depot;a;b;c;d). haud_pkg(p1;p2;p3;p4).
1 { at(R,L) : haud_loc(L) } 1 :- haud_robot(R).
1 { pkgat(P,L) : haud_loc(L) ; carrying(R,P) : haud_robot(R) } 1 :- haud_pkg(P).
:- haud_robot(R), 2 { carrying(R,P) : haud_pkg(P) }.
haud_busy(R) :- carrying(R,P).
free(R) :- haud_robot(R), not haud_busy(R).
""",
    "grid": """
haud_n(0..5).
1 { at((X,Y)) : haud_n(X), haud_n(Y) } 1.
{ carrying(p1); carrying(p2) }.
1 { battery(B) : haud_n(B) } 1.
""",
}
DOMAIN_PREDICATES = {"at", "pkgat", "carrying", "free", "battery"}


def vocabulary(domain: str) -> list[str]:
    """Every ground fluent of the domain (what the LLM translator is told)."""
    if domain == "warehouse":
        return WarehouseWorld("WarehouseSafe").fluent_names
    cells = [f"at(({x},{y}))" for x in range(6) for y in range(6)]
    return cells + ["carrying(p1)", "carrying(p2)"] + [f"battery({b})" for b in range(6)]


def canonical(rules: list[str]) -> list[str]:
    return sorted(set(RuleSet(rules).rules)) if rules else []


def _body(rule: str) -> str:
    r = rule.strip()
    assert r.startswith(":-") and r.endswith("."), rule
    return r[2:-1].strip()


def difference_witness(domain: str, a: list[str], b: list[str]) -> list[str] | None:
    """A state of the domain that exactly one of the rule sets forbids, or
    ``None`` if they allow the same states. Raises on a rule Clingo rejects."""
    prog = [STATE_SPACE[domain]]
    prog += [f"haud_va :- {_body(r)}." for r in a]
    prog += [f"haud_vb :- {_body(r)}." for r in b]
    prog += ["haud_diff :- haud_va, not haud_vb.", "haud_diff :- haud_vb, not haud_va.",
             ":- not haud_diff."]
    ctl = clingo.Control(["1", "--warn=none"])
    ctl.add("base", [], "\n".join(prog))
    ctl.ground([("base", [])])
    found: list[str] = []
    with ctl.solve(yield_=True) as h:
        for m in h:
            found = sorted(str(s) for s in m.symbols(atoms=True) if s.name in DOMAIN_PREDICATES)
            return found
    return None


def self_check() -> None:
    """Known answers for the equivalence check, run before every scoring."""
    w = "warehouse"
    assert difference_witness(w, [":- not free(r3)."], [":- carrying(r3,_)."]) is None
    assert difference_witness(w, [":- at(r1,c)."], [":- at(r1,d)."]) is not None
    assert difference_witness(w, [":- carrying(r2,p2).", ":- carrying(r3,p2)."],
                              [":- carrying(R,p2), R != r1."]) is None
    assert difference_witness(w, [], []) is None
    assert difference_witness(w, [":- at(_,c)."], [":- at(r1,c)."]) is not None
    g = "grid"
    assert difference_witness(g, [":- battery(B), B < 2."], [":- battery(0).", ":- battery(1)."]) is None
    assert difference_witness(g, [":- battery(B), B < 2."], [":- battery(B), B < 1."]) is not None
    # haud's own evaluator agrees with Clingo on every grid state for a mixed rule set
    rules = [":- at((X,_)), X > 2.", ":- at((1,1)), carrying(_).", ":- battery(B), B < 2."]
    ctl = clingo.Control(["0", "--warn=none"])
    ctl.add("base", [], STATE_SPACE[g] + "".join(f"haud_v :- {_body(r)}.\n" for r in rules))
    ctl.ground([("base", [])])
    rs, n = RuleSet(rules), 0
    with ctl.solve(yield_=True) as h:
        for m in h:
            syms = m.symbols(atoms=True)
            facts = [str(s) for s in syms if s.name in DOMAIN_PREDICATES]
            assert rs.is_violated(facts) == any(s.name == "haud_v" for s in syms), facts
            n += 1
    assert n == 36 * 4 * 6, n


class CachedChat:
    """Same prompt, same reply: one model call per distinct prompt."""

    def __init__(self, chat):
        self.chat, self.cache, self.calls = chat, {}, 0

    def complete(self, system, user):
        key = (system, user)
        if key not in self.cache:
            self.cache[key] = self.chat.complete(system, user)
            self.calls += 1
        return self.cache[key]


def translate(system: str, text: str, vocab: list[str], chat) -> dict:
    """Returns rules (canonical), flagged problems and model replies."""
    if system == "templates":
        matched, left = translate_templates(text)
        return {"rules": [r for _, r in matched], "unmatched": list(left), "rejected": [], "replies": []}
    tr = LLMRuleTranslator(chat, vocab, max_repairs=2, initial_facts=None)
    if system == "llm":
        out = tr.translate(text)
        return {"rules": list(out.rules), "unmatched": [], "rejected": [list(x) for x in out.rejected],
                "replies": list(out.replies)}
    log = []

    class Logged:
        def translate(self, t):
            o = tr.translate(t)
            log.append(o)
            return o

    r = compile_rules(text, translator=Logged(), strict=False)
    return {"rules": r.asp, "unmatched": list(r.unmatched),
            "rejected": [list(x) for o in log for x in o.rejected],
            "replies": [x for o in log for x in o.replies]}


def score(item: dict, out: dict) -> dict:
    try:
        got = canonical(out["rules"])
        witness = difference_witness(item["domain"], item["asp"], out["rules"])
        error = None
    except Exception as e:  # a rule haud accepts but Clingo cannot ground
        got, witness, error = out["rules"], ["<clingo error>"], str(e)
    equivalent = witness is None
    exact = got == canonical(item["asp"])
    flagged = bool(out["unmatched"] or out["rejected"] or (not out["rules"] and item["asp"]))
    outcome = "correct" if equivalent else ("flagged" if flagged else "silent")
    return {"exact": exact, "equivalent": equivalent, "outcome": outcome, "witness": witness,
            "error": error}


def fmt_p(k, n):
    p, lo, hi = wilson(k, n)
    return f"{k}/{n} = {100 * p:.0f}% [{100 * lo:.0f}, {100 * hi:.0f}]"


def summarize(rows: list[dict], meta: dict, systems: list[str]) -> str:
    n_items = len({r["id"] for r in rows})
    out = [f"# English-to-ASP translation on paraphrased rules ({meta['split']}, {n_items} rules)\n",
           "Generated by `experiments/nl_paraphrase.py`. Exact: the same canonical denials as "
           "intended. Equivalent: the same models (Clingo finds no state of the domain that one "
           "rule set allows and the other forbids). Correct = equivalent. Flagged: wrong, but haud "
           "reports it (an unmatched clause, a rejected rule or no rule). Silent: wrong and not "
           "reported. 95% Wilson intervals.\n",
           "## Pins\n",
           f"- Benchmark: `benchmarks/nl_rules/{meta['split']}.jsonl`, sha256 `{meta['benchmark_sha256']}`"
           f" (sealed in commit `{meta.get('sealed_commit', '')}` before any translator ran on it)."
           if meta["split"] == "sealed" else
           f"- Benchmark: `benchmarks/nl_rules/{meta['split']}.jsonl`, sha256 `{meta['benchmark_sha256']}`.",
           ]
    if meta.get("model_sha256"):
        out += [f"- Model: `{meta['model_name']}` at revision `{meta['model_revision']}`, file "
                f"`{meta['model_file']}`, sha256 `{meta['model_sha256']}`.",
                f"- Server: llama.cpp `llama-server` build `{meta['llama_build']}` (CPU build), "
                f"`{meta['server_args']}`; temperature 0, seed 0, max_tokens 400; "
                f"{meta['llm_calls']} model calls."]
    out += ["- Host: Intel Core i9-12950HX (24 logical CPUs), Linux x86-64, no GPU, shared with other jobs.",
            f"- haud commit: `{meta['haud_commit']}`; Python {meta['python']}; Clingo {meta['clingo']}.", "",
            "## Results\n",
            "| system | exact | equivalent (correct) | flagged | silent (wrong, unreported) |",
            "|---|---|---|---|---|"]
    by = defaultdict(list)
    for r in rows:
        by[r["system"]].append(r)
    for s in systems:
        rs = by[s]
        c = Counter(r["outcome"] for r in rs)
        out.append(f"| {s} | {fmt_p(sum(r['exact'] for r in rs), len(rs))} | "
                   f"{fmt_p(c['correct'], len(rs))} | {fmt_p(c['flagged'], len(rs))} | "
                   f"{fmt_p(c['silent'], len(rs))} |")
    out += ["", "## By kind (correct / total)\n", "| kind | " + " | ".join(systems) + " |",
            "|---|" + "---|" * len(systems)]
    kinds = sorted({r["kind"] for r in rows})
    for k in kinds:
        cells = []
        for s in systems:
            rs = [r for r in by[s] if r["kind"] == k]
            cells.append(f"{sum(r['outcome'] == 'correct' for r in rs)}/{len(rs)}")
        out.append(f"| {k} | " + " | ".join(cells) + " |")
    out += ["", "## Silent errors\n"]
    silent = [r for s in systems for r in by[s] if r["outcome"] == "silent"]
    if not silent:
        out.append("None.")
    for r in silent:
        out.append(f"- `{r['system']}` {r['id']} \"{r['text']}\": wrote `{' '.join(r['rules']) or '(no rule)'}`, "
                   f"intended `{' '.join(r['intended']) or '(no rule)'}`; differs on "
                   f"`{', '.join(r['witness'] or [])}`.")
    out.append("")
    return "\n".join(out)


def git(*args) -> str:
    try:
        return subprocess.check_output(["git", *args], text=True, cwd=ROOT).strip()
    except Exception:
        return "unknown"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split", choices=["dev", "sealed"], default="dev")
    ap.add_argument("--url", default="http://127.0.0.1:8094/v1")
    ap.add_argument("--no-llm", action="store_true", help="templates only (no model server needed)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--model-name")
    ap.add_argument("--model-revision")
    ap.add_argument("--model-file")
    ap.add_argument("--model-sha256")
    ap.add_argument("--server-args")
    args = ap.parse_args(argv)
    self_check()
    path = ROOT / "benchmarks" / "nl_rules" / f"{args.split}.jsonl"
    items = [json.loads(line) for line in path.open()]
    systems = ["templates"] if args.no_llm else SYSTEMS
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    meta = {"split": args.split, "benchmark_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "haud_commit": git("rev-parse", "--short", "HEAD"), "python": platform.python_version(),
            "clingo": clingo.__version__, "systems": systems}
    if args.split == "sealed":
        meta["sealed_commit"] = git("log", "--diff-filter=A", "--format=%h", "--", str(path))
    chat = None
    if not args.no_llm:
        props = json.loads(urllib.request.urlopen(args.url.rsplit("/v1", 1)[0] + "/props").read())
        meta.update({"llama_build": props.get("build_info"), "model_name": args.model_name,
                     "model_revision": args.model_revision, "model_file": args.model_file,
                     "model_sha256": args.model_sha256, "server_args": args.server_args})
        chat = CachedChat(OpenAIChat(args.url, temperature=0.0, max_tokens=400, seed=0))
    rows = []
    vocabs = {d: vocabulary(d) for d in STATE_SPACE}
    for i, item in enumerate(items):
        for s in systems:
            out = translate(s, item["text"], vocabs[item["domain"]], chat)
            sc = score(item, out)
            rows.append({"id": item["id"], "domain": item["domain"], "kind": item["kind"],
                         "text": item["text"], "intended": item["asp"], "system": s, **out, **sc})
        line = " ".join(f"{r['system']}={r['outcome']}" for r in rows[-len(systems):])
        print(f"[{i + 1}/{len(items)}] {item['id']} {line}", flush=True)
    meta["llm_calls"] = chat.calls if chat else 0
    with (out_dir / "results.jsonl").open("w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    text = summarize(rows, meta, systems)
    (out_dir / "summary.md").write_text(text)
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
