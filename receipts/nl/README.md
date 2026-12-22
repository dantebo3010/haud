# English-to-ASP translation on paraphrased rules (#7)

```bash
pip install ./python clingo==5.8.3
llama-server -m Qwen3-4B-Instruct-2507-Q4_K_M.gguf --port 8095 -t 4 -tb 4 -c 24576 -np 3 --jinja
python experiments/nl_paraphrase.py --split sealed --url http://127.0.0.1:8095/v1 \
    --out receipts/nl/qwen3-4b --model-name unsloth/Qwen3-4B-Instruct-2507-GGUF \
    --model-revision a06e946bb6b655725eafa393f4a9745d460374c9 \
    --model-file Qwen3-4B-Instruct-2507-Q4_K_M.gguf \
    --model-sha256 3605803b982cb64aead44f6c1b2ae36e3acdb41d8e46c8a94c6533bc4c67e597
```

The 100 sealed rules in [`benchmarks/nl_rules/sealed.jsonl`](../../benchmarks/nl_rules/sealed.jsonl)
were written and committed (`0a75a34`) before any translator ran on them,
and nothing was tuned on them afterwards: the templates and the LLM prompt
are the ones of the first LLM receipt. Full table, pins and every silent
error with a state that tells the rule sets apart:
[`qwen3-4b/summary.md`](qwen3-4b/summary.md); every rule and model reply:
[`qwen3-4b/results.jsonl`](qwen3-4b/results.jsonl).

| 100 sealed paraphrases | equivalent (correct) | exact | flagged | silent (wrong, unreported) |
|---|---|---|---|---|
| templates | 21/100 (CI 14-30) | 21/100 | 79/100 | **0/100** (CI 0-4) |
| LLM (Qwen3-4B) | 66/100 (CI 56-75) | 64/100 | 19/100 | 15/100 (CI 9-23) |
| templates, then the LLM | 73/100 (CI 64-81) | 71/100 | 13/100 | 14/100 (CI 9-22) |

## What this shows, plainly

1. **The 100/100 on the generator's phrasing does not carry over.** On
   paraphrases, templates then LLM translate 73 of 100 rules to a rule set
   with the same models.
2. **The templates never guess.** They translate only 21 rules, and every
   other one is reported as unmatched (with `strict=True`, `compile_rules`
   raises). They are safe and narrow.
3. **The LLM's errors are often silent.** 14 of the 100 rules came back
   from templates-then-LLM as valid rules that mean something else, and
   nothing in haud flags them. The typical faults: `_` where a shared
   variable is needed (`:- at(r2,_), at(r3,_).` for "never share a
   location"), swapped arguments (`pkgat(depot,_)`), "stay at" written as a
   ban on one place, and a rule the vocabulary cannot express ("avoid
   congestion near the loading bay") turned into 15 rules anyway. Check
   translated rules (`Rules.provenance`) before trusting them.
4. **Tuple-valued facts defeat the LLM prompt.** On the grid vocabulary
   (`at((X,Y))`) the LLM alone gets 5 of 25 right: the prompt lists
   predicates by name and arity only, so the model writes `at(p1,2,3)` or
   `at(2,3)`, which the vocabulary check rejects (flagged, not silent). The
   warehouse rules: 61 of 75.
5. **Exact match understates a little.** Two translations per LLM system are
   equivalent but not identical (body atoms in another order, a redundant
   atom such as `at(r2,L)` in `:- carrying(r2,_), at(r2,L), not at(r2,b).`);
   the model comparison counts them as correct.
