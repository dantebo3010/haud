# Contributing to haud

Thank you for helping. haud is small on purpose: a shield, its rules, its
adapters and the experiments that test them. Contributions of every size are
welcome, from a new English rule template to a new benchmark.

## Set up and run the tests

You need Python 3.10 or newer, a Rust toolchain (1.88 or newer) and a
virtual environment. Then:

```bash
git clone https://github.com/darg-labs/haud && cd haud
pip install "./python[test,asp]"     # builds the Rust core, installs pytest and Clingo
export CLINGO_PATH=$PWD/tools/clingo; cargo test --all-features && pytest python/tests
```

Before opening a pull request, also run what CI runs:
`cargo fmt --check`, `cargo clippy --workspace --all-targets --all-features -- -D warnings`,
`python examples/quickstart.py` and `python experiments/make_demo.py --check`.
Without Clingo the ASP tests are skipped; set `HAUD_REQUIRE_CLINGO=1` to make
them fail instead, as CI does.

## The quality bar

haud makes claims about safety, so every claim has to be checkable.

- **Receipts.** A number in the README, the docs or a PR description comes
  from a file committed under `receipts/` (CSV or JSONL plus a summary with
  pins: commit, versions, model hashes, hardware), produced by a committed
  script.
- **Sealed seeds are never used for selection.** Develop, tune and debug on
  the development seeds (0-999). The sealed ranges in
  [`python/haud/seeds.py`](python/haud/seeds.py) are used once, through the
  experiment script, for the reported run. If you need a new sealed range,
  add it to `seeds.py` in the PR before running anything on it.
- **Controls.** A shield result comes with the empty-rules control (must equal
  no shield) and a wrong-rules control, and violations are judged by the
  environment, not by the shield.
- **CLAIMS rows for every number.** Add a row to [CLAIMS.md](CLAIMS.md) with
  the evidence file, the command and the commit.
- **Honest limits.** Keep the README's "What doesn't work yet" and "What it
  does not guarantee" sections true. A negative or mixed result is a result:
  write it down plainly.

## Where to start

- **[Good first issues](https://github.com/darg-labs/haud/issues?q=is%3Aopen+label%3A%22good+first+issue%22)**: small, with exact file pointers and a checkable "Done when".
- **By track**: every issue carries one `track:` label, so you can filter by the kind of work you like: [robot safety](https://github.com/darg-labs/haud/issues?q=is%3Aopen+label%3A%22track%3A+robot-safety%22), [robotics integration](https://github.com/darg-labs/haud/issues?q=is%3Aopen+label%3A%22track%3A+robotics-integration%22), [robot learning](https://github.com/darg-labs/haud/issues?q=is%3Aopen+label%3A%22track%3A+robot-learning%22) and [benchmarks and data](https://github.com/darg-labs/haud/issues?q=is%3Aopen+label%3A%22track%3A+benchmarks-and-data%22). The same labels are used across Darg Labs, so an [org-wide search](https://github.com/search?q=org%3Adarg-labs+is%3Aissue+is%3Aopen+label%3A%22good+first+issue%22&type=issues) finds starting points in every project.
- **Larger work**: [help wanted](https://github.com/darg-labs/haud/issues?q=is%3Aopen+label%3A%22help+wanted%22) issues, for example Nav2 keep-out zones, a C/C++ interface and multi-agent shielding, and the open questions labelled [`research`](https://github.com/darg-labs/haud/issues?q=is%3Aopen+label%3Aresearch) and [`benchmark`](https://github.com/darg-labs/haud/issues?q=is%3Aopen+label%3Abenchmark).

## Claiming an issue

Pick an issue from the [roadmap](ROADMAP.md) or the
[`good first issue`](https://github.com/darg-labs/haud/issues?q=is%3Aissue+is%3Aopen+label%3A%22good+first+issue%22)
list and comment on it to say you are taking it. If you go quiet for two
weeks, someone else may pick it up. For anything not on the roadmap, open an
issue first so we can agree on the scope.

## Pull requests

- CI must be green: formatting, clippy with warnings as errors, Rust tests,
  the MSRV build, and the Python tests on every tested Python version.
- Keep pull requests small and focused: one issue, one change. Split large
  work into steps that each leave the repository working.
- Add tests for new behaviour, and update the docs and CLAIMS.md in the same PR.
- Never remove an existing capability in a PR without discussing it in an
  issue first.

## Licence

No CLA and no DCO sign-off. Unless you explicitly state otherwise, any
contribution intentionally submitted for inclusion in the work by you, as
defined in the Apache-2.0 license, shall be dual licensed under MIT OR
Apache-2.0, as described in the [README](README.md#license), without any
additional terms or conditions.

## Conduct and security

Please follow the [code of conduct](CODE_OF_CONDUCT.md). Report security
problems privately as described in [SECURITY.md](SECURITY.md), not in a public
issue.
