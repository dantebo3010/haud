# Security policy

haud is research software from Darg Labs. It is not certified for use on
robots that can hurt people or property, and a shield is only as good as its
rules and the model that predicts the next state (see
[What it does not guarantee](README.md#what-it-does-not-guarantee)). We
still want to hear about security problems.

## Reporting a vulnerability

Please **do not open a public issue** for a security problem.

Report it privately through GitHub's private vulnerability reporting: open
the repository's **Security** tab and choose **Report a vulnerability**
(<https://github.com/darg-labs/haud/security/advisories/new>). Only the
maintainers can see the report.

Please include:

- the affected component (Rust crate, Python package, experiment script) and
  commit;
- what an attacker can do, and the conditions they need;
- steps or a minimal example that reproduces it;
- any fix or mitigation you suggest.

We aim to acknowledge a report within 7 days and to agree a disclosure date
with you once we understand the problem. We will credit you in the advisory
unless you ask us not to.

## Scope

In scope:

- a shield that admits an action its own rules forbid, given a correct model
  (a bug in rule evaluation, table synthesis, the Clingo encoding or the
  wrappers);
- rule text that makes the parser or the Clingo call misbehave (for example,
  input that injects extra ASP into a synthesis program);
- LLM output handling in the rule translator and planner (a reply that gets
  an unchecked rule or action past the checks);
- the CI workflows in `.github/`.

Out of scope: vulnerabilities in dependencies that are already public (report
them upstream), and the absence of physical safety guarantees, which the
README states.

## Supported versions

Only the latest commit on `main` is supported. There are no releases.
