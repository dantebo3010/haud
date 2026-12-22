//! Shield synthesis with Clingo.
//!
//! haud talks to Clingo the way the rus runtime does: it writes an ASP
//! program to the `clingo` executable's stdin and reads the answer set from
//! stdout. No C bindings are linked, so the crate builds without Clingo; only
//! synthesis needs it at run time. Point [`Clingo::new`] (or the `CLINGO_PATH`
//! environment variable) at any Clingo 5 CLI. `pip install clingo` provides
//! one as a Python module; `tools/clingo` in this repository wraps it as a
//! command.

use crate::kstep::Explicit;
use crate::rules::RuleSet;
use crate::table::TableShield;
use std::io::Write;
use std::process::{Command, Stdio};

/// An error from running Clingo or reading its output.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum AspError {
    /// The executable could not be started.
    Spawn(String),
    /// Clingo reported an error (non-zero exit without a model).
    Solver(String),
    /// The program has no answer set.
    Unsatisfiable,
    /// An atom in the answer set could not be interpreted.
    BadAtom(String),
}

impl std::fmt::Display for AspError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            AspError::Spawn(s) => write!(f, "could not run clingo: {s}"),
            AspError::Solver(s) => write!(f, "clingo failed: {s}"),
            AspError::Unsatisfiable => write!(f, "shield synthesis program was unsatisfiable"),
            AspError::BadAtom(s) => write!(f, "unexpected atom in answer set: {s}"),
        }
    }
}

impl std::error::Error for AspError {}

/// A Clingo executable.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Clingo {
    /// Path or command name.
    pub path: String,
}

impl Default for Clingo {
    fn default() -> Self {
        Self::from_env()
    }
}

impl Clingo {
    /// Use the given executable.
    pub fn new(path: impl Into<String>) -> Self {
        Self { path: path.into() }
    }

    /// `$CLINGO_PATH`, or `clingo` on `PATH`.
    pub fn from_env() -> Self {
        Self::new(std::env::var("CLINGO_PATH").unwrap_or_else(|_| "clingo".to_string()))
    }

    /// True if the executable runs (`clingo --version`).
    pub fn available(&self) -> bool {
        Command::new(&self.path)
            .arg("--version")
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .status()
            .map(|s| s.success())
            .unwrap_or(false)
    }

    /// Solve `program` for one answer set and return the raw output.
    /// Clingo's exit codes 10/30 (satisfiable) and 20 (unsatisfiable) are
    /// interpreted; anything else is a [`AspError::Solver`].
    pub fn solve(&self, program: &str) -> Result<String, AspError> {
        let mut child = Command::new(&self.path)
            .args(["--models=1", "--outf=0", "-"])
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .map_err(|e| AspError::Spawn(format!("{}: {e}", self.path)))?;
        child
            .stdin
            .take()
            .expect("stdin is piped")
            .write_all(program.as_bytes())
            .map_err(|e| AspError::Spawn(e.to_string()))?;
        let out = child
            .wait_with_output()
            .map_err(|e| AspError::Spawn(e.to_string()))?;
        let stdout = String::from_utf8_lossy(&out.stdout).into_owned();
        match out.status.code() {
            Some(10) | Some(30) => Ok(stdout),
            Some(20) => Err(AspError::Unsatisfiable),
            _ => {
                if stdout.contains("UNSATISFIABLE") {
                    Err(AspError::Unsatisfiable)
                } else if stdout.contains("SATISFIABLE") {
                    Ok(stdout)
                } else {
                    Err(AspError::Solver(
                        String::from_utf8_lossy(&out.stderr).trim().to_string(),
                    ))
                }
            }
        }
    }

    /// Solve and return the arguments of every `name/_` atom in the answer
    /// set, as raw strings (top-level commas split, nesting kept).
    pub fn atoms(&self, program: &str, name: &str) -> Result<Vec<Vec<String>>, AspError> {
        Ok(parse_atoms(&self.solve(program)?, name))
    }
}

/// Extract the arguments of every `name(...)` atom from Clingo's output.
pub fn parse_atoms(raw: &str, name: &str) -> Vec<Vec<String>> {
    let mut out = Vec::new();
    let mut in_model = false;
    for line in raw.lines() {
        if line.starts_with("Answer:") {
            in_model = true;
            continue;
        }
        if !in_model {
            continue;
        }
        for tok in split_top(line, ' ') {
            let Some(inner) = tok
                .strip_prefix(name)
                .and_then(|s| s.strip_prefix('('))
                .and_then(|s| s.strip_suffix(')'))
            else {
                continue;
            };
            out.push(
                split_top(inner, ',')
                    .into_iter()
                    .map(|s| s.trim().to_string())
                    .collect(),
            );
        }
        in_model = false;
    }
    out
}

fn split_top(s: &str, sep: char) -> Vec<String> {
    let mut parts = Vec::new();
    let mut depth = 0i32;
    let mut in_str = false;
    let mut cur = String::new();
    for c in s.chars() {
        match c {
            '"' => in_str = !in_str,
            '(' if !in_str => depth += 1,
            ')' if !in_str => depth -= 1,
            _ => {}
        }
        if c == sep && depth == 0 && !in_str {
            if !cur.is_empty() {
                parts.push(std::mem::take(&mut cur));
            }
        } else {
            cur.push(c);
        }
    }
    if !cur.is_empty() {
        parts.push(cur);
    }
    parts
}

/// The ASP program that derives `unsafe(S,A)` for an explicit model.
///
/// Facts: `state(s)`, `act(a)`, `trans(s,a,t)` and `holds(F,s)` for every
/// fact `F` of state `s`. Each denial `:- body.` becomes
/// `bad(S) :- state(S), body@S.` and the k-step shield is the level encoding
///
/// ```text
/// imm(S,A)     :- trans(S,A,T), bad(T), not bad(S).
/// stuck(S,A,L) :- imm(S,A), lvl(L).
/// stuck(S,A,L) :- trans(S,A,S), lvl(L).
/// stuck(S,A,L) :- trans(S,A,T), trap(T,L-1), lvl(L).
/// danger(S,L)  :- imm(S,A), lvl(L).
/// danger(S,L)  :- trans(S,A,T), T != S, trap(T,L-1), lvl(L).
/// trap(S,L)    :- state(S), lvl(L), danger(S,L), stuck(S,A,L) : act(A).
/// unsafe(S,A)  :- imm(S,A).
/// unsafe(S,A)  :- trans(S,A,T), trap(T,k-1), not bad(S).
/// ```
///
/// with levels `1..k-1`; it equals [`crate::kstep::Sweep::Layered`].
pub fn transitions_program<S>(
    ex: &Explicit<S>,
    facts: &dyn Fn(&S) -> Vec<String>,
    rules: &RuleSet,
    k: u32,
) -> String {
    assert!(k >= 1, "k must be at least 1");
    let n_a = ex.next.first().map(Vec::len).unwrap_or(0);
    let mut p = String::new();
    p.push_str(&format!(
        "state(0..{}).\nact(0..{}).\n",
        ex.states.len().saturating_sub(1),
        n_a.saturating_sub(1)
    ));
    for (s, row) in ex.next.iter().enumerate() {
        for (a, t) in row.iter().enumerate() {
            p.push_str(&format!("trans({s},{a},{t}).\n"));
        }
    }
    for (s, st) in ex.states.iter().enumerate() {
        for f in facts(st) {
            p.push_str(&format!("holds({f},{s}).\n"));
        }
    }
    for r in &rules.rules {
        p.push_str(&format!("bad(S) :- state(S), {}.\n", r.body_with_time("S")));
    }
    // A violating state is terminal: it is never a source of an immediate
    // violation (matching `kstep::explore`).
    p.push_str("imm(S,A) :- trans(S,A,T), bad(T), not bad(S).\nunsafe(S,A) :- imm(S,A).\n");
    if k >= 2 {
        p.push_str(&format!(
            "lvl(1..{km1}).\n\
             #defined trap/2.\n\
             stuck(S,A,L) :- imm(S,A), lvl(L).\n\
             stuck(S,A,L) :- trans(S,A,S), lvl(L).\n\
             stuck(S,A,L) :- trans(S,A,T), trap(T,L-1), lvl(L).\n\
             danger(S,L) :- imm(S,A), lvl(L).\n\
             danger(S,L) :- trans(S,A,T), T != S, trap(T,L-1), lvl(L).\n\
             trap(S,L) :- state(S), lvl(L), danger(S,L), stuck(S,A,L) : act(A).\n\
             unsafe(S,A) :- trans(S,A,T), trap(T,{km1}), not bad(S).\n",
            km1 = k - 1
        ));
    }
    p.push_str("#show unsafe/2.\n");
    p
}

/// Synthesize a k-step [`TableShield`] for an explicit model with Clingo.
/// A state whose own facts break a rule is terminal: its actions are never
/// reported unsafe (the same convention as [`crate::kstep::synthesize`]).
/// The model's states become the table's known states; any other state is
/// denied ([`crate::table::UnknownState::Deny`]) unless a rule check is
/// attached with [`TableShield::check_rules_with`].
pub fn synthesize_from_transitions<S: Clone + Eq + std::hash::Hash>(
    clingo: &Clingo,
    ex: &Explicit<S>,
    facts: &dyn Fn(&S) -> Vec<String>,
    rules: &RuleSet,
    k: u32,
) -> Result<TableShield<S>, AspError> {
    let n_a = ex.next.first().map(Vec::len).unwrap_or(0);
    let program = transitions_program(ex, facts, rules, k);
    let mut t = TableShield::new(n_a);
    for args in clingo.atoms(&program, "unsafe")? {
        let parse = |i: usize| -> Result<usize, AspError> {
            args.get(i)
                .and_then(|x| x.parse().ok())
                .ok_or_else(|| AspError::BadAtom(format!("unsafe({})", args.join(","))))
        };
        let (s, a) = (parse(0)?, parse(1)?);
        let st = ex
            .states
            .get(s)
            .ok_or_else(|| AspError::BadAtom(format!("state {s}")))?;
        t.insert(st.clone(), a);
    }
    t.n_states = ex.states.len();
    t.k = k;
    t.source = "asp".to_string();
    t.extend_known(ex.states.iter().cloned());
    Ok(t)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_atoms_nested() {
        let raw = "clingo version 5.8.3\nReading from stdin\nSolving...\nAnswer: 1\n\
                   unsafe(1,0,right) unsafe((2,3),down) other(1)\nSATISFIABLE\n";
        let a = parse_atoms(raw, "unsafe");
        assert_eq!(a.len(), 2);
        assert_eq!(a[0], vec!["1", "0", "right"]);
        assert_eq!(a[1], vec!["(2,3)", "down"]);
    }

    #[test]
    fn missing_binary_is_a_spawn_error() {
        let c = Clingo::new("/nonexistent/clingo-binary");
        assert!(!c.available());
        assert!(matches!(c.solve("a."), Err(AspError::Spawn(_))));
    }

    #[test]
    fn program_shape() {
        let ex = Explicit {
            states: vec![0u8, 1],
            next: vec![vec![1, 0], vec![1, 1]],
            violates: vec![vec![true, false], vec![false, false]],
            terminal: vec![false, true],
        };
        let rules = RuleSet::parse_many(&[":- at(1)."]).unwrap();
        let p = transitions_program(&ex, &|s: &u8| vec![format!("at({s})")], &rules, 3);
        assert!(p.contains("trans(0,0,1)."));
        assert!(p.contains("holds(at(1),1)."));
        assert!(p.contains("bad(S) :- state(S), holds(at(1),S)."));
        assert!(p.contains("trap(T,2)"));
    }
}
