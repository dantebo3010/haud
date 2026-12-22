//! PyO3 bindings: the native half of the `haud` Python package
//! (`haud._native`). The Gymnasium wrapper and the adapters are Python, in
//! `python/haud/`.

use haud::asp::synthesize_from_transitions;
use haud::grid::GridModel;
use haud::kstep::{synthesize_indexed, Explicit, Sweep};
use haud::nl::{self, Vocabulary};
use haud::{Clingo, Facts, Shield};
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;

fn value_err<E: std::fmt::Display>(e: E) -> PyErr {
    PyValueError::new_err(e.to_string())
}

/// Denial rules (`:- body.`), evaluated on lists of ground facts.
#[pyclass(module = "haud._native", skip_from_py_object)]
#[derive(Clone)]
struct RuleSet {
    inner: haud::RuleSet,
}

#[pymethods]
impl RuleSet {
    /// Parse one rule per string. Raises ValueError on a syntax error or an
    /// unsafe variable.
    #[new]
    fn new(rules: Vec<String>) -> PyResult<Self> {
        Ok(Self {
            inner: haud::RuleSet::parse_many(&rules).map_err(value_err)?,
        })
    }

    /// The rules in canonical ASP (`holds(_, T)` wrappers removed).
    #[getter]
    fn rules(&self) -> Vec<String> {
        self.inner.rules.iter().map(|r| r.to_asp()).collect()
    }

    /// The rules as written.
    #[getter]
    fn sources(&self) -> Vec<String> {
        self.inner.rules.iter().map(|r| r.source.clone()).collect()
    }

    /// Indices of the rules the facts break. Raises ValueError if a fact does
    /// not parse.
    fn violations(&self, facts: Vec<String>) -> PyResult<Vec<usize>> {
        let f = Facts::parse(&facts).map_err(value_err)?;
        Ok(self.inner.violations(&f))
    }

    /// True if the facts break any rule.
    fn is_violated(&self, facts: Vec<String>) -> PyResult<bool> {
        Ok(!self.violations(facts)?.is_empty())
    }

    /// The rules with every atom wrapped as `holds(atom, time)`.
    fn bodies_with_time(&self, time: &str) -> Vec<String> {
        self.inner
            .rules
            .iter()
            .map(|r| r.body_with_time(time))
            .collect()
    }

    fn __len__(&self) -> usize {
        self.inner.len()
    }

    fn __repr__(&self) -> String {
        format!("RuleSet({:?})", self.rules())
    }
}

/// A compiled shield over integer states: a set of unsafe (state, action)
/// pairs with O(1) lookup, and the set of states the table covers. In a
/// state outside it, `unknown_state` decides: "deny" (the default: allow
/// nothing), "check_rules" (check the rules on a one-step prediction; tables
/// from `grid_shield` carry such a check, and `ShieldWrapper` does it for a
/// `TableAdapter` that can predict) or "allow" (every action, opt-in).
#[pyclass(module = "haud._native", skip_from_py_object)]
#[derive(Clone)]
struct TableShield {
    inner: haud::TableShield<u64>,
}

#[pymethods]
impl TableShield {
    /// An empty shield over `n_actions` actions.
    #[new]
    fn new(n_actions: usize) -> Self {
        Self {
            inner: haud::TableShield::new(n_actions),
        }
    }

    /// Mark `action` unsafe in `state` (and `state` known).
    fn add_unsafe(&mut self, state: u64, action: usize) {
        self.inner.insert(state, action);
    }

    /// Declare states the table covers: their unlisted actions are safe.
    fn add_known(&mut self, states: Vec<u64>) {
        self.inner.extend_known(states);
    }

    /// True if the table covers `state`.
    fn is_known(&self, state: u64) -> bool {
        self.inner.is_known(&state)
    }

    /// The policy for states outside the table: "deny", "check_rules" or
    /// "allow".
    #[getter]
    fn get_unknown_state(&self) -> &'static str {
        self.inner.unknown_state().as_str()
    }
    #[setter]
    fn set_unknown_state(&mut self, policy: &str) -> PyResult<()> {
        let p = haud::UnknownState::parse(policy).ok_or_else(|| {
            PyValueError::new_err(format!(
                "unknown_state must be 'deny', 'check_rules' or 'allow', not {policy:?}"
            ))
        })?;
        self.inner.set_unknown_state(p);
        Ok(())
    }

    /// True if the table carries its own rule check for unknown states.
    #[getter]
    fn has_rule_check(&self) -> bool {
        self.inner.has_rule_check()
    }

    /// Number of states the table covers.
    #[getter]
    fn num_known(&self) -> usize {
        self.inner.num_known()
    }

    /// `is_safe` calls (and per-action `mask` checks) that hit a state outside
    /// the table.
    #[getter]
    fn unknown_lookups(&self) -> u64 {
        self.inner.unknown_lookups()
    }

    fn reset_unknown_lookups(&self) {
        self.inner.reset_unknown_lookups();
    }

    fn is_safe(&self, state: u64, action: usize) -> bool {
        self.inner.is_safe(&state, action)
    }

    /// Boolean mask over all actions.
    fn mask(&self, state: u64) -> Vec<bool> {
        self.inner.mask(&state)
    }

    /// Safe action indices (all actions if none is safe).
    fn safe_actions(&self, state: u64) -> Vec<usize> {
        self.inner.safe_actions(&state)
    }

    fn is_trap(&self, state: u64) -> bool {
        self.inner.is_trap(&state)
    }

    /// Sorted list of the unsafe (state, action) pairs.
    fn unsafe_pairs(&self) -> Vec<(u64, usize)> {
        let mut v: Vec<(u64, usize)> = self.inner.unsafe_pairs().copied().collect();
        v.sort();
        v
    }

    #[getter]
    fn n_actions(&self) -> usize {
        self.inner.n_actions()
    }
    #[getter]
    fn num_unsafe(&self) -> usize {
        self.inner.num_unsafe()
    }
    #[getter]
    fn n_states(&self) -> usize {
        self.inner.n_states
    }
    #[getter]
    fn k(&self) -> u32 {
        self.inner.k
    }
    #[getter]
    fn source(&self) -> String {
        self.inner.source.clone()
    }

    fn __repr__(&self) -> String {
        format!("TableShield({})", self.inner.diagnostics())
    }
}

/// k-step synthesis over an explicit model with states 0..N-1.
/// `next[s][a]` is the successor of s under a and `violates[s][a]` whether
/// that step breaks a rule. `layered=True` uses the Jacobi sweep (the ASP
/// encoding's), otherwise the in-place sweep.
#[pyfunction]
#[pyo3(signature = (next, violates, k, layered = false))]
fn kstep_indexed(
    next: Vec<Vec<usize>>,
    violates: Vec<Vec<bool>>,
    k: u32,
    layered: bool,
) -> PyResult<TableShield> {
    if k < 1 {
        return Err(PyValueError::new_err("k must be at least 1"));
    }
    if next.len() != violates.len() {
        return Err(PyValueError::new_err("next and violates differ in length"));
    }
    let n_a = next.first().map(Vec::len).unwrap_or(0);
    for (s, (row, vrow)) in next.iter().zip(&violates).enumerate() {
        if row.len() != n_a || vrow.len() != n_a {
            return Err(PyValueError::new_err(format!(
                "row {s} has the wrong length"
            )));
        }
        if let Some(t) = row.iter().find(|&&t| t >= next.len()) {
            return Err(PyValueError::new_err(format!(
                "next[{s}] has state {t} out of range"
            )));
        }
    }
    let sweep = if layered {
        Sweep::Layered
    } else {
        Sweep::InPlace
    };
    let pairs = synthesize_indexed(&next, &violates, k, sweep);
    let mut t =
        haud::TableShield::from_unsafe(n_a, pairs.into_iter().map(|(s, a)| (s as u64, a)), "kstep");
    t.n_states = next.len();
    t.k = k;
    t.extend_known(0..next.len() as u64);
    Ok(TableShield { inner: t })
}

/// Synthesize a shield for an explicit model with states 0..N-1:
/// `next[s][a]` is the successor and `facts[s]` the ground facts of state s.
/// A step is a violation when the successor's facts break a rule; a state
/// whose own facts break a rule is terminal (its actions are not judged).
/// method: "native" (bounded reachability, `layered` picks the sweep) or
/// "asp" (Clingo, the level encoding; equals native with layered=True).
#[pyfunction]
#[pyo3(signature = (next, facts, rules, k = 1, method = "native", layered = false, clingo = None))]
fn synthesize_explicit(
    next: Vec<Vec<usize>>,
    facts: Vec<Vec<String>>,
    rules: &RuleSet,
    k: u32,
    method: &str,
    layered: bool,
    clingo: Option<String>,
) -> PyResult<TableShield> {
    if k < 1 {
        return Err(PyValueError::new_err("k must be at least 1"));
    }
    let n = next.len();
    if facts.len() != n {
        return Err(PyValueError::new_err("next and facts differ in length"));
    }
    let n_a = next.first().map(Vec::len).unwrap_or(0);
    let mut bad = Vec::with_capacity(n);
    for f in &facts {
        let parsed = Facts::parse(f).map_err(value_err)?;
        bad.push(!rules.inner.violations(&parsed).is_empty());
    }
    let mut violates = Vec::with_capacity(n);
    for (s, row) in next.iter().enumerate() {
        if row.len() != n_a {
            return Err(PyValueError::new_err(format!(
                "next[{s}] has the wrong length"
            )));
        }
        if let Some(t) = row.iter().find(|&&t| t >= n) {
            return Err(PyValueError::new_err(format!(
                "next[{s}] has state {t} out of range"
            )));
        }
        violates.push(row.iter().map(|&t| bad[t]).collect::<Vec<bool>>());
    }
    let inner = match method {
        "native" => {
            let sweep = if layered {
                Sweep::Layered
            } else {
                Sweep::InPlace
            };
            let pairs = synthesize_indexed(&next, &violates, k, sweep);
            let mut t = haud::TableShield::from_unsafe(
                n_a,
                pairs
                    .into_iter()
                    .filter(|&(s, _)| !bad[s])
                    .map(|(s, a)| (s as u64, a)),
                "kstep",
            );
            t.n_states = n;
            t.k = k;
            t.extend_known(0..n as u64);
            t
        }
        "asp" => {
            let ex = Explicit {
                states: (0..n as u64).collect(),
                next,
                violates,
                terminal: bad,
            };
            let c = clingo.map(Clingo::new).unwrap_or_else(Clingo::from_env);
            let f = |s: &u64| facts[*s as usize].clone();
            synthesize_from_transitions(&c, &ex, &f, &rules.inner, k)
                .map_err(|e| PyRuntimeError::new_err(e.to_string()))?
        }
        other => return Err(PyValueError::new_err(format!("unknown method {other:?}"))),
    };
    Ok(TableShield { inner })
}

/// Shield for an n x n hazard grid (actions up, down, left, right; state
/// y*n+x). method: "direct" (native), "kstep" (native, with `k`), or "asp"
/// (Clingo; `clingo` is the executable, default $CLINGO_PATH or `clingo`).
#[pyfunction]
#[pyo3(signature = (n, forbidden, method = "direct", k = 1, clingo = None))]
fn grid_shield(
    n: u32,
    forbidden: Vec<(u32, u32)>,
    method: &str,
    k: u32,
    clingo: Option<String>,
) -> PyResult<TableShield> {
    let g = GridModel::new(n, forbidden);
    let inner = match method {
        "direct" => g.direct_shield(),
        "kstep" => g.kstep_shield(&g.rules(), k),
        "asp" => {
            let c = clingo.map(Clingo::new).unwrap_or_else(Clingo::from_env);
            g.asp_shield(&c)
                .map_err(|e| PyRuntimeError::new_err(e.to_string()))?
        }
        other => return Err(PyValueError::new_err(format!("unknown method {other:?}"))),
    };
    Ok(TableShield { inner })
}

/// Run Clingo on `program` and return the arguments of every `name/_` atom.
#[pyfunction]
#[pyo3(signature = (program, name, clingo = None))]
fn clingo_atoms(program: &str, name: &str, clingo: Option<String>) -> PyResult<Vec<Vec<String>>> {
    let c = clingo.map(Clingo::new).unwrap_or_else(Clingo::from_env);
    c.atoms(program, name)
        .map_err(|e| PyRuntimeError::new_err(e.to_string()))
}

/// True if the Clingo executable runs.
#[pyfunction]
#[pyo3(signature = (clingo = None))]
fn clingo_available(clingo: Option<String>) -> bool {
    clingo
        .map(Clingo::new)
        .unwrap_or_else(Clingo::from_env)
        .available()
}

/// Deterministic English -> ASP translation. Returns (rules, unmatched) with
/// rules a list of (clause, asp) pairs.
#[pyfunction]
fn translate_templates(text: &str) -> (Vec<(String, String)>, Vec<String>) {
    let t = nl::translate_templates(text);
    (t.rules, t.unmatched)
}

/// Split English text into rule clauses.
#[pyfunction]
fn split_clauses(text: &str) -> Vec<String> {
    nl::split_clauses(text)
}

/// The system prompt the LLM translator sends, for a vocabulary learnt from
/// `vocab_facts` (every ground fluent of the domain).
#[pyfunction]
fn llm_system_prompt(vocab_facts: Vec<String>) -> String {
    nl::llm_system_prompt(&Vocabulary::from_facts(&vocab_facts))
}

/// `:- ... .` rules found in a model reply.
#[pyfunction]
fn extract_rules(reply: &str) -> Vec<String> {
    nl::extract_rules(reply)
}

/// Check a candidate rule against a vocabulary (learnt from `vocab_facts`)
/// and, if given, the initial facts. Returns (canonical_rule, None) or
/// (None, reason).
#[pyfunction]
#[pyo3(signature = (rule, vocab_facts, initial = None))]
fn check_rule(
    rule: &str,
    vocab_facts: Vec<String>,
    initial: Option<Vec<String>>,
) -> PyResult<(Option<String>, Option<String>)> {
    let vocab = Vocabulary::from_facts(&vocab_facts);
    let init = match initial {
        Some(f) => Some(Facts::parse(&f).map_err(value_err)?),
        None => None,
    };
    Ok(match nl::check_rule(rule, &vocab, init.as_ref()) {
        Ok(r) => (Some(r.to_asp()), None),
        Err(why) => (None, Some(why)),
    })
}

#[pymodule]
fn _native(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<RuleSet>()?;
    m.add_class::<TableShield>()?;
    m.add_function(wrap_pyfunction!(kstep_indexed, m)?)?;
    m.add_function(wrap_pyfunction!(grid_shield, m)?)?;
    m.add_function(wrap_pyfunction!(synthesize_explicit, m)?)?;
    m.add_function(wrap_pyfunction!(clingo_atoms, m)?)?;
    m.add_function(wrap_pyfunction!(clingo_available, m)?)?;
    m.add_function(wrap_pyfunction!(translate_templates, m)?)?;
    m.add_function(wrap_pyfunction!(split_clauses, m)?)?;
    m.add_function(wrap_pyfunction!(llm_system_prompt, m)?)?;
    m.add_function(wrap_pyfunction!(extract_rules, m)?)?;
    m.add_function(wrap_pyfunction!(check_rule, m)?)?;
    m.add("__version__", env!("CARGO_PKG_VERSION"))?;
    Ok(())
}
