//! A precompiled shield: a hash set of unsafe `(state, action)` pairs, plus
//! the set of states the table covers and a policy for states it does not.

use crate::rule_shield::{Predictor, RuleShield};
use crate::rules::RuleSet;
use crate::shield::Shield;
use std::collections::{HashMap, HashSet};
use std::hash::Hash;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

/// What a [`TableShield`] answers for a state it never enumerated.
///
/// A table lists the unsafe actions of the states it was built from. A state
/// outside that set has no entry, and treating "no entry" as "safe" makes the
/// shield fail open. The default is to fail closed.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum UnknownState {
    /// Allow no action. [`Shield::filter`] then applies its fallback: with
    /// [`crate::Fallback::Fixed`] the declared safe action runs, otherwise the
    /// proposal is blocked (or, in the Python wrapper, run as a trap).
    Deny,
    /// Check the rules on a one-step prediction, as [`RuleShield`] does
    /// (no k-step trap analysis). Needs a rule check attached with
    /// [`TableShield::check_rules_with`]; without one this behaves as
    /// [`UnknownState::Deny`].
    CheckRules,
    /// Allow every action, as pre-release builds did for every table. Opt-in only.
    Allow,
}

impl UnknownState {
    /// `"deny"`, `"check_rules"` or `"allow"`.
    pub fn as_str(&self) -> &'static str {
        match self {
            UnknownState::Deny => "deny",
            UnknownState::CheckRules => "check_rules",
            UnknownState::Allow => "allow",
        }
    }

    /// Parse [`UnknownState::as_str`]'s names.
    pub fn parse(name: &str) -> Option<Self> {
        match name {
            "deny" => Some(UnknownState::Deny),
            "check_rules" => Some(UnknownState::CheckRules),
            "allow" => Some(UnknownState::Allow),
            _ => None,
        }
    }
}

/// The unsafe actions of one known state: a bit set for actions below 64,
/// a hash set above.
#[derive(Debug, Clone, Default)]
struct Row {
    lo: u64,
    hi: Option<HashSet<usize>>,
}

impl Row {
    fn set(&mut self, action: usize) {
        if action < 64 {
            self.lo |= 1 << action;
        } else {
            self.hi.get_or_insert_with(Default::default).insert(action);
        }
    }

    #[inline]
    fn has(&self, action: usize) -> bool {
        if action < 64 {
            (self.lo >> action) & 1 == 1
        } else {
            self.hi.as_ref().is_some_and(|h| h.contains(&action))
        }
    }
}

/// A rule check for states outside the table: `true` if `action` is safe.
pub type RuleCheck<S> = Arc<dyn Fn(&S, usize) -> bool + Send + Sync>;

/// A compiled shield: the set of unsafe `(state, action)` pairs, and the set
/// of states the table covers (its known states). Lookup is one hash probe
/// on the state.
///
/// In a known state, an action is safe unless the pair is listed. In a state
/// the table never saw, the [`UnknownState`] policy decides: by default the
/// rules are checked if a rule check is attached, and otherwise nothing is
/// allowed. Every such lookup is counted ([`TableShield::unknown_lookups`]).
///
/// Build one with [`crate::kstep::synthesize`] (native bounded reachability
/// over a finite model), [`crate::kstep::synthesize_checked`] (the same,
/// with the rules as the unknown-state check),
/// [`crate::asp::synthesize_from_transitions`] or
/// [`crate::grid::GridModel::asp_shield`] (Clingo), or by inserting pairs and
/// marking states known.
pub struct TableShield<S: Eq + Hash> {
    unsafe_set: HashSet<(S, usize)>,
    known: HashMap<S, Row>,
    n_actions: usize,
    unknown_state: UnknownState,
    rule_check: Option<RuleCheck<S>>,
    unknown_lookups: AtomicU64,
    /// Number of states the synthesis covered (provenance; 0 if unknown).
    pub n_states: usize,
    /// Lookahead depth used during synthesis (1 = immediate violations only).
    pub k: u32,
    /// How the shield was built, e.g. `"kstep"`, `"asp"`, `"direct"`.
    pub source: String,
}

impl<S: Eq + Hash + Clone> Clone for TableShield<S> {
    fn clone(&self) -> Self {
        Self {
            unsafe_set: self.unsafe_set.clone(),
            known: self.known.clone(),
            n_actions: self.n_actions,
            unknown_state: self.unknown_state,
            rule_check: self.rule_check.clone(),
            unknown_lookups: AtomicU64::new(self.unknown_lookups()),
            n_states: self.n_states,
            k: self.k,
            source: self.source.clone(),
        }
    }
}

impl<S: Eq + Hash + std::fmt::Debug> std::fmt::Debug for TableShield<S> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("TableShield")
            .field("n_unsafe_pairs", &self.unsafe_set.len())
            .field("n_known_states", &self.known.len())
            .field("n_actions", &self.n_actions)
            .field("unknown_state", &self.unknown_state)
            .field("rule_check", &self.rule_check.is_some())
            .field(
                "unknown_lookups",
                &self.unknown_lookups.load(Ordering::Relaxed),
            )
            .field("n_states", &self.n_states)
            .field("k", &self.k)
            .field("source", &self.source)
            .finish()
    }
}

impl<S: Eq + Hash + Clone> TableShield<S> {
    /// An empty shield over `n_actions` actions. It knows no state, so until
    /// states are inserted or marked known it allows nothing.
    pub fn new(n_actions: usize) -> Self {
        Self::from_unsafe(n_actions, [], "manual")
    }

    /// Build from an iterator of unsafe pairs. The states named in the pairs
    /// become known; mark the states with no unsafe action known with
    /// [`TableShield::mark_known`] or [`TableShield::extend_known`].
    pub fn from_unsafe<I: IntoIterator<Item = (S, usize)>>(
        n_actions: usize,
        pairs: I,
        source: &str,
    ) -> Self {
        let unsafe_set: HashSet<(S, usize)> = pairs.into_iter().collect();
        let mut known: HashMap<S, Row> = HashMap::new();
        for (s, a) in &unsafe_set {
            known.entry(s.clone()).or_default().set(*a);
        }
        Self {
            unsafe_set,
            known,
            n_actions,
            unknown_state: UnknownState::Deny,
            rule_check: None,
            unknown_lookups: AtomicU64::new(0),
            n_states: 0,
            k: 1,
            source: source.to_string(),
        }
    }

    /// Mark `action` unsafe in `state` (and `state` known).
    pub fn insert(&mut self, state: S, action: usize) {
        self.known.entry(state.clone()).or_default().set(action);
        self.unsafe_set.insert((state, action));
    }

    /// Declare that the table covers `state`: its unlisted actions are safe.
    pub fn mark_known(&mut self, state: S) {
        self.known.entry(state).or_default();
    }

    /// [`TableShield::mark_known`] for every state in `states`.
    pub fn extend_known<I: IntoIterator<Item = S>>(&mut self, states: I) {
        for s in states {
            self.known.entry(s).or_default();
        }
    }

    /// True if the table covers `state`.
    pub fn is_known(&self, state: &S) -> bool {
        self.known.contains_key(state)
    }

    /// Number of known states.
    pub fn num_known(&self) -> usize {
        self.known.len()
    }

    /// The policy for states outside the table.
    pub fn unknown_state(&self) -> UnknownState {
        self.unknown_state
    }

    /// Set the policy for states outside the table. `Allow` restores the old
    /// fail-open behaviour; use it only when every reachable state is known.
    pub fn set_unknown_state(&mut self, policy: UnknownState) {
        self.unknown_state = policy;
    }

    /// Attach a rule check for states outside the table (`check(state,
    /// action)` is `true` if the action is safe) and switch the policy to
    /// [`UnknownState::CheckRules`].
    pub fn set_rule_check(&mut self, check: RuleCheck<S>) {
        self.rule_check = Some(check);
        self.unknown_state = UnknownState::CheckRules;
    }

    /// Use `rules` on `predictor`'s one-step prediction for states outside
    /// the table (a [`RuleShield`]), and switch the policy to
    /// [`UnknownState::CheckRules`].
    pub fn check_rules_with<P>(mut self, predictor: P, rules: RuleSet) -> Self
    where
        P: Predictor<State = S> + Send + Sync + 'static,
        S: 'static,
    {
        let rs = RuleShield::new(predictor, rules);
        self.set_rule_check(Arc::new(move |s: &S, a: usize| rs.is_safe(s, a)));
        self
    }

    /// True if a rule check is attached.
    pub fn has_rule_check(&self) -> bool {
        self.rule_check.is_some()
    }

    /// How many `is_safe` calls hit a state outside the table, since the
    /// table was built or [`TableShield::reset_unknown_lookups`] was called.
    /// [`Shield::mask`] calls `is_safe` once per action.
    pub fn unknown_lookups(&self) -> u64 {
        self.unknown_lookups.load(Ordering::Relaxed)
    }

    /// Set the unknown-lookup count back to 0.
    pub fn reset_unknown_lookups(&self) {
        self.unknown_lookups.store(0, Ordering::Relaxed);
    }

    /// Number of unsafe pairs.
    pub fn num_unsafe(&self) -> usize {
        self.unsafe_set.len()
    }

    /// Iterate the unsafe pairs (unordered).
    pub fn unsafe_pairs(&self) -> impl Iterator<Item = &(S, usize)> {
        self.unsafe_set.iter()
    }

    /// True if both shields forbid exactly the same pairs.
    pub fn same_pairs(&self, other: &Self) -> bool {
        self.unsafe_set == other.unsafe_set
    }

    /// Summary statistics.
    pub fn diagnostics(&self) -> Diagnostics {
        let mut per_state: HashMap<&S, u32> = HashMap::new();
        for (s, _) in &self.unsafe_set {
            *per_state.entry(s).or_insert(0) += 1;
        }
        let mean = if self.n_states == 0 {
            0.0
        } else {
            per_state.values().sum::<u32>() as f64 / self.n_states as f64
        };
        Diagnostics {
            k: self.k,
            n_unsafe_pairs: self.unsafe_set.len(),
            n_states: self.n_states,
            n_states_with_some_unsafe: per_state.len(),
            mean_disallowed_per_state: mean,
            n_actions: self.n_actions,
            n_known_states: self.known.len(),
            unknown_state: self.unknown_state,
            unknown_lookups: self.unknown_lookups(),
        }
    }
}

impl<S: Eq + Hash + Clone> Shield for TableShield<S> {
    type State = S;
    fn n_actions(&self) -> usize {
        self.n_actions
    }
    #[inline]
    fn is_safe(&self, state: &S, action: usize) -> bool {
        match self.known.get(state) {
            Some(row) => !row.has(action),
            None => {
                self.unknown_lookups.fetch_add(1, Ordering::Relaxed);
                match (self.unknown_state, &self.rule_check) {
                    (UnknownState::Allow, _) => true,
                    (UnknownState::CheckRules, Some(check)) => check(state, action),
                    _ => false,
                }
            }
        }
    }
}

/// Print-friendly summary of a [`TableShield`].
#[derive(Debug, Clone, PartialEq)]
pub struct Diagnostics {
    /// Lookahead depth.
    pub k: u32,
    /// Unsafe `(state, action)` pairs.
    pub n_unsafe_pairs: usize,
    /// States covered by the synthesis.
    pub n_states: usize,
    /// States with at least one unsafe action.
    pub n_states_with_some_unsafe: usize,
    /// Mean number of disallowed actions per covered state.
    pub mean_disallowed_per_state: f64,
    /// Size of the action space.
    pub n_actions: usize,
    /// States the table covers.
    pub n_known_states: usize,
    /// The policy for states outside the table.
    pub unknown_state: UnknownState,
    /// `is_safe` calls that hit a state outside the table so far.
    pub unknown_lookups: u64,
}

impl std::fmt::Display for Diagnostics {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "k={} unsafe_pairs={} states={} states_with_unsafe={} mean_disallowed/state={:.3}/{} \
             known_states={} unknown_state={} unknown_lookups={}",
            self.k,
            self.n_unsafe_pairs,
            self.n_states,
            self.n_states_with_some_unsafe,
            self.mean_disallowed_per_state,
            self.n_actions,
            self.n_known_states,
            self.unknown_state.as_str(),
            self.unknown_lookups
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::shield::Fallback;

    #[test]
    fn lookup_and_mask() {
        let mut t = TableShield::new(3);
        t.insert(7u64, 1);
        assert!(t.is_safe(&7, 0));
        assert!(!t.is_safe(&7, 1));
        assert_eq!(t.mask(&7), vec![true, false, true]);
        assert_eq!(t.filter(&7, 1, &Fallback::FirstSafe).executed, Some(0));
        assert_eq!(t.num_unsafe(), 1);
        assert_eq!(t.unknown_lookups(), 0);
        // state 8 was never seen: denied by default, and counted
        assert!(!t.is_safe(&8, 1));
        assert_eq!(t.unknown_lookups(), 1);
        t.mark_known(8);
        assert!(t.is_safe(&8, 1));
    }

    #[test]
    fn unknown_state_policies() {
        let mut t = TableShield::from_unsafe(4, [(0u64, 3)], "manual");
        assert_eq!(t.unknown_state(), UnknownState::Deny);
        assert_eq!(t.mask(&5), vec![false; 4]);
        assert_eq!(t.filter(&5, 2, &Fallback::FirstSafe).executed, None);
        assert_eq!(t.filter(&5, 2, &Fallback::Fixed(0)).executed, Some(0));
        // CheckRules without a rule check denies too
        t.set_unknown_state(UnknownState::CheckRules);
        assert!(!t.is_safe(&5, 0));
        // a rule check: action 1 is unsafe everywhere
        t.set_rule_check(Arc::new(|_s: &u64, a: usize| a != 1));
        assert_eq!(t.mask(&5), vec![true, false, true, true]);
        t.set_unknown_state(UnknownState::Allow);
        assert_eq!(t.mask(&5), vec![true; 4]);
        // mask 4, filter with FirstSafe 1 + 4, with Fixed 1, is_safe 1, two masks 8
        assert_eq!(t.unknown_lookups(), 4 + 5 + 1 + 1 + 4 + 4);
        assert_eq!(t.diagnostics().unknown_lookups, 19);
        t.reset_unknown_lookups();
        assert_eq!(t.unknown_lookups(), 0);
        assert!(!t.is_safe(&0, 3) && t.is_safe(&0, 0));
        assert_eq!(
            UnknownState::parse("check_rules"),
            Some(UnknownState::CheckRules)
        );
        assert_eq!(
            UnknownState::parse(UnknownState::Allow.as_str()),
            Some(UnknownState::Allow)
        );
        assert_eq!(UnknownState::parse("open"), None);
    }

    #[test]
    fn wide_action_spaces() {
        let mut t = TableShield::from_unsafe(200, [(1u32, 3), (1, 70), (1, 199)], "manual");
        t.insert(2, 64);
        for a in 0..200 {
            assert_eq!(t.is_safe(&1, a), ![3, 70, 199].contains(&a), "action {a}");
            assert_eq!(t.is_safe(&2, a), a != 64, "action {a}");
        }
        assert_eq!(t.unknown_lookups(), 0);
    }

    #[test]
    fn diagnostics_counts() {
        let mut t = TableShield::from_unsafe(2, [(1u64, 0), (1, 1), (2, 0)], "manual");
        t.n_states = 4;
        let d = t.diagnostics();
        assert_eq!(d.n_unsafe_pairs, 3);
        assert_eq!(d.n_states_with_some_unsafe, 2);
        assert!((d.mean_disallowed_per_state - 0.75).abs() < 1e-12);
        assert!(d.to_string().contains("unsafe_pairs=3"));
        assert_eq!(d.n_known_states, 2);
        assert!(d
            .to_string()
            .contains("unknown_state=deny unknown_lookups=0"));
    }
}
