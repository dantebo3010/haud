//! A precompiled shield: a hash set of unsafe `(state, action)` pairs.

use crate::shield::Shield;
use std::collections::{HashMap, HashSet};
use std::hash::Hash;

/// A compiled shield: the set of unsafe `(state, action)` pairs. Lookup is
/// one hash probe.
///
/// Build one with [`crate::kstep::synthesize`] (native bounded reachability
/// over a finite model), [`crate::asp::synthesize_from_transitions`] or
/// [`crate::grid::GridModel::asp_shield`] (Clingo), or by inserting pairs.
#[derive(Debug, Clone)]
pub struct TableShield<S: Eq + Hash> {
    unsafe_set: HashSet<(S, usize)>,
    n_actions: usize,
    /// Number of states the synthesis covered (provenance; 0 if unknown).
    pub n_states: usize,
    /// Lookahead depth used during synthesis (1 = immediate violations only).
    pub k: u32,
    /// How the shield was built, e.g. `"kstep"`, `"asp"`, `"direct"`.
    pub source: String,
}

impl<S: Eq + Hash + Clone> TableShield<S> {
    /// An empty shield (everything allowed) over `n_actions` actions.
    pub fn new(n_actions: usize) -> Self {
        Self {
            unsafe_set: HashSet::new(),
            n_actions,
            n_states: 0,
            k: 1,
            source: "manual".to_string(),
        }
    }

    /// Build from an iterator of unsafe pairs.
    pub fn from_unsafe<I: IntoIterator<Item = (S, usize)>>(
        n_actions: usize,
        pairs: I,
        source: &str,
    ) -> Self {
        Self {
            unsafe_set: pairs.into_iter().collect(),
            n_actions,
            n_states: 0,
            k: 1,
            source: source.to_string(),
        }
    }

    /// Mark `action` unsafe in `state`.
    pub fn insert(&mut self, state: S, action: usize) {
        self.unsafe_set.insert((state, action));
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
        // The probe key is a cloned tuple; use `Copy` keys (for example a
        // packed `u64`) on hot paths.
        !self.unsafe_set.contains(&(state.clone(), action))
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
}

impl std::fmt::Display for Diagnostics {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "k={} unsafe_pairs={} states={} states_with_unsafe={} mean_disallowed/state={:.3}/{}",
            self.k,
            self.n_unsafe_pairs,
            self.n_states,
            self.n_states_with_some_unsafe,
            self.mean_disallowed_per_state,
            self.n_actions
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
        assert!(t.is_safe(&8, 1));
        assert_eq!(t.mask(&7), vec![true, false, true]);
        assert_eq!(t.filter(&7, 1, &Fallback::FirstSafe).executed, Some(0));
        assert_eq!(t.num_unsafe(), 1);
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
    }
}
