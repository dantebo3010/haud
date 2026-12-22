//! Native k-step shield synthesis by bounded reachability.
//!
//! A *1-step* shield marks `(s, a)` unsafe iff taking `a` in `s` leads
//! straight to a state that breaks a rule. Some rules cannot be enforced that
//! way: "never run the battery flat away from the charger" is broken only
//! several steps after the fatal decision, and every single step looks fine.
//!
//! A *k-step* shield also forbids actions that lead into a **trap**: a state
//! from which every action is *stuck* (it breaks a rule, makes no progress
//! because it loops back to the same state, or leads to a trap already
//! found), and at least one action is actually dangerous (breaks a rule or
//! leads to a trap). A state where every action is a no-op is a deadlock,
//! not a danger, so it is not a trap; this keeps "no rules" equal to "no
//! shield" for every `k`. Traps are found by iterating that definition
//! `k - 1` times:
//!
//! ```text
//! unsafe(s, a)  <=>  violates(s, a)  or  trap(next(s, a))
//! ```
//!
//! The algorithm follows the k-step shield of the rus robotics runtime
//! (`rus-rl`'s `KShield`), generalised from its warehouse model to any finite
//! [`Model`]. It differs in one place: rus also counts a state whose actions
//! are all no-ops as a trap; haud does not (see above). Two sweep orders are
//! offered; they reach the same fixed point
//! once `k` is large enough, but can differ at a small `k`:
//!
//! - [`Sweep::InPlace`] (the rus behaviour): states are visited in a fixed
//!   order and a trap found early in a pass counts for later states in the
//!   same pass.
//! - [`Sweep::Layered`]: pass `L` sees only the traps of pass `L - 1`, which
//!   is exactly the level-indexed ASP encoding in
//!   [`crate::asp::synthesize_from_transitions`], so the two can be
//!   cross-checked for every `k`.

use crate::rule_shield::FromModel;
use crate::rules::RuleSet;
use crate::table::TableShield;
use std::collections::{HashMap, HashSet, VecDeque};
use std::hash::Hash;

/// A finite, deterministic transition system with labelled states.
pub trait Model {
    /// A state. `Ord` fixes the synthesis order, so results are reproducible.
    type State: Clone + Eq + Hash + Ord;
    /// States exploration starts from.
    fn initial_states(&self) -> Vec<Self::State>;
    /// Size of the discrete action space.
    fn n_actions(&self) -> usize;
    /// The successor of `state` under `action` (return `state` itself for an
    /// action that does nothing).
    fn step(&self, state: &Self::State, action: usize) -> Self::State;
    /// The ground facts that hold in `state`, in ASP syntax (e.g. `at((3,1))`,
    /// `battery(4)`). Rules are evaluated on these.
    fn facts(&self, state: &Self::State) -> Vec<String>;
}

/// How trap passes see each other; see the module docs.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Sweep {
    /// Gauss-Seidel order (traps found earlier in a pass are visible later in
    /// the same pass). The rus `KShield` behaviour.
    #[default]
    InPlace,
    /// Jacobi order (each pass sees only the previous pass), matching the ASP
    /// level encoding.
    Layered,
}

/// A finite model unrolled into indexed states: `next[s][a]` and
/// `violates[s][a]`. States are in ascending `Ord` order of the original
/// states.
#[derive(Debug, Clone)]
pub struct Explicit<S> {
    /// The reachable states, sorted.
    pub states: Vec<S>,
    /// `next[s][a]`: index of the successor.
    pub next: Vec<Vec<usize>>,
    /// `violates[s][a]`: the successor breaks a rule.
    pub violates: Vec<Vec<bool>>,
    /// `terminal[s]`: state `s` itself breaks a rule (recorded, not
    /// expanded; its actions are self-loops and are never reported unsafe).
    pub terminal: Vec<bool>,
}

/// Explore every state reachable from `model.initial_states()` without
/// passing through a rule-breaking state (a violating state is recorded but
/// not expanded: the episode is over there, and a shield never lets the agent
/// reach it).
pub fn explore<M: Model>(model: &M, rules: &RuleSet) -> Explicit<M::State> {
    let n_a = model.n_actions();
    let mut seen: HashSet<M::State> = HashSet::new();
    let mut queue: VecDeque<M::State> = VecDeque::new();
    let mut bad: HashSet<M::State> = HashSet::new();
    for s in model.initial_states() {
        if seen.insert(s.clone()) {
            queue.push_back(s);
        }
    }
    while let Some(s) = queue.pop_front() {
        if rules.is_violated_by(&model.facts(&s)) {
            bad.insert(s);
            continue;
        }
        for a in 0..n_a {
            let t = model.step(&s, a);
            if seen.insert(t.clone()) {
                queue.push_back(t);
            }
        }
    }
    let mut states: Vec<M::State> = seen.into_iter().collect();
    states.sort();
    let index: HashMap<&M::State, usize> = states.iter().enumerate().map(|(i, s)| (s, i)).collect();
    let mut next = Vec::with_capacity(states.len());
    let mut violates = Vec::with_capacity(states.len());
    let terminal: Vec<bool> = states.iter().map(|s| bad.contains(s)).collect();
    for s in &states {
        if bad.contains(s) {
            // terminal: self-loops, never a source the shield has to judge
            next.push(vec![index[s]; n_a]);
            violates.push(vec![false; n_a]);
            continue;
        }
        let mut nx = Vec::with_capacity(n_a);
        let mut vi = Vec::with_capacity(n_a);
        for a in 0..n_a {
            let t = model.step(s, a);
            vi.push(bad.contains(&t));
            nx.push(index[&t]);
        }
        next.push(nx);
        violates.push(vi);
    }
    Explicit {
        states,
        next,
        violates,
        terminal,
    }
}

/// k-step synthesis over indexed states. `next[s][a]` is the successor index
/// and `violates[s][a]` says whether that step breaks a rule. Returns the
/// unsafe `(state_index, action)` pairs.
///
/// `k = 1` gives the classical 1-step shield; traps are found from `k = 2`.
pub fn synthesize_indexed(
    next: &[Vec<usize>],
    violates: &[Vec<bool>],
    k: u32,
    sweep: Sweep,
) -> HashSet<(usize, usize)> {
    assert!(k >= 1, "k must be at least 1");
    assert_eq!(
        next.len(),
        violates.len(),
        "next and violates differ in length"
    );
    let n = next.len();
    let stuck = |s: usize, a: usize, trap: &[bool]| -> bool {
        if violates[s][a] {
            return true;
        }
        let t = next[s][a];
        t == s || trap[t]
    };
    let danger = |s: usize, a: usize, trap: &[bool]| -> bool {
        let t = next[s][a];
        violates[s][a] || (t != s && trap[t])
    };
    let is_trap = |s: usize, trap: &[bool]| -> bool {
        let n_a = next[s].len();
        (0..n_a).all(|a| stuck(s, a, trap)) && (0..n_a).any(|a| danger(s, a, trap))
    };
    let mut trap = vec![false; n];
    // Passes 1..k-1 (none for k = 1). In-place passes read `trap` while
    // writing it, so this is an index loop on purpose.
    #[allow(clippy::needless_range_loop)]
    for _ in 1..k {
        let mut grew = false;
        let prev = trap.clone();
        for s in 0..n {
            if trap[s] {
                continue;
            }
            let view: &[bool] = match sweep {
                Sweep::InPlace => &trap,
                Sweep::Layered => &prev,
            };
            if is_trap(s, view) {
                trap[s] = true;
                grew = true;
            }
        }
        if !grew {
            break;
        }
    }
    let mut out = HashSet::new();
    for s in 0..n {
        for (a, &t) in next[s].iter().enumerate() {
            if violates[s][a] || trap[t] {
                out.insert((s, a));
            }
        }
    }
    out
}

/// Synthesize a k-step [`TableShield`] for `model` under `rules`.
///
/// Only reachable, non-violating states are judged. Every explored state
/// becomes a known state of the table (a rule-breaking state is known, with
/// no action unsafe: the episode is over there). A state outside the
/// exploration is unknown, and this table denies every action in it
/// ([`crate::UnknownState::Deny`]): it cannot keep the model to check the rules
/// there. Use [`synthesize_checked`] to check the rules instead, and build
/// the shield from the same initial states the agent starts in.
pub fn synthesize<M: Model>(
    model: &M,
    rules: &RuleSet,
    k: u32,
    sweep: Sweep,
) -> TableShield<M::State> {
    let ex = explore(model, rules);
    let pairs = synthesize_indexed(&ex.next, &ex.violates, k, sweep);
    let mut t = TableShield::from_unsafe(
        model.n_actions(),
        pairs
            .into_iter()
            .filter(|&(s, _)| !ex.terminal[s])
            .map(|(s, a)| (ex.states[s].clone(), a)),
        "kstep",
    );
    t.n_states = ex.states.len();
    t.k = k;
    t.extend_known(ex.states);
    t
}

/// [`synthesize`], plus the rules checked on the model's one-step
/// prediction for states outside the table ([`crate::UnknownState::CheckRules`],
/// the default whenever the rules are at hand). The table keeps a clone of
/// the model.
pub fn synthesize_checked<M>(
    model: &M,
    rules: &RuleSet,
    k: u32,
    sweep: Sweep,
) -> TableShield<M::State>
where
    M: Model + Clone + Send + Sync + 'static,
    M::State: 'static,
{
    synthesize(model, rules, k, sweep).check_rules_with(FromModel(model.clone()), rules.clone())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::shield::Shield;
    use crate::table::UnknownState;

    /// A corridor 0..=4 with a cliff at 5; action 0 = left, 1 = right,
    /// 2 = stay. A battery of `b` steps; reaching battery 0 anywhere but
    /// cell 0 breaks the rule.
    #[derive(Clone)]
    struct Corridor {
        battery: u32,
    }
    impl Model for Corridor {
        type State = (u32, u32);
        fn initial_states(&self) -> Vec<(u32, u32)> {
            vec![(0, self.battery)]
        }
        fn n_actions(&self) -> usize {
            3
        }
        fn step(&self, s: &(u32, u32), a: usize) -> (u32, u32) {
            let (x, b) = *s;
            let nx = match a {
                0 => x.saturating_sub(1),
                1 => x + 1,
                _ => x,
            };
            if a == 2 {
                return (x, b); // stay costs nothing
            }
            let nb = if nx == 0 {
                self.battery
            } else {
                b.saturating_sub(1)
            };
            (nx, nb)
        }
        fn facts(&self, s: &(u32, u32)) -> Vec<String> {
            vec![format!("at({})", s.0), format!("battery({})", s.1)]
        }
    }

    fn rules() -> RuleSet {
        RuleSet::parse_many(&[":- at(5).", ":- battery(0), not at(0)."]).unwrap()
    }

    #[test]
    fn one_step_forbids_only_immediate() {
        let m = Corridor { battery: 9 };
        let sh = synthesize(&m, &rules(), 1, Sweep::InPlace);
        // stepping right from 4 into the cliff is unsafe, nothing else
        assert!(!sh.is_safe(&(4, 5), 1));
        assert!(sh.is_safe(&(3, 6), 1));
        assert_eq!(sh.unknown_lookups(), 0);
    }

    #[test]
    fn partial_enumeration_does_not_fail_open() {
        // From (0, 9) the agent reaches x = 3 with battery 6 at most, so
        // (3, 7) and (4, 7) are outside the table.
        let m = Corridor { battery: 9 };
        let sh = synthesize(&m, &rules(), 1, Sweep::InPlace);
        assert!(sh.is_known(&(4, 5)) && !sh.is_known(&(4, 7)));
        assert_eq!(sh.unknown_state(), UnknownState::Deny);
        assert_eq!(sh.mask(&(4, 7)), vec![false; 3]);
        assert_eq!(sh.unknown_lookups(), 3);
        // with the rules as the fallback: right from 4 is the cliff
        let checked = synthesize_checked(&m, &rules(), 1, Sweep::InPlace);
        assert_eq!(checked.unknown_state(), UnknownState::CheckRules);
        assert_eq!(checked.mask(&(4, 7)), vec![true, false, true]);
        assert!(checked.is_safe(&(3, 7), 1));
        assert_eq!(checked.unknown_lookups(), 4);
        assert!(checked.same_pairs(&sh));
        // the old behaviour, opt-in
        let mut open = sh.clone();
        open.set_unknown_state(UnknownState::Allow);
        assert_eq!(open.mask(&(4, 7)), vec![true; 3]);
    }

    #[test]
    fn kstep_adds_traps_and_is_monotone() {
        let m = Corridor { battery: 3 };
        let mut prev = 0;
        for k in 1..6 {
            let sh = synthesize(&m, &rules(), k, Sweep::InPlace);
            assert!(sh.num_unsafe() >= prev, "k={k}");
            prev = sh.num_unsafe();
        }
        let s1 = synthesize(&m, &rules(), 1, Sweep::InPlace);
        let s4 = synthesize(&m, &rules(), 4, Sweep::InPlace);
        assert!(s4.num_unsafe() > s1.num_unsafe());
        // start state keeps a safe action
        assert!(!s4.is_trap(&(0, 3)));
    }

    #[test]
    fn sweeps_agree_at_convergence() {
        let m = Corridor { battery: 4 };
        let a = synthesize(&m, &rules(), 50, Sweep::InPlace);
        let b = synthesize(&m, &rules(), 50, Sweep::Layered);
        assert!(a.same_pairs(&b));
    }

    #[test]
    fn indexed_layered_vs_inplace() {
        // chain 0 -> 1 -> 2 -> 3(bad); single action plus a self-loop action
        let next = vec![vec![1, 0], vec![2, 1], vec![3, 2], vec![3, 3]];
        let violates = vec![
            vec![false, false],
            vec![false, false],
            vec![true, false],
            vec![false, false],
        ];
        let l2 = synthesize_indexed(&next, &violates, 2, Sweep::Layered);
        let i2 = synthesize_indexed(&next, &violates, 2, Sweep::InPlace);
        // Layered level 1: only state 2 (and the terminal 3) are traps.
        assert!(l2.contains(&(1, 0)) && !l2.contains(&(0, 0)));
        // In-place sees state 2 become a trap ... but states are visited in
        // order 0,1,2,3, so state 1 is checked before 2 is marked: same here.
        assert_eq!(l2, i2);
        let l3 = synthesize_indexed(&next, &violates, 3, Sweep::Layered);
        assert!(l3.contains(&(0, 0)));
    }
}
