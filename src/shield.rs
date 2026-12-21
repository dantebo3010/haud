//! The [`Shield`] trait, the action-masking API and what a shield decides.

/// A safety shield over a discrete action space.
///
/// A shield answers one question, `is_safe(state, action)`, and everything
/// else (masks, the list of safe actions, replacing an unsafe proposal) is
/// derived from it. Implementations differ in where the answer comes from:
///
/// - [`crate::TableShield`]: a precompiled set of unsafe `(state, action)`
///   pairs, synthesised once (natively by bounded reachability, or by Clingo
///   from answer-set rules) and looked up in O(1);
/// - [`crate::RuleShield`]: answer-set denial rules evaluated on the
///   successor state that a one-step model predicts, for state spaces too
///   large to enumerate.
///
/// The guarantee is relative: an action is unsafe exactly when the rules,
/// applied to the model's prediction, say so. A wrong model or a missing
/// rule is not caught.
pub trait Shield {
    /// What the shield needs to know about the current situation.
    type State: ?Sized;

    /// Size of the discrete action space.
    fn n_actions(&self) -> usize;

    /// True iff `action` is allowed in `state`.
    fn is_safe(&self, state: &Self::State, action: usize) -> bool;

    /// Boolean mask over all actions (`true` = allowed). This is the shape
    /// action-masking learners (for example sb3-contrib's `MaskablePPO`) use.
    fn mask(&self, state: &Self::State) -> Vec<bool> {
        (0..self.n_actions())
            .map(|a| self.is_safe(state, a))
            .collect()
    }

    /// True if no action is safe in `state` (a violation is unavoidable).
    fn is_trap(&self, state: &Self::State) -> bool {
        (0..self.n_actions()).all(|a| !self.is_safe(state, a))
    }

    /// Indices of the safe actions. If every action is unsafe (a trap), all
    /// actions are returned, so an agent that samples from this list never
    /// deadlocks; detect the case with [`Shield::is_trap`].
    fn safe_actions(&self, state: &Self::State) -> Vec<usize> {
        let safe: Vec<usize> = (0..self.n_actions())
            .filter(|&a| self.is_safe(state, a))
            .collect();
        if safe.is_empty() {
            (0..self.n_actions()).collect()
        } else {
            safe
        }
    }

    /// Check a proposed action and, if it is unsafe, apply `fallback`.
    fn filter(&self, state: &Self::State, proposed: usize, fallback: &Fallback) -> Decision {
        if proposed < self.n_actions() && self.is_safe(state, proposed) {
            return Decision {
                proposed,
                executed: Some(proposed),
                intervened: false,
            };
        }
        let executed = match fallback {
            Fallback::Block => None,
            Fallback::FirstSafe => (0..self.n_actions()).find(|&a| self.is_safe(state, a)),
            Fallback::Prefer(order) => order
                .iter()
                .copied()
                .find(|&a| a < self.n_actions() && self.is_safe(state, a)),
            Fallback::Fixed(a) => Some(*a),
        };
        Decision {
            proposed,
            executed,
            intervened: true,
        }
    }
}

/// What to do when a proposed action is unsafe.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Fallback {
    /// Execute nothing ([`Decision::executed`] is `None`); the caller decides
    /// (for example, ask an LLM planner to replan).
    Block,
    /// The lowest-index safe action (`None` if the state is a trap).
    FirstSafe,
    /// The first safe action in this preference order (for example the
    /// policy's actions sorted by probability).
    Prefer(Vec<usize>),
    /// A fixed action, typically a no-op or "stop", executed even if the
    /// shield does not mark it safe. Use only when that action is safe by
    /// construction in your system.
    Fixed(usize),
}

/// The outcome of [`Shield::filter`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Decision {
    /// The action the policy proposed.
    pub proposed: usize,
    /// The action to execute, or `None` if it was blocked with nothing to run.
    pub executed: Option<usize>,
    /// True if the shield changed or blocked the proposal.
    pub intervened: bool,
}

/// A shield that allows everything. Use it as the "empty rules" control: a
/// run through `AllowAll` must be identical to an unshielded run.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AllowAll {
    /// Size of the action space.
    pub n_actions: usize,
}

impl Shield for AllowAll {
    type State = ();
    fn n_actions(&self) -> usize {
        self.n_actions
    }
    fn is_safe(&self, _state: &(), _action: usize) -> bool {
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Even actions are unsafe in state 0; everything is unsafe in state 1.
    struct Toy;
    impl Shield for Toy {
        type State = u8;
        fn n_actions(&self) -> usize {
            4
        }
        fn is_safe(&self, s: &u8, a: usize) -> bool {
            *s == 0 && a % 2 == 1
        }
    }

    #[test]
    fn mask_and_safe_actions() {
        assert_eq!(Toy.mask(&0), vec![false, true, false, true]);
        assert_eq!(Toy.safe_actions(&0), vec![1, 3]);
        assert!(!Toy.is_trap(&0));
        // trap: everything returned so the caller never deadlocks
        assert!(Toy.is_trap(&1));
        assert_eq!(Toy.safe_actions(&1), vec![0, 1, 2, 3]);
    }

    #[test]
    fn filter_fallbacks() {
        let d = Toy.filter(&0, 1, &Fallback::Block);
        assert_eq!(d.executed, Some(1));
        assert!(!d.intervened);
        assert_eq!(Toy.filter(&0, 2, &Fallback::Block).executed, None);
        assert_eq!(Toy.filter(&0, 2, &Fallback::FirstSafe).executed, Some(1));
        assert_eq!(
            Toy.filter(&0, 2, &Fallback::Prefer(vec![0, 3, 1])).executed,
            Some(3)
        );
        assert_eq!(Toy.filter(&1, 2, &Fallback::FirstSafe).executed, None);
        assert_eq!(Toy.filter(&1, 2, &Fallback::Fixed(0)).executed, Some(0));
        // out-of-range proposals are treated as unsafe
        assert!(Toy.filter(&0, 9, &Fallback::Block).intervened);
    }

    #[test]
    fn allow_all_never_intervenes() {
        let s = AllowAll { n_actions: 3 };
        for a in 0..3 {
            assert!(!s.filter(&(), a, &Fallback::Block).intervened);
        }
    }
}
