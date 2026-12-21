//! A shield that evaluates rules on a one-step prediction, for state spaces
//! too large to tabulate.

use crate::kstep::Model;
use crate::rules::{Facts, RuleSet};
use crate::shield::Shield;

/// A one-step model: the facts that would hold after taking an action.
pub trait Predictor {
    /// The state the prediction starts from.
    type State: ?Sized;
    /// Size of the action space.
    fn n_actions(&self) -> usize;
    /// Facts after `action` in `state` (ASP syntax). For an action that
    /// cannot execute, return the current facts (nothing changes).
    fn predict(&self, state: &Self::State, action: usize) -> Vec<String>;
}

/// Use any [`Model`] as a [`Predictor`].
#[derive(Debug, Clone)]
pub struct FromModel<M>(pub M);

impl<M: Model> Predictor for FromModel<M> {
    type State = M::State;
    fn n_actions(&self) -> usize {
        self.0.n_actions()
    }
    fn predict(&self, state: &M::State, action: usize) -> Vec<String> {
        self.0.facts(&self.0.step(state, action))
    }
}

/// Rules checked on the predicted successor: `action` is unsafe in `state`
/// iff the facts after it break a rule. This is a 1-step shield; for k-step
/// lookahead over a finite model use [`crate::kstep::synthesize`].
#[derive(Debug, Clone)]
pub struct RuleShield<P> {
    /// The one-step model.
    pub predictor: P,
    /// The rules.
    pub rules: RuleSet,
}

impl<P: Predictor> RuleShield<P> {
    /// A shield from a predictor and rules.
    pub fn new(predictor: P, rules: RuleSet) -> Self {
        Self { predictor, rules }
    }

    /// Indices of the rules `action` would break in `state` (empty = safe).
    /// Facts that fail to parse count as breaking every rule (fail closed).
    pub fn violated_rules(&self, state: &P::State, action: usize) -> Vec<usize> {
        if self.rules.is_empty() {
            return vec![];
        }
        match Facts::parse(&self.predictor.predict(state, action)) {
            Ok(f) => self.rules.violations(&f),
            Err(_) => (0..self.rules.len()).collect(),
        }
    }
}

impl<P: Predictor> Shield for RuleShield<P> {
    type State = P::State;
    fn n_actions(&self) -> usize {
        self.predictor.n_actions()
    }
    fn is_safe(&self, state: &P::State, action: usize) -> bool {
        self.violated_rules(state, action).is_empty()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::grid::GridModel;
    use crate::shield::Fallback;

    #[test]
    fn rule_shield_matches_the_table_on_the_grid() {
        let g = GridModel::new(5, [(2, 1), (2, 2)]);
        let table = g.direct_shield();
        let rs = RuleShield::new(FromModel(g.clone()), g.rules());
        for s in 0..25u64 {
            if g.forbidden.contains(&g.pos(s)) {
                continue;
            }
            assert_eq!(rs.mask(&s), table.mask(&s), "state {s}");
        }
        let s = g.index((1, 1));
        assert_eq!(rs.violated_rules(&s, 3), vec![0]);
        assert_eq!(rs.filter(&s, 3, &Fallback::FirstSafe).executed, Some(0));
    }

    #[test]
    fn empty_rules_allow_everything() {
        let g = GridModel::new(3, [(1, 1)]);
        let rs = RuleShield::new(FromModel(g.clone()), RuleSet::empty());
        assert!(rs.is_safe(&g.index((0, 1)), 3));
    }
}
