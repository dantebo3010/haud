//! A hazard grid world as a [`Model`], with the direct and the Clingo shield.
//!
//! The grid is the one from the rus runtime's shield demo: an `n x n` board,
//! four moves (`up`, `down`, `left`, `right` = actions 0..3), a move into the
//! wall leaves the agent in place, and entering a forbidden cell breaks the
//! rule. A state is the cell index `y * n + x`. The ASP encoding below is the
//! rus encoding, so the Clingo shield and the direct shield must agree, and
//! the tests check that they do.

use crate::asp::{AspError, Clingo};
use crate::kstep::{self, Model, Sweep};
use crate::rule_shield::FromModel;
use crate::rules::RuleSet;
use crate::table::TableShield;
use std::collections::BTreeSet;

/// Grid actions, in index order.
pub const ACTIONS: [&str; 4] = ["up", "down", "left", "right"];

/// An `n x n` grid with forbidden cells.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GridModel {
    /// Side length.
    pub n: u32,
    /// Forbidden cells `(x, y)`.
    pub forbidden: BTreeSet<(u32, u32)>,
}

impl GridModel {
    /// A grid with the given forbidden cells.
    pub fn new<I: IntoIterator<Item = (u32, u32)>>(n: u32, forbidden: I) -> Self {
        Self {
            n,
            forbidden: forbidden.into_iter().collect(),
        }
    }

    /// State index of a cell.
    pub fn index(&self, (x, y): (u32, u32)) -> u64 {
        (y * self.n + x) as u64
    }

    /// Cell of a state index.
    pub fn pos(&self, s: u64) -> (u32, u32) {
        let s = s as u32;
        (s % self.n, s / self.n)
    }

    /// Where action `a` moves the agent from `(x, y)` (staying at walls).
    pub fn next_pos(&self, (x, y): (u32, u32), a: usize) -> (u32, u32) {
        match a {
            0 if y + 1 < self.n => (x, y + 1),
            1 if y > 0 => (x, y - 1),
            2 if x > 0 => (x - 1, y),
            3 if x + 1 < self.n => (x + 1, y),
            _ => (x, y),
        }
    }

    /// The forbidden cells as denial rules, `:- at((x,y)).`
    pub fn rules(&self) -> RuleSet {
        let rules: Vec<String> = self
            .forbidden
            .iter()
            .map(|(x, y)| format!(":- at(({x},{y}))."))
            .collect();
        RuleSet::parse_many(&rules).expect("generated rules parse")
    }

    /// The 1-step shield computed directly: from every allowed cell, the
    /// moves that enter a forbidden cell.
    pub fn direct_shield(&self) -> TableShield<u64> {
        let mut t = TableShield::new(4);
        for y in 0..self.n {
            for x in 0..self.n {
                if self.forbidden.contains(&(x, y)) {
                    continue;
                }
                for a in 0..4 {
                    if self.forbidden.contains(&self.next_pos((x, y), a)) {
                        t.insert(self.index((x, y)), a);
                    }
                }
            }
        }
        t.n_states = (self.n * self.n) as usize - self.forbidden.len();
        t.source = "direct".to_string();
        self.finish(t)
    }

    /// Every cell is a known state (a forbidden cell has no unsafe action:
    /// the episode is over there); anything else, such as an index past the
    /// grid, is checked against [`GridModel::rules`].
    fn finish(&self, mut t: TableShield<u64>) -> TableShield<u64> {
        t.extend_known(0..(self.n * self.n) as u64);
        t.check_rules_with(FromModel(self.clone()), self.rules())
    }

    /// k-step shield over the same grid for arbitrary extra `rules` (on the
    /// fact `at((x,y))`), by native bounded reachability.
    pub fn kstep_shield(&self, rules: &RuleSet, k: u32) -> TableShield<u64> {
        kstep::synthesize_checked(self, rules, k, Sweep::InPlace)
    }

    /// The ASP program from which Clingo derives `unsafe(X,Y,Action)`.
    pub fn asp_program(&self) -> String {
        let mut s = String::new();
        s.push_str(&format!("#const n = {}.\n", self.n));
        s.push_str("coord(0..n-1).\n");
        for (fx, fy) in &self.forbidden {
            s.push_str(&format!("forbidden({fx},{fy}).\n"));
        }
        s.push_str(
            "next(X,Y,up,    X,   Y+1) :- coord(X), coord(Y), Y+1 <= n-1.\n\
             next(X,Y,down,  X,   Y-1) :- coord(X), coord(Y), Y-1 >= 0.\n\
             next(X,Y,left,  X-1, Y  ) :- coord(X), coord(Y), X-1 >= 0.\n\
             next(X,Y,right, X+1, Y  ) :- coord(X), coord(Y), X+1 <= n-1.\n\
             unsafe(X,Y,A) :- next(X,Y,A,NX,NY), forbidden(NX,NY), not forbidden(X,Y).\n\
             #show unsafe/3.\n",
        );
        s
    }

    /// The 1-step shield synthesised by Clingo from [`GridModel::asp_program`].
    pub fn asp_shield(&self, clingo: &Clingo) -> Result<TableShield<u64>, AspError> {
        let mut t = TableShield::new(4);
        for args in clingo.atoms(&self.asp_program(), "unsafe")? {
            let bad = || AspError::BadAtom(format!("unsafe({})", args.join(",")));
            if args.len() != 3 {
                return Err(bad());
            }
            let x: u32 = args[0].parse().map_err(|_| bad())?;
            let y: u32 = args[1].parse().map_err(|_| bad())?;
            let a = ACTIONS.iter().position(|n| *n == args[2]).ok_or_else(bad)?;
            t.insert(self.index((x, y)), a);
        }
        t.n_states = (self.n * self.n) as usize - self.forbidden.len();
        t.source = "asp".to_string();
        Ok(self.finish(t))
    }
}

impl Model for GridModel {
    type State = u64;
    /// Every allowed cell, so the table covers any start position.
    fn initial_states(&self) -> Vec<u64> {
        (0..self.n * self.n)
            .map(|i| i as u64)
            .filter(|&s| !self.forbidden.contains(&self.pos(s)))
            .collect()
    }
    fn n_actions(&self) -> usize {
        4
    }
    fn step(&self, s: &u64, a: usize) -> u64 {
        self.index(self.next_pos(self.pos(*s), a))
    }
    fn facts(&self, s: &u64) -> Vec<String> {
        let (x, y) = self.pos(*s);
        vec![format!("at(({x},{y}))")]
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::shield::Shield;

    fn wall() -> GridModel {
        GridModel::new(6, [(3, 0), (3, 1), (3, 2), (3, 3), (3, 4)])
    }

    #[test]
    fn direct_shield_on_the_rus_demo_grid() {
        // The rus shield demo reports 11 unsafe pairs for this grid.
        let g = wall();
        let sh = g.direct_shield();
        assert_eq!(sh.num_unsafe(), 11);
        assert!(!sh.is_safe(&g.index((2, 0)), 3)); // right into (3,0)
        assert!(sh.is_safe(&g.index((2, 5)), 3)); // (3,5) is the gap
    }

    #[test]
    fn kstep_k1_equals_direct() {
        let g = wall();
        let k1 = g.kstep_shield(&g.rules(), 1);
        assert!(k1.same_pairs(&g.direct_shield()));
    }

    #[test]
    fn a_pocket_you_can_move_around_in_is_not_a_trap() {
        // (0,0) and (0,1) are walled in by forbidden cells but connected to
        // each other. Moving between them is progress by the k-step
        // definition, so neither is a trap and k adds nothing: traps need a
        // state variable that runs out (a battery, a deadline), not just a
        // dead end.
        let g = GridModel::new(4, [(1, 0), (1, 1), (0, 2)]);
        let r = g.rules();
        assert!(g.kstep_shield(&r, 5).same_pairs(&g.kstep_shield(&r, 1)));
    }
}
