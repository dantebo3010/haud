//! The Clingo shields must equal the native ones.
//!
//! Runs when a Clingo CLI is available (`CLINGO_PATH`, or `clingo` on PATH);
//! set `HAUD_REQUIRE_CLINGO=1` to make a missing Clingo a failure (CI does).

use haud::asp::synthesize_from_transitions;
use haud::grid::GridModel;
use haud::kstep::{self, Model, Sweep};
use haud::{Clingo, RuleSet};

fn clingo() -> Option<Clingo> {
    let c = Clingo::from_env();
    if c.available() {
        Some(c)
    } else {
        assert!(
            std::env::var("HAUD_REQUIRE_CLINGO").is_err(),
            "HAUD_REQUIRE_CLINGO is set but clingo is not runnable (CLINGO_PATH={:?})",
            c.path
        );
        eprintln!("clingo not available; skipping");
        None
    }
}

#[test]
fn grid_asp_equals_direct() {
    let Some(c) = clingo() else { return };
    for (n, cells) in [
        (6u32, vec![(3u32, 0u32), (3, 1), (3, 2), (3, 3), (3, 4)]),
        (5, vec![(0, 1), (2, 2), (4, 4), (1, 3)]),
        (3, vec![]),
    ] {
        let g = GridModel::new(n, cells);
        let asp = g.asp_shield(&c).unwrap();
        let direct = g.direct_shield();
        assert!(asp.same_pairs(&direct), "n={n}");
        assert!(direct.same_pairs(&g.kstep_shield(&g.rules(), 1)));
    }
}

/// Corridor with a battery: the k-step case where traps matter.
struct BatteryLine {
    len: u32,
    battery: u32,
}
impl Model for BatteryLine {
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
            1 => (x + 1).min(self.len),
            _ => return *s,
        };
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

#[test]
fn transitions_program_equals_native_layered_for_every_k() {
    let Some(c) = clingo() else { return };
    let m = BatteryLine { len: 7, battery: 4 };
    let rules = RuleSet::parse_many(&[":- battery(0), not at(0).", ":- at(7)."]).unwrap();
    let ex = kstep::explore(&m, &rules);
    let facts = |s: &(u32, u32)| m.facts(s);
    for k in 1..=6 {
        let asp = synthesize_from_transitions(&c, &ex, &facts, &rules, k).unwrap();
        let native = kstep::synthesize(&m, &rules, k, Sweep::Layered);
        assert!(
            asp.same_pairs(&native),
            "k={k}: asp {} native {}",
            asp.num_unsafe(),
            native.num_unsafe()
        );
    }
    // and both sweep orders meet at the fixed point
    let a = kstep::synthesize(&m, &rules, 30, Sweep::InPlace);
    let b = synthesize_from_transitions(&c, &ex, &facts, &rules, 30).unwrap();
    assert!(a.same_pairs(&b));
    assert!(a.num_unsafe() > kstep::synthesize(&m, &rules, 1, Sweep::InPlace).num_unsafe());
}

#[test]
fn empty_rules_give_an_empty_shield() {
    let Some(c) = clingo() else { return };
    let m = BatteryLine { len: 3, battery: 9 };
    let rules = RuleSet::empty();
    let ex = kstep::explore(&m, &rules);
    let facts = |s: &(u32, u32)| m.facts(s);
    let asp = synthesize_from_transitions(&c, &ex, &facts, &rules, 3).unwrap();
    assert_eq!(asp.num_unsafe(), 0);
}

#[test]
fn no_rules_means_no_shield_for_every_k() {
    // native: holds without clingo
    let m = BatteryLine { len: 4, battery: 2 };
    for k in 1..6 {
        assert_eq!(
            kstep::synthesize(&m, &RuleSet::empty(), k, Sweep::InPlace).num_unsafe(),
            0
        );
    }
}
