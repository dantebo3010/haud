//! # haud: a safety shield for any robot policy
//!
//! *haud* is Scots for "hold", as in "haud the line". It sits between a
//! policy (an RL agent, an LLM planner, a vision-language-action model) and
//! the actuators, and refuses actions that would break a stated rule.
//!
//! Rules are answer-set programming denials, `:- body.` ("no state may make
//! this body true"), written by hand or translated from English
//! ([`nl`]). From them haud builds a [`Shield`]:
//!
//! - [`TableShield`]: unsafe `(state, action)` pairs compiled once, either
//!   natively by bounded reachability over a finite [`kstep::Model`]
//!   ([`kstep::synthesize`], with k-step trap analysis) or by Clingo
//!   ([`asp`]); lookup is a hash probe.
//! - [`RuleShield`]: the rules evaluated on a one-step prediction of the
//!   successor state, for state spaces too large to tabulate.
//!
//! Every shield offers the same action-masking API: [`Shield::is_safe`],
//! [`Shield::mask`], [`Shield::safe_actions`] and [`Shield::filter`], which
//! replaces or blocks an unsafe proposal according to a [`Fallback`].
//!
//! ```
//! use haud::{grid::GridModel, Fallback, Shield};
//!
//! // A 6x6 grid with a wall of hazards in column 3.
//! let grid = GridModel::new(6, [(3, 0), (3, 1), (3, 2), (3, 3), (3, 4)]);
//! let shield = grid.kstep_shield(&grid.rules(), 1);
//! let s = grid.index((2, 0));
//! assert!(!shield.is_safe(&s, 3)); // moving right would enter (3, 0)
//! let d = shield.filter(&s, 3, &Fallback::FirstSafe);
//! assert_eq!(d.executed, Some(0)); // replaced by "up"
//! ```
//!
//! **What the guarantee is.** An action is blocked exactly when the rules,
//! applied to the model's prediction of the next state, are broken (for
//! k-step tables: or when it leads into a state from which every action is
//! blocked within `k` steps). Nothing is promised about rules you did not
//! write, a model that mispredicts, or physics the model does not describe.

#![warn(missing_docs)]

pub mod asp;
pub mod grid;
pub mod kstep;
pub mod nl;
pub mod rule_shield;
pub mod rules;
pub mod shield;
pub mod table;

pub use asp::{AspError, Clingo};
pub use kstep::{Model, Sweep};
pub use rule_shield::{FromModel, Predictor, RuleShield};
pub use rules::{Facts, Rule, RuleError, RuleSet};
pub use shield::{AllowAll, Decision, Fallback, Shield};
pub use table::{Diagnostics, RuleCheck, TableShield, UnknownState};
