//! Quickstart: build a shield for a hazard grid three ways and use it.
//!
//! ```bash
//! cargo run --example grid_shield
//! CLINGO_PATH=$PWD/tools/clingo cargo run --example grid_shield   # adds the Clingo path
//! ```

use haud::grid::{GridModel, ACTIONS};
use haud::{Clingo, Fallback, RuleSet, Shield};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    // The rus shield-demo grid: 6x6, hazard wall in column 3 with a gap at the top.
    let grid = GridModel::new(6, [(3, 0), (3, 1), (3, 2), (3, 3), (3, 4)]);

    // 1. Rules, as ASP denials (here generated from the hazard cells).
    let rules: RuleSet = grid.rules();
    println!("rules:\n{}", rules.to_asp());

    // 2. Native synthesis (bounded reachability, k = 1).
    let native = grid.kstep_shield(&rules, 1);
    println!("native: {}", native.diagnostics());

    // 3. The same shield synthesised by Clingo, if it is installed.
    let clingo = Clingo::from_env();
    if clingo.available() {
        let asp = grid.asp_shield(&clingo)?;
        println!(
            "clingo: {} unsafe pairs, identical to native: {}",
            asp.num_unsafe(),
            asp.same_pairs(&native)
        );
    } else {
        println!("clingo not found (set CLINGO_PATH); skipping the ASP path");
    }

    // 4. Use it: a policy proposes "right" next to the wall.
    let s = grid.index((2, 1));
    let d = native.filter(&s, 3, &Fallback::FirstSafe);
    println!(
        "at (2,1) the policy proposed {}; the shield executed {} (intervened: {})",
        ACTIONS[d.proposed],
        d.executed.map(|a| ACTIONS[a]).unwrap_or("nothing"),
        d.intervened
    );
    println!("mask at (2,1): {:?}", native.mask(&s));
    Ok(())
}
