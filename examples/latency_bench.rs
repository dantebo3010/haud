//! Synthesis time and lookup latency of haud's table shield.
//!
//! The model is a battery grid: an `n x n` floor, a charger at (0,0), hazard
//! cells, a battery of `2n` that recharges at the charger, and five actions
//! (four moves and wait). Rules: never enter a hazard; never run the battery
//! flat away from the charger. Reachable states grow from under a hundred
//! (n = 4) to about 14k (n = 24); the lookup is measured at n = 12.
//!
//! ```bash
//! cargo run --release --example latency_bench > timings.csv
//! ```

use haud::kstep::{self, Model, Sweep};
use haud::{RuleSet, Shield};
use std::hint::black_box;
use std::time::Instant;

struct BatteryGrid {
    n: u32,
    hazards: Vec<(u32, u32)>,
    battery: u32,
}

impl BatteryGrid {
    fn new(n: u32) -> Self {
        // a fixed scatter of hazards (every 4th cell on a diagonal band)
        let hazards = (0..n * n)
            .map(|i| (i % n, i / n))
            .filter(|&(x, y)| (x + 2 * y) % 5 == 3 && (x, y) != (0, 0) && x > 0)
            .collect();
        Self {
            n,
            hazards,
            battery: 2 * n,
        }
    }
    fn pack(&self, x: u32, y: u32, b: u32) -> u64 {
        ((b as u64) << 32) | ((y as u64) << 16) | x as u64
    }
    fn unpack(s: u64) -> (u32, u32, u32) {
        (
            (s & 0xffff) as u32,
            ((s >> 16) & 0xffff) as u32,
            (s >> 32) as u32,
        )
    }
    fn rules(&self) -> RuleSet {
        let mut r: Vec<String> = self
            .hazards
            .iter()
            .map(|(x, y)| format!(":- at(({x},{y}))."))
            .collect();
        r.push(":- battery(0), not at((0,0)).".to_string());
        RuleSet::parse_many(&r).unwrap()
    }
}

impl Model for BatteryGrid {
    type State = u64;
    fn initial_states(&self) -> Vec<u64> {
        vec![self.pack(0, 0, self.battery)]
    }
    fn n_actions(&self) -> usize {
        5
    }
    fn step(&self, s: &u64, a: usize) -> u64 {
        let (x, y, b) = Self::unpack(*s);
        if a == 4 {
            return *s; // wait
        }
        let (nx, ny) = match a {
            0 if y + 1 < self.n => (x, y + 1),
            1 if y > 0 => (x, y - 1),
            2 if x > 0 => (x - 1, y),
            3 if x + 1 < self.n => (x + 1, y),
            _ => (x, y),
        };
        let nb = if (nx, ny) == (0, 0) {
            self.battery
        } else {
            b.saturating_sub(1)
        };
        self.pack(nx, ny, nb)
    }
    fn facts(&self, s: &u64) -> Vec<String> {
        let (x, y, b) = Self::unpack(*s);
        vec![format!("at(({x},{y}))"), format!("battery({b})")]
    }
}

fn main() {
    println!("## synthesis");
    println!("n,k,reachable,unsafe_pairs,synth_ms");
    for n in [4u32, 8, 12, 16, 20, 24] {
        let m = BatteryGrid::new(n);
        let rules = m.rules();
        for k in [1u32, 3, 5, 7] {
            let t0 = Instant::now();
            let sh = kstep::synthesize(&m, &rules, k, Sweep::InPlace);
            let ms = t0.elapsed().as_secs_f64() * 1e3;
            println!("{n},{k},{},{},{ms:.3}", sh.n_states, sh.num_unsafe());
        }
    }

    println!("## lookup");
    println!("k,reachable,unsafe_pairs,n_lookups,mean_ns,median_ns,p99_ns");
    let m = BatteryGrid::new(12);
    let rules = m.rules();
    let ex = kstep::explore(&m, &rules);
    for k in [1u32, 3, 5, 7] {
        let sh = kstep::synthesize(&m, &rules, k, Sweep::InPlace);
        // a fixed pseudo-random query stream over reachable states
        let mut x: u64 = 0x9E37_79B9_7F4A_7C15;
        let queries: Vec<(u64, usize)> = (0..1_000_000)
            .map(|_| {
                x ^= x << 13;
                x ^= x >> 7;
                x ^= x << 17;
                (
                    ex.states[(x as usize) % ex.states.len()],
                    (x >> 40) as usize % 5,
                )
            })
            .collect();
        // batches of 1000 lookups, timed per batch, reported per lookup
        let mut per = Vec::with_capacity(1000);
        let mut hits = 0usize;
        for chunk in queries.chunks(1000) {
            let t0 = Instant::now();
            for (s, a) in chunk {
                hits += black_box(sh.is_safe(black_box(s), *a)) as usize;
            }
            per.push(t0.elapsed().as_nanos() as f64 / chunk.len() as f64);
        }
        black_box(hits);
        per.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let mean = per.iter().sum::<f64>() / per.len() as f64;
        println!(
            "{k},{},{},{},{mean:.1},{:.1},{:.1}",
            sh.n_states,
            sh.num_unsafe(),
            queries.len(),
            per[per.len() / 2],
            per[per.len() * 99 / 100]
        );
    }
}
