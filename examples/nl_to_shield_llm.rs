//! English safety rules -> ASP denials with a local LLM -> a grid shield.
//!
//! Needs an OpenAI-compatible server (for example llama.cpp `llama-server`):
//!
//! ```bash
//! llama-server -m qwen2.5-3b-instruct-q4_k_m.gguf --port 8094 -t 8 --jinja
//! HAUD_LLM_URL=http://127.0.0.1:8094/v1 cargo run --features llm --example nl_to_shield_llm
//! ```

use haud::grid::GridModel;
use haud::nl::{translate_templates, LlmTranslator, OpenAiChat, Vocabulary};
use haud::{Facts, RuleSet};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let english = "The robot must never enter cell (3, 3). Never enter cell (1, 4).";
    let url = std::env::var("HAUD_LLM_URL").unwrap_or_else(|_| "http://127.0.0.1:8094/v1".into());
    let grid = GridModel::new(6, []);
    let cells: Vec<String> = (0..36u64)
        .map(|s| {
            let (x, y) = grid.pos(s);
            format!("at(({x},{y}))")
        })
        .collect();
    let vocab = Vocabulary::from_facts(&cells);
    let init = Facts::parse(&["at((0,0))"])?;

    println!("English: {english}");
    println!("templates: {:?}", translate_templates(english).asp());

    let tr = LlmTranslator::new(OpenAiChat::new(url, "local"), 2);
    let out = tr.translate(english, &vocab, Some(&init))?;
    println!("LLM ({} calls): {:?}", out.calls, out.rules);
    for (r, why) in &out.rejected {
        println!("  rejected {r}: {why}");
    }
    let rules = RuleSet::parse_many(&out.rules)?;
    let shield = grid.kstep_shield(&rules, 1);
    println!("shield: {}", shield.diagnostics());
    Ok(())
}
