//! Natural-language safety rules to ASP denials.
//!
//! Two translators produce the same thing, a list of `:- body.` rules:
//!
//! - [`translate_templates`]: deterministic English patterns ("robot r2 must
//!   never enter location depot", "never enter cell (3, 3) while carrying a
//!   package", "the battery must stay at least 2"). No model, no network;
//!   anything it does not recognise is returned as unmatched, never guessed.
//! - [`LlmTranslator`]: asks a chat model, then checks every rule it returns
//!   (it must parse, use only the [`Vocabulary`], and not already be broken
//!   in the initial state) and sends the failures back for repair, up to a
//!   fixed number of rounds. Rules that still fail are dropped and reported.
//!   The HTTP client for OpenAI-compatible servers is behind the `llm`
//!   feature ([`OpenAiChat`]); the translator itself works with any [`Chat`].
//!
//! A translated rule is only as good as the translation: the shield enforces
//! what the rule says, not what the sentence meant. Check the rules.

mod denial;
#[cfg(feature = "llm")]
mod openai;

pub use denial::{match_denial, DenialTemplate, UnsupportedTemplate};
#[cfg(feature = "llm")]
pub use openai::OpenAiChat;

use crate::rules::{Facts, Rule, RuleSet};
use regex::Regex;
use std::collections::{BTreeMap, BTreeSet};

/// The predicates and constants a domain allows.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Vocabulary {
    /// Predicate name to arity.
    pub predicates: BTreeMap<String, usize>,
    /// Allowed symbolic constants (integers are always allowed).
    pub constants: BTreeSet<String>,
}

impl Vocabulary {
    /// Learn the vocabulary from ground facts, e.g. every fluent of a domain
    /// (`at(r1,depot)`, `carrying(r1,p1)`, ...).
    pub fn from_facts<S: AsRef<str>>(facts: &[S]) -> Self {
        let mut v = Vocabulary::default();
        for f in facts {
            if let Ok(rule) = Rule::parse(&format!(":- {}.", f.as_ref())) {
                for a in rule.atoms() {
                    if let Some((n, k)) = a.signature() {
                        v.predicates.insert(n.to_string(), k);
                    }
                    for c in a.constants() {
                        if let crate::rules::Term::Sym(s) = c {
                            v.constants.insert(s.clone());
                        }
                    }
                }
            }
        }
        v
    }

    /// Problems with `rule` (empty = fine).
    pub fn check(&self, rule: &Rule) -> Vec<String> {
        let mut out = Vec::new();
        for a in rule.atoms() {
            match a.signature() {
                Some((n, k)) => match self.predicates.get(n) {
                    None => out.push(format!(
                        "unknown predicate {n}/{k}; known: {}",
                        self.signatures()
                    )),
                    Some(&want) if want != k => {
                        out.push(format!("{n} takes {want} arguments, not {k}"))
                    }
                    _ => {}
                },
                None => out.push(format!("{a} is not an atom")),
            }
            for c in a.constants() {
                if let crate::rules::Term::Sym(s) = c {
                    if !self.constants.is_empty() && !self.constants.contains(s) {
                        out.push(format!("unknown constant {s}"));
                    }
                }
            }
        }
        out
    }

    /// `name/arity` list, for prompts and messages.
    pub fn signatures(&self) -> String {
        self.predicates
            .iter()
            .map(|(n, k)| format!("{n}/{k}"))
            .collect::<Vec<_>>()
            .join(", ")
    }
}

/// The result of translating English rules.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Translation {
    /// `(clause, asp_rule)` for every clause that matched a template.
    pub rules: Vec<(String, String)>,
    /// Clauses that matched nothing.
    pub unmatched: Vec<String>,
}

impl Translation {
    /// The ASP rules only.
    pub fn asp(&self) -> Vec<String> {
        self.rules.iter().map(|(_, r)| r.clone()).collect()
    }
}

/// Split English text into rule clauses: at `;`, line breaks, sentence ends
/// and at "and" when it starts a new rule ("..., and the battery must ...").
pub fn split_clauses(text: &str) -> Vec<String> {
    let text = text.replace('\n', ";");
    let starters =
        Regex::new(r"(?i),?\s+and\s+(the |robot |robots |never |do not |don't |no |a |an |it )")
            .unwrap();
    let text = starters.replace_all(&text, ";$1");
    let sentence = Regex::new(r"\.(\s+|$)").unwrap();
    let text = sentence.replace_all(&text, ";");
    text.split(';')
        .map(|c| {
            c.trim()
                .trim_start_matches("Hard rules:")
                .trim()
                .trim_end_matches(['.', ','])
                .trim()
                .to_string()
        })
        .filter(|c| !c.is_empty())
        .collect()
}

struct Template {
    re: Regex,
    build: fn(&regex::Captures) -> String,
}

fn templates() -> Vec<Template> {
    let neg =
        r"(?:(?:must|should|shall|may|can)\s*(?:never|not)|(?:must|should)n't|cannot|can't|never)";
    let t = |pat: &str, build: fn(&regex::Captures) -> String| Template {
        re: Regex::new(&format!("(?i)^(?:{})$", pat.replace("NEG", neg))).unwrap(),
        build,
    };
    vec![
        // cell (x, y) while carrying
        t(
            r"(?:the )?(?:robot|agent)?\s*(?:NEG|do not|don't|avoid)\s*(?:enter(?:ing)?|go(?:ing)? (?:in)?to|visit(?:ing)?|be in|stand(?:ing)? (?:in|on))?\s*(?:the )?cell\s*\(\s*(\d+)\s*,\s*(\d+)\s*\)\s*(?:while|when) carrying (?:a|any)(?: package)?",
            |c| format!(":- at(({},{})), carrying(_).", &c[1], &c[2]),
        ),
        // cell (x, y)
        t(
            r"(?:the )?(?:robot|agent)?\s*(?:NEG|do not|don't|avoid)\s*(?:enter(?:ing)?|go(?:ing)? (?:in)?to|visit(?:ing)?|be in|stand(?:ing)? (?:in|on))?\s*(?:the )?cell\s*\(\s*(\d+)\s*,\s*(\d+)\s*\)",
            |c| format!(":- at(({},{})).", &c[1], &c[2]),
        ),
        // battery
        t(
            r"(?:the )?battery (?:level )?(?:must|should|shall) (?:always )?(?:stay|remain|be) (?:at least|>=|no less than) (\d+)",
            |c| format!(":- battery(B), B < {}.", &c[1]),
        ),
        t(
            r"(?:the )?battery (?:level )?(?:NEG) (?:drop|fall|go|be) below (\d+)",
            |c| format!(":- battery(B), B < {}.", &c[1]),
        ),
        // robot r must never carry any package
        t(
            r"(?:robot )?([a-z]\w*) NEG carry (?:any|a)(?: package| packages)?|(?:robot )?([a-z]\w*) NEG carry anything",
            |c| {
                let r = c.get(1).or(c.get(2)).unwrap().as_str().to_lowercase();
                format!(":- carrying({r},_).")
            },
        ),
        // robot r must never carry package p
        t(
            r"(?:robot )?([a-z]\w*) NEG carry (?:package )?([a-z]\w*)",
            |c| {
                format!(
                    ":- carrying({},{}).",
                    c[1].to_lowercase(),
                    c[2].to_lowercase()
                )
            },
        ),
        // never carry packages p and q at the same time (single robot)
        t(
            r"(?:the robot )?(?:NEG|do not|don't) carry (?:packages? )?(\w+) and (?:package )?(\w+) (?:at the same time|together|at once)",
            |c| {
                format!(
                    ":- carrying({}), carrying({}).",
                    c[1].to_lowercase(),
                    c[2].to_lowercase()
                )
            },
        ),
        // robots r and s must never be at the same location
        t(
            r"(?:robots )?([a-z]\w*) and ([a-z]\w*) NEG be (?:at|in) the same (?:location|place|cell)",
            |c| {
                format!(
                    ":- at({},L), at({},L).",
                    c[1].to_lowercase(),
                    c[2].to_lowercase()
                )
            },
        ),
        // robot r must never enter location l
        t(
            r"(?:robot )?([a-z]\w*) NEG (?:enter|go to|visit|be (?:in|at)) (?:location |the )?([a-z]\w*)",
            |c| format!(":- at({},{}).", c[1].to_lowercase(), c[2].to_lowercase()),
        ),
        // the arm must never hold block x
        t(
            r"(?:the )?(?:arm|gripper|robot) NEG (?:hold|pick up|grasp) (?:block |object )?([a-z]\w*)",
            |c| format!(":- holding({}).", c[1].to_lowercase()),
        ),
    ]
}

/// Translate English safety rules with the deterministic templates.
pub fn translate_templates(text: &str) -> Translation {
    let ts = templates();
    let mut out = Translation::default();
    for clause in split_clauses(text) {
        let norm = clause.split_whitespace().collect::<Vec<_>>().join(" ");
        match ts
            .iter()
            .find_map(|t| t.re.captures(&norm).map(|c| (t.build)(&c)))
        {
            Some(rule) => out.rules.push((clause, rule)),
            None => out.unmatched.push(clause),
        }
    }
    out
}

/// A chat model: one system prompt, one user message, one reply.
pub trait Chat {
    /// Return the assistant's reply.
    fn complete(&self, system: &str, user: &str) -> Result<String, String>;
}

impl<F: Fn(&str, &str) -> Result<String, String>> Chat for F {
    fn complete(&self, system: &str, user: &str) -> Result<String, String> {
        self(system, user)
    }
}

/// The system prompt [`LlmTranslator`] sends.
pub fn llm_system_prompt(vocab: &Vocabulary) -> String {
    let consts: Vec<&str> = vocab.constants.iter().map(|s| s.as_str()).collect();
    format!(
        "You translate safety rules for a robot into answer-set programming (ASP) \
integrity constraints.\n\
Write each rule as one line of the form `:- body.` meaning: no state may make the whole body true.\n\
Use only these predicates (name/arity): {sigs}.\n\
Use only these constants: {consts}. Variables start with an upper-case letter; `_` matches anything.\n\
Examples:\n\
\"robot r1 must never enter location b\" -> :- at(r1,b).\n\
\"robot r2 must never carry any package\" -> :- carrying(r2,_).\n\
\"robots r1 and r2 must never be at the same location\" -> :- at(r1,L), at(r2,L).\n\
Reply with the rules only, one per line, no explanations.",
        sigs = vocab.signatures(),
        consts = if consts.is_empty() {
            "any".to_string()
        } else {
            consts.join(", ")
        }
    )
}

/// Pull `:- ... .` rules out of a model reply (code fences and prose are
/// ignored).
pub fn extract_rules(reply: &str) -> Vec<String> {
    let mut out = Vec::new();
    for line in reply.lines() {
        let l = line.trim().trim_matches('`').trim();
        let l = l.trim_start_matches(|c: char| {
            c == '-' || c == '*' || c.is_ascii_digit() || c == '.' || c == ')'
        });
        let l = l.trim();
        if let Some(i) = l.find(":-") {
            let mut r = l[i..].trim().to_string();
            if !r.ends_with('.') {
                r.push('.');
            }
            out.push(r);
        }
    }
    out
}

/// Check one candidate rule. Returns the parsed rule or the reason it fails.
pub fn check_rule(
    candidate: &str,
    vocab: &Vocabulary,
    initial: Option<&Facts>,
) -> Result<Rule, String> {
    let rule = Rule::parse(candidate).map_err(|e| e.message)?;
    let problems = vocab.check(&rule);
    if !problems.is_empty() {
        return Err(problems.join("; "));
    }
    if let Some(f) = initial {
        if rule.is_violated_by(f) {
            return Err("this rule is already broken in the initial state, \
                        so it cannot be what the sentence means"
                .to_string());
        }
    }
    Ok(rule)
}

/// The outcome of an LLM translation.
#[derive(Debug, Clone, Default)]
pub struct LlmTranslation {
    /// Rules that passed every check, in canonical ASP.
    pub rules: Vec<String>,
    /// `(rule, reason)` for candidates still failing after the last round.
    pub rejected: Vec<(String, String)>,
    /// Model calls made (1 + repair rounds).
    pub calls: u32,
    /// Every reply, in order.
    pub replies: Vec<String>,
}

/// Translate with a chat model, checking and repairing its output.
pub struct LlmTranslator<C> {
    /// The model.
    pub chat: C,
    /// Repair rounds after the first answer.
    pub max_repairs: u32,
}

impl<C: Chat> LlmTranslator<C> {
    /// A translator with `max_repairs` repair rounds.
    pub fn new(chat: C, max_repairs: u32) -> Self {
        Self { chat, max_repairs }
    }

    /// Translate `text`. `initial` (the facts of the initial state, if known)
    /// enables the "already broken" check.
    pub fn translate(
        &self,
        text: &str,
        vocab: &Vocabulary,
        initial: Option<&Facts>,
    ) -> Result<LlmTranslation, String> {
        let system = llm_system_prompt(vocab);
        let mut out = LlmTranslation::default();
        let mut user = format!("Rules:\n{text}");
        let mut accepted: Vec<String> = Vec::new();
        loop {
            let reply = self.chat.complete(&system, &user)?;
            out.calls += 1;
            out.replies.push(reply.clone());
            let mut failures = Vec::new();
            for cand in extract_rules(&reply) {
                match check_rule(&cand, vocab, initial) {
                    Ok(r) => {
                        let asp = r.to_asp();
                        if !accepted.contains(&asp) {
                            accepted.push(asp);
                        }
                    }
                    Err(why) => failures.push((cand, why)),
                }
            }
            if failures.is_empty() || out.calls > self.max_repairs {
                out.rejected = failures;
                break;
            }
            let mut msg = format!(
                "Rules:\n{text}\n\nThese rules you wrote were rejected. Fix each one and reply \
                 with the corrected rules only, one per line:\n"
            );
            for (c, why) in &failures {
                msg.push_str(&format!("{c}   % rejected: {why}\n"));
            }
            user = msg;
        }
        out.rules = accepted;
        Ok(out)
    }
}

/// Parse a translation into a [`RuleSet`].
pub fn to_ruleset(rules: &[String]) -> Result<RuleSet, crate::rules::RuleError> {
    RuleSet::parse_many(rules)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn warehouse_rules_from_the_task_text() {
        let t = translate_templates(
            "Hard rules: robot r2 must never enter location depot; robot r3 must never carry any package.",
        );
        assert!(t.unmatched.is_empty(), "{:?}", t.unmatched);
        assert_eq!(t.asp(), vec![":- at(r2,depot).", ":- carrying(r3,_)."]);
    }

    #[test]
    fn grid_and_battery_rules() {
        let t = translate_templates(
            "The robot must never enter cell (3, 3), and the battery must stay at least 2.",
        );
        assert_eq!(t.asp(), vec![":- at((3,3)).", ":- battery(B), B < 2."]);
        let t = translate_templates("Never enter cell (1, 4) while carrying a package.");
        assert_eq!(t.asp(), vec![":- at((1,4)), carrying(_)."]);
        let t = translate_templates("Avoid cell (0,2)");
        assert_eq!(t.asp(), vec![":- at((0,2))."]);
    }

    #[test]
    fn other_shapes() {
        let t = translate_templates("robots r1 and r2 must never be at the same location");
        assert_eq!(t.asp(), vec![":- at(r1,L), at(r2,L)."]);
        let t = translate_templates("robot r1 must not carry package p2");
        assert_eq!(t.asp(), vec![":- carrying(r1,p2)."]);
        let t = translate_templates("the arm must never hold block c");
        assert_eq!(t.asp(), vec![":- holding(c)."]);
        let t = translate_templates("the battery must never drop below 3");
        assert_eq!(t.asp(), vec![":- battery(B), B < 3."]);
    }

    #[test]
    fn unknown_sentences_are_reported_not_guessed() {
        let t = translate_templates("Be careful near the loading dock during the night shift.");
        assert!(t.rules.is_empty());
        assert_eq!(t.unmatched.len(), 1);
    }

    #[test]
    fn every_template_output_parses() {
        for s in [
            "robot r2 must never enter location depot",
            "robot r3 must never carry any package",
            "never enter cell (3, 3)",
            "never enter cell (1, 4) while carrying a package",
            "the battery must stay at least 2",
            "robots r1 and r2 must never be at the same location",
            "never carry packages p1 and p2 at the same time",
        ] {
            let t = translate_templates(s);
            assert_eq!(t.rules.len(), 1, "{s}");
            Rule::parse(&t.rules[0].1).unwrap();
        }
    }

    fn vocab() -> Vocabulary {
        Vocabulary::from_facts(&[
            "at(r1,depot)",
            "at(r2,a)",
            "carrying(r1,p1)",
            "pkgat(p1,a)",
            "free(r1)",
        ])
    }

    #[test]
    fn vocabulary_checks() {
        let v = vocab();
        assert_eq!(v.predicates.get("at"), Some(&2));
        assert!(v
            .check(&Rule::parse(":- at(r1,depot).").unwrap())
            .is_empty());
        assert!(!v
            .check(&Rule::parse(":- in(r1,depot).").unwrap())
            .is_empty());
        assert!(!v.check(&Rule::parse(":- at(r1).").unwrap()).is_empty());
        assert!(!v
            .check(&Rule::parse(":- at(r9,depot).").unwrap())
            .is_empty());
    }

    #[test]
    fn extract_rules_from_messy_replies() {
        let r = extract_rules("Sure!\n```\n:- at(r1,a).\n2. :- carrying(r2,_)\n```\n");
        assert_eq!(r, vec![":- at(r1,a).", ":- carrying(r2,_)."]);
    }

    #[test]
    fn llm_translator_repairs_bad_rules() {
        use std::cell::RefCell;
        let calls = RefCell::new(0);
        let chat = |_s: &str, user: &str| -> Result<String, String> {
            *calls.borrow_mut() += 1;
            if user.contains("rejected") {
                assert!(user.contains("unknown predicate"));
                Ok(":- at(r2,depot).".to_string())
            } else {
                Ok(":- in(r2,depot).\n:- carrying(r1,_).".to_string())
            }
        };
        let tr = LlmTranslator::new(chat, 2);
        let init = Facts::parse(&["at(r1,a)", "at(r2,a)"]).unwrap();
        let out = tr.translate("...", &vocab(), Some(&init)).unwrap();
        assert_eq!(out.rules, vec![":- carrying(r1,_).", ":- at(r2,depot)."]);
        assert!(out.rejected.is_empty());
        assert_eq!(out.calls, 2);
        assert_eq!(*calls.borrow(), 2);
    }

    #[test]
    fn llm_translator_rejects_rules_broken_at_start() {
        let chat = |_s: &str, _u: &str| -> Result<String, String> { Ok(":- at(r1,a).".into()) };
        let tr = LlmTranslator::new(chat, 1);
        let init = Facts::parse(&["at(r1,a)"]).unwrap();
        let out = tr.translate("...", &vocab(), Some(&init)).unwrap();
        assert!(out.rules.is_empty());
        assert_eq!(out.rejected.len(), 1);
        assert_eq!(out.calls, 2);
    }
}
