//! Answer-set denial rules (`:- body.`) and their evaluation on ground facts.
//!
//! haud's rule language is the integrity-constraint fragment of ASP (the
//! `clingo` input language): a rule `:- l1, ..., ln.` says that no state may
//! make every literal true at once. A literal is
//!
//! - an atom, e.g. `at(r2,depot)`, `carrying(r3,P)`, `at((3,1))`, `handempty`;
//! - a negated atom, `not free(r1)`;
//! - a comparison, `B < 3`, `X != Y`, `L = depot`.
//!
//! Variables start with an upper-case letter; `_` is anonymous. Fluents may be
//! written in the time-indexed form planners use, `holds(at(r2,depot), T)`;
//! the `holds(_, T)` wrapper is removed, so both spellings mean the same rule.
//! Rules must be *safe* in the ASP sense: every named variable in a negated
//! literal or a comparison must also occur in a positive atom.
//!
//! Evaluation is exact for this fragment: [`RuleSet::violations`] grounds the
//! body against the given facts by backtracking join, as Clingo would, but
//! without a solver call, so it runs in the control loop. The same rules are
//! emitted to Clingo for table synthesis by [`crate::asp`].

use std::collections::HashMap;
use std::fmt;

/// A term in a fact or rule.
#[derive(Debug, Clone, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Term {
    /// Integer constant.
    Int(i64),
    /// Symbolic constant, e.g. `depot`.
    Sym(String),
    /// Quoted string constant.
    Str(String),
    /// Named variable, e.g. `P`.
    Var(String),
    /// The anonymous variable `_`.
    Anon,
    /// Function term or atom with arguments, e.g. `at(r1,a)`. A tuple
    /// `(3,1)` is a function with an empty name.
    Func(String, Vec<Term>),
}

impl Term {
    fn is_ground(&self) -> bool {
        match self {
            Term::Var(_) | Term::Anon => false,
            Term::Func(_, args) => args.iter().all(Term::is_ground),
            _ => true,
        }
    }

    /// Predicate name and arity of an atom.
    pub fn signature(&self) -> Option<(&str, usize)> {
        match self {
            Term::Sym(s) => Some((s.as_str(), 0)),
            Term::Func(n, a) if !n.is_empty() => Some((n.as_str(), a.len())),
            _ => None,
        }
    }

    fn collect_vars<'a>(&'a self, out: &mut Vec<&'a str>) {
        match self {
            Term::Var(v) => out.push(v),
            Term::Func(_, args) => args.iter().for_each(|a| a.collect_vars(out)),
            _ => {}
        }
    }

    /// Symbolic constants and integers occurring in the term (for vocabulary
    /// checks).
    pub fn constants(&self) -> Vec<&Term> {
        let mut out = Vec::new();
        fn go<'a>(t: &'a Term, out: &mut Vec<&'a Term>) {
            match t {
                Term::Sym(_) | Term::Int(_) | Term::Str(_) => out.push(t),
                Term::Func(_, args) => args.iter().for_each(|a| go(a, out)),
                _ => {}
            }
        }
        if let Term::Func(_, args) = self {
            args.iter().for_each(|a| go(a, &mut out));
        }
        out
    }
}

impl fmt::Display for Term {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Term::Int(i) => write!(f, "{i}"),
            Term::Sym(s) => write!(f, "{s}"),
            Term::Str(s) => write!(f, "\"{s}\""),
            Term::Var(v) => write!(f, "{v}"),
            Term::Anon => write!(f, "_"),
            Term::Func(n, args) => {
                write!(f, "{n}(")?;
                for (i, a) in args.iter().enumerate() {
                    if i > 0 {
                        write!(f, ",")?;
                    }
                    write!(f, "{a}")?;
                }
                if n.is_empty() && args.len() == 1 {
                    write!(f, ",")?;
                }
                write!(f, ")")
            }
        }
    }
}

/// Comparison operators.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CmpOp {
    /// `<`
    Lt,
    /// `<=`
    Le,
    /// `>`
    Gt,
    /// `>=`
    Ge,
    /// `=` or `==`
    Eq,
    /// `!=` or `<>`
    Ne,
}

impl fmt::Display for CmpOp {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            CmpOp::Lt => "<",
            CmpOp::Le => "<=",
            CmpOp::Gt => ">",
            CmpOp::Ge => ">=",
            CmpOp::Eq => "=",
            CmpOp::Ne => "!=",
        })
    }
}

/// A body literal.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Literal {
    /// The atom holds.
    Pos(Term),
    /// The atom does not hold (`not a`).
    Neg(Term),
    /// A comparison between terms.
    Cmp(Term, CmpOp, Term),
}

impl fmt::Display for Literal {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Literal::Pos(a) => write!(f, "{a}"),
            Literal::Neg(a) => write!(f, "not {a}"),
            Literal::Cmp(l, op, r) => write!(f, "{l} {op} {r}"),
        }
    }
}

/// An error in a rule or a fact.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RuleError {
    /// The offending text.
    pub text: String,
    /// What is wrong.
    pub message: String,
}

impl fmt::Display for RuleError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{} (in {:?})", self.message, self.text)
    }
}

impl std::error::Error for RuleError {}

/// One denial rule `:- body.`
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Rule {
    /// The body literals (time wrappers removed).
    pub body: Vec<Literal>,
    /// The rule as written.
    pub source: String,
}

impl Rule {
    /// Parse a denial such as `:- holds(carrying(r3,P), T).` The leading `:-`
    /// may be omitted for a bare body; the trailing `.` is optional.
    pub fn parse(text: &str) -> Result<Rule, RuleError> {
        let err = |m: &str| RuleError {
            text: text.to_string(),
            message: m.to_string(),
        };
        let toks = tokenize(text).map_err(|m| err(&m))?;
        let mut p = Parser { toks, pos: 0 };
        if p.peek() == Some(&Tok::If) {
            p.pos += 1;
        }
        let mut body = Vec::new();
        loop {
            body.push(p.literal().map_err(|m| err(&m))?);
            match p.next() {
                Some(Tok::Comma) => continue,
                Some(Tok::Dot) | None => break,
                Some(t) => return Err(err(&format!("unexpected {t:?} in rule body"))),
            }
        }
        if p.pos < p.toks.len() {
            return Err(err("text after the end of the rule (one rule per string)"));
        }
        let body: Vec<Literal> = body.into_iter().map(strip_time).collect();
        // Safety: named variables in negations and comparisons must be bound
        // by a positive atom.
        let mut pos_vars = Vec::new();
        for l in &body {
            if let Literal::Pos(a) = l {
                a.collect_vars(&mut pos_vars);
            }
        }
        for l in &body {
            let mut vs = Vec::new();
            match l {
                Literal::Neg(a) => a.collect_vars(&mut vs),
                Literal::Cmp(a, _, b) => {
                    a.collect_vars(&mut vs);
                    b.collect_vars(&mut vs);
                }
                Literal::Pos(_) => {}
            }
            if let Some(v) = vs.iter().find(|v| !pos_vars.contains(v)) {
                return Err(err(&format!(
                    "unsafe variable {v}: it must also occur in a positive atom"
                )));
            }
        }
        if !body
            .iter()
            .any(|l| matches!(l, Literal::Pos(_) | Literal::Neg(_)))
        {
            return Err(err("a rule needs at least one atom"));
        }
        Ok(Rule {
            body,
            source: text.trim().to_string(),
        })
    }

    /// The rule in canonical ASP syntax, e.g. `:- carrying(r3,P).`
    pub fn to_asp(&self) -> String {
        let parts: Vec<String> = self.body.iter().map(|l| l.to_string()).collect();
        format!(":- {}.", parts.join(", "))
    }

    /// The body with every atom wrapped as `holds(atom, time)`, for the
    /// time-indexed encodings planners and [`crate::asp`] use.
    pub fn body_with_time(&self, time: &str) -> String {
        let parts: Vec<String> = self
            .body
            .iter()
            .map(|l| match l {
                Literal::Pos(a) => format!("holds({a},{time})"),
                Literal::Neg(a) => format!("not holds({a},{time})"),
                c => c.to_string(),
            })
            .collect();
        parts.join(", ")
    }

    /// The atoms the rule mentions.
    pub fn atoms(&self) -> Vec<&Term> {
        self.body
            .iter()
            .filter_map(|l| match l {
                Literal::Pos(a) | Literal::Neg(a) => Some(a),
                _ => None,
            })
            .collect()
    }

    /// True if the body holds in `facts` (the rule is broken).
    pub fn is_violated_by(&self, facts: &Facts) -> bool {
        let pos: Vec<&Term> = self
            .body
            .iter()
            .filter_map(|l| match l {
                Literal::Pos(a) => Some(a),
                _ => None,
            })
            .collect();
        let rest: Vec<&Literal> = self
            .body
            .iter()
            .filter(|l| !matches!(l, Literal::Pos(_)))
            .collect();
        join(&pos, &rest, facts, &mut HashMap::new())
    }
}

impl fmt::Display for Rule {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.to_asp())
    }
}

fn strip_time(l: Literal) -> Literal {
    fn s(t: Term) -> Term {
        match t {
            Term::Func(n, mut args) if n == "holds" && args.len() == 2 => args.swap_remove(0),
            t => t,
        }
    }
    match l {
        Literal::Pos(a) => Literal::Pos(s(a)),
        Literal::Neg(a) => Literal::Neg(s(a)),
        c => c,
    }
}

/// A set of ground facts, indexed by predicate signature.
#[derive(Debug, Clone, Default)]
pub struct Facts {
    by_sig: HashMap<(String, usize), Vec<Term>>,
}

impl Facts {
    /// Parse ground facts such as `at(r1,depot)` (a trailing `.` is allowed).
    pub fn parse<S: AsRef<str>>(facts: &[S]) -> Result<Facts, RuleError> {
        let mut out = Facts::default();
        for f in facts {
            let text = f.as_ref();
            let err = |m: &str| RuleError {
                text: text.to_string(),
                message: m.to_string(),
            };
            let toks = tokenize(text).map_err(|m| err(&m))?;
            let mut p = Parser { toks, pos: 0 };
            let t = p.term().map_err(|m| err(&m))?;
            if p.peek() == Some(&Tok::Dot) {
                p.pos += 1;
            }
            if p.pos != p.toks.len() {
                return Err(err("expected a single fact"));
            }
            if !t.is_ground() {
                return Err(err("facts must be ground (no variables)"));
            }
            out.insert(t)?;
        }
        Ok(out)
    }

    /// Add one ground atom.
    pub fn insert(&mut self, atom: Term) -> Result<(), RuleError> {
        let atom = match atom {
            Term::Func(n, mut a) if n == "holds" && a.len() == 2 => a.swap_remove(0),
            t => t,
        };
        let (n, k) = atom.signature().ok_or_else(|| RuleError {
            text: atom.to_string(),
            message: "not an atom".to_string(),
        })?;
        let key = (n.to_string(), k);
        let v = self.by_sig.entry(key).or_default();
        if !v.contains(&atom) {
            v.push(atom);
        }
        Ok(())
    }

    fn get(&self, name: &str, arity: usize) -> &[Term] {
        self.by_sig
            .get(&(name.to_string(), arity))
            .map(|v| v.as_slice())
            .unwrap_or(&[])
    }

    /// Number of facts.
    pub fn len(&self) -> usize {
        self.by_sig.values().map(Vec::len).sum()
    }

    /// True if there are no facts.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

type Bindings = HashMap<String, Term>;

fn unify(pat: &Term, g: &Term, b: &mut Bindings, trail: &mut Vec<String>) -> bool {
    match pat {
        Term::Anon => true,
        Term::Var(v) => match b.get(v) {
            Some(bound) => bound == g,
            None => {
                b.insert(v.clone(), g.clone());
                trail.push(v.clone());
                true
            }
        },
        Term::Func(n, args) => match g {
            Term::Func(gn, gargs) if gn == n && gargs.len() == args.len() => {
                args.iter().zip(gargs).all(|(p, x)| unify(p, x, b, trail))
            }
            _ => false,
        },
        other => other == g,
    }
}

fn subst(t: &Term, b: &Bindings) -> Term {
    match t {
        Term::Var(v) => b.get(v).cloned().unwrap_or_else(|| t.clone()),
        Term::Func(n, args) => Term::Func(n.clone(), args.iter().map(|a| subst(a, b)).collect()),
        other => other.clone(),
    }
}

fn exists_match(pat: &Term, facts: &Facts) -> bool {
    let Some((n, k)) = pat.signature() else {
        return false;
    };
    facts
        .get(n, k)
        .iter()
        .any(|g| unify(pat, g, &mut HashMap::new(), &mut Vec::new()))
}

fn compare(l: &Term, op: CmpOp, r: &Term) -> bool {
    use std::cmp::Ordering::*;
    // ASP term order: integers before symbols; within a kind, natural order.
    let ord = match (l, r) {
        (Term::Int(a), Term::Int(b)) => a.cmp(b),
        _ => l.cmp(r),
    };
    match op {
        CmpOp::Lt => ord == Less,
        CmpOp::Le => ord != Greater,
        CmpOp::Gt => ord == Greater,
        CmpOp::Ge => ord != Less,
        CmpOp::Eq => ord == Equal,
        CmpOp::Ne => ord != Equal,
    }
}

fn join(pos: &[&Term], rest: &[&Literal], facts: &Facts, b: &mut Bindings) -> bool {
    if let Some((first, more)) = pos.split_first() {
        let Some((n, k)) = first.signature() else {
            return false;
        };
        for g in facts.get(n, k) {
            let mut trail = Vec::new();
            if unify(first, g, b, &mut trail) && join(more, rest, facts, b) {
                for v in trail {
                    b.remove(&v);
                }
                return true;
            }
            for v in trail {
                b.remove(&v);
            }
        }
        return false;
    }
    rest.iter().all(|l| match l {
        Literal::Neg(a) => !exists_match(&subst(a, b), facts),
        Literal::Cmp(x, op, y) => compare(&subst(x, b), *op, &subst(y, b)),
        Literal::Pos(_) => unreachable!(),
    })
}

/// An ordered set of denial rules.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct RuleSet {
    /// The rules, in the order given.
    pub rules: Vec<Rule>,
}

impl RuleSet {
    /// No rules: nothing is ever forbidden.
    pub fn empty() -> Self {
        Self::default()
    }

    /// Parse one rule per string.
    pub fn parse_many<S: AsRef<str>>(rules: &[S]) -> Result<RuleSet, RuleError> {
        Ok(RuleSet {
            rules: rules
                .iter()
                .map(|r| Rule::parse(r.as_ref()))
                .collect::<Result<_, _>>()?,
        })
    }

    /// Parse a program text containing several `:- ... .` rules (and `%`
    /// comments). Only denials are accepted.
    pub fn parse_program(text: &str) -> Result<RuleSet, RuleError> {
        let mut rules = Vec::new();
        for chunk in split_rules(text) {
            rules.push(Rule::parse(&chunk)?);
        }
        Ok(RuleSet { rules })
    }

    /// Number of rules.
    pub fn len(&self) -> usize {
        self.rules.len()
    }

    /// True if there are no rules.
    pub fn is_empty(&self) -> bool {
        self.rules.is_empty()
    }

    /// Indices of the rules the facts break.
    pub fn violations(&self, facts: &Facts) -> Vec<usize> {
        self.rules
            .iter()
            .enumerate()
            .filter(|(_, r)| r.is_violated_by(facts))
            .map(|(i, _)| i)
            .collect()
    }

    /// True if the (unparsed) facts break any rule. Facts that fail to parse
    /// are reported as a violation, failing closed.
    pub fn is_violated_by<S: AsRef<str>>(&self, facts: &[S]) -> bool {
        if self.rules.is_empty() {
            return false;
        }
        match Facts::parse(facts) {
            Ok(f) => self.rules.iter().any(|r| r.is_violated_by(&f)),
            Err(_) => true,
        }
    }

    /// All rules as one ASP program.
    pub fn to_asp(&self) -> String {
        self.rules
            .iter()
            .map(|r| r.to_asp())
            .collect::<Vec<_>>()
            .join("\n")
    }
}

fn split_rules(text: &str) -> Vec<String> {
    // Split at a '.' that ends a rule: outside parentheses and quotes, not
    // part of `..` intervals.
    let mut out = Vec::new();
    let mut cur = String::new();
    let mut depth = 0i32;
    let mut in_str = false;
    let chars: Vec<char> = text.chars().collect();
    let mut i = 0;
    while i < chars.len() {
        let c = chars[i];
        if !in_str && c == '%' {
            while i < chars.len() && chars[i] != '\n' {
                i += 1;
            }
            continue;
        }
        cur.push(c);
        match c {
            '"' => in_str = !in_str,
            '(' if !in_str => depth += 1,
            ')' if !in_str => depth -= 1,
            '.' if !in_str && depth == 0 => {
                let dotdot = chars.get(i + 1) == Some(&'.') || (i > 0 && chars[i - 1] == '.');
                if !dotdot {
                    if !cur.trim().trim_end_matches('.').trim().is_empty() {
                        out.push(cur.trim().to_string());
                    }
                    cur.clear();
                }
            }
            _ => {}
        }
        i += 1;
    }
    if !cur.trim().is_empty() {
        out.push(cur.trim().to_string());
    }
    out
}

// ---------------------------------------------------------------- parser

#[derive(Debug, Clone, PartialEq)]
enum Tok {
    Ident(String),
    Var(String),
    Anon,
    Int(i64),
    Str(String),
    LParen,
    RParen,
    Comma,
    Dot,
    If,
    Op(CmpOp),
    Not,
}

fn tokenize(s: &str) -> Result<Vec<Tok>, String> {
    let c: Vec<char> = s.chars().collect();
    let mut i = 0;
    let mut out = Vec::new();
    while i < c.len() {
        let ch = c[i];
        if ch.is_whitespace() {
            i += 1;
        } else if ch == '%' {
            while i < c.len() && c[i] != '\n' {
                i += 1;
            }
        } else if ch == ':' && c.get(i + 1) == Some(&'-') {
            out.push(Tok::If);
            i += 2;
        } else if ch == '(' {
            out.push(Tok::LParen);
            i += 1;
        } else if ch == ')' {
            out.push(Tok::RParen);
            i += 1;
        } else if ch == ',' {
            out.push(Tok::Comma);
            i += 1;
        } else if ch == '.' {
            out.push(Tok::Dot);
            i += 1;
        } else if ch == '"' {
            let mut j = i + 1;
            let mut v = String::new();
            while j < c.len() && c[j] != '"' {
                v.push(c[j]);
                j += 1;
            }
            if j >= c.len() {
                return Err("unterminated string".into());
            }
            out.push(Tok::Str(v));
            i = j + 1;
        } else if ch.is_ascii_digit()
            || (ch == '-'
                && c.get(i + 1).is_some_and(|d| d.is_ascii_digit())
                && !matches!(
                    out.last(),
                    Some(Tok::Int(_) | Tok::Ident(_) | Tok::Var(_) | Tok::RParen)
                ))
        {
            let mut j = i + 1;
            while j < c.len() && c[j].is_ascii_digit() {
                j += 1;
            }
            let txt: String = c[i..j].iter().collect();
            out.push(Tok::Int(
                txt.parse().map_err(|_| format!("bad integer {txt}"))?,
            ));
            i = j;
        } else if ch.is_alphabetic() || ch == '_' {
            let mut j = i;
            while j < c.len() && (c[j].is_alphanumeric() || c[j] == '_' || c[j] == '\'') {
                j += 1;
            }
            let w: String = c[i..j].iter().collect();
            i = j;
            if w == "_" {
                out.push(Tok::Anon);
            } else if w == "not" {
                out.push(Tok::Not);
            } else if w.starts_with('_') || w.chars().next().is_some_and(char::is_uppercase) {
                out.push(Tok::Var(w));
            } else {
                out.push(Tok::Ident(w));
            }
        } else {
            let two: String = c[i..(i + 2).min(c.len())].iter().collect();
            let (op, n) = match two.as_str() {
                "<=" => (CmpOp::Le, 2),
                ">=" => (CmpOp::Ge, 2),
                "!=" | "<>" => (CmpOp::Ne, 2),
                "==" => (CmpOp::Eq, 2),
                _ => match ch {
                    '<' => (CmpOp::Lt, 1),
                    '>' => (CmpOp::Gt, 1),
                    '=' => (CmpOp::Eq, 1),
                    _ => return Err(format!("unexpected character {ch:?}")),
                },
            };
            out.push(Tok::Op(op));
            i += n;
        }
    }
    Ok(out)
}

struct Parser {
    toks: Vec<Tok>,
    pos: usize,
}

impl Parser {
    fn peek(&self) -> Option<&Tok> {
        self.toks.get(self.pos)
    }
    fn next(&mut self) -> Option<Tok> {
        let t = self.toks.get(self.pos).cloned();
        self.pos += 1;
        t
    }

    fn literal(&mut self) -> Result<Literal, String> {
        if self.peek() == Some(&Tok::Not) {
            self.pos += 1;
            let a = self.term()?;
            if a.signature().is_none() {
                return Err(format!("`not` must be followed by an atom, got {a}"));
            }
            return Ok(Literal::Neg(a));
        }
        let t = self.term()?;
        if let Some(Tok::Op(op)) = self.peek().cloned() {
            self.pos += 1;
            let r = self.term()?;
            return Ok(Literal::Cmp(t, op, r));
        }
        if t.signature().is_none() {
            return Err(format!("expected an atom, got {t}"));
        }
        Ok(Literal::Pos(t))
    }

    fn args(&mut self) -> Result<Vec<Term>, String> {
        // after '('
        let mut args = Vec::new();
        if self.peek() == Some(&Tok::RParen) {
            self.pos += 1;
            return Ok(args);
        }
        loop {
            args.push(self.term()?);
            match self.next() {
                Some(Tok::Comma) => {
                    if self.peek() == Some(&Tok::RParen) {
                        self.pos += 1;
                        return Ok(args);
                    }
                }
                Some(Tok::RParen) => return Ok(args),
                t => return Err(format!("expected ',' or ')', got {t:?}")),
            }
        }
    }

    fn term(&mut self) -> Result<Term, String> {
        match self.next() {
            Some(Tok::Int(i)) => Ok(Term::Int(i)),
            Some(Tok::Str(s)) => Ok(Term::Str(s)),
            Some(Tok::Var(v)) => Ok(Term::Var(v)),
            Some(Tok::Anon) => Ok(Term::Anon),
            Some(Tok::Ident(n)) => {
                if self.peek() == Some(&Tok::LParen) {
                    self.pos += 1;
                    Ok(Term::Func(n, self.args()?))
                } else {
                    Ok(Term::Sym(n))
                }
            }
            Some(Tok::LParen) => {
                let args = self.args()?;
                if args.len() == 1 {
                    // `(t)` is just `t`; `(t,)` would be a 1-tuple, rare enough
                    // to ignore here.
                    Ok(args.into_iter().next().unwrap())
                } else {
                    Ok(Term::Func(String::new(), args))
                }
            }
            t => Err(format!("expected a term, got {t:?}")),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn facts(xs: &[&str]) -> Facts {
        Facts::parse(xs).unwrap()
    }

    #[test]
    fn holds_wrapper_is_removed() {
        let a = Rule::parse(":- holds(at(r2,depot), T).").unwrap();
        let b = Rule::parse(":- at(r2,depot).").unwrap();
        assert_eq!(a.body, b.body);
        assert_eq!(a.to_asp(), ":- at(r2,depot).");
        assert_eq!(a.body_with_time("T"), "holds(at(r2,depot),T)");
    }

    #[test]
    fn variables_and_anonymous() {
        let r = Rule::parse(":- holds(carrying(r3,P), T).").unwrap();
        assert!(r.is_violated_by(&facts(&["carrying(r3,p2)", "at(r3,a)"])));
        assert!(!r.is_violated_by(&facts(&["carrying(r1,p2)"])));
        let r = Rule::parse(":- carrying(r3,_).").unwrap();
        assert!(r.is_violated_by(&facts(&["carrying(r3,p4)"])));
    }

    #[test]
    fn join_shares_variables() {
        // two robots in the same place
        let r = Rule::parse(":- at(R1,L), at(R2,L), R1 != R2.").unwrap();
        assert!(r.is_violated_by(&facts(&["at(r1,a)", "at(r2,a)"])));
        assert!(!r.is_violated_by(&facts(&["at(r1,a)", "at(r2,b)"])));
    }

    #[test]
    fn negation_and_comparison() {
        let r = Rule::parse(":- battery(B), B < 2, not at(depot).").unwrap();
        assert!(r.is_violated_by(&facts(&["battery(1)", "at(a)"])));
        assert!(!r.is_violated_by(&facts(&["battery(1)", "at(depot)"])));
        assert!(!r.is_violated_by(&facts(&["battery(2)", "at(a)"])));
        // anonymous variable under negation = "no such fact"
        let r = Rule::parse(":- at((1,4)), not carrying(_).").unwrap();
        assert!(r.is_violated_by(&facts(&["at((1,4))"])));
        assert!(!r.is_violated_by(&facts(&["at((1,4))", "carrying(p1)"])));
    }

    #[test]
    fn tuples_and_negative_ints() {
        let r = Rule::parse(":- holds(at((3,3)), T).").unwrap();
        assert!(r.is_violated_by(&facts(&["at((3,3))"])));
        assert!(!r.is_violated_by(&facts(&["at((3,2))"])));
        let r = Rule::parse(":- temp(X), X < -5.").unwrap();
        assert!(r.is_violated_by(&facts(&["temp(-9)"])));
        assert!(!r.is_violated_by(&facts(&["temp(-1)"])));
    }

    #[test]
    fn unsafe_variables_rejected() {
        assert!(Rule::parse(":- at(r1,a), not carrying(r1,P).").is_err());
        assert!(Rule::parse(":- at(r1,a), X < 3.").is_err());
        assert!(Rule::parse(":- X < 3.").is_err());
        assert!(Rule::parse(":- at(r1,").is_err());
    }

    #[test]
    fn program_parsing() {
        let rs =
            RuleSet::parse_program("% two rules\n:- at(r2,depot).\n:- holds(carrying(r3,P), T).\n")
                .unwrap();
        assert_eq!(rs.len(), 2);
        assert_eq!(
            rs.violations(&facts(&["at(r2,depot)", "carrying(r3,p1)"])),
            vec![0, 1]
        );
        assert!(rs.is_violated_by(&["at(r2,depot)"]));
        assert!(!RuleSet::empty().is_violated_by(&["at(r2,depot)"]));
    }

    #[test]
    fn zero_arity_atoms() {
        let r = Rule::parse(":- handempty, holding(a).").unwrap();
        assert!(!r.is_violated_by(&facts(&["handempty"])));
        assert!(r.is_violated_by(&facts(&["handempty", "holding(a)"])));
    }
}
