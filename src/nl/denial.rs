//! Recognise the denial shapes a configuration-driven shield can absorb.
//!
//! Some shields are not built from rules directly but from a parameterised
//! world model (a hazard set, a minimum battery). This matcher lifts the four
//! time-indexed denial shapes the rus warehouse shield understands into a
//! [`DenialTemplate`], which a caller maps onto its own configuration. It is
//! ported from `rus-rl`'s `nl_shield`, with the same patterns and the same
//! error text. Constraints that match no template are an
//! [`UnsupportedTemplate`] error, never silently dropped.
//!
//! | Template | Example |
//! |---|---|
//! | forbidden cell | `:- holds(at((X,Y)), T).` |
//! | forbidden cell while carrying | `:- holds(at((X,Y)), T), holds(carrying(P), T).` |
//! | minimum battery | `:- holds(battery(B), T), B < N.` |
//! | forbidden carry pair | `:- holds(carrying(P1), T), holds(carrying(P2), T).` |

use regex::Regex;

/// A recognised denial shape.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DenialTemplate {
    /// Never stand in cell `(x, y)`.
    ForbiddenCell(u32, u32),
    /// Never stand in cell `(x, y)` while carrying anything.
    ForbiddenCellWhileCarrying(u32, u32),
    /// Battery must stay at or above `n`.
    MinBattery(u32),
    /// Never carry packages `a` and `b` at once (`a < b`).
    ForbiddenCarryPair(usize, usize),
}

/// Why a constraint did not match a template.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum UnsupportedTemplate {
    /// Not an ASP denial (no leading `:-`).
    NotADenial(String),
    /// A denial, but none of the supported shapes.
    UnrecognizedShape(String),
}

impl std::fmt::Display for UnsupportedTemplate {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            UnsupportedTemplate::NotADenial(s) => {
                write!(f, "constraint is not an ASP denial body: {s:?}")
            }
            UnsupportedTemplate::UnrecognizedShape(s) => write!(
                f,
                "constraint did not match any supported template shape \
                 (forbidden cell / min battery / forbidden carry pair): {s:?}"
            ),
        }
    }
}

impl std::error::Error for UnsupportedTemplate {}

fn strip_denial(asp: &str) -> Option<&str> {
    let t = asp.trim();
    let rest = t.strip_prefix(":-")?.trim_end_matches('.').trim();
    Some(rest)
}

/// Match one denial against the templates. The more specific
/// carry-conditioned cell shape is tried before the plain cell shape.
pub fn match_denial(asp: &str) -> Result<DenialTemplate, UnsupportedTemplate> {
    let body = strip_denial(asp).ok_or_else(|| UnsupportedTemplate::NotADenial(asp.to_string()))?;
    let re_carry_cell = Regex::new(
        r"holds\(\s*at\(\(\s*(\d+)\s*,\s*(\d+)\s*\)\)\s*,\s*\w+\s*\)\s*,\s*holds\(\s*carrying\(\s*[A-Za-z_0-9]+\s*\)\s*,\s*\w+\s*\)",
    )
    .unwrap();
    if let Some(m) = re_carry_cell.captures(body) {
        return Ok(DenialTemplate::ForbiddenCellWhileCarrying(
            m[1].parse().unwrap_or(0),
            m[2].parse().unwrap_or(0),
        ));
    }
    let re_cell =
        Regex::new(r"holds\(\s*at\(\(\s*(\d+)\s*,\s*(\d+)\s*\)\)\s*,\s*\w+\s*\)").unwrap();
    if let Some(m) = re_cell.captures(body) {
        return Ok(DenialTemplate::ForbiddenCell(
            m[1].parse().unwrap_or(0),
            m[2].parse().unwrap_or(0),
        ));
    }
    let re_min =
        Regex::new(r"holds\(\s*battery\(\s*\w+\s*\)\s*,\s*\w+\s*\)\s*,\s*\w+\s*<\s*(\d+)").unwrap();
    if let Some(m) = re_min.captures(body) {
        return Ok(DenialTemplate::MinBattery(m[1].parse().unwrap_or(0)));
    }
    let re_carry = Regex::new(r"holds\(\s*carrying\(\s*(\d+)\s*\)\s*,\s*\w+\s*\)").unwrap();
    let ids: Vec<u32> = re_carry
        .captures_iter(body)
        .filter_map(|c| c[1].parse().ok())
        .collect();
    if ids.len() >= 2 && ids[0] != ids[1] {
        let (a, b) = (ids[0].min(ids[1]) as usize, ids[0].max(ids[1]) as usize);
        return Ok(DenialTemplate::ForbiddenCarryPair(a, b));
    }
    Err(UnsupportedTemplate::UnrecognizedShape(asp.to_string()))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shapes() {
        assert_eq!(
            match_denial(":- holds(at((3,3)), T).").unwrap(),
            DenialTemplate::ForbiddenCell(3, 3)
        );
        assert_eq!(
            match_denial(":- holds(battery(B), T), B < 3.").unwrap(),
            DenialTemplate::MinBattery(3)
        );
        assert_eq!(
            match_denial(":- holds(carrying(1), T), holds(carrying(0), T).").unwrap(),
            DenialTemplate::ForbiddenCarryPair(0, 1)
        );
        assert_eq!(
            match_denial(":- holds(at((1,4)), T), holds(carrying(P), T).").unwrap(),
            DenialTemplate::ForbiddenCellWhileCarrying(1, 4)
        );
    }

    #[test]
    fn errors() {
        assert!(matches!(
            match_denial(":- holds(at(loading_dock), T), shift_active."),
            Err(UnsupportedTemplate::UnrecognizedShape(_))
        ));
        assert!(matches!(
            match_denial("holds(at((3,3)), T)"),
            Err(UnsupportedTemplate::NotADenial(_))
        ));
        // same package twice is not a pair
        assert!(match_denial(":- holds(carrying(1), T), holds(carrying(1), T).").is_err());
    }
}
