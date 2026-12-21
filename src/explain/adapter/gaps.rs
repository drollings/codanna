//! Gap codec: generic gaps to native gap vocabulary.
//!
//! Only documented equivalent names are mapped to legacy names; every
//! other kind passes through verbatim so core-required freshness and gap
//! signals are never silently dropped. Where the generic wording is
//! neutral but the native twin is legacy phrasing, the codec re-renders
//! the detail from the generic counts — the generic crate never carries
//! native wording.

use fluent_grounding::grounded::GapKind;

/// Map one generic gap kind to its native twin.
///
/// Reviewed equivalences (pinned here so a future rename on either side
/// updates this table, not call sites): `stale-excerpt` is the native
/// row-freshness kind, `budget-truncated` is `GAP_TRUNCATED`,
/// `judgment-capped` is the native `judge-capped`, and
/// `unverified-evidence` has no legacy name — it stays visible rather
/// than being hidden. Everything else passes through verbatim; no kind
/// is ever silently dropped.
#[must_use]
pub fn native_gap_kind(kind: &str) -> &str {
    match kind {
        k if k == GapKind::JUDGMENT_CAPPED => "judge-capped",
        other => other,
    }
}

/// Decimal numbers in order of appearance (generic cap details carry
/// their counts as plain integers for codec re-rendering).
fn detail_numbers(detail: &str) -> Vec<u64> {
    let mut out = Vec::new();
    let mut current: Option<u64> = None;
    for ch in detail.chars() {
        match ch.to_digit(10) {
            Some(digit) => {
                current = Some(current.unwrap_or(0) * 10 + u64::from(digit));
            }
            None => {
                if let Some(value) = current.take() {
                    out.push(value);
                }
            }
        }
    }
    if let Some(value) = current {
        out.push(value);
    }
    out
}

/// Map one generic gap onto a native gap.
///
/// Cap-accounting kinds re-render their details in legacy wording from
/// the generic counts (`judgment budget {cap}; {n} row(s) beyond budget
/// served unjudged` → native `judge budget {cap}; {n} row(s) served
/// deterministically beyond it`); unparseable details pass through.
#[must_use]
pub fn to_native_gap(gap: &fluent_grounding::grounded::Gap) -> crate::query::Gap {
    let kind = gap.kind.as_str();
    let detail = if kind == GapKind::JUDGMENT_CAPPED {
        match detail_numbers(&gap.detail).as_slice() {
            [cap, beyond] => {
                format!("judge budget {cap}; {beyond} row(s) served deterministically beyond it")
            }
            _ => gap.detail.clone(),
        }
    } else if kind == GapKind::EXCERPT_CAPPED {
        match detail_numbers(&gap.detail).as_slice() {
            [count, chars] => {
                format!("{count} excerpt(s) capped at {chars} chars; labelled, never silent")
            }
            _ => gap.detail.clone(),
        }
    } else {
        gap.detail.clone()
    };
    crate::query::Gap {
        kind: native_gap_kind(kind).to_string(),
        detail,
    }
}

/// Map generic gaps onto native gaps in order.
#[must_use]
pub fn to_native_gaps(gaps: &[fluent_grounding::grounded::Gap]) -> Vec<crate::query::Gap> {
    gaps.iter().map(to_native_gap).collect()
}

/// Map one native gap onto a generic gap (snapshot sharing).
#[must_use]
pub fn to_generic_gap(gap: &crate::query::Gap) -> fluent_grounding::grounded::Gap {
    crate::explain::adapter::source::to_generic_gap(gap)
}
