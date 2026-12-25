//! Calibration metric definitions on synthetic cells: trigger firing,
//! improvement, precision/recall, and admission precision arithmetic.
//! These definitions are the frozen measurement contract; the bench
//! analysis applies the same formulas to recorded receipts.

#[derive(Clone, Copy)]
struct Cell {
    fired: bool,
    control_rank: Option<usize>,
    trial_rank: Option<usize>,
    scored: bool,
}

fn rank_value(rank: Option<usize>) -> usize {
    rank.unwrap_or(usize::MAX)
}

fn improved(cell: &Cell) -> bool {
    rank_value(cell.trial_rank) < rank_value(cell.control_rank)
}

fn trigger_precision(cells: &[Cell]) -> f64 {
    let fired: Vec<&Cell> = cells.iter().filter(|c| c.fired && c.scored).collect();
    if fired.is_empty() {
        return 0.0;
    }
    fired.iter().filter(|c| improved(c)).count() as f64 / fired.len() as f64
}

fn trigger_recall(cells: &[Cell]) -> f64 {
    let imperfect: Vec<&Cell> = cells
        .iter()
        .filter(|c| c.scored && rank_value(c.control_rank) > 1)
        .collect();
    if imperfect.is_empty() {
        return 0.0;
    }
    imperfect.iter().filter(|c| c.fired && improved(c)).count() as f64 / imperfect.len() as f64
}

/// Admission precision over synthetic (admitted, acceptable) row pairs:
/// acceptable admitted rows over all admitted rows.
fn admission_precision(rows: &[(bool, bool)]) -> f64 {
    let admitted: Vec<&(bool, bool)> = rows.iter().filter(|(a, _)| *a).collect();
    if admitted.is_empty() {
        return 0.0;
    }
    admitted.iter().filter(|(_, ok)| *ok).count() as f64 / admitted.len() as f64
}

fn fired_from_report(report: &serde_json::Value) -> bool {
    let rounds_used = report["rounds_used"].as_u64().unwrap_or(1);
    let added =
        report["rows_added"].as_u64().unwrap_or(0) + report["docs_added"].as_u64().unwrap_or(0);
    rounds_used > 1 || added > 0
}

#[test]
fn trigger_definition_reads_the_report_shape() {
    assert!(!fired_from_report(
        &serde_json::json!({"rounds_used": 1, "rows_added": 0, "docs_added": 0})
    ));
    assert!(fired_from_report(
        &serde_json::json!({"rounds_used": 2, "rows_added": 0, "docs_added": 0})
    ));
    assert!(fired_from_report(
        &serde_json::json!({"rounds_used": 1, "rows_added": 1, "docs_added": 0})
    ));
    assert!(fired_from_report(
        &serde_json::json!({"rounds_used": 1, "rows_added": 0, "docs_added": 2})
    ));
    assert!(
        !fired_from_report(&serde_json::json!({})),
        "absent report never fires"
    );
}

#[test]
fn trigger_precision_and_recall_use_rank_improvement() {
    let cells = vec![
        // Fired and improved (control rank 3 -> trial rank 1).
        Cell {
            fired: true,
            control_rank: Some(3),
            trial_rank: Some(1),
            scored: true,
        },
        // Fired, unchanged.
        Cell {
            fired: true,
            control_rank: Some(2),
            trial_rank: Some(2),
            scored: true,
        },
        // Fired, regressed (1 -> 4): not an improvement.
        Cell {
            fired: true,
            control_rank: Some(1),
            trial_rank: Some(4),
            scored: true,
        },
        // Not fired, would have improved: counts against recall only.
        Cell {
            fired: false,
            control_rank: Some(5),
            trial_rank: Some(1),
            scored: true,
        },
        // Unscored control: excluded from both metrics.
        Cell {
            fired: true,
            control_rank: None,
            trial_rank: Some(1),
            scored: false,
        },
        // Already perfect baseline: excluded from recall denominator.
        Cell {
            fired: true,
            control_rank: Some(1),
            trial_rank: Some(1),
            scored: true,
        },
    ];
    // Fired scored cells: improved, unchanged, regressed, already-perfect.
    assert!((trigger_precision(&cells) - 1.0 / 4.0).abs() < 1e-9);
    // Imperfect scored cells: ranks 3, 2, 5 (three); fired+improved: 1.
    assert!((trigger_recall(&cells) - 1.0 / 3.0).abs() < 1e-9);
    assert!(improved(&Cell {
        fired: false,
        control_rank: None,
        trial_rank: Some(2),
        scored: true
    }));
    assert!(!improved(&Cell {
        fired: false,
        control_rank: Some(1),
        trial_rank: None,
        scored: true
    }));
}

#[test]
fn admission_precision_counts_only_acceptable_admitted_rows() {
    // (admitted, acceptable) pairs: 2 of 3 admitted rows acceptable.
    let rows = [(true, true), (true, true), (true, false), (false, true)];
    assert!((admission_precision(&rows) - 2.0 / 3.0).abs() < 1e-9);
    assert_eq!(admission_precision(&[]), 0.0);
    assert_eq!(admission_precision(&[(false, true)]), 0.0);
}
