//! Judge-free loop policy: eligibility, ordered planning, admission,
//! pin selection, and the exhaustive protected-pin ordering property.

mod common;

use std::sync::Arc;

use codanna::explain::adapter::rank::{BaselinePins, CodannaRank, InvestigationRank};
use codanna::explain::evidence::EvidenceItem;
use codanna::explain::policy::{
    EXPLAIN_LOOP_PROTECTED_PIN_LIMIT, LoopActionKind, LoopAdmission, LoopCandidateFacts, LoopFacts,
    PinCandidateFacts, admit_loop_candidate, loop_route_eligible, plan_loop_round,
    select_protected_pins,
};
use codanna::explain::rank::CONCEPTUAL_DEMOTION_MAX_FIT;
use codanna::query::{Freshness, Intent};
use fluent_grounding::grounded::RankPolicy;

fn facts(overrides: impl FnOnce(&mut LoopFacts)) -> LoopFacts {
    let mut facts = LoopFacts {
        route_eligible: true,
        limit: 8,
        rounds_used: 1,
        max_rounds: 3,
        candidate_count: 4,
        subject_terms: 2,
        required_subject_floor: 1,
        top_subject_matches: 2,
        pool_max_subject: 2,
        top_contentful: true,
        top_fresh: true,
        top_multi_leg: true,
        domain_agreed: true,
        docs_grounded: false,
        doctrine_abstained: false,
        substantiated: true,
        uncovered_term_groups: 0,
        actionable_omitted_targets: 0,
        has_exact_targets: true,
        has_type_or_trait_seed: false,
        wants_callers: false,
        docs_wanted: false,
        attempted_mask: 0,
        wide_survey_done: true,
        wide_survey_only: false,
    };
    overrides(&mut facts);
    facts
}

#[test]
fn eligibility_allows_only_unfixed_conceptual_unknown_routes_with_room() {
    for intent in [Intent::Conceptual, Intent::Unknown] {
        assert!(loop_route_eligible(
            intent,
            false,
            false,
            false,
            "multi-symbol",
            false,
            8
        ));
    }
    for intent in [
        Intent::Exact,
        Intent::Definition,
        Intent::CallerSeeking,
        Intent::Orientation,
    ] {
        assert!(
            !loop_route_eligible(intent, false, false, false, "multi-symbol", false, 8),
            "{intent:?} ineligible in v1"
        );
    }
    assert!(
        !loop_route_eligible(
            Intent::Conceptual,
            true,
            false,
            false,
            "multi-symbol",
            false,
            8
        ),
        "head-complete"
    );
    assert!(
        !loop_route_eligible(
            Intent::Conceptual,
            false,
            true,
            false,
            "multi-symbol",
            false,
            8
        ),
        "list-only"
    );
    assert!(
        !loop_route_eligible(
            Intent::Conceptual,
            false,
            false,
            true,
            "multi-symbol",
            false,
            8
        ),
        "card"
    );
    for scope in ["file", "document", "project", "single-symbol"] {
        assert!(
            !loop_route_eligible(Intent::Conceptual, false, false, false, scope, false, 8),
            "scope {scope} fixed"
        );
    }
    assert!(
        !loop_route_eligible(
            Intent::Conceptual,
            false,
            false,
            false,
            "multi-symbol",
            true,
            8
        ),
        "exact target query"
    );
    assert!(
        !loop_route_eligible(
            Intent::Conceptual,
            false,
            false,
            false,
            "multi-symbol",
            false,
            1
        ),
        "limit below two"
    );
    assert!(
        loop_route_eligible(Intent::Conceptual, false, false, false, "none", false, 2),
        "empty-pool scope with room"
    );
}

#[test]
fn planning_stops_in_order_and_requires_a_substantiated_healthy_pool() {
    let healthy = plan_loop_round(&facts(|_f| {}));
    assert_eq!(healthy.stop_reason, Some("substantiated"));
    assert!(healthy.actions.is_empty());

    // Bare lexical subject-max while unsubstantiated never stops.
    let ungrounded = plan_loop_round(&facts(|f| {
        f.substantiated = false;
        f.doctrine_abstained = true;
    }));
    assert!(
        ungrounded.stop_reason.is_none(),
        "unsubstantiated pool plans lanes: {ungrounded:?}"
    );
    assert!(!ungrounded.actions.is_empty());

    // Every healthy ingredient is required.
    for (label, mutate) in [
        (
            "stale top",
            Box::new(|f: &mut LoopFacts| f.top_fresh = false) as Box<dyn FnOnce(&mut LoopFacts)>,
        ),
        (
            "bare top",
            Box::new(|f: &mut LoopFacts| f.top_contentful = false)
                as Box<dyn FnOnce(&mut LoopFacts)>,
        ),
        (
            "subject disagreement",
            Box::new(|f: &mut LoopFacts| f.top_subject_matches = 1)
                as Box<dyn FnOnce(&mut LoopFacts)>,
        ),
        (
            "domain disagreement",
            Box::new(|f: &mut LoopFacts| f.domain_agreed = false)
                as Box<dyn FnOnce(&mut LoopFacts)>,
        ),
        (
            "single-leg with uncovered terms",
            Box::new(|f: &mut LoopFacts| {
                f.top_multi_leg = false;
                f.uncovered_term_groups = 2;
            }) as Box<dyn FnOnce(&mut LoopFacts)>,
        ),
    ] {
        let plan = plan_loop_round(&facts(mutate));
        assert_ne!(
            plan.stop_reason,
            Some("substantiated"),
            "{label} must not healthy-stop"
        );
    }

    // Docs-grounded healthy pools stop even without subject agreement.
    let docs = plan_loop_round(&facts(|f| {
        f.docs_grounded = true;
        f.top_subject_matches = 0;
        f.pool_max_subject = 3;
        f.domain_agreed = false;
    }));
    assert_eq!(docs.stop_reason, Some("substantiated"));

    // Ordered stops: eligibility before round cap.
    let ineligible = plan_loop_round(&facts(|f| {
        f.route_eligible = false;
        f.rounds_used = 99;
    }));
    assert_eq!(ineligible.stop_reason, Some("ineligible-route"));
    let capped = plan_loop_round(&facts(|f| f.rounds_used = 3));
    assert_eq!(capped.stop_reason, Some("round-cap"));
    let thin_limit = plan_loop_round(&facts(|f| f.limit = 1));
    assert_eq!(thin_limit.stop_reason, Some("ineligible-route"));

    // Wide-survey-only calibration mode never plans follow-up lanes.
    let wide_only = plan_loop_round(&facts(|f| {
        f.wide_survey_only = true;
        f.wide_survey_done = false;
        f.substantiated = false;
        f.uncovered_term_groups = 3;
    }));
    assert!(wide_only.actions.is_empty());
    assert!(wide_only.include_wide_survey);
    assert_eq!(wide_only.stop_reason, Some("wide-survey-only"));
}

#[test]
fn planning_orders_lanes_masks_attempts_and_caps_per_round() {
    let all = |f: &mut LoopFacts| {
        f.substantiated = false;
        f.actionable_omitted_targets = 2;
        f.has_type_or_trait_seed = true;
        f.wants_callers = true;
        f.docs_wanted = true;
        f.uncovered_term_groups = 2;
    };
    let first = plan_loop_round(&facts(all));
    let kinds: Vec<LoopActionKind> = first.actions.iter().map(|a| a.kind).collect();
    assert_eq!(
        kinds,
        vec![
            LoopActionKind::VerifyOmissions,
            LoopActionKind::ExpandImplementations
        ],
        "verify first, implementations second, capped at two lanes"
    );
    assert!(first.stop_reason.is_none());

    let after_verify = plan_loop_round(&facts(|f| {
        all(f);
        f.attempted_mask = LoopActionKind::VerifyOmissions.bit();
    }));
    assert_eq!(
        after_verify
            .actions
            .iter()
            .map(|a| a.kind)
            .collect::<Vec<_>>(),
        vec![
            LoopActionKind::ExpandImplementations,
            LoopActionKind::ExpandCallers
        ]
    );

    let after_some = plan_loop_round(&facts(|f| {
        all(f);
        f.attempted_mask = LoopActionKind::VerifyOmissions.bit()
            | LoopActionKind::ExpandImplementations.bit()
            | LoopActionKind::ExpandCallers.bit();
    }));
    assert_eq!(
        after_some
            .actions
            .iter()
            .map(|a| a.kind)
            .collect::<Vec<_>>(),
        vec![
            LoopActionKind::ExpandCallees,
            LoopActionKind::ReadDocsSections
        ]
    );

    // Attempting everything terminates the loop by name.
    let exhausted = plan_loop_round(&facts(|f| {
        all(f);
        f.attempted_mask = LoopActionKind::ALL.iter().map(|k| k.bit()).sum();
    }));
    assert_eq!(exhausted.stop_reason, Some("no-unattempted-action"));
    assert!(exhausted.actions.is_empty());

    // Pending wide survey with no lanes yet is not a stop.
    let pending = plan_loop_round(&facts(|f| {
        f.substantiated = false;
        f.wide_survey_done = false;
        f.has_exact_targets = false;
        f.top_subject_matches = 0;
        f.pool_max_subject = 0;
    }));
    assert!(pending.include_wide_survey);
    assert!(pending.actions.is_empty());
    assert!(pending.stop_reason.is_none());
}

#[test]
fn planning_is_flat_for_a_uniform_substantiated_pool() {
    // Every row identical on the measured facts: no disagreement signal,
    // no uncovered terms, substantiated — the loop must not fire.
    let plan = plan_loop_round(&facts(|f| {
        f.candidate_count = 6;
        f.top_subject_matches = 1;
        f.pool_max_subject = 1;
        f.top_multi_leg = false;
        f.uncovered_term_groups = 0;
        f.has_exact_targets = false;
        f.actionable_omitted_targets = 0;
    }));
    assert_eq!(plan.stop_reason, Some("substantiated"));
    assert!(plan.actions.is_empty() && !plan.include_wide_survey);
}

#[test]
fn action_bits_are_distinct_and_complete() {
    let bits: Vec<u8> = LoopActionKind::ALL.iter().map(|kind| kind.bit()).collect();
    assert_eq!(bits.len(), 6);
    for (index, bit) in bits.iter().enumerate() {
        assert_eq!(*bit, 1 << index);
    }
    let names: Vec<&str> = LoopActionKind::ALL
        .iter()
        .map(|kind| kind.as_str())
        .collect();
    assert_eq!(
        names,
        vec![
            "verify-omissions",
            "expand-callees",
            "expand-callers",
            "expand-implementations",
            "read-docs-sections",
            "search-uncovered-terms"
        ]
    );
}

fn candidate(overrides: impl FnOnce(&mut LoopCandidateFacts)) -> LoopCandidateFacts {
    let mut facts = LoopCandidateFacts {
        fresh: true,
        production_path: true,
        subject_matches: 1,
        grounded_atoms: 1,
        grounded_floor: 1,
        explicit_identifier_match: false,
        demotion_fit: CONCEPTUAL_DEMOTION_MAX_FIT,
        asks_tests: false,
        strict_empty_pool: false,
    };
    overrides(&mut facts);
    facts
}

#[test]
fn admission_applies_freshness_fixture_kind_and_relevance_rules_in_order() {
    assert_eq!(
        admit_loop_candidate(&candidate(|_| {})),
        LoopAdmission::Admit
    );
    assert_eq!(
        admit_loop_candidate(&candidate(|f| f.fresh = false)),
        LoopAdmission::Reject("stale")
    );
    assert_eq!(
        admit_loop_candidate(&candidate(|f| f.production_path = false)),
        LoopAdmission::Reject("fixture")
    );
    assert_eq!(
        admit_loop_candidate(&candidate(|f| {
            f.production_path = false;
            f.asks_tests = true;
        })),
        LoopAdmission::Admit,
        "test asks admit fixture paths"
    );
    assert_eq!(
        admit_loop_candidate(&candidate(|f| f.demotion_fit = 1)),
        LoopAdmission::Reject("kind-demoted")
    );
    assert_eq!(
        admit_loop_candidate(&candidate(|f| {
            f.demotion_fit = 0;
            f.asks_tests = true;
        })),
        LoopAdmission::Admit
    );
    assert_eq!(
        admit_loop_candidate(&candidate(|f| {
            f.subject_matches = 0;
            f.grounded_atoms = 0;
        })),
        LoopAdmission::Reject("unrelated")
    );
    assert_eq!(
        admit_loop_candidate(&candidate(|f| {
            f.subject_matches = 0;
            f.grounded_atoms = 0;
            f.explicit_identifier_match = true;
        })),
        LoopAdmission::Admit,
        "explicit identifier admits without lexical grounding"
    );
    // Freshness beats every later guard.
    assert_eq!(
        admit_loop_candidate(&candidate(|f| {
            f.fresh = false;
            f.production_path = false;
            f.demotion_fit = 0;
        })),
        LoopAdmission::Reject("stale")
    );
}

#[test]
fn admission_strict_empty_pool_requires_floor_and_subject() {
    let strict = |f: &mut LoopCandidateFacts| {
        f.strict_empty_pool = true;
        f.grounded_floor = 2;
    };
    assert_eq!(
        admit_loop_candidate(&candidate(|f| {
            strict(f);
            f.grounded_atoms = 2;
            f.subject_matches = 1;
        })),
        LoopAdmission::Admit
    );
    for (label, mutate) in [
        (
            "below grounded floor",
            Box::new(|f: &mut LoopCandidateFacts| {
                strict(f);
                f.grounded_atoms = 1;
                f.subject_matches = 2;
            }) as Box<dyn FnOnce(&mut LoopCandidateFacts)>,
        ),
        (
            "no subject match",
            Box::new(|f: &mut LoopCandidateFacts| {
                strict(f);
                f.grounded_atoms = 3;
                f.subject_matches = 0;
            }) as Box<dyn FnOnce(&mut LoopCandidateFacts)>,
        ),
    ] {
        assert_eq!(
            admit_loop_candidate(&candidate(mutate)),
            LoopAdmission::Reject("unrelated"),
            "{label}"
        );
    }
    // The same row admits freely once the pool is non-empty.
    assert_eq!(
        admit_loop_candidate(&candidate(|f| {
            f.grounded_atoms = 1;
            f.subject_matches = 0;
        })),
        LoopAdmission::Admit
    );
}

fn pin(overrides: impl FnOnce(&mut PinCandidateFacts)) -> PinCandidateFacts {
    let mut row = PinCandidateFacts {
        fresh: true,
        contentful: true,
        production_path: true,
        subject_matches: 1,
        grounded_atoms: 1,
        grounded_floor: 1,
        definition_or_operation_kind_fit: true,
        asks_tests: false,
    };
    overrides(&mut row);
    row
}

#[test]
fn pin_selection_keeps_baseline_order_and_bounds_the_count() {
    let baseline = vec![
        pin(|f| f.fresh = false),      // stale: never a witness
        pin(|_| {}),                   // witness at 1
        pin(|f| f.contentful = false), // bare: no
        pin(|f| {
            f.subject_matches = 0;
            f.grounded_atoms = 0;
        }), // ungrounded: no
        pin(|f| f.subject_matches = 9), // witness at 4 (stronger, still baseline order)
        pin(|f| f.production_path = false), // fixture path: no unless asked
        pin(|_| {}),                   // witness at 6
    ];
    assert_eq!(select_protected_pins(&baseline, 4, 8), vec![1, 4, 6]);
    assert_eq!(
        select_protected_pins(&baseline, 2, 8),
        vec![1, 4],
        "max_pins caps"
    );
    assert_eq!(
        select_protected_pins(&baseline, 4, 2),
        vec![1],
        "limit-1 caps"
    );
    assert!(
        select_protected_pins(&baseline, 4, 1).is_empty(),
        "no room below limit two"
    );
    assert!(select_protected_pins(&baseline, 0, 8).is_empty());

    let asked = vec![pin(|f| {
        f.production_path = false;
        f.asks_tests = true;
    })];
    assert_eq!(
        select_protected_pins(&asked, EXPLAIN_LOOP_PROTECTED_PIN_LIMIT, 8),
        vec![0]
    );
}

#[test]
fn loop_inputs_ignore_judge_marks_on_source_rows() {
    // The facts projection reads freshness/path/subject facts only:
    // permuting judge labels and confidence on the source rows cannot
    // change admission or pin selection built from that projection.
    let rows = [
        common::make_item(
            "src/a.rs",
            "alpha",
            1,
            1,
            "Function",
            "fn alpha()",
            "alpha doc",
            Freshness::Fresh,
            0,
            Some(("relevant", 0.99, "judged")),
            false,
        ),
        common::make_item(
            "src/b.rs",
            "beta",
            2,
            1,
            "Function",
            "fn beta()",
            "beta doc",
            Freshness::Fresh,
            0,
            Some(("irrelevant", 0.01, "judged")),
            false,
        ),
    ];
    let project = |rows: &[EvidenceItem]| {
        rows.iter()
            .map(|row| PinCandidateFacts {
                fresh: row.freshness == Freshness::Fresh,
                contentful: !row.signature.is_empty() || !row.doc.is_empty(),
                production_path: !codanna::query::is_fixture_path(&row.file),
                subject_matches: usize::from(row.symbol.contains("a")),
                grounded_atoms: 1,
                grounded_floor: 1,
                definition_or_operation_kind_fit: true,
                asks_tests: false,
            })
            .collect::<Vec<_>>()
    };
    let before = select_protected_pins(&project(&rows), 4, 8);

    let mut permuted = rows.clone();
    permuted[0].judge = Some(codanna::explain::evidence::JudgeMark {
        label: "irrelevant".to_string(),
        confidence: 0.01,
        rung: "judged".to_string(),
    });
    permuted[1].judge = Some(codanna::explain::evidence::JudgeMark {
        label: "relevant".to_string(),
        confidence: 0.99,
        rung: "judged".to_string(),
    });
    let after = select_protected_pins(&project(&permuted), 4, 8);
    assert_eq!(before, after, "pin selection is invariant to judge marks");
    assert_eq!(before, vec![0, 1]);
}

fn record_for(
    symbol: &str,
    index: u32,
    judge: Option<(&str, &str)>,
) -> fluent_grounding::grounded::EvidenceRecord {
    let mut item = common::make_item(
        &format!("src/{symbol}.rs"),
        symbol,
        10 + index,
        1,
        "Function",
        &format!("fn {symbol}()"),
        &format!("{symbol} doc"),
        Freshness::Fresh,
        0,
        judge.map(|(label, rung)| (label, 0.9, rung)),
        false,
    );
    item.symbol_id = 10 + index;
    codanna::explain::adapter::source::to_generic_record(&item)
}

#[test]
fn empty_or_absent_pins_reproduce_the_exact_legacy_key() {
    let record = record_for("alpha", 0, Some(("relevant", "judged")));
    let plan = fluent_grounding::grounded::Plan::new("alpha doc", "definition");
    let none_rank = InvestigationRank::default();
    let empty_rank = InvestigationRank {
        pins: Some(Arc::new(BaselinePins::default())),
        ..Default::default()
    };
    assert_eq!(
        none_rank.key(&record, &plan),
        empty_rank.key(&record, &plan),
        "empty pins are byte-identical to no pins"
    );

    let pinned_rank = InvestigationRank {
        pins: Some(Arc::new(BaselinePins::from_ordered_ids([
            record.id.as_str().to_string(),
            "other-id".to_string(),
        ]))),
        ..Default::default()
    };
    let pinned_key = pinned_rank.key(&record, &plan);
    assert_eq!(&pinned_key[..2], &[1, 0], "first pin sequence zero");
    assert_eq!(
        &pinned_key[2..],
        none_rank.key(&record, &plan).as_slice(),
        "legacy tail untouched"
    );

    let unpinned = record_for("beta", 1, None);
    let unpinned_key = pinned_rank.key(&unpinned, &plan);
    assert_eq!(
        &unpinned_key[..2],
        &[0, 0],
        "unpinned rows sort after every pinned row"
    );
    assert_eq!(
        &unpinned_key[2..],
        none_rank.key(&unpinned, &plan).as_slice()
    );
}

fn permutations(items: &[usize]) -> Vec<Vec<usize>> {
    if items.len() <= 1 {
        return vec![items.to_vec()];
    }
    let mut out = Vec::new();
    for (index, item) in items.iter().enumerate() {
        let mut rest = items.to_vec();
        rest.remove(index);
        for mut tail in permutations(&rest) {
            let mut perm = vec![*item];
            perm.append(&mut tail);
            out.push(perm);
        }
    }
    out
}

/// Simulate engine ordering: key descending, advisory tier descending,
/// then record id for a deterministic tie-break. Returns record indices
/// in final order. Legacy keys and tiers are precomputed once per record
/// through the real rank adapter; pin prefixes come from `BaselinePins`.
fn simulated_trim(
    legacy_keys: &[Vec<i64>],
    tiers: &[i64],
    ids: &[String],
    pins: &BaselinePins,
    limit: usize,
) -> Vec<usize> {
    let mut order: Vec<usize> = (0..ids.len()).collect();
    let prefixed = |index: usize| -> Vec<i64> {
        if pins.is_empty() {
            legacy_keys[index].clone()
        } else {
            let mut key = match pins.position_for(&ids[index]) {
                Some(sequence) => vec![1, -(sequence as i64)],
                None => vec![0, 0],
            };
            key.extend(legacy_keys[index].iter().copied());
            key
        }
    };
    order.sort_by(|a, b| {
        prefixed(*b)
            .cmp(&prefixed(*a))
            .then_with(|| tiers[*b].cmp(&tiers[*a]))
            .then_with(|| ids[*a].cmp(&ids[*b]))
    });
    order.truncate(limit);
    order
}

#[test]
fn protected_pins_preserve_baseline_order_and_rank_exhaustively() {
    let plan = fluent_grounding::grounded::Plan::new("alpha doc", "definition");
    let base_rank = InvestigationRank::default();
    for n in 1..=6u32 {
        // Adversarial tiers: earlier records are irrelevant, later ones
        // relevant, so advisory order fights baseline order.
        let records: Vec<_> = (0..n)
            .map(|index| {
                record_for(
                    &format!("sym{index}"),
                    index,
                    Some((
                        if index % 2 == 0 {
                            "irrelevant"
                        } else {
                            "relevant"
                        },
                        "judged",
                    )),
                )
            })
            .collect();
        let ids: Vec<String> = records.iter().map(|r| r.id.as_str().to_string()).collect();
        let legacy_keys: Vec<Vec<i64>> = records.iter().map(|r| base_rank.key(r, &plan)).collect();
        let tiers: Vec<i64> = records
            .iter()
            .map(|r| CodannaRank.advisory_tier(r))
            .collect();

        for perm in permutations(&(0..n as usize).collect::<Vec<_>>()) {
            // perm is the baseline served order (record indices).
            for mask in 0u32..(1 << n) {
                let pinned_positions: Vec<usize> = (0..n as usize)
                    .filter(|pos| mask & (1 << pos) != 0)
                    .collect();
                let pins = BaselinePins::from_ordered_ids(
                    pinned_positions.iter().map(|pos| ids[perm[*pos]].clone()),
                );
                let limit = (pinned_positions.len() + 1).max(2);
                let trimmed = simulated_trim(&legacy_keys, &tiers, &ids, &pins, limit);

                // Every pinned row survives trim, in baseline relative
                // order, at a final rank no worse than its baseline rank.
                let pinned_records: Vec<usize> =
                    pinned_positions.iter().map(|pos| perm[*pos]).collect();
                for record in &pinned_records {
                    assert!(
                        trimmed.contains(record),
                        "n={n} perm={perm:?} mask={mask}: pinned {record} trimmed away"
                    );
                }
                let surviving_pinned: Vec<usize> = trimmed
                    .iter()
                    .copied()
                    .filter(|r| pinned_records.contains(r))
                    .collect();
                assert_eq!(
                    surviving_pinned, pinned_records,
                    "n={n} perm={perm:?} mask={mask}: pinned relative order preserved"
                );
                for (seq, record) in pinned_records.iter().enumerate() {
                    let baseline_rank = perm.iter().position(|r| r == record).expect("in perm") + 1;
                    let final_rank =
                        trimmed.iter().position(|r| r == record).expect("survives") + 1;
                    assert!(
                        final_rank <= baseline_rank,
                        "n={n} perm={perm:?} mask={mask}: pinned {record} rank {final_rank} > baseline {baseline_rank}"
                    );
                    let _ = seq;
                }
            }
        }
    }
}

#[test]
fn protected_pins_hold_for_seven_rows_across_all_permutations() {
    let plan = fluent_grounding::grounded::Plan::new("alpha doc", "definition");
    let base_rank = InvestigationRank::default();
    let n = 7usize;
    let records: Vec<_> = (0..n as u32)
        .map(|index| record_for(&format!("sym{index}"), index, Some(("relevant", "judged"))))
        .collect();
    let ids: Vec<String> = records.iter().map(|r| r.id.as_str().to_string()).collect();
    let legacy_keys: Vec<Vec<i64>> = records.iter().map(|r| base_rank.key(r, &plan)).collect();
    let tiers: Vec<i64> = records
        .iter()
        .map(|r| CodannaRank.advisory_tier(r))
        .collect();
    let perms = permutations(&(0..n).collect::<Vec<_>>());
    assert_eq!(perms.len(), 5040);

    // All pin subsets for the identity and reversed baselines, and the
    // even-position subset for every permutation.
    let mut cases: Vec<(Vec<usize>, Vec<usize>)> = Vec::new();
    for baseline in [
        perms.first().expect("perm").clone(),
        perms.last().expect("perm").clone(),
    ] {
        for mask in 0u32..(1 << n) {
            let positions: Vec<usize> = (0..n).filter(|pos| mask & (1 << pos) != 0).collect();
            cases.push((baseline.clone(), positions));
        }
    }
    for perm in &perms {
        cases.push((perm.clone(), vec![0, 2, 4]));
    }
    for (perm, pinned_positions) in &cases {
        let pins = BaselinePins::from_ordered_ids(
            pinned_positions.iter().map(|pos| ids[perm[*pos]].clone()),
        );
        let limit = (pinned_positions.len() + 1).max(2);
        let trimmed = simulated_trim(&legacy_keys, &tiers, &ids, &pins, limit);
        let pinned_records: Vec<usize> = pinned_positions.iter().map(|pos| perm[*pos]).collect();
        let surviving: Vec<usize> = trimmed
            .iter()
            .copied()
            .filter(|r| pinned_records.contains(r))
            .collect();
        assert_eq!(
            surviving, pinned_records,
            "perm={perm:?} pins={pinned_positions:?}: order preserved"
        );
        for record in &pinned_records {
            let baseline_rank = perm.iter().position(|r| r == record).expect("in perm") + 1;
            let final_rank = trimmed
                .iter()
                .position(|r| r == record)
                .expect("survives trim")
                + 1;
            assert!(final_rank <= baseline_rank, "perm={perm:?}: rank guarantee");
        }
    }
}
