//! Bounded, deterministic probes through the existing index and citation seams.

use std::collections::HashSet;

use serde::Serialize;

use crate::SymbolId;
use crate::config::Settings;
use crate::indexing::IndexFacade;
use crate::query::references::{
    DocumentReference, bare_tokens, code_spelling, document_reference, quoted_spans,
    reference_char, reference_identifier,
};
use crate::query::resolve::{SymbolResolution, SymbolTarget, resolve_symbol_or_id};
use crate::query::{Freshness, Gap, Intent, is_path_query};
use crate::relationship::RelationKind;

use super::docs::{DocSection, admits_dense, qualifies, required_terms};
use super::evidence::{
    Evidence, collect_ambiguous, collect_file, collect_single, item_from_symbol,
};

const MAX_REFERENCES: usize = 8;
const MAX_NEIGHBOR_CHECKS: usize = 16;
const MAX_NEIGHBOR_TARGETS: usize = 8;
const MAX_PER_RELATION: usize = 2;

#[derive(Debug, Clone, Default, Serialize)]
pub struct Investigation {
    pub references: Vec<String>,
    pub rounds: Vec<&'static str>,
    pub targets: Vec<Target>,
    pub document_links: Vec<DocumentLink>,
    pub document_candidates: Vec<DocSection>,
    /// Branch orientation for indexed documentation candidates; omitted from
    /// JSON while empty so default live-document surfaces stay unchanged.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub document_branches: Vec<crate::documents::tree::DocBranchContext>,
    pub deadline_ms: u64,
    #[serde(skip)]
    pub elapsed_ms: u128,
    pub acquisition_calls: usize,
    pub selection: fluent_grounding::grounded::SelectionReport,
    pub judgments: Vec<fluent_grounding::grounded::JudgmentAudit>,
    pub analyst: Option<super::adapter::analysis::AnalysisReport>,
    pub omitted_candidates: Vec<Candidate>,
    /// Bounded investigation-loop report; omitted from JSON while the loop
    /// is inactive so single-pass output bytes stay unchanged.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub loop_report: Option<LoopReport>,
    /// Full symbol card for an expressly resolved single-symbol lookup:
    /// metadata and all relationship lists shared with `retrieve describe`.
    /// Omitted for other routes so existing output bytes stay unchanged.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub symbol_context: Option<crate::symbol::context::SymbolContext>,
}

/// Deterministic accounting for one bounded investigation loop. Records
/// only structural decisions, counts, and budgets — never model output or
/// confidence scores.
#[derive(Debug, Clone, Default, Serialize)]
pub struct LoopReport {
    /// `stop` or `drill` for the final decision.
    pub decision: String,
    /// Machine-readable deterministic reason.
    pub reason: String,
    /// Configured maximum total rounds.
    pub max_rounds: usize,
    /// Total rounds used, including the initial retrieval.
    pub rounds_used: usize,
    /// Candidate limit used for the initial wide retrieval.
    pub retrieval_limit: usize,
    /// Per-follow-up-round raw retrieval character budget.
    pub round_chars: usize,
    /// Raw retrieval characters used by each follow-up round.
    pub chars_per_round: Vec<usize>,
    /// Seed citations drilled, in order.
    pub seeds: Vec<String>,
    /// Follow-up rows appended to the candidate pool.
    pub rows_added: usize,
    /// Follow-up documentation sections appended to the pool.
    pub docs_added: usize,
    /// Per-round typed accounting; empty on the single-pass path.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub rounds: Vec<LoopRoundRecord>,
    /// Closed-reason reject counts across all lanes.
    #[serde(default, skip_serializing_if = "LoopRejectCounts::is_zero")]
    pub reject_counts: LoopRejectCounts,
    /// Rows inspected by the initial wide survey acquisition.
    #[serde(default, skip_serializing_if = "is_zero")]
    pub wide_survey_rows_inspected: usize,
    /// Pre-ledger omission identities retained in the ledger.
    #[serde(default, skip_serializing_if = "is_zero")]
    pub omissions_retained: usize,
    /// Pre-ledger omissions beyond the retention cap (exact count).
    #[serde(default, skip_serializing_if = "is_zero")]
    pub omissions_overflow: usize,
}

fn is_zero(value: &usize) -> bool {
    *value == 0
}

/// One follow-up round's typed accounting. Charges are raw inspected
/// characters counted before dedupe/filter admission.
#[derive(Debug, Clone, Default, Serialize)]
pub struct LoopRoundRecord {
    /// Round number (initial acquisition is round one).
    pub round: usize,
    /// Lanes executed this round, in execution order.
    pub actions: Vec<super::policy::LoopActionKind>,
    /// Planned lanes not started because a budget, row, inspect, abort,
    /// or deadline stop fired first; omitted while empty.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub actions_not_run: Vec<super::policy::LoopActionKind>,
    /// Raw characters inspected across lanes this round.
    pub chars_inspected: usize,
    /// Raw characters of admitted rows this round.
    pub chars_admitted: usize,
    /// Candidate rows inspected across lanes this round.
    pub rows_inspected: usize,
    /// Rows appended to the ledger this round.
    pub rows_added: usize,
    /// Documentation sections appended this round.
    pub docs_added: usize,
    /// Candidates skipped when budget/row/inspect caps bound the round.
    pub budget_skipped: usize,
}

/// Closed-reason reject tallies for follow-up candidates. Reasons are
/// the admission closed set plus accounting-bound reasons.
#[derive(Debug, Clone, Default, Serialize)]
pub struct LoopRejectCounts {
    /// Stale or unverified candidates.
    pub stale: usize,
    /// Fixture/test-path candidates on non-test asks.
    pub fixture: usize,
    /// Kind-demoted candidates.
    pub kind_demoted: usize,
    /// Candidates with no subject/grounded/explicit relevance.
    pub unrelated: usize,
    /// Candidates beyond the candidate-pool cap.
    pub pool_cap: usize,
    /// Candidates beyond the per-round row cap.
    pub row_cap: usize,
    /// Candidates beyond char/inspect budgets.
    pub round_budget: usize,
    /// Candidates already in the ledger (or already rejected).
    pub duplicate: usize,
}

impl LoopRejectCounts {
    /// Whether every count is zero (serde omission predicate).
    #[must_use]
    pub fn is_zero(&self) -> bool {
        self.stale == 0
            && self.fixture == 0
            && self.kind_demoted == 0
            && self.unrelated == 0
            && self.pool_cap == 0
            && self.row_cap == 0
            && self.round_budget == 0
            && self.duplicate == 0
    }

    /// Increment the named closed reason; unknown reasons are ignored
    /// by construction of the closed set at call sites.
    pub fn record(&mut self, reason: &str) {
        match reason {
            "stale" => self.stale += 1,
            "fixture" => self.fixture += 1,
            "kind-demoted" => self.kind_demoted += 1,
            "unrelated" => self.unrelated += 1,
            "pool-cap" => self.pool_cap += 1,
            "row-cap" => self.row_cap += 1,
            "round-budget" => self.round_budget += 1,
            "duplicate" => self.duplicate += 1,
            _ => {}
        }
    }
}

#[derive(Debug, Clone, Serialize)]
pub struct Candidate {
    pub evidence_id: String,
    pub citation: String,
    pub symbol_id: u32,
    pub kind: String,
    pub freshness: &'static str,
    /// Pipeline phase that withheld this candidate.
    pub phase: &'static str,
    /// Deterministic reason it was not served.
    pub reason: &'static str,
}

impl Candidate {
    /// Identity for a resolved symbol that was not live-source inspected.
    pub(crate) fn from_symbol(
        symbol: &crate::Symbol,
        phase: &'static str,
        reason: &'static str,
    ) -> Self {
        Self {
            evidence_id: super::adapter::source::canonical_evidence_id(
                &symbol.file_path,
                symbol.id.value(),
            ),
            citation: crate::query::citation_label(&symbol.file_path, &symbol.name),
            symbol_id: symbol.id.value(),
            kind: format!("{:?}", symbol.kind),
            freshness: "unverified",
            phase,
            reason,
        }
    }
}

#[derive(Debug, Clone, Serialize)]
pub struct Target {
    pub symbol_id: u32,
    pub citation: String,
    pub kind: String,
    pub domain: Option<String>,
    pub freshness: &'static str,
    pub neighbors: Vec<Neighbor>,
    pub call_sites: Vec<CallWitness>,
}

#[derive(Debug, Clone, Serialize)]
pub struct CallWitness {
    pub citation: String,
    pub line: u32,
    pub text: String,
}

#[derive(Debug, Clone, Serialize)]
pub struct Neighbor {
    pub relation: RelationKind,
    pub symbol_id: u32,
    pub citation: String,
}

#[derive(Debug, Clone, Serialize)]
pub struct DocumentLink {
    pub section: String,
    pub symbol_id: u32,
    pub citation: String,
}

enum DocumentReferenceResolution {
    Resolved(crate::Symbol),
    Ambiguous(Vec<crate::Symbol>),
    NotFound,
}

#[derive(Clone, Copy)]
enum MentionedReference<'a> {
    Name(&'a str),
    Document(DocumentReference<'a>),
}

fn mechanism_subject(query: &str) -> Option<&str> {
    let mut words = bare_tokens(query).into_iter();
    let first = words.next()?;
    let second = words.next()?;
    if (first.eq_ignore_ascii_case("how") || first.eq_ignore_ascii_case("where"))
        && (second.eq_ignore_ascii_case("does") || second.eq_ignore_ascii_case("did"))
    {
        let subject = words.next()?;
        if !crate::query::significant_terms(subject).is_empty() && reference_identifier(subject) {
            return Some(subject);
        }
    }
    None
}

fn has_mechanism_target(candidates: &[crate::Symbol]) -> bool {
    candidates.iter().any(|symbol| {
        let kind = format!("{:?}", symbol.kind);
        kind != "Module" && super::evidence::is_definition_kind(&kind)
    })
}

/// Resolve a single exact structured subject (for example `what does walk
/// do?`) without turning generic module-only ambiguity into an answer.
pub(crate) fn collect_exact_subject(
    facade: &IndexFacade,
    settings: &Settings,
    intent: Intent,
    name: &str,
    limit: usize,
    excerpt_cap: usize,
    evidence: &mut Evidence,
    investigation: &mut Investigation,
    omitted: &mut Vec<crate::Symbol>,
) -> bool {
    investigation.references.push(name.to_owned());
    investigation.rounds.push("resolve-subject");
    match resolve(facade, name) {
        SymbolResolution::Resolved { symbol, .. } => {
            if !super::evidence::is_definition_kind(&format!("{:?}", symbol.kind)) {
                return false;
            }
            collect_single(
                facade,
                settings,
                intent,
                limit,
                excerpt_cap,
                evidence,
                &symbol,
            );
            true
        }
        SymbolResolution::Ambiguous { candidates, .. } if has_mechanism_target(&candidates) => {
            collect_ambiguous(
                facade,
                limit,
                excerpt_cap,
                settings,
                evidence,
                candidates,
                omitted,
                intent == Intent::Definition,
            );
            true
        }
        _ => false,
    }
}

fn resolve(facade: &IndexFacade, name: &str) -> SymbolResolution {
    resolve_symbol_or_id(
        facade,
        &SymbolTarget {
            name: Some(name.to_owned()),
            symbol_id: None,
        },
        None,
    )
}

fn parse_file_reference(
    query: &str,
    separator: usize,
) -> Option<(std::ops::Range<usize>, DocumentReference<'_>)> {
    let mut left_end = separator;
    while let Some((index, c)) = query[..left_end].char_indices().next_back() {
        if c.is_whitespace() {
            left_end = index;
        } else {
            break;
        }
    }
    let mut left_start = left_end;
    while let Some((index, c)) = query[..left_start].char_indices().next_back() {
        if reference_char(c) {
            left_start = index;
        } else {
            break;
        }
    }
    if left_start == left_end {
        return None;
    }

    let mut right_start = separator + 2;
    while let Some(c) = query[right_start..].chars().next() {
        if c.is_whitespace() {
            right_start += c.len_utf8();
        } else {
            break;
        }
    }
    let mut right_end = right_start;
    while let Some(c) = query[right_end..].chars().next() {
        if reference_char(c) {
            right_end += c.len_utf8();
        } else {
            break;
        }
    }
    if right_start == right_end {
        return None;
    }
    let name = query[right_start..right_end].trim_end_matches(|c: char| "?!.,;'\"".contains(c));
    if name.is_empty() {
        return None;
    }
    right_end = right_start + name.len();
    // Do not mask half of a qualified member or another adjacent path.
    if query[right_end..].trim_start().starts_with("::") {
        return None;
    }

    let range = left_start..right_end;
    let reference = document_reference(&query[range.clone()])?;
    let file = reference.file?;
    if file.contains("://") {
        return None;
    }
    Some((range, reference))
}

/// Extract file-qualified references and mask their complete spans so the
/// ordinary token pass cannot resolve the file and symbol independently.
/// Both backticked and plain-prose citations use this same bounded scanner.
fn explicit_file_references(query: &str) -> (Vec<DocumentReference<'_>>, String) {
    let mut references = Vec::new();
    let mut spans = Vec::new();
    let mut cursor = 0;
    while let Some(found) = query[cursor..].find("::") {
        let separator = cursor + found;
        if let Some((range, reference)) = parse_file_reference(query, separator) {
            if range.start < cursor || range.end <= cursor {
                cursor = separator + 2;
                continue;
            }
            cursor = range.end;
            references.push(reference);
            spans.push(range);
        } else {
            cursor = separator + 2;
        }
    }
    let mut masked = query.to_string();
    for range in spans.into_iter().rev() {
        masked.replace_range(range.clone(), &" ".repeat(range.len()));
    }
    (references, masked)
}

fn absorb_symbols(
    symbols: &mut Vec<crate::Symbol>,
    ids: &mut HashSet<u32>,
    incoming: Vec<crate::Symbol>,
) {
    let before = symbols.len();
    symbols.extend(incoming);
    let unique = symbols.split_off(before);
    symbols.extend(
        unique
            .into_iter()
            .filter(|symbol| ids.insert(symbol.id.value())),
    );
}

/// Resolve deliberate code spellings irrespective of the broad intent route.
/// Ordinary prose still goes through the shared subject parser and recall.
pub(crate) fn collect_mentioned_targets(
    facade: &IndexFacade,
    settings: &Settings,
    intent: Intent,
    query: &str,
    limit: usize,
    excerpt_cap: usize,
    evidence: &mut Evidence,
    investigation: &mut Investigation,
    omitted: &mut Vec<crate::Symbol>,
) -> bool {
    let (file_references, masked_query) = explicit_file_references(query);
    let mut references: Vec<MentionedReference> = file_references
        .into_iter()
        .map(MentionedReference::Document)
        .collect();
    let mut seen = HashSet::new();
    references.extend(
        quoted_spans(&masked_query)
            .into_iter()
            .chain(
                bare_tokens(&masked_query)
                    .into_iter()
                    .filter(|token| code_spelling(token)),
            )
            .filter(|token| reference_identifier(token) && seen.insert(*token))
            .map(MentionedReference::Name),
    );
    references.truncate(MAX_REFERENCES + 1);
    if references.is_empty() {
        let Some(name) = mechanism_subject(query) else {
            return false;
        };
        investigation.references.push(name.to_owned());
        investigation.rounds.push("resolve-subject");
        return match resolve(facade, name) {
            SymbolResolution::Resolved { symbol, .. } => {
                if !super::evidence::is_definition_kind(&format!("{:?}", symbol.kind)) {
                    return false;
                }
                collect_single(
                    facade,
                    settings,
                    intent,
                    limit,
                    excerpt_cap,
                    evidence,
                    &symbol,
                );
                true
            }
            SymbolResolution::Ambiguous { candidates, .. } if has_mechanism_target(&candidates) => {
                // A generic module name is a domain lead, not proof of the
                // mechanism asked about. Recall can find the actual behavior;
                // callable/type ambiguity still keeps every identity, including
                // any modules sharing the name.
                collect_ambiguous(
                    facade,
                    limit,
                    excerpt_cap,
                    settings,
                    evidence,
                    candidates,
                    omitted,
                    intent == Intent::Definition,
                );
                true
            }
            _ => false,
        };
    }
    investigation.rounds.push("resolve-references");
    if references.len() > MAX_REFERENCES {
        evidence.gaps.push(Gap {
            kind: "target-cap".into(),
            detail: format!("examined the first {MAX_REFERENCES} explicit references"),
        });
    }
    let mut symbols = Vec::new();
    let mut paths = Vec::new();
    let mut ids = HashSet::new();
    for reference in references.into_iter().take(MAX_REFERENCES) {
        match reference {
            MentionedReference::Name(name) => {
                investigation.references.push(name.to_owned());
                // Dotted members and dotted paths share syntax. An indexed file
                // proves the path interpretation; otherwise try symbol resolution.
                if is_path_query(name) && facade.get_file_id_for_path(name).is_some() {
                    paths.push(name);
                    continue;
                }
                let incoming = match resolve(facade, name) {
                    SymbolResolution::Resolved { symbol, .. } => vec![symbol],
                    SymbolResolution::Ambiguous { candidates, .. } => candidates,
                    _ => {
                        evidence.gaps.push(Gap {
                            kind: "unresolved-reference".into(),
                            detail: format!("'{name}' did not resolve in the indexed workspace"),
                        });
                        Vec::new()
                    }
                };
                absorb_symbols(&mut symbols, &mut ids, incoming);
            }
            MentionedReference::Document(reference) => {
                let display = reference.file.map_or_else(
                    || reference.name.to_string(),
                    |file| crate::query::citation_label(file, reference.name),
                );
                investigation.references.push(display.clone());
                let incoming = match resolve_document_reference(facade, reference) {
                    DocumentReferenceResolution::Resolved(symbol) => vec![symbol],
                    DocumentReferenceResolution::Ambiguous(candidates) => candidates,
                    DocumentReferenceResolution::NotFound => {
                        evidence.gaps.push(Gap {
                            kind: "unresolved-reference".into(),
                            detail: format!(
                                "'{display}' did not resolve to one indexed symbol in the stated file"
                            ),
                        });
                        Vec::new()
                    }
                };
                absorb_symbols(&mut symbols, &mut ids, incoming);
            }
        }
    }
    if symbols.is_empty() {
        if let [path] = paths.as_slice() {
            collect_file(facade, settings, path, limit, excerpt_cap, evidence);
            return true;
        }
        if paths.len() > 1 {
            evidence.gaps.push(Gap { kind: "ambiguous-files".into(), detail: format!("multiple indexed files were named ({}); specify the file or symbol to investigate", paths.join(", ")) });
        }
        return false;
    }
    if !paths.is_empty() {
        evidence.gaps.push(Gap {
            kind: "file-probes-deferred".into(),
            detail: format!(
                "{} file reference(s) also resolved; symbol neighborhoods take precedence",
                paths.len()
            ),
        });
    }
    if symbols.len() == 1 {
        collect_single(
            facade,
            settings,
            intent,
            limit,
            excerpt_cap,
            evidence,
            &symbols[0],
        );
    } else {
        collect_ambiguous(
            facade,
            limit,
            excerpt_cap,
            settings,
            evidence,
            symbols,
            omitted,
            intent == Intent::Definition,
        );
    }
    true
}

/// Follow the indexed graph for each retained definition. Only a verified
/// destination earns a citation; edges themselves are indexed relationships.
pub(crate) fn neighborhoods(
    facade: &IndexFacade,
    settings: &Settings,
    intent: Intent,
    excerpt_cap: usize,
    evidence: &mut Evidence,
) -> Vec<Target> {
    let count = match evidence.scope.as_str() {
        "single-symbol" => 1,
        "multi-symbol" if evidence.list_only => evidence.items.len(),
        _ => return Vec::new(),
    };
    let mut targets = Vec::with_capacity(count);
    if count > MAX_NEIGHBOR_TARGETS {
        evidence.gaps.push(Gap {
            kind: "neighborhood-target-cap".into(),
            detail: format!(
                "neighborhoods explored for the first {MAX_NEIGHBOR_TARGETS} of {count} definitions"
            ),
        });
    }
    for (index, item) in evidence.items.iter().take(count).enumerate() {
        let id = SymbolId(item.symbol_id);
        let mut target = Target {
            symbol_id: item.symbol_id,
            citation: crate::query::citation_label(&item.file, &item.symbol),
            kind: item.kind.clone(),
            domain: item.domain.clone(),
            freshness: item.freshness.as_str(),
            neighbors: Vec::new(),
            call_sites: Vec::new(),
        };
        if index >= MAX_NEIGHBOR_TARGETS || item.freshness != Freshness::Fresh {
            targets.push(target);
            continue;
        }
        let mut edges: Vec<_> = facade
            .get_relationships_for_symbol(id)
            .unwrap_or_default()
            .into_iter()
            .filter_map(|(from, to, relationship)| {
                if from == to {
                    return None;
                }
                if from == id {
                    Some((relationship.kind, to))
                } else {
                    Some((relationship.kind.inverse(), from))
                }
            })
            .collect();
        // Interleave relation types so a hub's callers cannot consume the
        // whole budget before implementations or owning definitions.
        edges.sort_by_key(|(kind, other)| (*kind as u8, other.value()));
        edges.dedup();
        let total = edges.len();
        let mut by_relation = std::collections::BTreeMap::<u8, Vec<_>>::new();
        for edge in edges {
            by_relation.entry(edge.0 as u8).or_default().push(edge);
        }
        let mut probes: Vec<_> = by_relation
            .into_values()
            .flat_map(|group| group.into_iter().enumerate().take(MAX_PER_RELATION))
            .collect();
        probes.sort_by_key(|(position, (kind, _))| {
            (
                *position,
                intent != Intent::CallerSeeking || *kind != RelationKind::CalledBy,
                *kind as u8,
            )
        });
        let checked = probes.len().min(MAX_NEIGHBOR_CHECKS);
        for (_, (relation, other)) in probes.into_iter().take(checked) {
            let Some(symbol) = facade.get_symbol(other) else {
                continue;
            };
            let (item, citation) =
                item_from_symbol(settings, &symbol, Vec::new(), Vec::new(), excerpt_cap);
            if item.freshness == Freshness::Fresh {
                target.neighbors.push(Neighbor {
                    relation,
                    symbol_id: other.value(),
                    citation: crate::query::citation_label(&citation.file, &citation.symbol),
                });
            }
        }
        if total > target.neighbors.len() {
            evidence.gaps.push(Gap { kind: "neighborhood-limited".into(), detail: format!("{}: {} indexed edge(s) outside the neighborhood budget, {} checked destination(s) not verified", target.citation, total - checked, checked - target.neighbors.len()) });
        }
        if evidence.list_only
            && target
                .neighbors
                .iter()
                .any(|edge| edge.relation == RelationKind::CalledBy)
        {
            target.call_sites = super::snippet::call_sites(
                facade,
                settings.workspace_root.as_deref(),
                id,
                &item.symbol,
                MAX_PER_RELATION,
                180,
            )
            .into_iter()
            .filter(|site| !site.text.is_empty())
            .map(|site| CallWitness {
                citation: crate::query::citation_label(&site.file, &site.symbol),
                line: site.line,
                text: site.text,
            })
            .collect();
        }
        targets.push(target);
    }
    targets
}

fn normalized_document_path(path: &str) -> String {
    let path = path.replace('\\', "/");
    path.strip_prefix("./").unwrap_or(&path).to_string()
}

fn document_file_matches(symbol_path: &str, requested: &str) -> bool {
    let symbol_path = normalized_document_path(symbol_path);
    let requested = normalized_document_path(requested);
    symbol_path == requested
        || (!requested.contains('/') && symbol_path.ends_with(&format!("/{requested}")))
}

/// Resolve a document reference without allowing a same-named symbol from a
/// different file to satisfy a file-qualified citation. The shared resolver
/// remains the only name/qualified-member lookup; this adds only the file
/// constraint and refuses any remaining ambiguity.
fn resolve_document_reference(
    facade: &IndexFacade,
    reference: DocumentReference<'_>,
) -> DocumentReferenceResolution {
    let candidates = match resolve(facade, reference.name) {
        SymbolResolution::Resolved { symbol, .. } => vec![symbol],
        SymbolResolution::Ambiguous { candidates, .. } => candidates,
        _ => return DocumentReferenceResolution::NotFound,
    };
    let mut matches: Vec<_> = candidates
        .into_iter()
        .filter(|symbol| {
            reference
                .file
                .is_none_or(|file| document_file_matches(&symbol.file_path, file))
        })
        .collect();
    matches.sort_by_key(|symbol| symbol.id.value());
    matches.dedup_by_key(|symbol| symbol.id.value());
    match matches.len() {
        0 => DocumentReferenceResolution::NotFound,
        1 => DocumentReferenceResolution::Resolved(matches.remove(0)),
        _ => DocumentReferenceResolution::Ambiguous(matches),
    }
}

/// Follow explicit references from relevant, live document sections. A
/// document can suggest an identity; only the index and live code can prove it.
pub(crate) fn follow_document_links(
    facade: &IndexFacade,
    settings: &Settings,
    query: &str,
    docs: &[DocSection],
    excerpt_cap: usize,
    evidence: &mut Evidence,
    investigation: &mut Investigation,
) {
    let terms = required_terms(query);
    let mut probed = HashSet::new();
    let mut ids: HashSet<_> = evidence.items.iter().map(|item| item.symbol_id).collect();
    for doc in docs {
        let directly_qualified = qualifies(doc, &terms);
        // Dense category sections are leads, not direct answers. They may
        // suggest only an explicit file-qualified code identity; partial
        // heading matches and unqualified bare names cannot acquire rows.
        let covering_category_lead =
            !directly_qualified && !doc.heading_hit && admits_dense(doc, &terms);
        for reference in quoted_spans(&doc.text)
            .into_iter()
            .filter_map(document_reference)
        {
            if !directly_qualified && !(covering_category_lead && reference.file.is_some()) {
                continue;
            }
            let key = match reference.file {
                Some(file) => format!("{file}::{}", reference.name),
                None => reference.name.to_string(),
            };
            if !probed.insert(key) {
                continue;
            }
            if probed.len() > MAX_REFERENCES {
                evidence.gaps.push(Gap {
                    kind: "doc-links-capped".into(),
                    detail: format!(
                        "examined {MAX_REFERENCES} code references in matching documentation"
                    ),
                });
                return;
            }
            if probed.len() == 1 {
                investigation.rounds.push("follow-document-references");
            }
            let symbol = match resolve_document_reference(facade, reference) {
                DocumentReferenceResolution::Resolved(symbol) => symbol,
                DocumentReferenceResolution::Ambiguous(candidates) => {
                    if let Some(file) = reference.file {
                        investigation
                            .omitted_candidates
                            .extend(candidates.iter().map(|symbol| {
                                Candidate::from_symbol(
                                    symbol,
                                    "document-link",
                                    "ambiguous-file-reference",
                                )
                            }));
                        evidence.gaps.push(Gap {
                            kind: "doc-link-ambiguous".into(),
                            detail: format!(
                                "'{}' matches {} indexed symbols in '{file}'; no document link followed",
                                reference.name,
                                candidates.len()
                            ),
                        });
                    }
                    continue;
                }
                DocumentReferenceResolution::NotFound => {
                    if let Some(file) = reference.file {
                        evidence.gaps.push(Gap {
                            kind: "doc-link-unresolved".into(),
                            detail: format!(
                                "'{}' did not resolve to one indexed symbol in '{file}'; no document link followed",
                                reference.name
                            ),
                        });
                    }
                    continue;
                }
            };
            let (item, citation) =
                item_from_symbol(settings, &symbol, Vec::new(), Vec::new(), excerpt_cap);
            if item.freshness != Freshness::Fresh {
                continue;
            }
            investigation.document_links.push(DocumentLink {
                section: doc.citation(),
                symbol_id: item.symbol_id,
                citation: crate::query::citation_label(&item.file, &item.symbol),
            });
            if ids.insert(item.symbol_id) {
                evidence.items.push(item);
                evidence.citations.push(citation);
            }
        }
    }
}
