//! Bounded, deterministic probes through the existing index and citation seams.

use std::collections::HashSet;

use serde::Serialize;

use crate::SymbolId;
use crate::config::Settings;
use crate::indexing::IndexFacade;
use crate::mcp::service::{SymbolResolution, SymbolTarget, resolve_symbol_or_id};
use crate::query::{Freshness, Gap, Intent, is_path_query};
use crate::relationship::RelationKind;

use super::docs::{DocSection, qualifies, required_terms};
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
    pub deadline_ms: u64,
    #[serde(skip)]
    pub elapsed_ms: u128,
    pub acquisition_calls: usize,
    pub selection: fluent_grounding::grounded::SelectionReport,
    pub judgments: Vec<fluent_grounding::grounded::JudgmentAudit>,
    pub analyst: Option<super::adapter::analysis::AnalysisReport>,
    pub omitted_candidates: Vec<Candidate>,
}

#[derive(Debug, Clone, Serialize)]
pub struct Candidate {
    pub evidence_id: String,
    pub citation: String,
    pub symbol_id: u32,
    pub kind: String,
    pub freshness: &'static str,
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

fn identifier(token: &str) -> bool {
    token.len() <= 256
        && token.chars().any(|c| c.is_alphabetic())
        && token
            .chars()
            .all(|c| c.is_alphanumeric() || "_:./-".contains(c))
}

fn code_spelling(token: &str) -> bool {
    token.contains('_')
        || token.contains("::")
        || token.contains('.')
        || token.chars().skip(1).any(|c| c.is_uppercase())
        || is_path_query(token)
}

fn quoted(text: &str) -> impl Iterator<Item = &str> {
    let mut pieces = text.split('`');
    pieces.next();
    std::iter::from_fn(move || {
        let piece = pieces.next()?;
        pieces.next()?;
        Some(piece.trim())
    })
}

fn bare_tokens(text: &str) -> impl Iterator<Item = &str> {
    text.split_whitespace()
        .map(|token| token.trim_matches(|c: char| "?!.,;'\"`()[]{}".contains(c)))
}

fn mechanism_subject(query: &str) -> Option<&str> {
    let mut words = bare_tokens(query);
    let first = words.next()?;
    let second = words.next()?;
    if (first.eq_ignore_ascii_case("how") || first.eq_ignore_ascii_case("where"))
        && (second.eq_ignore_ascii_case("does") || second.eq_ignore_ascii_case("did"))
    {
        let subject = words.next()?;
        if !crate::query::significant_terms(subject).is_empty() && identifier(subject) {
            return Some(subject);
        }
    }
    None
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
) -> bool {
    let mut seen = HashSet::new();
    let candidates: Vec<_> = quoted(query)
        .chain(bare_tokens(query).filter(|token| code_spelling(token)))
        .filter(|token| identifier(token) && seen.insert(*token))
        .take(MAX_REFERENCES + 1)
        .collect();
    if candidates.is_empty() {
        let Some(name) = mechanism_subject(query) else {
            return false;
        };
        investigation.references.push(name.to_owned());
        investigation.rounds.push("resolve-subject");
        let SymbolResolution::Resolved { symbol, .. } = resolve(facade, name) else {
            return false;
        };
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
        return true;
    }
    investigation.rounds.push("resolve-references");
    if candidates.len() > MAX_REFERENCES {
        evidence.gaps.push(Gap {
            kind: "target-cap".into(),
            detail: format!("examined the first {MAX_REFERENCES} explicit references"),
        });
    }
    let mut symbols = Vec::new();
    let mut paths = Vec::new();
    let mut ids = HashSet::new();
    for name in candidates.into_iter().take(MAX_REFERENCES) {
        investigation.references.push(name.to_owned());
        // Dotted members and dotted paths share syntax. An indexed file
        // proves the path interpretation; otherwise try symbol resolution.
        if is_path_query(name) && facade.get_file_id_for_path(name).is_some() {
            paths.push(name);
            continue;
        }
        let before = symbols.len();
        match resolve(facade, name) {
            SymbolResolution::Resolved { symbol, .. } => symbols.push(symbol),
            SymbolResolution::Ambiguous { candidates, .. } => symbols.extend(candidates),
            _ => evidence.gaps.push(Gap {
                kind: "unresolved-reference".into(),
                detail: format!("'{name}' did not resolve in the indexed workspace"),
            }),
        }
        let unique = symbols.split_off(before);
        symbols.extend(unique.into_iter().filter(|symbol| ids.insert(symbol.id)));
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
        collect_ambiguous(facade, limit, excerpt_cap, settings, evidence, symbols);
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
            citation: format!("{} :: {}", item.file, item.symbol),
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
                    citation: format!("{} :: {}", citation.file, citation.symbol),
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
                citation: format!("{} :: {}", site.file, site.symbol),
                line: site.line,
                text: site.text,
            })
            .collect();
        }
        targets.push(target);
    }
    targets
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
    for doc in docs.iter().filter(|doc| qualifies(doc, &terms)) {
        for name in quoted(&doc.text).filter(|token| identifier(token) && code_spelling(token)) {
            if !probed.insert(name) {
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
            let SymbolResolution::Resolved { symbol, .. } = resolve(facade, name) else {
                continue;
            };
            let (item, citation) =
                item_from_symbol(settings, &symbol, Vec::new(), Vec::new(), excerpt_cap);
            if item.freshness != Freshness::Fresh {
                continue;
            }
            investigation.document_links.push(DocumentLink {
                section: doc.citation(),
                symbol_id: item.symbol_id,
                citation: format!("{} :: {}", item.file, item.symbol),
            });
            if ids.insert(item.symbol_id) {
                evidence.items.push(item);
                evidence.citations.push(citation);
            }
        }
    }
}
