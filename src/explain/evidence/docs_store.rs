//! Documentation-store fallback and doc-candidate collection.

use std::path::{Path, PathBuf};

use crate::documents::tree::DocBranchContext;

use super::*;

/// One read-only accessor for existing document stores. All lexical
/// fallback/probe readers resolve collection scope, open the store, search,
/// and live-verify through this type; no caller keeps its own store policy.
struct DocStoreReader<'a> {
    config: &'a Settings,
    root: &'a Path,
}

/// One bounded lexical scan request shared by tree and fallback readers.
struct LexicalScanRequest<'a> {
    collections: &'a [(String, Vec<PathBuf>)],
    search_text: &'a str,
    terms: &'a [String],
    hits_per_collection: usize,
    section_cap: usize,
    candidate_cap: Option<usize>,
    time_budget: Option<(&'a std::time::Instant, u128)>,
}

/// Bounded lexical scan result; callers map caps onto their own gaps.
struct LexicalScanOutcome {
    sections: Vec<DocSection>,
    timed_out: bool,
    candidate_cap_hit: bool,
}

impl<'a> DocStoreReader<'a> {
    fn new(config: &'a Settings, root: &'a Path) -> Self {
        Self { config, root }
    }

    fn store_path(&self) -> PathBuf {
        self.config.index_path.join("documents")
    }

    fn store_has_meta(&self) -> bool {
        self.store_path().join("tantivy").join("meta.json").exists()
    }

    fn open_existing(&self) -> Result<crate::documents::DocumentStore, String> {
        crate::documents::DocumentStore::open_existing(self.store_path())
            .map_err(|error| error.to_string())
    }

    /// Canonical collection scope in deterministic name order, skipping
    /// collections whose configured paths do not resolve.
    fn scoped_collections(&self) -> Vec<(String, Vec<PathBuf>)> {
        let mut names: Vec<&String> = self.config.documents.collections.keys().collect();
        names.sort();
        let mut out = Vec::new();
        for name in names {
            let Some(collection) = self.config.documents.collections.get(name) else {
                continue;
            };
            let paths: Vec<PathBuf> = collection
                .paths
                .iter()
                .filter_map(|path| configured_doc_path(self.root, path))
                .collect();
            if !paths.is_empty() {
                out.push((name.clone(), paths));
            }
        }
        out
    }

    /// Shadow-probe scope: all collection names plus existing raw roots and
    /// the workspace root (diagnostic containment, never serving scope).
    fn shadow_scope(&self) -> (Vec<String>, Vec<PathBuf>) {
        let mut roots: Vec<PathBuf> = Vec::new();
        let mut collections: Vec<String> = Vec::new();
        for (name, collection) in &self.config.documents.collections {
            collections.push(name.clone());
            for path in &collection.paths {
                if path.exists() {
                    roots.push(path.clone());
                }
            }
        }
        if let Some(workspace) = self.config.workspace_root.as_deref() {
            if workspace.exists() {
                roots.push(workspace.to_path_buf());
            }
        }
        (collections, roots)
    }

    fn search_lexical(
        &self,
        store: &crate::documents::DocumentStore,
        collection: &str,
        text: &str,
        limit: usize,
    ) -> Result<Vec<crate::documents::store::SearchResult>, String> {
        store
            .search_lexical(&crate::documents::SearchQuery {
                text: text.to_string(),
                collection: Some(collection.to_string()),
                limit,
                ..Default::default()
            })
            .map_err(|error| error.to_string())
    }

    fn verify_lexical_hit(
        &self,
        hit: &crate::documents::store::SearchResult,
        paths: &[PathBuf],
        terms: &[String],
    ) -> Option<DocSection> {
        crate::explain::docs::from_store_hit_with_workspace(hit, paths, Some(self.root), terms)
    }

    fn verify_shadow_hit(
        &self,
        hit: &crate::documents::store::SearchResult,
        roots: &[PathBuf],
        terms: &[String],
    ) -> Option<DocSection> {
        crate::explain::docs::from_store_hit(hit, roots, terms)
    }

    /// The one bounded lexical reader: per collection, search, live-verify
    /// each hit, and apply the caller's admission/expansion filter with
    /// identity dedupe and explicit caps.
    fn scan_lexical(
        &self,
        store: &crate::documents::DocumentStore,
        request: &LexicalScanRequest<'_>,
        mut accept: impl FnMut(&mut DocSection) -> bool,
    ) -> LexicalScanOutcome {
        let mut sections = Vec::new();
        let mut seen = std::collections::HashSet::new();
        let mut checked = 0usize;
        let mut timed_out = false;
        let mut candidate_cap_hit = false;
        'collections: for (collection, paths) in request.collections {
            if sections.len() >= request.section_cap {
                break;
            }
            if let Some((started, budget)) = request.time_budget
                && started.elapsed().as_millis() > budget
            {
                timed_out = true;
                break;
            }
            let Ok(found) = self.search_lexical(
                store,
                collection,
                request.search_text,
                request.hits_per_collection,
            ) else {
                continue;
            };
            for hit in found.iter().take(request.hits_per_collection) {
                if sections.len() >= request.section_cap {
                    break 'collections;
                }
                if let Some(cap) = request.candidate_cap
                    && checked >= cap
                {
                    candidate_cap_hit = true;
                    break 'collections;
                }
                checked += 1;
                let Some(mut section) = self.verify_lexical_hit(hit, paths, request.terms) else {
                    continue;
                };
                if !accept(&mut section) {
                    continue;
                }
                if seen.insert(section.identity_key()) {
                    sections.push(section);
                    if sections.len() >= request.section_cap {
                        break 'collections;
                    }
                }
            }
        }
        LexicalScanOutcome {
            sections,
            timed_out,
            candidate_cap_hit,
        }
    }
}

/// Serve the documentation sections that ground the question, and let the
/// composed prose cite them: a doc citation is evidence like any other.
///
/// Docs earn the answer when the code pool does not have one — nothing
/// judged relevant or partial — or when a section is maximally on-topic
/// (heading hit plus every query term). Beside code rows that already
/// answer, a section sharing two words of a three-word question is
/// commentary at best, and concision is the point.
/// Shadow indexed fallback probe: one bounded read-only lookup for
/// calibration only. Never mutates evidence, never syncs, never creates a
/// store, never warms providers. Records trigger opportunity (live miss vs
/// store hit) and selection (verified sections) via `debug_emit` so a
/// later receipt can measure opportunity precision/recall separately from
/// served-answer precision/recall while shadow bytes stay identical.
fn shadow_store_probe(config: &Settings, query: &str) {
    if !config.recall.debug_flow {
        return;
    }
    // Explicit budgets pinned before any A/B: one lookup, bounded
    // candidates/files/bytes/time, stable identity, no refresh.
    const SHADOW_LIMIT: usize = 5;
    const SHADOW_TIME_MS: u128 = 500;
    if !config.documents.enabled || config.documents.collections.is_empty() {
        debug_emit(
            true,
            "evidence.store_shadow",
            query,
            &[
                ("eligible", "false".to_string()),
                ("reason", "no configured collections".to_string()),
            ],
        );
        return;
    }
    let root = workspace_dir(config.workspace_root.as_deref());
    let reader = DocStoreReader::new(config, &root);
    let started = std::time::Instant::now();
    let store = match reader.open_existing() {
        Ok(store) => store,
        Err(detail) => {
            debug_emit(
                true,
                "evidence.store_shadow",
                query,
                &[
                    ("eligible", "false".to_string()),
                    ("reason", format!("absent store: {detail}")),
                ],
            );
            return;
        }
    };
    let terms = doc_required_terms(query);
    // Allowed roots come from the shared shadow scope: existing configured
    // collection paths plus an existing workspace root; reads never widen
    // outside these roots (the adapter enforces containment).
    let (collections, roots) = reader.shadow_scope();
    if roots.is_empty() {
        debug_emit(
            true,
            "evidence.store_shadow",
            query,
            &[
                ("eligible", "false".to_string()),
                ("reason", "no existing allowed roots".to_string()),
            ],
        );
        return;
    }
    let mut verified = 0usize;
    let mut checked = 0usize;
    // One lookup per eligible request: try collections in sorted order,
    // stop at the first verified section to bound work.
    let mut sorted = collections;
    sorted.sort();
    for collection in sorted.iter().take(2) {
        if started.elapsed().as_millis() > SHADOW_TIME_MS {
            break;
        }
        let found = match reader.search_lexical(&store, collection, query, SHADOW_LIMIT) {
            Ok(found) => found,
            Err(detail) => {
                debug_emit(
                    true,
                    "evidence.store_shadow",
                    query,
                    &[
                        ("eligible", "true".to_string()),
                        ("collection", collection.clone()),
                        ("fault", detail),
                    ],
                );
                continue;
            }
        };
        for hit in found.iter().take(SHADOW_LIMIT) {
            checked += 1;
            if reader.verify_shadow_hit(hit, &roots, &terms).is_some() {
                verified += 1;
                break;
            }
        }
        if verified > 0 {
            break;
        }
    }
    debug_emit(
        true,
        "evidence.store_shadow",
        query,
        &[
            ("eligible", "true".to_string()),
            ("checked", checked.to_string()),
            ("verified", verified.to_string()),
            ("limit", SHADOW_LIMIT.to_string()),
            ("elapsed_ms", started.elapsed().as_millis().to_string()),
        ],
    );
}

/// Existing allowed paths for live documentation reads. Configured
/// collection paths are the knowledge-base scope; when no collection
/// carries paths, fall back to the workspace root (the legacy behavior
/// for unconfigured checkouts and tests). Missing configured paths are
/// skipped, never silently widened back to the whole workspace.
pub(crate) fn configured_doc_paths(
    config: &Settings,
    root: &std::path::Path,
) -> Option<Vec<std::path::PathBuf>> {
    let mut configured = false;
    let mut paths: Vec<std::path::PathBuf> = Vec::new();
    let mut names: Vec<&String> = config.documents.collections.keys().collect();
    names.sort();
    for name in names {
        let Some(collection) = config.documents.collections.get(name) else {
            continue;
        };
        for path in &collection.paths {
            configured = true;
            paths.extend(configured_doc_path(root, path));
        }
    }
    if !configured {
        return None;
    }
    paths.sort();
    paths.dedup();
    Some(paths)
}

fn configured_doc_path(
    root: &std::path::Path,
    path: &std::path::Path,
) -> Option<std::path::PathBuf> {
    root.join(path).canonicalize().ok()
}

/// Resolve a literal document in the configured corpus, independent of the
/// code index's file table.
pub(crate) fn collect_document_path(
    config: &Settings,
    query: &str,
    limit: usize,
    evidence: &mut Evidence,
) -> bool {
    let Some(path) = crate::explain::docs::document_path(query) else {
        return false;
    };
    let raw = path.display();
    let root = workspace_dir(config.workspace_root.as_deref());
    let source = resolve_document_path(config, path);
    let Some(source) = source else {
        evidence.gaps.push(Gap {
            kind: "docs-outside-scope".into(),
            detail: format!("'{raw}' does not resolve within the configured documentation corpus"),
        });
        return true;
    };
    let Some(text) = crate::explain::docs::read_bounded_text(&source) else {
        evidence.gaps.push(Gap {
            kind: "docs-source-limited".into(),
            detail: format!("'{raw}' could not be read as a bounded documentation file"),
        });
        return true;
    };
    let file = source
        .strip_prefix(&root)
        .unwrap_or(&source)
        .to_string_lossy()
        .replace('\\', "/");
    let mut docs = crate::explain::docs::sections(&file, &text);
    let total = docs.len();
    if total == 0 {
        evidence.gaps.push(Gap {
            kind: "docs-no-sections".into(),
            detail: format!("'{raw}' has no citable heading with content"),
        });
        return true;
    }
    let count = limit.min(EXPLAIN_DOC_ROWS);
    docs.truncate(count);
    if total > count {
        evidence.gaps.push(Gap {
            kind: "docs-capped".into(),
            detail: format!("showing {count} of {total} sections in {file}"),
        });
    }
    evidence.scope = "document".into();
    evidence.docs = docs;
    true
}

pub(crate) fn resolve_document_path(config: &Settings, path: &Path) -> Option<PathBuf> {
    let root = workspace_dir(config.workspace_root.as_deref());
    let allowed = configured_doc_paths(config, &root)
        .unwrap_or_else(|| root.canonicalize().into_iter().collect());
    configured_doc_path(&root, path)
        .filter(|source| allowed.iter().any(|allowed| source.starts_with(allowed)))
}

/// Budgets for the bounded read-only indexed-document fallback.
const STORE_FALLBACK_HITS: usize = 5;
const STORE_FALLBACK_TIME_MS: u128 = 500;
const STORE_FALLBACK_COLLECTIONS: usize = 2;
const STORE_FALLBACK_CANDIDATES: usize = 5;
const TREE_FIRST_COLLECTIONS: usize = 2;

/// Read-only policy for preferring verified indexed document-tree branches
/// over live workspace grep. Enabled only by the opt-in settings flag; an
/// absent store or a stale/out-of-scope tree miss falls back to live grep.
pub(crate) struct DocumentTreeFirst<'a> {
    config: &'a Settings,
    root: &'a Path,
}

impl<'a> DocumentTreeFirst<'a> {
    pub(crate) fn new(config: &'a Settings, root: &'a Path) -> Self {
        Self { config, root }
    }

    pub(crate) fn enabled(&self, allowed: Option<&[PathBuf]>) -> bool {
        self.config.documents.enabled
            && self.tree_requested()
            && !self.config.documents.collections.is_empty()
            && allowed.is_some_and(|paths| !paths.is_empty())
    }

    /// One tree-activation decision: `tree_primary` is canonical and
    /// `explain_tree_candidates` is its deprecated compatibility
    /// alias; both select the same unified collection flow.
    fn tree_requested(&self) -> bool {
        self.config.documents.tree_primary || self.config.documents.explain_tree_candidates
    }

    fn live_siblings(&self, seed: &DocSection, terms: &[String]) -> Vec<DocSection> {
        let mut bases = vec![self.root.to_path_buf()];
        for (_, paths) in DocStoreReader::new(self.config, self.root).scoped_collections() {
            for path in paths {
                if path.is_dir() {
                    bases.push(path);
                } else if let Some(parent) = path.parent() {
                    bases.push(parent.to_path_buf());
                }
            }
        }
        for base in bases {
            let candidate = base.join(&seed.file);
            let Some(canonical) = candidate.canonicalize().ok() else {
                continue;
            };
            let Some(body) = crate::explain::docs::read_bounded_text(&canonical) else {
                continue;
            };
            let all: Vec<DocSection> = crate::explain::docs::sections(&seed.file, &body)
                .into_iter()
                .map(|section| crate::explain::docs::frame_scored_section(&section, terms))
                .collect();
            return crate::explain::docs::sibling_sections_under_parent(
                seed,
                &all,
                terms,
                crate::explain::docs::EXPLAIN_DOC_SIBLING_LIMIT,
            );
        }
        Vec::new()
    }

    fn collect(
        &self,
        terms: &[String],
        query: &str,
        limit: usize,
    ) -> Result<DocCandidateCollection, Gap> {
        let reader = DocStoreReader::new(self.config, self.root);
        if !reader.store_has_meta() {
            return Ok(DocCandidateCollection::default());
        }
        let store = reader.open_existing().map_err(|error| Gap {
            kind: "docs-index-unavailable".into(),
            detail: format!("indexed document tree unavailable: {error}"),
        })?;
        let collections = reader.scoped_collections();
        if collections.is_empty() {
            return Ok(DocCandidateCollection::default());
        }
        let mut gaps = Vec::new();
        let scoped: Vec<_> = collections
            .iter()
            .take(TREE_FIRST_COLLECTIONS)
            .cloned()
            .collect();
        if collections.len() > scoped.len() {
            gaps.push(Gap {
                kind: "docs-index-cap".into(),
                detail: format!(
                    "checked {TREE_FIRST_COLLECTIONS} of {} configured document collections",
                    collections.len()
                ),
            });
        }
        let search_text = if terms.is_empty() {
            query.to_string()
        } else {
            terms.join(" ")
        };
        if search_text.trim().is_empty() {
            return Ok(DocCandidateCollection {
                docs: Vec::new(),
                gaps,
                branches: Vec::new(),
            });
        }
        let cap = limit.max(1);
        let expansion = self.config.documents.explain_section_expansion;
        let set = crate::explain::docs::collect_tree_candidates_with_branches(
            &store,
            &scoped,
            Some(self.root),
            &search_text,
            terms,
            cap,
        );
        let unverified = set.total_unverified;
        let mut sections = set.sections;
        sections.retain_mut(|section| {
            crate::explain::docs::admit_verified_section_with_expansion(section, terms, expansion)
        });
        // Bounded existing-store lexical fallback for the tree
        // candidate path: legacy chunk-only stores have no tree branches.
        if self.tree_requested() && sections.is_empty() {
            let outcome = reader.scan_lexical(
                &store,
                &LexicalScanRequest {
                    collections: &scoped,
                    search_text: &search_text,
                    terms,
                    hits_per_collection: STORE_FALLBACK_HITS,
                    section_cap: cap,
                    candidate_cap: None,
                    time_budget: None,
                },
                |section| {
                    crate::explain::docs::admit_verified_section_with_expansion(
                        section, terms, expansion,
                    )
                },
            );
            sections.extend(outcome.sections);
        }
        if self.tree_requested() && unverified > 0 && sections.is_empty() {
            gaps.push(Gap {
                kind: "docs-index-stale".into(),
                detail: "indexed document candidates failed live verification or scope; serving live documentation"
                    .into(),
            });
        }
        if expansion && !sections.is_empty() {
            let mut seen: std::collections::HashSet<String> =
                sections.iter().map(DocSection::identity_key).collect();
            let seeds = sections.clone();
            for seed in &seeds {
                for sibling in self.live_siblings(seed, terms) {
                    if sections.len() >= cap {
                        break;
                    }
                    if seen.insert(sibling.identity_key()) {
                        sections.push(sibling);
                    }
                }
            }
        }
        if set.total_verified > sections.len() && sections.len() >= cap {
            gaps.push(Gap {
                kind: "docs-capped".into(),
                detail: format!(
                    "{} of {} matching document sections retained",
                    sections.len(),
                    set.total_verified
                ),
            });
        }
        let files: std::collections::HashSet<&str> = sections
            .iter()
            .map(|section| section.file.as_str())
            .collect();
        let branches: Vec<DocBranchContext> = set
            .branches
            .into_iter()
            .filter(|branch| files.contains(branch.file.as_str()))
            .collect();
        Ok(DocCandidateCollection {
            docs: sections,
            gaps,
            branches,
        })
    }
}

/// True when a fresh code row covers every required base term; such a
/// confirmed code answer keeps precedence over indexed documentation.
/// Task-value evidence only: judge labels/confidence never enter.
#[must_use]
pub fn has_healthy_code_answer(evidence: &Evidence, terms: &[String]) -> bool {
    if terms.is_empty() {
        return false;
    }
    let need = terms.len();
    evidence
        .items
        .iter()
        .any(|item| item.freshness == Freshness::Fresh && coverage_of(item, terms) >= need)
}

/// Eligibility for the bounded read-only document fallback: how-to
/// procedure-frame asks with no healthy code answer witness. Task-value
/// evidence only (judge labels/confidence never enter); structural routes
/// stay off the store path.
#[must_use]
pub fn store_fallback_eligible(
    config: &Settings,
    intent: Intent,
    query: &str,
    evidence: &Evidence,
    terms: &[String],
) -> bool {
    if !config.documents.store_fallback || !config.documents.enabled {
        return false;
    }
    if !matches!(intent, Intent::Conceptual | Intent::Unknown) {
        return false;
    }
    if evidence.list_only || evidence.card_text.is_some() || evidence.scope == "file" {
        return false;
    }
    if terms.is_empty() {
        return false;
    }
    let structure = interpret_structure(query);
    if !matches!(structure.operation, Operation::Explain | Operation::Unknown) {
        return false;
    }
    if !is_procedure_frame_query(query) {
        return false;
    }
    !has_healthy_code_answer(evidence, terms)
}

/// One bounded read-only lexical lookup over an existing document store,
/// verified against live bytes inside configured collection roots. Never
/// creates or syncs a store and never dials a provider. Returns at most one
/// directly answering section, or empty when none qualifies.
fn store_fallback_sections(
    config: &Settings,
    root: &std::path::Path,
    terms: &[String],
) -> Result<Vec<DocSection>, Gap> {
    let reader = DocStoreReader::new(config, root);
    let store = reader.open_existing().map_err(|error| Gap {
        kind: "docs-index-unavailable".into(),
        detail: format!("indexed documentation fallback unavailable: {error}"),
    })?;
    let collections = reader.scoped_collections();
    // Query the lookup with content terms only: generic how-to frame nouns
    // and question fillers would otherwise dominate the literal-term match
    // with chunks that merely repeat them.
    let search_text = terms
        .iter()
        .filter(|term| !is_procedure_frame(term))
        .cloned()
        .collect::<Vec<_>>()
        .join(" ");
    if search_text.is_empty() {
        return Ok(Vec::new());
    }
    let started = std::time::Instant::now();
    // Layered tree lookup first: branches with heading paths find the
    // best section quickly and preserve preamble sections.
    let scoped: Vec<(String, Vec<std::path::PathBuf>)> = collections
        .iter()
        .take(STORE_FALLBACK_COLLECTIONS)
        .cloned()
        .collect();
    for mut section in crate::explain::docs::collect_tree_candidates(
        &store,
        &scoped,
        Some(root),
        &search_text,
        terms,
        STORE_FALLBACK_HITS,
    ) {
        if !admits_store_direct(&section, terms) {
            continue;
        }
        section.store_verified = true;
        return Ok(vec![section]);
    }
    let outcome = reader.scan_lexical(
        &store,
        &LexicalScanRequest {
            collections: &scoped,
            search_text: &search_text,
            terms,
            hits_per_collection: STORE_FALLBACK_HITS,
            section_cap: 1,
            candidate_cap: Some(STORE_FALLBACK_CANDIDATES),
            time_budget: Some((&started, STORE_FALLBACK_TIME_MS)),
        },
        |section| {
            if !admits_store_direct(section, terms) {
                return false;
            }
            section.store_verified = true;
            true
        },
    );
    if outcome.candidate_cap_hit {
        return Err(Gap {
            kind: "docs-index-cap".into(),
            detail: format!(
                "checked {STORE_FALLBACK_CANDIDATES} indexed document leads without a verified answer"
            ),
        });
    }
    if outcome.timed_out {
        return Err(Gap {
            kind: "docs-index-cap".into(),
            detail: format!(
                "indexed documentation lookup reached its {STORE_FALLBACK_TIME_MS} ms budget"
            ),
        });
    }
    if let Some(section) = outcome.sections.into_iter().next() {
        return Ok(vec![section]);
    }
    if collections.len() > STORE_FALLBACK_COLLECTIONS {
        return Err(Gap {
            kind: "docs-index-cap".into(),
            detail: format!(
                "checked {STORE_FALLBACK_COLLECTIONS} of {} configured document collections",
                collections.len()
            ),
        });
    }
    Ok(Vec::new())
}

/// Shared doc-candidate gathering: tree-first or live grep plus store
/// fallback, no clearing and no answer-key mutation. The retrieval owner and
/// the native tail share this; post-judgment clearing lives in the tail and
/// in the adapter arbitration policy, never here.
#[derive(Debug, Clone, Default)]
pub(crate) struct DocCandidateCollection {
    pub docs: Vec<DocSection>,
    pub gaps: Vec<Gap>,
    pub branches: Vec<DocBranchContext>,
}

pub(crate) fn collect_doc_candidates(
    config: &Settings,
    intent: Intent,
    query: &str,
    evidence: &Evidence,
) -> DocCandidateCollection {
    if !wants_docs(intent) || evidence.list_only {
        return DocCandidateCollection::default();
    }
    // Query text is used as-is; no preamble focus transform.
    // Shadow indexed fallback (no serving effect): one bounded read-only
    // lookup whose trigger/selection is recorded for calibration while the
    // served docs still come from the live grep below. Keeps the
    // previous bytes identical by construction — no mutation here.
    shadow_store_probe(config, query);
    let root = workspace_dir(config.workspace_root.as_deref());
    let allowed = configured_doc_paths(config, &root);
    let doc_terms = doc_required_terms(query);
    let mut tree_gaps = Vec::new();
    let tree_first = DocumentTreeFirst::new(config, &root);
    if tree_first.enabled(allowed.as_deref()) {
        match tree_first.collect(&doc_terms, query, EXPLAIN_DOC_ROWS) {
            Ok(mut collected) => {
                collected
                    .docs
                    .retain(|doc| !evidence.card_files.contains(&doc.file));
                if !collected.docs.is_empty() {
                    // Unified flow: tree/store candidates never preempt
                    // live grep. Live candidates merge after verified
                    // tree candidates, deduped by section identity and
                    // bounded by the same row cap.
                    let (live_docs, live_gaps) =
                        crate::explain::docs::grep_scoped_with_gaps_and_gate(
                            &root,
                            allowed.as_deref(),
                            query,
                            EXPLAIN_DOC_ROWS,
                            config.documents.explain_section_expansion,
                        );
                    let mut gaps = collected.gaps;
                    gaps.extend(live_gaps);
                    let mut seen: std::collections::HashSet<String> = collected
                        .docs
                        .iter()
                        .map(DocSection::identity_key)
                        .collect();
                    for doc in live_docs {
                        if collected.docs.len() >= EXPLAIN_DOC_ROWS {
                            break;
                        }
                        if evidence.card_files.contains(&doc.file) {
                            continue;
                        }
                        if seen.insert(doc.identity_key()) {
                            collected.docs.push(doc);
                        }
                    }
                    let files: std::collections::HashSet<&str> =
                        collected.docs.iter().map(|doc| doc.file.as_str()).collect();
                    collected
                        .branches
                        .retain(|branch| files.contains(branch.file.as_str()));
                    return DocCandidateCollection {
                        docs: collected.docs,
                        gaps,
                        branches: collected.branches,
                    };
                }
                tree_gaps.extend(collected.gaps);
            }
            Err(gap) => tree_gaps.push(gap),
        }
    }
    let (mut docs, live_gaps) = crate::explain::docs::grep_scoped_with_gaps_and_gate(
        &root,
        allowed.as_deref(),
        query,
        EXPLAIN_DOC_ROWS,
        config.documents.explain_section_expansion,
    );
    let mut gaps = tree_gaps;
    gaps.extend(live_gaps);
    if allowed.as_ref().is_some_and(Vec::is_empty) {
        gaps.push(Gap {
            kind: "docs-outside-scope".to_string(),
            detail: "None of the configured document collection paths exists in this workspace"
                .to_string(),
        });
    }
    // The card already rendered its own sources; a section from the same
    // file would repeat the answer the card just gave.
    docs.retain(|doc| !evidence.card_files.contains(&doc.file));
    let live_qualified = docs.iter().any(|doc| qualifies(doc, &doc_terms));
    if !live_qualified
        && store_fallback_eligible(config, intent, query, evidence, &doc_terms)
        && allowed.as_ref().is_some_and(|paths| !paths.is_empty())
    {
        let fallback = match store_fallback_sections(config, &root, &doc_terms) {
            Ok(sections) => sections,
            Err(gap) => {
                gaps.push(gap);
                Vec::new()
            }
        };
        if !fallback.is_empty() {
            let mut merged = fallback;
            for doc in docs {
                if merged.len() >= EXPLAIN_DOC_ROWS {
                    break;
                }
                if !merged
                    .iter()
                    .any(|m| m.identity_key() == doc.identity_key())
                {
                    merged.push(doc);
                }
            }
            docs = merged;
        }
    }
    // Fallback-only tree retrieval: the indexed tree is consulted only
    // when live grep and the indexed-section fallback produced nothing,
    // unlike tree-primary which preempts live grep.
    if config.documents.tree_fallback && docs.is_empty() {
        match tree_first.collect(&doc_terms, query, EXPLAIN_DOC_ROWS) {
            Ok(mut collected) => {
                collected
                    .docs
                    .retain(|doc| !evidence.card_files.contains(&doc.file));
                if !collected.docs.is_empty() {
                    gaps.extend(collected.gaps);
                    return DocCandidateCollection {
                        docs: collected.docs,
                        gaps,
                        branches: collected.branches,
                    };
                }
                gaps.extend(collected.gaps);
            }
            Err(gap) => gaps.push(gap),
        }
    }
    DocCandidateCollection {
        docs,
        gaps,
        branches: Vec::new(),
    }
}

/// Post-judgment docs clearing rule, shared by serving and calibration:
/// a healthy code answer (a row grounding a code term that the judge
/// found relevant or partial) keeps precedence over documentation that is
/// not maximally on-topic, so non-maximal docs withhold. Docs already
/// maximally on-topic (first section store-verified or fully covering)
/// stay, as do docs beside pools with no healthy code answer.
#[must_use]
pub fn docs_should_clear(
    items: &[EvidenceItem],
    docs: &[DocSection],
    code_terms: &[String],
    doc_terms: &[String],
) -> bool {
    let code_answers = items.iter().any(|item| {
        coverage_of(item, code_terms) > 0
            && matches!(judge_label(item), Some("relevant" | "partial"))
    });
    let maximally_on_topic = docs.first().is_some_and(|doc| qualifies(doc, doc_terms));
    code_answers && !maximally_on_topic
}

pub(crate) fn collect_docs(
    config: &Settings,
    intent: Intent,
    query: &str,
    evidence: &mut Evidence,
) {
    if !wants_docs(intent) || evidence.list_only {
        return;
    }
    let code_terms = order_terms(query);
    let doc_terms = doc_required_terms(query);
    let candidates = collect_doc_candidates(config, intent, query, evidence);
    evidence.docs = candidates.docs;
    evidence.gaps.extend(candidates.gaps);
    evidence.doc_branches = candidates.branches;
    // Deterministic admission: docs earn the answer when the code pool
    // lacks grounding — never on a judge verdict alone, but a code pool
    // that merely mentions a term must not evict documentation that
    // answers. A section sharing query terms beside code rows that ground
    // the question is commentary at best, and concision is the point. A
    // code row clears docs only when it both grounds a term and was
    // judged relevant or partial: lexical coincidence is not an answer.
    if docs_should_clear(&evidence.items, &evidence.docs, &code_terms, &doc_terms) {
        evidence.docs.clear();
        evidence.doc_branches.clear();
        return;
    }
    evidence
        .answer_keys
        .extend(evidence.docs.iter().map(DocSection::citation));
}
