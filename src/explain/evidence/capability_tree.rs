//! Read-only capability-tree retrieval lane.
//!
//! Loads one atomic index snapshot (state plus nodes from a single
//! searcher), seeds a bounded BFS from text hits over single-parent
//! containment plus explicit cross-references, and projects only
//! live-verified rows/sections through the shared identities and
//! admission owners. Comment blocks enrich traversal only — they never
//! become citations. Missing, stale, or version-mismatched trees yield
//! named gaps and leave normal retrieval untouched. Serving never
//! writes, syncs, or opens a writer here.

use std::collections::{HashMap, HashSet};

use crate::capability_tree::{
    CAPABILITY_TREE_BRANCH_LIMIT, CAPABILITY_TREE_CANDIDATE_TEXT_CAP,
    CAPABILITY_TREE_MAX_CANDIDATES, CAPABILITY_TREE_MAX_DEPTH, CAPABILITY_TREE_MAX_VISITS,
    CapabilityNode, CapabilityNodeKind,
};
use crate::config::Settings;
use crate::explain::docs::DocSection;
use crate::explain::evidence::{EvidenceItem, item_from_symbol};
use crate::indexing::IndexFacade;
use crate::query::{Citation, Gap, Intent};

/// Lane outcome: verified candidates ready to merge into the bundle.
#[derive(Debug, Default)]
pub(crate) struct CapabilityLaneResult {
    /// Verified code rows with citations in lockstep.
    pub rows: Vec<(EvidenceItem, Citation)>,
    /// Verified doc sections through shared admission.
    pub docs: Vec<DocSection>,
    /// Bounded branch orientation for projected docs.
    pub branches: Vec<crate::documents::tree::DocBranchContext>,
    /// Named operational gaps (unavailable/stale tree).
    pub gaps: Vec<Gap>,
}

fn gap(kind: &'static str, detail: String) -> Gap {
    Gap {
        kind: kind.to_string(),
        detail,
    }
}

/// Collect capability-tree candidates for one query. The caller gates
/// on `recall.capability_tree` and route eligibility; this helper is
/// read-only and bounded by the capability-tree constants.
pub(crate) fn collect_capability_tree_candidates(
    facade: &IndexFacade,
    settings: &Settings,
    intent: Intent,
    query: &str,
    limit: usize,
) -> CapabilityLaneResult {
    if settings.capability_tree.keyed_lookup {
        return collect_keyed_capability_tree_candidates(facade, settings, intent, query, limit);
    }
    let mut result = CapabilityLaneResult::default();
    let index = facade.document_index();
    let (state, nodes) = match index.load_capability_tree_snapshot() {
        Ok(snapshot) => snapshot,
        Err(error) => {
            result.gaps.push(gap(
                "capability-tree-unavailable",
                format!("capability tree snapshot unavailable: {error}"),
            ));
            return result;
        }
    };
    let Some(state) = state else {
        result.gaps.push(gap(
            "capability-tree-unavailable",
            "no capability tree state in the index; run an explicit index sync with the capability tree enabled".to_string(),
        ));
        return result;
    };
    if state.schema_version != crate::capability_tree::CAPABILITY_TREE_SCHEMA_VERSION {
        result.gaps.push(gap(
            "capability-tree-stale",
            format!(
                "capability tree schema version {} does not match reader version {}; explicit resync required",
                state.schema_version,
                crate::capability_tree::CAPABILITY_TREE_SCHEMA_VERSION
            ),
        ));
        return result;
    }
    if nodes.is_empty() {
        return result;
    }

    let terms = crate::explain::docs::required_terms(query);
    if terms.is_empty() {
        return result;
    }
    let seeds = index
        .search_capability_nodes(&terms, CAPABILITY_TREE_MAX_CANDIDATES * 2)
        .unwrap_or_default();
    if seeds.is_empty() {
        return result;
    }

    let excerpt_cap = settings.models.decision.max_excerpt_chars.max(1);
    let root = crate::query::workspace_dir(settings.workspace_root.as_deref());
    let by_key: HashMap<&str, &CapabilityNode> =
        nodes.iter().map(|node| (node.key.as_str(), node)).collect();
    let mut children: HashMap<String, Vec<String>> = HashMap::new();
    for node in &nodes {
        if let Some(parent) = &node.parent_key {
            children
                .entry(parent.clone())
                .or_default()
                .push(node.key.clone());
        }
    }
    for list in children.values_mut() {
        list.sort();
    }

    // Bounded BFS: seeds first, then containment children and explicit
    // cross-references. The visited set makes cross-reference cycles
    // terminate; depth/visit/candidate caps bound the whole lane.
    let mut queue: std::collections::VecDeque<(String, usize)> = std::collections::VecDeque::new();
    let mut visited: HashSet<String> = HashSet::new();
    for seed in &seeds {
        if visited.insert(seed.key.clone()) {
            queue.push_back((seed.key.clone(), 0));
        }
    }
    let mut visits = 0usize;
    let mut stale_declines = 0usize;
    let mut stale_titles: Vec<String> = Vec::new();
    let mut comment_expansions = 0usize;
    while let Some((key, depth)) = queue.pop_front() {
        if visits >= CAPABILITY_TREE_MAX_VISITS
            || result.rows.len() + result.docs.len() >= CAPABILITY_TREE_MAX_CANDIDATES.max(1)
        {
            break;
        }
        let Some(node) = by_key.get(key.as_str()).copied() else {
            continue;
        };
        visits += 1;
        if node.kind == CapabilityNodeKind::CommentBlock {
            // Comment blocks are traversal leads only: verify the live
            // comment text hash before following the single owner edge,
            // and never project the comment itself as a citation.
            if !verify_live_comment(&root, node) {
                stale_declines += 1;
                if stale_titles.len() < 3 {
                    stale_titles.push(crate::query::citation_label(&node.file_path, &node.title));
                }
            } else if depth < CAPABILITY_TREE_MAX_DEPTH
                && comment_expansions < CAPABILITY_TREE_BRANCH_LIMIT * 4
                && let Some(parent) = &node.parent_key
                && visited.insert(parent.clone())
            {
                comment_expansions += 1;
                queue.push_back((parent.clone(), depth + 1));
            }
            continue;
        }
        let projected = project_node(
            facade,
            settings,
            &root,
            node,
            &terms,
            intent,
            limit,
            excerpt_cap,
            &mut result,
        );
        if projected == ProjectOutcome::Stale {
            stale_declines += 1;
            if stale_titles.len() < 3 {
                stale_titles.push(crate::query::citation_label(&node.file_path, &node.title));
            }
        }
        if depth < CAPABILITY_TREE_MAX_DEPTH {
            if let Some(kids) = children.get(&key) {
                for kid in kids {
                    if visited.insert(kid.clone()) {
                        queue.push_back((kid.clone(), depth + 1));
                    }
                }
            }
            for edge in &node.cross_refs {
                if visited.insert(edge.target_key.clone()) {
                    queue.push_back((edge.target_key.clone(), depth + 1));
                }
            }
        }
    }
    if stale_declines > 0 {
        result.gaps.push(gap(
            "capability-tree-stale",
            format!(
                "{stale_declines} capability candidate(s) declined against live bytes; tree may be stale (first: {})",
                stale_titles.join(", ")
            ),
        ));
    }
    result.docs.truncate(CAPABILITY_TREE_MAX_CANDIDATES.max(1));
    result
}

/// Keyed read-only lane: state + workspace subtree verify, search-seeded
/// BFS with on-demand keyed/owner-scoped node fetches, live owner hashes
/// and existing projection/admission/caps. Never loads the whole snapshot.
fn collect_keyed_capability_tree_candidates(
    facade: &IndexFacade,
    settings: &Settings,
    intent: Intent,
    query: &str,
    limit: usize,
) -> CapabilityLaneResult {
    let mut result = CapabilityLaneResult::default();
    let index = facade.document_index();
    let state = match index.load_capability_tree_state() {
        Ok(Some(state)) => state,
        Ok(None) => {
            result.gaps.push(gap(
                "capability-tree-unavailable",
                "no capability tree state in the index; run an explicit index sync with the capability tree enabled".to_string(),
            ));
            return result;
        }
        Err(error) => {
            result.gaps.push(gap(
                "capability-tree-unavailable",
                format!("capability tree state unavailable: {error}"),
            ));
            return result;
        }
    };
    if state.schema_version != crate::capability_tree::CAPABILITY_TREE_SCHEMA_VERSION {
        result.gaps.push(gap(
            "capability-tree-stale",
            format!(
                "capability tree schema version {} does not match reader version {}; explicit resync required",
                state.schema_version,
                crate::capability_tree::CAPABILITY_TREE_SCHEMA_VERSION
            ),
        ));
        return result;
    }
    let Ok(Some(workspace)) =
        index.capability_node_by_key(crate::capability_tree::WORKSPACE_NODE_KEY)
    else {
        result.gaps.push(gap(
            "capability-tree-unavailable",
            "capability tree workspace root missing; explicit resync required".to_string(),
        ));
        return result;
    };
    let owner_lines: Vec<String> = state
        .owner_hashes
        .iter()
        .map(|(path, hash)| format!("{path}={hash}"))
        .collect();
    let expected_state_hash = crate::capability_tree::hash_parts(
        "capability-state",
        &[&owner_lines.join("\n"), &workspace.subtree_hash],
    );
    if expected_state_hash != state.state_hash {
        result.gaps.push(gap(
            "capability-tree-stale",
            "capability tree state hash does not match stored owners; explicit resync required"
                .to_string(),
        ));
        return result;
    }
    let terms = crate::explain::docs::required_terms(query);
    if terms.is_empty() {
        return result;
    }
    let seeds = index
        .search_capability_nodes(&terms, CAPABILITY_TREE_MAX_CANDIDATES * 2)
        .unwrap_or_default();
    if seeds.is_empty() {
        return result;
    }
    let excerpt_cap = settings.models.decision.max_excerpt_chars.max(1);
    let root = crate::query::workspace_dir(settings.workspace_root.as_deref());
    let mut cache: HashMap<String, CapabilityNode> = HashMap::new();
    for seed in seeds {
        cache.insert(seed.key.clone(), seed);
    }
    let mut owner_cache: HashMap<String, Vec<CapabilityNode>> = HashMap::new();
    let mut live_hashes: HashMap<String, Option<String>> = HashMap::new();
    let mut queue: std::collections::VecDeque<(String, usize)> =
        cache.keys().cloned().map(|key| (key, 0)).collect();
    let mut visited: HashSet<String> = cache.keys().cloned().collect();
    let mut visits = 0usize;
    let mut stale_declines = 0usize;
    let mut stale_titles: Vec<String> = Vec::new();
    let mut comment_expansions = 0usize;
    while let Some((key, depth)) = queue.pop_front() {
        if visits >= CAPABILITY_TREE_MAX_VISITS
            || result.rows.len() + result.docs.len() >= CAPABILITY_TREE_MAX_CANDIDATES.max(1)
        {
            break;
        }
        let node = match cache.get(&key) {
            Some(node) => node.clone(),
            None => match index.capability_node_by_key(&key) {
                Ok(Some(node)) => {
                    cache.insert(key.clone(), node.clone());
                    node
                }
                _ => continue,
            },
        };
        visits += 1;
        if node.kind != CapabilityNodeKind::Workspace
            && node_owner_stale(&root, &state, &node, &mut live_hashes)
        {
            stale_declines += 1;
            if stale_titles.len() < 3 {
                stale_titles.push(crate::query::citation_label(&node.file_path, &node.title));
            }
            continue;
        }
        if node.kind == CapabilityNodeKind::CommentBlock {
            if !verify_live_comment(&root, &node) {
                stale_declines += 1;
                if stale_titles.len() < 3 {
                    stale_titles.push(crate::query::citation_label(&node.file_path, &node.title));
                }
            } else if depth < CAPABILITY_TREE_MAX_DEPTH
                && comment_expansions < CAPABILITY_TREE_BRANCH_LIMIT * 4
                && let Some(parent) = &node.parent_key
                && visited.insert(parent.clone())
            {
                comment_expansions += 1;
                queue.push_back((parent.clone(), depth + 1));
            }
            continue;
        }
        let projected = project_node(
            facade,
            settings,
            &root,
            &node,
            &terms,
            intent,
            limit,
            excerpt_cap,
            &mut result,
        );
        if projected == ProjectOutcome::Stale {
            stale_declines += 1;
            if stale_titles.len() < 3 {
                stale_titles.push(crate::query::citation_label(&node.file_path, &node.title));
            }
        }
        if depth < CAPABILITY_TREE_MAX_DEPTH {
            if !node.file_path.is_empty() {
                let owner_nodes = owner_cache
                    .entry(node.file_path.clone())
                    .or_insert_with(|| {
                        index
                            .capability_nodes_for_owner(&node.file_path)
                            .unwrap_or_default()
                    });
                let kids: Vec<String> = owner_nodes
                    .iter()
                    .filter(|candidate| candidate.parent_key.as_deref() == Some(node.key.as_str()))
                    .map(|candidate| candidate.key.clone())
                    .collect();
                for kid in kids {
                    if visited.insert(kid.clone()) {
                        if let Some(child) =
                            owner_nodes.iter().find(|candidate| candidate.key == kid)
                        {
                            cache.insert(kid.clone(), child.clone());
                        }
                        queue.push_back((kid, depth + 1));
                    }
                }
            }
            for edge in &node.cross_refs {
                if visited.insert(edge.target_key.clone()) {
                    queue.push_back((edge.target_key.clone(), depth + 1));
                }
            }
        }
    }
    if stale_declines > 0 {
        result.gaps.push(gap(
            "capability-tree-stale",
            format!(
                "{stale_declines} capability candidate(s) declined against live bytes; tree may be stale (first: {})",
                stale_titles.join(", ")
            ),
        ));
    }
    result.docs.truncate(CAPABILITY_TREE_MAX_CANDIDATES.max(1));
    result
}

fn node_owner_stale(
    root: &std::path::Path,
    state: &crate::capability_tree::CapabilityTreeState,
    node: &CapabilityNode,
    cache: &mut HashMap<String, Option<String>>,
) -> bool {
    if state.owner_hashes.get(&node.file_path) != Some(&node.owner_file_hash) {
        return true;
    }
    let live = cache.entry(node.file_path.clone()).or_insert_with(|| {
        let root_canon = root.canonicalize().ok()?;
        let file_canon = root.join(&node.file_path).canonicalize().ok()?;
        if !file_canon.starts_with(&root_canon) {
            return None;
        }
        let body = std::fs::read_to_string(&file_canon).ok()?;
        Some(crate::indexing::calculate_hash(&body))
    });
    live.as_deref() != Some(node.owner_file_hash.as_str())
}

#[derive(PartialEq, Eq)]
enum ProjectOutcome {
    Projected,
    Skipped,
    Stale,
}

#[allow(clippy::too_many_arguments)]
fn project_node(
    facade: &IndexFacade,
    settings: &Settings,
    root: &std::path::Path,
    node: &CapabilityNode,
    terms: &[String],
    intent: Intent,
    limit: usize,
    excerpt_cap: usize,
    result: &mut CapabilityLaneResult,
) -> ProjectOutcome {
    match node.kind {
        CapabilityNodeKind::Section | CapabilityNodeKind::DocumentTitle => {
            project_doc_node(root, node, terms, result)
        }
        CapabilityNodeKind::Symbol => {
            project_symbol_node(facade, settings, root, node, excerpt_cap, result)
        }
        // Workspace, file, module, and comment-block nodes are traversal
        // structure only: comments never become standalone citations.
        _ => {
            let _ = (intent, limit);
            ProjectOutcome::Skipped
        }
    }
}

/// Verify one stored comment-block node against live bytes: containment
/// inside the workspace root, readable source, supported language, and
/// exact normalized text hash of the live comment group. Used only before
/// following the owner edge; comment text is never projected.
fn verify_live_comment(root: &std::path::Path, node: &CapabilityNode) -> bool {
    let Ok(root_canon) = root.canonicalize() else {
        return false;
    };
    let Ok(file_canon) = root.join(&node.file_path).canonicalize() else {
        return false;
    };
    if !file_canon.starts_with(&root_canon) {
        return false;
    }
    let Ok(body) = std::fs::read_to_string(&file_canon) else {
        return false;
    };
    let Some(extension) = std::path::Path::new(&node.file_path)
        .extension()
        .and_then(|ext| ext.to_str())
    else {
        return false;
    };
    let Some(language) = crate::parsing::Language::from_extension(extension) else {
        return false;
    };
    crate::capability_tree::comment_block_text_hash(language, &body, node.start_line, node.end_line)
        .is_some_and(|hash| hash == node.text_hash)
}

fn project_doc_node(
    root: &std::path::Path,
    node: &CapabilityNode,
    terms: &[String],
    result: &mut CapabilityLaneResult,
) -> ProjectOutcome {
    // Bodyless branch rebuilds carry no section text: traversal only.
    if node.text_excerpt.is_empty() {
        return ProjectOutcome::Skipped;
    }
    // Canonical containment: the live file must stay inside the
    // workspace root (symlink escapes decline).
    let Ok(root_canon) = root.canonicalize() else {
        return ProjectOutcome::Stale;
    };
    let Ok(file_canon) = root.join(&node.file_path).canonicalize() else {
        return ProjectOutcome::Stale;
    };
    if !file_canon.starts_with(&root_canon) {
        return ProjectOutcome::Stale;
    }
    let Ok(body) = std::fs::read_to_string(&file_canon) else {
        return ProjectOutcome::Stale;
    };
    // Exact-hash verification over the live parse, matched by full
    // heading path plus 0-based start line identity.
    let live_doc = crate::documents::tree::parse_markdown(&node.file_path, &body);
    let live_section = live_doc.sections.iter().find(|section| {
        section.heading_path == node.heading_path
            && section.start_line.saturating_sub(1) == node.start_line
    });
    let Some(live_section) = live_section else {
        // A document title with no preamble section is a traversal
        // branch, not a stale candidate.
        if node.kind == CapabilityNodeKind::DocumentTitle {
            return ProjectOutcome::Skipped;
        }
        return ProjectOutcome::Stale;
    };
    let live_hash = crate::capability_tree::text_hash(&crate::capability_tree::normalize_text(
        &live_section.text,
    ));
    if live_hash != node.text_hash {
        return ProjectOutcome::Stale;
    }
    // Served projection through the shared docs owner, matched by the
    // same full heading path plus start-line identity.
    let sections = crate::explain::docs::sections(&node.file_path, &body);
    let Some(mut section) = sections.into_iter().find(|candidate| {
        candidate.heading_path == node.heading_path
            && candidate.start_line == live_section.start_line
    }) else {
        return ProjectOutcome::Stale;
    };
    section = crate::explain::docs::frame_scored_section(&section, terms);
    if !crate::explain::docs::admits_section_policy(
        section.coverage,
        section.heading_hit,
        section.heading_focus,
        section.store_verified,
        terms,
    ) && !crate::explain::docs::qualifies(&section, terms)
    {
        return ProjectOutcome::Skipped;
    }
    if section.text.chars().count() > CAPABILITY_TREE_CANDIDATE_TEXT_CAP {
        section.text = section
            .text
            .chars()
            .take(CAPABILITY_TREE_CANDIDATE_TEXT_CAP)
            .collect();
    }
    if result.branches.len() < CAPABILITY_TREE_BRANCH_LIMIT {
        result
            .branches
            .push(crate::documents::tree::DocBranchContext {
                file: section.file.clone(),
                title: Some(section.heading.clone()),
                outline: section.heading_path.clone(),
                matched: vec![section.heading_path.join(" > ")],
            });
    }
    result.docs.push(section);
    ProjectOutcome::Projected
}

fn project_symbol_node(
    facade: &IndexFacade,
    settings: &Settings,
    root: &std::path::Path,
    node: &CapabilityNode,
    excerpt_cap: usize,
    result: &mut CapabilityLaneResult,
) -> ProjectOutcome {
    // Canonical containment: live owner bytes must stay inside root.
    let Ok(root_canon) = root.canonicalize() else {
        return ProjectOutcome::Stale;
    };
    let Ok(file_canon) = root.join(&node.file_path).canonicalize() else {
        return ProjectOutcome::Stale;
    };
    if !file_canon.starts_with(&root_canon) {
        return ProjectOutcome::Stale;
    }
    let verified = node.symbol_id_hint.and_then(|hint| {
        let symbol = facade.get_symbol(crate::SymbolId(hint))?;
        (symbol.file_path.as_ref() == node.file_path.as_str()
            && symbol.name.as_ref() == node.title.as_str()
            && symbol.range.start_line == node.start_line)
            .then_some(symbol)
    });
    let symbol = match verified {
        Some(symbol) => symbol,
        None => {
            // Fall back to the shared resolver, filtered to this file
            // and declaration line; ambiguity declines.
            let target = crate::query::resolve::SymbolTarget {
                name: Some(node.title.clone()),
                symbol_id: None,
            };
            let candidates =
                match crate::query::resolve::resolve_symbol_or_id(facade, &target, None) {
                    crate::query::resolve::SymbolResolution::Resolved { symbol, .. } => {
                        vec![symbol]
                    }
                    crate::query::resolve::SymbolResolution::Ambiguous { candidates, .. } => {
                        candidates
                    }
                    _ => Vec::new(),
                };
            let mut matches: Vec<_> = candidates
                .into_iter()
                .filter(|symbol| {
                    symbol.file_path.as_ref() == node.file_path.as_str()
                        && symbol.range.start_line == node.start_line
                })
                .collect();
            if matches.len() != 1 {
                return ProjectOutcome::Stale;
            }
            matches.remove(0)
        }
    };
    // Exact content-hash check: never project a tree node whose stored
    // symbol text no longer matches the resolved symbol.
    let live_text = crate::capability_tree::normalize_text(&format!(
        "{}\n{}",
        symbol.signature.as_deref().unwrap_or(""),
        symbol.doc_comment.as_deref().unwrap_or("")
    ));
    if crate::capability_tree::text_hash(&live_text) != node.text_hash {
        return ProjectOutcome::Stale;
    }
    let (item, citation) = item_from_symbol(settings, &symbol, Vec::new(), Vec::new(), excerpt_cap);
    if item.freshness != crate::query::Freshness::Fresh {
        return ProjectOutcome::Stale;
    }
    result.rows.push((item, citation));
    ProjectOutcome::Projected
}
