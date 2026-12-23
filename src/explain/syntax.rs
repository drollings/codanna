//! AST/syntax-tree navigation over indexed symbols.
//!
//! The parser already stores each symbol's source range and scope context;
//! this module reconstructs the containment tree deterministically from
//! those ranges (outer range contains inner range), so `explain` can walk
//! file -> namespace/type -> member -> nested declaration without a second
//! parser or persistent index. The tree is also the shape the decision/chat
//! adapter can show as hierarchy evidence.

use crate::Symbol;
use crate::config::Settings;
use crate::indexing::IndexFacade;
use crate::types::{Range, SymbolId};

use super::evidence::{Evidence, item_from_symbol};
use crate::query::Gap;

/// Maximum member rows appended for one container question.
pub const EXPLAIN_SYNTAX_MEMBERS: usize = 12;

/// One node in the syntax containment tree.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize)]
pub struct SyntaxNode {
    /// Stable symbol identity.
    pub symbol_id: u32,
    /// Declaration name.
    pub name: String,
    /// Symbol kind label (for example `Struct` or `Method`).
    pub kind: String,
    /// 0-indexed start line.
    pub start_line: u32,
    /// 0-indexed end line.
    pub end_line: u32,
    /// Nested declarations in source order.
    pub children: Vec<SyntaxNode>,
}

/// One file's syntax containment forest.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize)]
pub struct SyntaxTree {
    /// Workspace-relative file path.
    pub file: String,
    /// Top-level declarations in source order.
    pub roots: Vec<SyntaxNode>,
}

fn start_key(range: &Range) -> (u32, u16) {
    (range.start_line, range.start_column)
}

fn end_key(range: &Range) -> (u32, u16) {
    (range.end_line, range.end_column)
}

fn contains(outer: &Range, inner: &Range) -> bool {
    start_key(outer) <= start_key(inner)
        && end_key(inner) <= end_key(outer)
        && (start_key(outer) != start_key(inner) || end_key(outer) != end_key(inner))
}

/// Build the containment tree from one file's indexed symbols.
///
/// Ranges are sorted outermost-first (start ascending, end descending), so
/// a stack assigns each symbol to its nearest strictly containing parent.
/// Equal ranges cannot nest (the later symbol in deterministic id order is a
/// sibling), which prevents cycles from duplicated/overlapping parser spans.
#[must_use]
pub fn build_outline(file: &str, symbols: &[Symbol]) -> SyntaxTree {
    struct Frame<'a> {
        symbol: &'a Symbol,
        node: SyntaxNode,
    }
    let mut ordered: Vec<&Symbol> = symbols.iter().collect();
    ordered.sort_by_key(|symbol| {
        (
            symbol.range.start_line,
            symbol.range.start_column,
            std::cmp::Reverse(symbol.range.end_line),
            std::cmp::Reverse(symbol.range.end_column),
            symbol.id.value(),
        )
    });
    let mut roots: Vec<SyntaxNode> = Vec::new();
    // Stack of (symbol range, child list target node path). Rust ownership is
    // simpler with an explicit pending stack of frames; attach children when
    // a frame is popped into its parent.
    let mut stack: Vec<Frame<'_>> = Vec::new();
    for symbol in ordered {
        while let Some(top) = stack.last() {
            if contains(&top.symbol.range, &symbol.range) {
                break;
            }
            let finished = stack.pop().expect("checked non-empty");
            let node = finished.node;
            if let Some(parent) = stack.last_mut() {
                parent.node.children.push(node);
            } else {
                roots.push(node);
            }
        }
        stack.push(Frame {
            symbol,
            node: SyntaxNode {
                symbol_id: symbol.id.value(),
                name: symbol.name.to_string(),
                kind: format!("{:?}", symbol.kind),
                start_line: symbol.range.start_line,
                end_line: symbol.range.end_line,
                children: Vec::new(),
            },
        });
    }
    while let Some(finished) = stack.pop() {
        let node = finished.node;
        if let Some(parent) = stack.last_mut() {
            parent.node.children.push(node);
        } else {
            roots.push(node);
        }
    }
    SyntaxTree {
        file: file.to_string(),
        roots,
    }
}

/// Find one node by symbol id in a tree.
#[must_use]
pub fn find_node(nodes: &[SyntaxNode], symbol_id: u32) -> Option<&SyntaxNode> {
    for node in nodes {
        if node.symbol_id == symbol_id {
            return Some(node);
        }
        if let Some(found) = find_node(&node.children, symbol_id) {
            return Some(found);
        }
    }
    None
}

/// Flatten descendant ids under one anchor: direct children only, or the
/// whole subtree in pre-order when `deep` is true.
#[must_use]
pub fn descendant_ids(tree: &SyntaxTree, anchor_id: u32, deep: bool) -> Vec<u32> {
    fn collect(node: &SyntaxNode, deep: bool, out: &mut Vec<u32>) {
        for child in &node.children {
            out.push(child.symbol_id);
            if deep {
                collect(child, true, out);
            }
        }
    }
    let mut out = Vec::new();
    if let Some(node) = find_node(&tree.roots, anchor_id) {
        collect(node, deep, &mut out);
    }
    out
}

fn path_to_node(nodes: &[SyntaxNode], symbol_id: u32, path: &mut Vec<u32>) -> bool {
    for node in nodes {
        path.push(node.symbol_id);
        if node.symbol_id == symbol_id || path_to_node(&node.children, symbol_id, path) {
            return true;
        }
        path.pop();
    }
    false
}

/// Symbol-id path from a top-level root through the named node, inclusive.
/// Empty when the symbol is not in the tree.
#[must_use]
pub fn syntax_path(tree: &SyntaxTree, symbol_id: u32) -> Vec<u32> {
    let mut path = Vec::new();
    if path_to_node(&tree.roots, symbol_id, &mut path) {
        path
    } else {
        Vec::new()
    }
}

/// Symbol-kind path matching [`syntax_path`] (for example
/// `["Module", "Struct", "Field"]`). Empty when the node is absent.
#[must_use]
pub fn syntax_kind_path(tree: &SyntaxTree, symbol_id: u32) -> Vec<String> {
    syntax_path(tree, symbol_id)
        .into_iter()
        .filter_map(|id| find_node(&tree.roots, id).map(|node| node.kind.clone()))
        .collect()
}

/// Nearest enclosing syntax scope id (parent node), or `None` for roots
/// and absent symbols.
#[must_use]
pub fn syntax_scope(tree: &SyntaxTree, symbol_id: u32) -> Option<u32> {
    let path = syntax_path(tree, symbol_id);
    match path.len() {
        0 | 1 => None,
        len => path.get(len.saturating_sub(2)).copied(),
    }
}

/// Descendant/member ids for one symbol from both range containment and
/// parser `Defines` edges (which connect out-of-line methods and members).
/// One deterministic owner shared by member expansion and navigation tests.
#[must_use]
pub fn member_ids(facade: &IndexFacade, anchor: SymbolId, deep: bool) -> Vec<u32> {
    let Some(anchor_symbol) = facade.get_symbol(anchor) else {
        return Vec::new();
    };
    let symbols = facade.get_symbols_by_file(anchor_symbol.file_id);
    if symbols.len() < 2 {
        return Vec::new();
    }
    let file = anchor_symbol.file_path.to_string();
    let tree = build_outline(&file, &symbols);
    let mut ids = descendant_ids(&tree, anchor.value(), deep);
    let mut visited = std::collections::HashSet::new();
    visited.insert(anchor.value());
    for id in &ids {
        visited.insert(*id);
    }
    let mut linked = Vec::new();
    let mut queue = std::collections::VecDeque::new();
    queue.push_back(anchor.value());
    while let Some(current) = queue.pop_front() {
        let Some(current_id) = SymbolId::new(current) else {
            continue;
        };
        let Some(mut defined) = facade
            .get_dependencies(current_id)
            .remove(&crate::relationship::RelationKind::Defines)
        else {
            continue;
        };
        defined.sort_by_key(|symbol| {
            (
                symbol.range.start_line,
                symbol.range.start_column,
                symbol.id.value(),
            )
        });
        for symbol in defined {
            if !visited.insert(symbol.id.value()) {
                continue;
            }
            linked.push(symbol.id.value());
            if deep {
                queue.push_back(symbol.id.value());
            }
        }
    }
    for id in linked {
        if !ids.contains(&id) {
            ids.push(id);
        }
    }
    ids
}

/// Reorder a file-scope evidence list into syntax pre-order when the query
/// asks for an outline/tree. Citations travel in lockstep; unknown ids keep
/// their relative tail order. No-op for any other scope or cue.
pub fn reorder_file_outline(
    facade: &IndexFacade,
    config: &Settings,
    query: &str,
    evidence: &mut Evidence,
) {
    if !config.recall.syntax_navigation
        || evidence.scope != "file"
        || !wants_deep_outline(query)
        || evidence.items.is_empty()
    {
        return;
    }
    if evidence.items.len() != evidence.citations.len() {
        return;
    }
    let file = evidence.items[0].file.clone();
    let Some(file_id) = facade.get_file_id_for_path(&file) else {
        return;
    };
    let symbols = facade.get_symbols_by_file(file_id);
    let tree = build_outline(&file, &symbols);
    let mut order = Vec::new();
    fn walk(nodes: &[SyntaxNode], out: &mut Vec<u32>) {
        for node in nodes {
            out.push(node.symbol_id);
            walk(&node.children, out);
        }
    }
    walk(&tree.roots, &mut order);
    let items = std::mem::take(&mut evidence.items);
    let citations = std::mem::take(&mut evidence.citations);
    let mut indexed: Vec<(
        usize,
        usize,
        crate::explain::evidence::EvidenceItem,
        crate::query::Citation,
    )> = items
        .into_iter()
        .zip(citations)
        .enumerate()
        .map(|(index, (item, citation))| {
            let position = order
                .iter()
                .position(|id| *id == item.symbol_id)
                .unwrap_or(usize::MAX);
            (position, index, item, citation)
        })
        .collect();
    indexed.sort_by_key(|(position, index, _, _)| (*position, *index));
    for (_, _, item, citation) in indexed {
        evidence.items.push(item);
        evidence.citations.push(citation);
    }
}

/// True when a natural-language query asks for member/structure navigation
/// rather than only a symbol definition or mechanism. Pure cue check over
/// whole lowercased words; never a domain-specific phrase list.
#[must_use]
pub fn wants_members(query: &str) -> bool {
    let lower = query.to_lowercase();
    lower
        .split(|ch: char| !ch.is_alphanumeric() && ch != '_')
        .filter(|word| !word.is_empty())
        .any(|word| {
            matches!(
                word,
                "member"
                    | "members"
                    | "field"
                    | "fields"
                    | "variant"
                    | "variants"
                    | "method"
                    | "methods"
                    | "children"
                    | "child"
                    | "contains"
                    | "contain"
                    | "inside"
                    | "subtree"
                    | "outline"
                    | "syntax"
                    | "ast"
                    | "structure"
                    | "layout"
                    | "declares"
                    | "declarations"
            )
        })
}

/// True when the query asks for a wider outline/subtree rather than just
/// direct members.
#[must_use]
pub fn wants_deep_outline(query: &str) -> bool {
    let lower = query.to_lowercase();
    lower
        .split(|ch: char| !ch.is_alphanumeric() && ch != '_')
        .filter(|word| !word.is_empty())
        .any(|word| {
            matches!(
                word,
                "subtree" | "outline" | "syntax" | "ast" | "structure" | "tree"
            )
        })
}

/// Expand a resolved container anchor with its syntax children as verified
/// evidence rows. Bounded by the remaining serving budget and a member cap;
/// every omitted child is named with a gap. No new index read beyond the
/// anchor's own file symbol list.
pub fn expand_members(
    facade: &IndexFacade,
    config: &Settings,
    query: &str,
    limit: usize,
    excerpt_cap: usize,
    evidence: &mut Evidence,
) {
    if !config.recall.syntax_navigation
        || evidence.scope != "single-symbol"
        || !wants_members(query)
    {
        return;
    }
    let Some(anchor) = evidence.items.first() else {
        return;
    };
    let Some(anchor_id) = SymbolId::new(anchor.symbol_id) else {
        return;
    };
    let deep = wants_deep_outline(query);
    let ids = member_ids(facade, anchor_id, deep)
        .into_iter()
        .filter(|id| !evidence.items.iter().any(|item| item.symbol_id == *id))
        .collect::<Vec<_>>();
    if ids.is_empty() {
        return;
    }
    let budget = limit
        .saturating_sub(evidence.items.len())
        .min(EXPLAIN_SYNTAX_MEMBERS);
    let served: std::collections::HashSet<u32> =
        evidence.items.iter().map(|item| item.symbol_id).collect();
    let mut added = 0usize;
    for id in ids {
        if served.contains(&id) {
            continue;
        }
        if added >= budget {
            break;
        }
        let Some(symbol_id) = SymbolId::new(id) else {
            continue;
        };
        let Some(symbol) = facade.get_symbol(symbol_id) else {
            continue;
        };
        let (item, citation) =
            item_from_symbol(config, &symbol, Vec::new(), Vec::new(), excerpt_cap);
        evidence.citations.push(citation);
        evidence.items.push(item);
        added += 1;
    }
    if added > 0 && evidence.items.len() >= limit.max(1) {
        evidence.gaps.push(Gap {
            kind: "syntax-members-capped".into(),
            detail: format!(
                "AST member expansion filled the serving budget ({added} added); remaining members omitted"
            ),
        });
    }
}
