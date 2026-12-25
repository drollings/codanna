//! Comment/documentation capability tree: pure model, builders, and
//! hashing over live workspace inputs.
//!
//! A strict single-parent containment tree (workspace -> documents and
//! files -> modules/sections -> symbols/comments) with cross-references
//! stored as edges, never as extra parents. Node identity is derived
//! from canonical path, heading/scope path, name, kind, and a same-key
//! occurrence ordinal — never from mutable index symbol ids (an id is
//! kept only as a per-build hint). Hashes use the one shared
//! `calculate_hash` owner with length-prefixed frames. This module is
//! pure: no I/O, no index handles, no writes; callers supply live bytes
//! and parsed symbols.

use std::collections::{BTreeMap, HashMap, HashSet};

use serde::{Deserialize, Serialize};

use crate::Symbol;
use crate::indexing::calculate_hash;
use crate::parsing::comments::{CommentSpan, extract_comment_spans};
use crate::parsing::language::Language;
use crate::purpose::purpose_text;

/// Current capability-tree payload schema version. Bump whenever the
/// builder's node construction changes shape: sync treats a mismatched
/// stored version as no usable previous build and rebuilds fully,
/// instead of reusing retained nodes from the older builder.
pub const CAPABILITY_TREE_SCHEMA_VERSION: u32 = 2;
/// Stable key of the single workspace root node.
pub const WORKSPACE_NODE_KEY: &str = "workspace";
/// Char cap for stored node excerpts (reference resolution input).
const EXCERPT_CHARS: usize = 4_000;

/// Length-prefixed multi-part hash over the shared hash owner: each
/// part is framed as `{len}:{bytes}` under a domain prefix, so segment
/// boundaries can never bleed into one another.
#[must_use]
pub fn hash_parts(domain: &str, parts: &[&str]) -> String {
    let mut framed = String::from(domain);
    framed.push('\n');
    for part in parts {
        framed.push_str(&part.len().to_string());
        framed.push(':');
        framed.push_str(part);
        framed.push('\n');
    }
    calculate_hash(&framed)
}

/// Normalized text hash: line-trimmed text under the text domain.
#[must_use]
pub fn text_hash(normalized: &str) -> String {
    hash_parts("capability-text", &[normalized])
}

/// Normalize text for hashing/summaries: trailing whitespace trimmed
/// per line, overall leading/trailing blank lines removed. Internal
/// whitespace changes still change the hash.
#[must_use]
pub fn normalize_text(text: &str) -> String {
    text.lines()
        .map(str::trim_end)
        .collect::<Vec<_>>()
        .join("\n")
        .trim()
        .to_string()
}

fn excerpt(text: &str) -> String {
    text.chars().take(EXCERPT_CHARS).collect()
}

fn summarize(text: &str) -> String {
    purpose_text(text).unwrap_or_default()
}

/// Stable node identity wrapper.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(transparent)]
pub struct CapabilityNodeKey(pub String);

impl std::fmt::Display for CapabilityNodeKey {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

impl AsRef<str> for CapabilityNodeKey {
    fn as_ref(&self) -> &str {
        &self.0
    }
}

/// Closed node-kind vocabulary (kebab-case in payloads).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum CapabilityNodeKind {
    /// Workspace root.
    Workspace,
    /// Markdown document title branch.
    DocumentTitle,
    /// Markdown section (including rebuilt bodyless branches).
    Section,
    /// Source file.
    File,
    /// Code module (path prefix chain).
    Module,
    /// Code symbol.
    Symbol,
    /// Grouped comment block.
    CommentBlock,
}

impl CapabilityNodeKind {
    /// Stable kebab-case name.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Workspace => "workspace",
            Self::DocumentTitle => "document-title",
            Self::Section => "section",
            Self::File => "file",
            Self::Module => "module",
            Self::Symbol => "symbol",
            Self::CommentBlock => "comment-block",
        }
    }
}

/// Cross-reference edge kinds (edges never act as parents).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum CapabilityEdgeKind {
    /// Documentation section linking to code or another document.
    DocLink,
    /// Documentation reference resolving to a code node.
    CodeRef,
    /// Related-node link (e.g. workspace to README).
    Related,
}

/// One cross-reference edge from a node to another node key.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CapabilityEdge {
    /// Edge classification.
    pub kind: CapabilityEdgeKind,
    /// Target node key.
    pub target_key: String,
    /// Reference text as written at the source.
    pub detail: String,
}

/// One capability-tree node. Lines are 0-based. `symbol_id_hint` is a
/// per-build lookup hint only, never durable identity.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CapabilityNode {
    /// Stable content-derived node key.
    pub key: String,
    /// Single containment parent, when not the workspace root.
    pub parent_key: Option<String>,
    /// Node kind.
    pub kind: CapabilityNodeKind,
    /// Display title (heading, symbol name, module segment, file path).
    pub title: String,
    /// Canonical workspace-relative owner path.
    pub file_path: String,
    /// Full heading path for doc nodes; empty for code nodes.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub heading_path: Vec<String>,
    /// Qualified module/scope for code nodes.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub qualified_scope: Option<String>,
    /// 0-based first line.
    pub start_line: u32,
    /// 0-based last line.
    pub end_line: u32,
    /// Byte range in the owner source.
    pub byte_range: (usize, usize),
    /// Hash of normalized node text.
    pub text_hash: String,
    /// Hash over own fields plus ordered child subtree hashes.
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub subtree_hash: String,
    /// First-sentence summary, capped at the purpose text cap.
    pub summary: String,
    /// Bounded normalized text excerpt.
    pub text_excerpt: String,
    /// Resolved doc-link target keys (mirrors `cross_refs` for doc edges).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub doc_links: Vec<String>,
    /// Cross-reference edges (never parents).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub cross_refs: Vec<CapabilityEdge>,
    /// Per-build symbol lookup hint, verified before use.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub symbol_id_hint: Option<u32>,
    /// Owner file hash at build time (freshness comparison input).
    pub owner_file_hash: String,
}

/// Persisted tree state: owner hashes plus the aggregate state hash.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CapabilityTreeState {
    /// Payload schema version.
    pub schema_version: u32,
    /// Monotonic build generation.
    pub generation: u64,
    /// Owner path to source hash at build time, sorted by path.
    pub owner_hashes: BTreeMap<String, String>,
    /// Aggregate hash over owner hashes and the workspace subtree.
    pub state_hash: String,
}

/// One built tree: canonically ordered nodes plus persisted state.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CapabilityTreeBuild {
    /// Nodes in canonical (file, line, kind, title, key) order.
    pub nodes: Vec<CapabilityNode>,
    /// Persisted state for this build.
    pub state: CapabilityTreeState,
}

/// One code-file owner input: live text plus already-parsed symbols.
#[derive(Debug, Clone)]
pub struct CodeFileInput {
    /// Canonical workspace-relative path.
    pub file_path: String,
    /// Language for comment extraction.
    pub language: Language,
    /// Exact live source text.
    pub source_text: String,
    /// Symbols parsed from this file (any order; builders sort).
    pub symbols: Vec<Symbol>,
}

/// One owner whose nodes are built independently: a Markdown document
/// or a code file. Incremental updates rebuild only changed owners.
#[derive(Debug, Clone)]
pub enum TreeOwnerInput {
    /// Live Markdown document.
    Markdown {
        /// Canonical workspace-relative path.
        file_path: String,
        /// Exact live body.
        body: String,
    },
    /// Live code file with its parsed symbols.
    Code(CodeFileInput),
}

impl TreeOwnerInput {
    /// Canonical owner path.
    #[must_use]
    pub fn file_path(&self) -> &str {
        match self {
            Self::Markdown { file_path, .. } => file_path,
            Self::Code(code) => &code.file_path,
        }
    }

    /// Owner source hash over exact live bytes.
    #[must_use]
    pub fn owner_hash(&self) -> String {
        match self {
            Self::Markdown { body, .. } => calculate_hash(body),
            Self::Code(code) => calculate_hash(&code.source_text),
        }
    }
}

fn node_key(
    file: &str,
    kind: CapabilityNodeKind,
    scope: &str,
    name: &str,
    ordinal: usize,
) -> String {
    hash_parts(
        "capability-node",
        &[file, kind.as_str(), scope, name, &ordinal.to_string()],
    )
}

fn workspace_node(owner_hash: String) -> CapabilityNode {
    CapabilityNode {
        key: WORKSPACE_NODE_KEY.to_string(),
        parent_key: None,
        kind: CapabilityNodeKind::Workspace,
        title: "workspace".to_string(),
        file_path: String::new(),
        heading_path: Vec::new(),
        qualified_scope: None,
        start_line: 0,
        end_line: 0,
        byte_range: (0, 0),
        text_hash: text_hash(""),
        subtree_hash: String::new(),
        summary: String::new(),
        text_excerpt: String::new(),
        doc_links: Vec::new(),
        cross_refs: Vec::new(),
        symbol_id_hint: None,
        owner_file_hash: owner_hash,
    }
}

fn build_markdown_nodes(file_path: &str, body: &str, owner_hash: &str) -> Vec<CapabilityNode> {
    let doc = crate::documents::tree::parse_markdown(file_path, body);
    let title = doc.title.clone().unwrap_or_else(|| {
        file_path
            .rsplit('/')
            .next()
            .unwrap_or(file_path)
            .to_string()
    });
    let mut nodes: Vec<CapabilityNode> = Vec::new();
    let title_key = node_key(file_path, CapabilityNodeKind::DocumentTitle, "", &title, 0);
    let (title_start, title_end) = doc
        .sections
        .first()
        .map(|first| {
            (
                first.start_line.saturating_sub(1),
                first.end_line.saturating_sub(1),
            )
        })
        .unwrap_or((0, 0));
    nodes.push(CapabilityNode {
        key: title_key.clone(),
        parent_key: Some(WORKSPACE_NODE_KEY.to_string()),
        kind: CapabilityNodeKind::DocumentTitle,
        title: title.clone(),
        file_path: file_path.to_string(),
        heading_path: Vec::new(),
        qualified_scope: None,
        start_line: title_start,
        end_line: title_end,
        byte_range: (0, 0),
        text_hash: text_hash(&title),
        subtree_hash: String::new(),
        summary: summarize(&title),
        text_excerpt: excerpt(&title),
        doc_links: Vec::new(),
        cross_refs: Vec::new(),
        symbol_id_hint: None,
        owner_file_hash: owner_hash.to_string(),
    });

    // Span union per heading-path prefix, for bodyless branch nodes.
    let mut prefix_spans: HashMap<Vec<String>, (u32, u32)> = HashMap::new();
    for section in &doc.sections {
        for len in 1..section.heading_path.len() {
            let prefix = section.heading_path[..len].to_vec();
            let entry = prefix_spans.entry(prefix).or_insert((
                section.start_line.saturating_sub(1),
                section.end_line.saturating_sub(1),
            ));
            entry.0 = entry.0.min(section.start_line.saturating_sub(1));
            entry.1 = entry.1.max(section.end_line.saturating_sub(1));
        }
    }

    let mut path_keys: HashMap<Vec<String>, String> = HashMap::new();
    let mut path_ordinals: HashMap<String, usize> = HashMap::new();
    let ensure_branch = |prefix: &[String],
                         nodes: &mut Vec<CapabilityNode>,
                         path_keys: &mut HashMap<Vec<String>, String>,
                         path_ordinals: &mut HashMap<String, usize>|
     -> String {
        if let Some(key) = path_keys.get(prefix) {
            return key.clone();
        }
        let ordinal_key = prefix.join("\u{1f}");
        let ordinal = *path_ordinals.get(&ordinal_key).unwrap_or(&0);
        path_ordinals.insert(ordinal_key, ordinal + 1);
        let heading = prefix.last().cloned().unwrap_or_default();
        let key = node_key(
            file_path,
            CapabilityNodeKind::Section,
            &prefix[..prefix.len().saturating_sub(1)].join(" > "),
            &heading,
            ordinal,
        );
        let parent_key = if prefix.len() <= 1 {
            title_key.clone()
        } else {
            path_keys
                .get(&prefix[..prefix.len() - 1].to_vec())
                .cloned()
                .unwrap_or_else(|| title_key.clone())
        };
        let (start_line, end_line) = prefix_spans.get(prefix).copied().unwrap_or((0, 0));
        nodes.push(CapabilityNode {
            key: key.clone(),
            parent_key: Some(parent_key),
            kind: CapabilityNodeKind::Section,
            title: heading.clone(),
            file_path: file_path.to_string(),
            heading_path: prefix.to_vec(),
            qualified_scope: None,
            start_line,
            end_line,
            byte_range: (0, 0),
            text_hash: text_hash(""),
            subtree_hash: String::new(),
            summary: summarize(&heading),
            text_excerpt: String::new(),
            doc_links: Vec::new(),
            cross_refs: Vec::new(),
            symbol_id_hint: None,
            owner_file_hash: owner_hash.to_string(),
        });
        path_keys.insert(prefix.to_vec(), key.clone());
        key
    };

    for section in &doc.sections {
        // Rebuild every bodyless ancestor branch first.
        for len in 1..section.heading_path.len() {
            let prefix = section.heading_path[..len].to_vec();
            ensure_branch(&prefix, &mut nodes, &mut path_keys, &mut path_ordinals);
        }
        let ordinal_key = section.heading_path.join("\u{1f}");
        let ordinal = *path_ordinals.get(&ordinal_key).unwrap_or(&0);
        path_ordinals.insert(ordinal_key, ordinal + 1);
        let parent_scope = if section.heading_path.len() <= 1 {
            String::new()
        } else {
            section.heading_path[..section.heading_path.len() - 1].join(" > ")
        };
        let key = node_key(
            file_path,
            CapabilityNodeKind::Section,
            &parent_scope,
            &section.heading,
            ordinal,
        );
        let parent_key = if section.heading_path.len() <= 1 {
            title_key.clone()
        } else {
            path_keys
                .get(&section.heading_path[..section.heading_path.len() - 1])
                .cloned()
                .unwrap_or_else(|| title_key.clone())
        };
        let normalized = normalize_text(&section.text);
        path_keys
            .entry(section.heading_path.clone())
            .or_insert_with(|| key.clone());
        nodes.push(CapabilityNode {
            key,
            parent_key: Some(parent_key),
            kind: CapabilityNodeKind::Section,
            title: section.heading.clone(),
            file_path: file_path.to_string(),
            heading_path: section.heading_path.clone(),
            qualified_scope: None,
            start_line: section.start_line.saturating_sub(1),
            end_line: section.end_line.saturating_sub(1),
            byte_range: section.byte_range,
            text_hash: text_hash(&normalized),
            subtree_hash: String::new(),
            summary: summarize(&normalized),
            text_excerpt: excerpt(&normalized),
            doc_links: Vec::new(),
            cross_refs: Vec::new(),
            symbol_id_hint: None,
            owner_file_hash: owner_hash.to_string(),
        });
    }
    nodes
}

fn module_chain(module_path: &str) -> Vec<String> {
    let mut prefixes = Vec::new();
    let mut current = String::new();
    for segment in module_path.split("::") {
        for sub in segment.split('.') {
            if sub.is_empty() {
                continue;
            }
            if !current.is_empty() {
                current.push_str("::");
            }
            current.push_str(sub);
            prefixes.push(current.clone());
        }
    }
    prefixes
}

fn grouped_comments(spans: &[CommentSpan]) -> Vec<Vec<CommentSpan>> {
    let mut groups: Vec<Vec<CommentSpan>> = Vec::new();
    for span in spans {
        match groups.last_mut() {
            Some(group) if span.start_line <= group.last().expect("non-empty").end_line + 2 => {
                group.push(span.clone());
            }
            _ => groups.push(vec![span.clone()]),
        }
    }
    groups
}

fn grouped_comment_text(group: &[CommentSpan]) -> String {
    normalize_text(
        &group
            .iter()
            .map(|span| span.normalized_text.as_str())
            .collect::<Vec<_>>()
            .join("\n"),
    )
}

/// Recompute the normalized text hash of the live comment group starting
/// at `start_line` and ending at `end_line`, using the exact grouping and
/// normalization the builder used. `None` when live bytes no longer
/// contain that group (moved, removed, or unsupported language).
#[must_use]
pub fn comment_block_text_hash(
    language: Language,
    source: &str,
    start_line: u32,
    end_line: u32,
) -> Option<String> {
    let spans = extract_comment_spans(language, source);
    for group in grouped_comments(&spans) {
        let first = group.first()?;
        let last = group.last()?;
        if first.start_line == start_line && last.end_line == end_line {
            return Some(text_hash(&grouped_comment_text(&group)));
        }
    }
    None
}

fn build_code_nodes(code: &CodeFileInput, owner_hash: &str) -> Vec<CapabilityNode> {
    let mut nodes: Vec<CapabilityNode> = Vec::new();
    let file_key = node_key(&code.file_path, CapabilityNodeKind::File, "", "", 0);
    let file_end = code
        .symbols
        .iter()
        .map(|symbol| symbol.range.end_line)
        .max()
        .unwrap_or(0);
    nodes.push(CapabilityNode {
        key: file_key.clone(),
        parent_key: Some(WORKSPACE_NODE_KEY.to_string()),
        kind: CapabilityNodeKind::File,
        title: code.file_path.clone(),
        file_path: code.file_path.clone(),
        heading_path: Vec::new(),
        qualified_scope: None,
        start_line: 0,
        end_line: file_end,
        byte_range: (0, code.source_text.len()),
        text_hash: text_hash(&code.file_path),
        subtree_hash: String::new(),
        summary: summarize(&code.file_path),
        text_excerpt: String::new(),
        doc_links: Vec::new(),
        cross_refs: Vec::new(),
        symbol_id_hint: None,
        owner_file_hash: owner_hash.to_string(),
    });

    // Module prefix nodes.
    let mut module_keys: HashMap<String, String> = HashMap::new();
    let mut module_paths: Vec<String> = code
        .symbols
        .iter()
        .filter_map(|symbol| symbol.module_path.as_deref())
        .flat_map(module_chain)
        .collect();
    module_paths.sort();
    module_paths.dedup();
    for module_path in &module_paths {
        let segments = module_chain(module_path);
        let mut parent_key = file_key.clone();
        for prefix in &segments {
            if let Some(existing) = module_keys.get(prefix) {
                parent_key = existing.clone();
                continue;
            }
            let segment = prefix.rsplit("::").next().unwrap_or(prefix).to_string();
            let key = node_key(
                &code.file_path,
                CapabilityNodeKind::Module,
                prefix.rsplit_once("::").map_or("", |(head, _)| head),
                &segment,
                0,
            );
            let (start_line, end_line) = code
                .symbols
                .iter()
                .filter(|symbol| {
                    symbol.module_path.as_deref().is_some_and(|path| {
                        path == prefix || path.starts_with(&format!("{prefix}::"))
                    })
                })
                .fold((u32::MAX, 0u32), |acc, symbol| {
                    (
                        acc.0.min(symbol.range.start_line),
                        acc.1.max(symbol.range.end_line),
                    )
                });
            nodes.push(CapabilityNode {
                key: key.clone(),
                parent_key: Some(parent_key.clone()),
                kind: CapabilityNodeKind::Module,
                title: segment.clone(),
                file_path: code.file_path.clone(),
                heading_path: Vec::new(),
                qualified_scope: Some(prefix.clone()),
                start_line: if start_line == u32::MAX {
                    0
                } else {
                    start_line
                },
                end_line,
                byte_range: (0, 0),
                text_hash: text_hash(prefix),
                subtree_hash: String::new(),
                summary: summarize(&segment),
                text_excerpt: String::new(),
                doc_links: Vec::new(),
                cross_refs: Vec::new(),
                symbol_id_hint: None,
                owner_file_hash: owner_hash.to_string(),
            });
            module_keys.insert(prefix.clone(), key.clone());
            parent_key = key;
        }
    }

    // Symbols in deterministic source order (never index-id order).
    let mut symbols: Vec<&Symbol> = code.symbols.iter().collect();
    symbols.sort_by(|a, b| {
        (a.range.start_line, a.range.start_column, a.name.to_string())
            .cmp(&(b.range.start_line, b.range.start_column, b.name.to_string()))
            .then_with(|| format!("{:?}", a.kind).cmp(&format!("{:?}", b.kind)))
    });
    let mut symbol_ordinals: HashMap<String, usize> = HashMap::new();
    let mut symbol_nodes: Vec<(String, &Symbol)> = Vec::new();
    for symbol in &symbols {
        // Module declarations are represented by module nodes; the
        // pipeline index does not store them as symbols, so a symbol
        // node for one could never verify at read time.
        if symbol.kind == crate::SymbolKind::Module {
            continue;
        }
        let scope = symbol.module_path.as_deref().unwrap_or("");
        let kind_name = format!("{:?}", symbol.kind);
        let ordinal_key = format!("{scope}\u{1f}{}\u{1f}{kind_name}", symbol.name);
        let ordinal = *symbol_ordinals.get(&ordinal_key).unwrap_or(&0);
        symbol_ordinals.insert(ordinal_key, ordinal + 1);
        let key = node_key(
            &code.file_path,
            CapabilityNodeKind::Symbol,
            scope,
            &symbol.name,
            ordinal,
        );
        let parent_key = if scope.is_empty() {
            file_key.clone()
        } else {
            module_keys
                .get(scope)
                .cloned()
                .unwrap_or_else(|| file_key.clone())
        };
        let doc = symbol.doc_comment.as_deref().unwrap_or("");
        let signature = symbol.signature.as_deref().unwrap_or("");
        let text = normalize_text(&format!("{signature}\n{doc}"));
        nodes.push(CapabilityNode {
            key: key.clone(),
            parent_key: Some(parent_key),
            kind: CapabilityNodeKind::Symbol,
            title: symbol.name.to_string(),
            file_path: code.file_path.clone(),
            heading_path: Vec::new(),
            qualified_scope: (!scope.is_empty()).then(|| scope.to_string()),
            start_line: symbol.range.start_line,
            end_line: symbol.range.end_line,
            byte_range: (0, 0),
            text_hash: text_hash(&text),
            subtree_hash: String::new(),
            summary: summarize(doc).if_empty(summarize(signature)),
            text_excerpt: excerpt(&text),
            doc_links: Vec::new(),
            cross_refs: Vec::new(),
            symbol_id_hint: Some(symbol.id.value()),
            owner_file_hash: owner_hash.to_string(),
        });
        symbol_nodes.push((key, symbol));
    }

    // Comment blocks attach to the owning symbol when one contains or
    // immediately precedes the block; otherwise to module/file.
    let spans = extract_comment_spans(code.language, &code.source_text);
    for group in grouped_comments(&spans) {
        let first = group.first().expect("non-empty group");
        let last = group.last().expect("non-empty group");
        let text = grouped_comment_text(&group);
        // Doc comments precede their declaration: prefer the containing
        // symbol, then the next declaration, then the preceding one.
        let owner = symbol_nodes
            .iter()
            .find(|(_, symbol)| {
                symbol.range.start_line <= first.start_line
                    && first.start_line <= symbol.range.end_line
            })
            .or_else(|| {
                symbol_nodes
                    .iter()
                    .find(|(_, symbol)| symbol.range.start_line >= first.start_line)
            })
            .or_else(|| {
                symbol_nodes
                    .iter()
                    .rev()
                    .find(|(_, symbol)| symbol.range.start_line <= first.start_line)
            });
        let (parent_key, scope) = match owner {
            Some((key, symbol)) => (
                key.clone(),
                symbol.module_path.as_deref().unwrap_or("").to_string(),
            ),
            None => (file_key.clone(), String::new()),
        };
        let title: String = text.chars().take(80).collect();
        let key = node_key(
            &code.file_path,
            CapabilityNodeKind::CommentBlock,
            &scope,
            &first.start_line.to_string(),
            0,
        );
        nodes.push(CapabilityNode {
            key,
            parent_key: Some(parent_key),
            kind: CapabilityNodeKind::CommentBlock,
            title,
            file_path: code.file_path.clone(),
            heading_path: Vec::new(),
            qualified_scope: (!scope.is_empty()).then_some(scope),
            start_line: first.start_line,
            end_line: last.end_line,
            byte_range: (first.start_byte, last.end_byte),
            text_hash: text_hash(&text),
            subtree_hash: String::new(),
            summary: summarize(&text),
            text_excerpt: excerpt(&text),
            doc_links: Vec::new(),
            cross_refs: Vec::new(),
            symbol_id_hint: owner.map(|(_, symbol)| symbol.id.value()),
            owner_file_hash: owner_hash.to_string(),
        });
    }
    nodes
}

trait IfEmpty {
    fn if_empty(self, fallback: String) -> String;
}

impl IfEmpty for String {
    fn if_empty(self, fallback: String) -> String {
        if self.is_empty() { fallback } else { self }
    }
}

fn build_owner_nodes(input: &TreeOwnerInput) -> Vec<CapabilityNode> {
    let owner_hash = input.owner_hash();
    match input {
        TreeOwnerInput::Markdown { file_path, body } => {
            build_markdown_nodes(file_path, body, &owner_hash)
        }
        TreeOwnerInput::Code(code) => build_code_nodes(code, &owner_hash),
    }
}

fn canonical_order(nodes: &mut [CapabilityNode]) {
    nodes.sort_by(|a, b| {
        (
            a.file_path.as_str(),
            a.start_line,
            a.kind.as_str(),
            a.title.as_str(),
            a.key.as_str(),
        )
            .cmp(&(
                b.file_path.as_str(),
                b.start_line,
                b.kind.as_str(),
                b.title.as_str(),
                b.key.as_str(),
            ))
    });
}

/// Resolve doc cross-references over stored excerpts and link the
/// workspace root to any README document node.
fn resolve_cross_refs(nodes: &mut [CapabilityNode]) {
    let mut by_file: HashMap<String, String> = HashMap::new();
    let mut symbols_by_name: HashMap<String, Vec<usize>> = HashMap::new();
    let mut readme_key: Option<String> = None;
    for (index, node) in nodes.iter().enumerate() {
        match node.kind {
            CapabilityNodeKind::File | CapabilityNodeKind::DocumentTitle => {
                by_file
                    .entry(node.file_path.clone())
                    .or_insert_with(|| node.key.clone());
                let base = node.file_path.rsplit('/').next().unwrap_or("");
                if base.eq_ignore_ascii_case("readme.md") || base.eq_ignore_ascii_case("readme") {
                    readme_key.get_or_insert_with(|| node.key.clone());
                }
            }
            CapabilityNodeKind::Symbol => {
                symbols_by_name
                    .entry(node.title.clone())
                    .or_default()
                    .push(index);
            }
            _ => {}
        }
    }
    let file_key_for = |nodes: &[CapabilityNode], requested: &str| -> Option<String> {
        let requested = requested.replace('\\', "/");
        let requested = requested
            .strip_prefix("./")
            .unwrap_or(&requested)
            .to_string();
        nodes
            .iter()
            .find(|node| {
                matches!(
                    node.kind,
                    CapabilityNodeKind::File | CapabilityNodeKind::DocumentTitle
                ) && (node.file_path == requested
                    || node.file_path.ends_with(&format!("/{requested}")))
            })
            .map(|node| node.key.clone())
            .or_else(|| {
                nodes
                    .iter()
                    .find(|node| {
                        matches!(
                            node.kind,
                            CapabilityNodeKind::File | CapabilityNodeKind::DocumentTitle
                        ) && !requested.contains('/')
                            && node
                                .file_path
                                .rsplit('/')
                                .next()
                                .is_some_and(|base| base == requested)
                    })
                    .map(|node| node.key.clone())
            })
    };
    let _ = &by_file;

    let mut additions: HashMap<String, Vec<CapabilityEdge>> = HashMap::new();
    for node in nodes.iter() {
        if !matches!(
            node.kind,
            CapabilityNodeKind::Section | CapabilityNodeKind::DocumentTitle
        ) {
            continue;
        }
        for reference in crate::query::references::parse_code_references(&node.text_excerpt) {
            if let Some(target) =
                resolve_reference(nodes, &symbols_by_name, &file_key_for, &reference)
            {
                additions
                    .entry(node.key.clone())
                    .or_default()
                    .push(CapabilityEdge {
                        kind: CapabilityEdgeKind::CodeRef,
                        target_key: target,
                        detail: reference.text.clone(),
                    });
            }
        }
    }
    for node in nodes.iter_mut() {
        if let Some(edges) = additions.remove(&node.key) {
            for edge in edges {
                if !node.doc_links.contains(&edge.target_key) {
                    node.doc_links.push(edge.target_key.clone());
                }
                if !node.cross_refs.contains(&edge) {
                    node.cross_refs.push(edge);
                }
            }
            node.doc_links.sort();
            node.doc_links.dedup();
        }
    }
    if let Some(readme) = readme_key {
        if let Some(root) = nodes.iter_mut().find(|node| node.key == WORKSPACE_NODE_KEY) {
            let edge = CapabilityEdge {
                kind: CapabilityEdgeKind::Related,
                target_key: readme,
                detail: "README.md".to_string(),
            };
            if !root.cross_refs.contains(&edge) {
                root.cross_refs.push(edge);
            }
        }
    }
}

fn resolve_reference(
    nodes: &[CapabilityNode],
    symbols_by_name: &HashMap<String, Vec<usize>>,
    file_key_for: &dyn Fn(&[CapabilityNode], &str) -> Option<String>,
    reference: &crate::query::references::CodeReference,
) -> Option<String> {
    use crate::query::references::CodeReferenceKind;
    match reference.kind {
        CodeReferenceKind::Path => {
            if let Some((file, name)) = reference.text.split_once("::") {
                let file_key = file_key_for(nodes, file.trim())?;
                let name = name.trim();
                // Prefer the named symbol inside the resolved file.
                if let Some(candidates) = symbols_by_name.get(name) {
                    let file_path = nodes
                        .iter()
                        .find(|node| node.key == file_key)
                        .map(|node| node.file_path.clone())?;
                    if let Some(symbol) = candidates
                        .iter()
                        .map(|index| &nodes[*index])
                        .find(|node| node.file_path == file_path)
                    {
                        return Some(symbol.key.clone());
                    }
                }
                return Some(file_key);
            }
            file_key_for(nodes, &reference.text)
        }
        CodeReferenceKind::Qualified | CodeReferenceKind::Symbol => {
            let name = reference
                .text
                .rsplit("::")
                .next()
                .unwrap_or(&reference.text);
            let candidates = symbols_by_name.get(name)?;
            if candidates.len() == 1 {
                return Some(nodes[candidates[0]].key.clone());
            }
            // Prefer an owner-qualified match, never guess among equals.
            let owner = reference.text.rsplit_once("::").map(|(head, _)| head);
            let preferred: Vec<&CapabilityNode> = candidates
                .iter()
                .map(|index| &nodes[*index])
                .filter(|node| {
                    owner.is_some_and(|owner| {
                        node.qualified_scope.as_deref().is_some_and(|scope| {
                            scope == owner || scope.ends_with(&format!("::{owner}"))
                        })
                    })
                })
                .collect();
            if preferred.len() == 1 {
                return Some(preferred[0].key.clone());
            }
            None
        }
    }
}

fn compute_subtree_hashes(nodes: &mut [CapabilityNode]) {
    let mut children: HashMap<String, Vec<String>> = HashMap::new();
    for node in nodes.iter() {
        if let Some(parent) = &node.parent_key {
            children
                .entry(parent.clone())
                .or_default()
                .push(node.key.clone());
        }
    }
    for child_list in children.values_mut() {
        child_list.sort();
        child_list.dedup();
    }
    fn depth_of(
        key: &str,
        parents: &HashMap<String, Option<String>>,
        seen: &mut HashSet<String>,
    ) -> usize {
        if !seen.insert(key.to_string()) {
            return 0;
        }
        match parents.get(key) {
            Some(Some(parent)) => 1 + depth_of(parent, parents, seen),
            _ => 0,
        }
    }
    let parents: HashMap<String, Option<String>> = nodes
        .iter()
        .map(|node| (node.key.clone(), node.parent_key.clone()))
        .collect();
    let mut order: Vec<String> = nodes.iter().map(|node| node.key.clone()).collect();
    let mut depths: HashMap<String, usize> = HashMap::new();
    for key in &order {
        let mut seen = HashSet::new();
        depths.insert(key.clone(), depth_of(key, &parents, &mut seen));
    }
    order.sort_by_key(|key| std::cmp::Reverse(depths.get(key).copied().unwrap_or(0)));
    let index_of: HashMap<String, usize> = nodes
        .iter()
        .enumerate()
        .map(|(index, node)| (node.key.clone(), index))
        .collect();
    let mut subtree: HashMap<String, String> = HashMap::new();
    for key in &order {
        let child_hashes: Vec<String> = children
            .get(key)
            .map(|list| {
                list.iter()
                    .filter_map(|child| subtree.get(child).cloned())
                    .collect()
            })
            .unwrap_or_default();
        let node = &nodes[index_of[key]];
        let hash = hash_parts(
            "capability-subtree",
            &[
                &node.key,
                node.kind.as_str(),
                &node.title,
                &node.text_hash,
                &child_hashes.join("\n"),
            ],
        );
        subtree.insert(key.clone(), hash);
    }
    for node in nodes.iter_mut() {
        if let Some(hash) = subtree.get(&node.key) {
            node.subtree_hash = hash.clone();
        }
    }
}

fn finalize(
    mut nodes: Vec<CapabilityNode>,
    owner_hashes: BTreeMap<String, String>,
    generation: u64,
) -> CapabilityTreeBuild {
    resolve_cross_refs(&mut nodes);
    compute_subtree_hashes(&mut nodes);
    canonical_order(&mut nodes);
    let root_subtree = nodes
        .iter()
        .find(|node| node.key == WORKSPACE_NODE_KEY)
        .map(|node| node.subtree_hash.clone())
        .unwrap_or_default();
    let owner_lines: Vec<String> = owner_hashes
        .iter()
        .map(|(path, hash)| format!("{path}={hash}"))
        .collect();
    let state_hash = hash_parts(
        "capability-state",
        &[&owner_lines.join("\n"), &root_subtree],
    );
    CapabilityTreeBuild {
        nodes,
        state: CapabilityTreeState {
            schema_version: CAPABILITY_TREE_SCHEMA_VERSION,
            generation,
            owner_hashes,
            state_hash,
        },
    }
}

/// Build a capability tree from scratch over the given owners.
#[must_use]
pub fn build_capability_tree(inputs: &[TreeOwnerInput]) -> CapabilityTreeBuild {
    let mut owner_hashes = BTreeMap::new();
    let mut nodes = Vec::new();
    for input in inputs {
        owner_hashes.insert(input.file_path().to_string(), input.owner_hash());
    }
    let owner_lines = owner_hashes
        .iter()
        .map(|(path, hash)| format!("{path}={hash}"))
        .collect::<Vec<_>>()
        .join("\n");
    let aggregate_owner_hash = hash_parts("capability-owners", &[&owner_lines]);
    nodes.push(workspace_node(aggregate_owner_hash));
    for input in inputs {
        nodes.extend(build_owner_nodes(input));
    }
    // Deterministic owner order regardless of input order.
    canonical_order(&mut nodes);
    finalize(nodes, owner_hashes, 1)
}

/// Incrementally rebuild changed owners over a previous build. Retained
/// owner nodes are reused verbatim except cross-references and subtree
/// hashes, which are recomputed globally — the result equals a full
/// rebuild over the retained-plus-updated inputs.
#[must_use]
pub fn apply_owner_changes(
    previous: &CapabilityTreeBuild,
    updates: Vec<TreeOwnerInput>,
    deletions: &[String],
) -> CapabilityTreeBuild {
    let changed_paths: HashSet<String> = updates
        .iter()
        .map(|input| input.file_path().to_string())
        .chain(deletions.iter().cloned())
        .collect();
    let mut owner_hashes = previous.state.owner_hashes.clone();
    for path in deletions {
        owner_hashes.remove(path);
    }
    for update in &updates {
        owner_hashes.insert(update.file_path().to_string(), update.owner_hash());
    }
    let retained: Vec<CapabilityNode> = previous
        .nodes
        .iter()
        .filter(|node| {
            node.kind != CapabilityNodeKind::Workspace
                && !node.file_path.is_empty()
                && !changed_paths.contains(&node.file_path)
        })
        .cloned()
        .map(|mut node| {
            node.cross_refs.clear();
            node.doc_links.clear();
            node.subtree_hash.clear();
            node
        })
        .collect();
    let owner_lines = owner_hashes
        .iter()
        .map(|(path, hash)| format!("{path}={hash}"))
        .collect::<Vec<_>>()
        .join("\n");
    let aggregate_owner_hash = hash_parts("capability-owners", &[&owner_lines]);
    let mut nodes = vec![workspace_node(aggregate_owner_hash)];
    nodes.extend(retained);
    for update in &updates {
        nodes.extend(build_owner_nodes(update));
    }
    canonical_order(&mut nodes);
    finalize(nodes, owner_hashes, previous.state.generation + 1)
}

impl CapabilityTreeBuild {
    /// Aggregate state hash for this build.
    #[must_use]
    pub fn state_hash(&self) -> &str {
        &self.state.state_hash
    }

    /// Node by stable key.
    #[must_use]
    pub fn node(&self, key: &str) -> Option<&CapabilityNode> {
        self.nodes.iter().find(|node| node.key == key)
    }

    /// Direct children of one node, in canonical node order.
    pub fn children_of<'a>(
        &'a self,
        parent_key: &str,
    ) -> impl Iterator<Item = &'a CapabilityNode> + 'a {
        let parent = parent_key.to_string();
        self.nodes
            .iter()
            .filter(move |node| node.parent_key.as_deref() == Some(parent.as_str()))
    }
}

/// Explicit sync scope: canonical workspace-relative owners to include.
#[derive(Debug, Clone)]
pub struct CapabilitySyncScope {
    /// Workspace root all owners must stay inside (canonical containment).
    pub workspace_root: std::path::PathBuf,
    /// Workspace-relative Markdown paths.
    pub markdown_files: Vec<String>,
    /// Workspace-relative code paths with their languages.
    pub code_files: Vec<(String, Language)>,
}

fn read_contained(root: &std::path::Path, relative: &str) -> Option<String> {
    let root_canon = root.canonicalize().ok()?;
    let candidate = root.join(relative);
    let canon = candidate.canonicalize().ok()?;
    if !canon.starts_with(&root_canon) {
        return None;
    }
    std::fs::read_to_string(canon).ok()
}

/// Pure changed-owner selector over persisted owner hashes and live
/// hashes: changed/added paths (to parse/rebuild) and deleted paths.
#[must_use]
pub fn changed_owner_paths(
    previous_hashes: &BTreeMap<String, String>,
    live_hashes: &BTreeMap<String, String>,
) -> (Vec<String>, Vec<String>) {
    let changed = live_hashes
        .iter()
        .filter(|(path, hash)| previous_hashes.get(*path) != Some(*hash))
        .map(|(path, _)| path.clone())
        .collect();
    let deletions = previous_hashes
        .keys()
        .filter(|path| !live_hashes.contains_key(*path))
        .cloned()
        .collect();
    (changed, deletions)
}

/// Explicit capability-tree sync: hash live owners, rebuild only
/// changed owners (full build when no usable previous state exists),
/// and persist nodes plus state in one atomic batch (rollback on any
/// failure leaves the previous tree intact). Callers invoke this only
/// from explicit indexing/maintenance write paths behind the
/// `recall.capability_tree` gate; serving never calls it.
pub fn sync_capability_tree(
    index: &crate::storage::DocumentIndex,
    settings: &crate::config::Settings,
    scope: &CapabilitySyncScope,
) -> Result<CapabilityTreeState, String> {
    let (previous_state, previous_nodes) = index
        .load_capability_tree_snapshot()
        .map_err(|error| error.to_string())?;
    let previous_build = match previous_state {
        Some(state) if state.schema_version == CAPABILITY_TREE_SCHEMA_VERSION => {
            Some(CapabilityTreeBuild {
                nodes: previous_nodes,
                state,
            })
        }
        _ => None,
    };

    let mut markdown_paths: Vec<String> = scope.markdown_files.clone();
    markdown_paths.sort();
    markdown_paths.dedup();
    let mut code_paths: Vec<(String, Language)> = scope.code_files.clone();
    code_paths.sort_by(|a, b| a.0.cmp(&b.0));
    code_paths.dedup_by(|a, b| a.0 == b.0);

    let mut markdown_inputs: Vec<(String, String)> = Vec::new();
    let mut code_sources: Vec<(String, Language, String)> = Vec::new();
    let mut live_hashes: BTreeMap<String, String> = BTreeMap::new();
    for relative in &markdown_paths {
        if let Some(body) = read_contained(&scope.workspace_root, relative) {
            live_hashes.insert(relative.clone(), crate::indexing::calculate_hash(&body));
            markdown_inputs.push((relative.clone(), body));
        }
    }
    for (relative, language) in &code_paths {
        if let Some(source_text) = read_contained(&scope.workspace_root, relative) {
            live_hashes.insert(
                relative.clone(),
                crate::indexing::calculate_hash(&source_text),
            );
            code_sources.push((relative.clone(), *language, source_text));
        }
    }
    let previous_hashes = previous_build
        .as_ref()
        .map(|build| build.state.owner_hashes.clone())
        .unwrap_or_default();
    let (changed_paths, deletions) = changed_owner_paths(&previous_hashes, &live_hashes);
    let changed: HashSet<&str> = changed_paths.iter().map(String::as_str).collect();
    let mut inputs: Vec<TreeOwnerInput> = Vec::new();
    for (file_path, body) in markdown_inputs {
        if changed.contains(file_path.as_str()) {
            inputs.push(TreeOwnerInput::Markdown { file_path, body });
        }
    }
    let factory = crate::parsing::ParserFactory::new(std::sync::Arc::new(settings.clone()));
    for (position, (relative, language, source_text)) in code_sources.into_iter().enumerate() {
        // Unchanged owners skip parsing entirely and are retained verbatim.
        if !changed.contains(relative.as_str()) {
            continue;
        }
        let symbols = match factory.create_parser(language) {
            Ok(mut parser) => {
                let file_id = crate::FileId::new((position + 1) as u32).expect("file id");
                let mut counter = crate::types::SymbolCounter::new();
                parser.parse(&source_text, file_id, &mut counter)
            }
            Err(_) => Vec::new(),
        };
        inputs.push(TreeOwnerInput::Code(CodeFileInput {
            file_path: relative,
            language,
            source_text,
            symbols,
        }));
    }

    let new_build = match &previous_build {
        Some(previous) => apply_owner_changes(previous, inputs, &deletions),
        None => build_capability_tree(&inputs),
    };

    index.start_batch().map_err(|error| error.to_string())?;
    let persist = (|index: &crate::storage::DocumentIndex| -> Result<(), String> {
        index
            .delete_all_capability_nodes()
            .map_err(|error| error.to_string())?;
        index
            .delete_capability_tree_state()
            .map_err(|error| error.to_string())?;
        for node in &new_build.nodes {
            index
                .index_capability_node(node)
                .map_err(|error| error.to_string())?;
        }
        index
            .index_capability_tree_state(&new_build.state)
            .map_err(|error| error.to_string())?;
        Ok(())
    })(index);
    match persist {
        Ok(()) => index.commit_batch().map_err(|error| error.to_string())?,
        Err(error) => {
            let _ = index.rollback_batch();
            return Err(error);
        }
    }
    Ok(new_build.state)
}

/// Retrieval-lane bounds (task-value constants, never confidence):
/// maximum nodes visited, BFS depth, candidates projected, and branch
/// contexts carried into one explain request.
pub const CAPABILITY_TREE_MAX_VISITS: usize = 256;
/// Maximum BFS depth below a seed node.
pub const CAPABILITY_TREE_MAX_DEPTH: usize = 6;
/// Maximum candidates (rows plus docs) projected into one bundle.
pub const CAPABILITY_TREE_MAX_CANDIDATES: usize = 8;
/// Maximum branch contexts carried from the lane.
pub const CAPABILITY_TREE_BRANCH_LIMIT: usize = 3;
/// Char cap applied to projected candidate text.
pub const CAPABILITY_TREE_CANDIDATE_TEXT_CAP: usize = 600;
