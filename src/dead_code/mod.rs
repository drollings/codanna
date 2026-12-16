//! Dead-code report over the resolved graph.
//!
//! Read-only enumeration over `&IndexFacade` using only existing query
//! verbs (`get_all_symbols`, `get_calling_functions`, `get_used_by`).
//! No `IndexFacade` changes, no index writes. Severity is a structural
//! predicate over the graph, never a score or model vote.

use crate::indexing::IndexFacade;
use crate::{Symbol, SymbolKind, Visibility};
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};

/// Severity taxonomy: deterministic buckets, no thresholds.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum Severity {
    /// Non-public, zero callers anywhere. Removable without breaking change.
    #[serde(rename = "dead-private")]
    DeadPrivate,
    /// Public, zero callers anywhere. Dead surface; removal breaks API.
    #[serde(rename = "unused-public-api")]
    UnusedPublicApi,
    /// Has callers, all of them test-attributed. Dead in production.
    #[serde(rename = "test-only-called")]
    TestOnlyCalled,
    /// Trait-item dispatch the `Calls` graph cannot see. Never dead.
    #[serde(rename = "dispatched-unknown")]
    DispatchedUnknown,
}

impl Severity {
    pub fn as_str(&self) -> &'static str {
        match self {
            Severity::DeadPrivate => "dead-private",
            Severity::UnusedPublicApi => "unused-public-api",
            Severity::TestOnlyCalled => "test-only-called",
            Severity::DispatchedUnknown => "dispatched-unknown",
        }
    }
}

/// One caller with its test attribution.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CallerInfo {
    pub name: String,
    pub file_path: String,
    pub is_test: bool,
}

impl CallerInfo {
    pub fn is_test(&self) -> bool {
        self.is_test
    }
}

/// One dead-code candidate with evidence.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Candidate {
    pub symbol: Symbol,
    pub severity: Severity,
    pub callers: Vec<CallerInfo>,
    /// Total caller count (callers vec may be capped with `+N more` at render).
    pub caller_count: usize,
    /// External rescues from registered dependents (crate-relative identity).
    #[serde(default)]
    pub external_rescues: Vec<ExternalRescue>,
    /// Named gaps that qualify this verdict (alias-heuristic, missing sidecar…).
    #[serde(default)]
    pub gaps: Vec<String>,
}

/// One cross-crate rescue: a dependent calls this symbol.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ExternalRescue {
    pub dependent: String,
    pub caller: String,
    pub target_path: String,
}

/// Whole-report result: candidates plus counts and gaps.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct Report {
    pub candidates: Vec<Candidate>,
    /// Symbols excluded by construction (main, macros, harnesses…).
    #[serde(default)]
    pub excluded: usize,
    /// Live symbols (have production callers or rescued cross-crate).
    #[serde(default)]
    pub live: usize,
    /// Named report-level gaps (missing sidecars, alias-heuristic…).
    #[serde(default)]
    pub gaps: Vec<String>,
}

/// Canonical cross-crate identity: (crate, relative module path, name, kind).
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct CanonicalId {
    pub crate_name: String,
    pub module_path: String,
    pub name: String,
    pub kind: SymbolKind,
}

/// One external-use row: a dependent's unresolved crate-rooted import use.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ExternalUse {
    pub caller: String,
    pub caller_file: String,
    pub target_crate: String,
    pub target_path: String,
    pub target_name: String,
}

/// Test-path fallback (legacy tier): path heuristic only.
pub fn is_test_path(file_path: &str) -> bool {
    let normalized = file_path.replace('\\', "/");
    let lower = normalized.to_lowercase();
    lower.starts_with("tests/")
        || lower.contains("/tests/")
        || lower.starts_with("benches/")
        || lower.contains("/benches/")
        || lower.starts_with("examples/")
        || lower.contains("/examples/")
        || lower.ends_with("_test.rs")
        || lower.contains("_test.rs")
        || lower
            .split('/')
            .any(|seg| seg == "tests" || seg == "benches" || seg == "examples")
}

/// Portable relative path for test-path checks.
///
/// Stored `file_path` is relative in production indexes but absolute in
/// ad-hoc test facades. Absolute paths under `tests/dead_code_fixtures/`
/// contain a `tests` segment from the fixture location itself, which must
/// not count as test attribution. Strip the indexed root (or the dep
/// root) first so only workspace-relative `tests/`, `benches/`,
/// `examples/` segments decide.
pub fn portable_path(facade: &IndexFacade, file_path: &str) -> String {
    let path = PathBuf::from(file_path);
    if path.is_absolute() {
        for root in facade.get_indexed_paths() {
            if let Ok(rel) = path.strip_prefix(root) {
                return rel.to_string_lossy().replace('\\', "/");
            }
        }
        // Fallback when the indexed set is empty: cut at the first
        // workspace marker so fixture-location segments do not leak.
        let absolute = file_path.replace('\\', "/");
        for marker in ["/src/", "/tests/", "/benches/", "/examples/"] {
            if let Some(idx) = absolute.to_lowercase().rfind(marker) {
                return absolute[idx + 1..].to_string();
            }
        }
        return absolute;
    }
    file_path.replace('\\', "/")
}

/// Portable path relative to an explicit root (dependents, alias scans).
pub fn portable_path_under(root: &Path, file_path: &Path) -> String {
    if let Ok(rel) = file_path.strip_prefix(root) {
        return rel.to_string_lossy().replace('\\', "/");
    }
    let absolute = file_path.to_string_lossy().replace('\\', "/");
    let root_str = root.to_string_lossy().replace('\\', "/");
    if let Some(rest) = absolute.strip_prefix(root_str.as_str()) {
        return rest.trim_start_matches('/').to_string();
    }
    for marker in ["/src/", "/tests/", "/benches/", "/examples/"] {
        if let Some(idx) = absolute.to_lowercase().rfind(marker) {
            return absolute[idx + 1..].to_string();
        }
    }
    absolute
}

/// Report-time file cache: one read per backing file no matter how many
/// symbols (and callers) resolve into it. Without this the per-symbol
/// fallback reads turn a report over N symbols in F files into N file
/// opens instead of F.
#[derive(Default)]
struct FileTextCache {
    texts: HashMap<PathBuf, Option<String>>,
}

impl FileTextCache {
    fn text_for(&mut self, facade: &IndexFacade, symbol: &Symbol) -> Option<&str> {
        let mut candidates = Vec::new();
        for root in facade.get_indexed_paths() {
            candidates.push(root.join(symbol.file_path.as_ref() as &str));
        }
        // Also try the stored path directly (absolute indexes, test fixtures).
        candidates.push(PathBuf::from(symbol.file_path.as_ref() as &str));
        for path in &candidates {
            self.texts
                .entry(path.clone())
                .or_insert_with(|| std::fs::read_to_string(path).ok());
        }
        for path in &candidates {
            if let Some(Some(text)) = self.texts.get(path) {
                return Some(text.as_str());
            }
        }
        None
    }
}

/// Direct attribute immediately above a symbol: walk upward past blanks,
/// comments, and doc comments; the first `#[…]` line decides (test iff it is
/// exactly `#[test]` / `#[cfg(test)]`, comment suffixes stripped). The walk
/// stops at the first code line, so one item's attribute can never bleed
/// into the next item.
fn direct_attr_above(lines: &[&str], start_line: usize, test_only: bool) -> bool {
    let mut idx = start_line.min(lines.len());
    while idx > 0 {
        idx -= 1;
        let mut line = lines[idx].trim();
        if line.is_empty() {
            continue;
        }
        // Doc comments and plain comments are transparent (an attribute may
        // sit above them); they never count as attributes themselves.
        if line.starts_with("///")
            || line.starts_with("//!")
            || line.starts_with("//")
            || line.starts_with("/**")
            || line.starts_with("/*")
            || line.starts_with('*')
        {
            continue;
        }
        // Strip a trailing `//` comment (`#[test] // reason` still counts).
        if let Some((head, _)) = line.split_once("//") {
            let trimmed = head.trim();
            if !trimmed.is_empty() {
                line = trimmed;
            }
        }
        if line.starts_with("#[") || line.starts_with("#!") {
            let normalized: String = line.chars().filter(|c| !c.is_whitespace()).collect();
            if normalized == "#[test]" {
                return true;
            }
            if !test_only && normalized == "#[cfg(test)]" {
                return true;
            }
            continue;
        }
        return false;
    }
    false
}

/// Anchored path-filter match (no substring surprises): the needle matches
/// when it equals the portable path, is a parent directory of it, matches
/// the file name (`other.rs`), or matches the file stem (`other`).
/// `other` matches `src/other.rs` but never `src/another.rs`.
pub fn path_filter_matches(portable: &str, needle: &str) -> bool {
    let raw = needle.replace('\\', "/");
    // Absolute needles match by suffix so an absolute CLI path still
    // selects the indexed file it points at. Check before trimming: the
    // generic normalization below strips the leading `/`.
    if Path::new(raw.trim()).is_absolute() {
        let absolute = raw.trim().trim_matches('/');
        return portable == absolute || absolute.ends_with(&format!("/{portable}"));
    }
    let needle = raw.trim_matches('/').trim_start_matches("./").trim();
    if needle.is_empty() {
        return true;
    }
    if portable == needle {
        return true;
    }
    if portable.starts_with(&format!("{needle}/")) {
        return true;
    }
    if let Some(without_ext) = portable.strip_suffix(".rs") {
        if without_ext == needle {
            return true;
        }
    }
    if let Some(last) = portable.rsplit('/').next() {
        if last == needle {
            return true;
        }
        if let Some(stem) = last.strip_suffix(".rs") {
            if stem == needle {
                return true;
            }
        }
    }
    false
}
/// Best-effort live check for `#[test]` / `#[cfg(test)]` attribution.
///
/// Report-time file read (fallback for old indexes without the harvested
/// field): looks at the attribute directly above the symbol. Index-time
/// harvesting replaces this; the precedence rule (attribute beats path)
/// already holds here.
pub fn has_test_attribute(facade: &IndexFacade, symbol: &Symbol) -> bool {
    let mut cache = FileTextCache::default();
    has_test_attribute_cached(facade, symbol, &mut cache)
}

fn has_test_attribute_cached(
    facade: &IndexFacade,
    symbol: &Symbol,
    cache: &mut FileTextCache,
) -> bool {
    let start_line = symbol.range.start_line as usize;
    if start_line == 0 {
        return false;
    }
    let Some(text) = cache.text_for(facade, symbol) else {
        return false;
    };
    let lines: Vec<&str> = text.lines().collect();
    direct_attr_above(&lines, start_line, false)
}

/// True when the caller is test-attributed (attribute beats module beats path).
pub fn is_test_caller(facade: &IndexFacade, caller: &Symbol) -> bool {
    let mut cache = FileTextCache::default();
    is_test_caller_cached(facade, caller, &mut cache)
}

fn is_test_caller_cached(facade: &IndexFacade, caller: &Symbol, cache: &mut FileTextCache) -> bool {
    // Index-time attribute wins; old indexes (None) fall back.
    if let Some(is_test) = caller.is_test {
        return is_test;
    }
    if has_test_attribute_cached(facade, caller, cache) {
        return true;
    }
    is_test_path(&portable_path(facade, &caller.file_path))
}

/// Entry-point / harness exclusions: never candidates, counted in header.
pub fn is_excluded(facade: &IndexFacade, symbol: &Symbol) -> bool {
    let mut cache = FileTextCache::default();
    is_excluded_cached(facade, symbol, &mut cache)
}

fn is_excluded_cached(facade: &IndexFacade, symbol: &Symbol, cache: &mut FileTextCache) -> bool {
    if symbol.name.as_ref() == "main" {
        return true;
    }
    if symbol.kind == SymbolKind::Macro {
        return true;
    }
    // Index-time test attribution excludes test code itself (harness fns and
    // in-module helpers alike); production symbols called only from tests
    // surface as test-only-called via their callers, not here.
    if let Some(is_test) = symbol.is_test {
        if is_test {
            // Only functions/methods carry test meaning; modules/structs in
            // test files are still harness-owned via the path rule below.
            if symbol.kind == SymbolKind::Function || symbol.kind == SymbolKind::Method {
                return true;
            }
        }
    }
    // Test/bench harness files define their own entry points.
    if is_test_path(&portable_path(facade, &symbol.file_path)) {
        return true;
    }
    // Fallback for old indexes without the field: #[test] fns excluded.
    if (symbol.kind == SymbolKind::Function || symbol.kind == SymbolKind::Method)
        && has_test_attribute_cached(facade, symbol, cache)
    {
        // Distinguish harness fns from helpers: a test-attributed
        // symbol with zero production callers is still excluded here;
        // helpers called only from tests surface as test-only-called
        // via their callers, not via their own attribute.
        // Heuristic: harness fns carry #[test] directly; module-level
        // #[cfg(test)] helpers do not. The window check above conflates
        // them, so only exclude when the immediate attribute is #[test].
        // Re-read narrowly: one line back.
        return is_test_harness_cached(facade, symbol, cache);
    }
    false
}

fn is_test_harness_cached(
    facade: &IndexFacade,
    symbol: &Symbol,
    cache: &mut FileTextCache,
) -> bool {
    let start_line = symbol.range.start_line as usize;
    if start_line == 0 {
        return false;
    }
    let Some(text) = cache.text_for(facade, symbol) else {
        return false;
    };
    let lines: Vec<&str> = text.lines().collect();
    // Harness fns carry #[test] directly; module-level #[cfg(test)] helpers
    // do not, so only the exact test attribute excludes here.
    direct_attr_above(&lines, start_line, true)
}

/// Canonical crate name: `Cargo.toml [package] name` enclosing the root
/// (walked upward, so indexed `src/` dirs resolve to their workspace crate),
/// else explicit override, else root directory name.
pub fn crate_name_for(root: &Path, override_name: Option<&str>) -> String {
    if let Some(name) = override_name {
        if !name.trim().is_empty() {
            return name.trim().to_string();
        }
    }
    for ancestor in root.ancestors() {
        let manifest = ancestor.join("Cargo.toml");
        if !manifest.is_file() {
            continue;
        }
        let Ok(text) = std::fs::read_to_string(&manifest) else {
            continue;
        };
        let Ok(value) = toml::from_str::<toml::Value>(&text) else {
            continue;
        };
        let Some(name) = value
            .get("package")
            .and_then(|p| p.get("name"))
            .and_then(|n| n.as_str())
        else {
            continue;
        };
        if !name.trim().is_empty() {
            return name.trim().to_string();
        }
    }
    root.file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("unknown")
        .to_string()
}

/// Normalize a callee module path to crate-relative form.
///
/// Strips the leading `crate::` root; empty means the crate root.
pub fn relative_module_path(module_path: Option<&str>) -> String {
    match module_path {
        None => String::new(),
        Some(m) => {
            let m = m.trim();
            if m == "crate" {
                String::new()
            } else if let Some(rest) = m.strip_prefix("crate::") {
                rest.to_string()
            } else {
                m.to_string()
            }
        }
    }
}

/// File-derived module fallback when the index carries no module path
/// (old indexes, ad-hoc test facades). `src/other.rs` -> `other`,
/// `src/lib.rs` -> `` (root), `src/a/b.rs` -> `a::b`.
fn module_from_file_path(file_path: &str) -> Option<String> {
    let normalized = file_path.replace('\\', "/");
    let lower = normalized.to_lowercase();
    // Find the crate-relative suffix after the last `/src/`.
    let after_src = lower
        .rfind("/src/")
        .map(|i| &normalized[i + 5..])
        .or_else(|| {
            normalized
                .strip_prefix("src/")
                .or_else(|| normalized.strip_prefix("./src/"))
        })?;
    let without_ext = after_src.strip_suffix(".rs").unwrap_or(after_src);
    if without_ext == "lib" || without_ext == "mod" || without_ext == "main" {
        return Some(String::new());
    }
    if let Some(parent) = without_ext.strip_suffix("/mod") {
        return Some(parent.replace('/', "::"));
    }
    if let Some(parent) = without_ext.strip_suffix("/lib") {
        return Some(parent.replace('/', "::"));
    }
    Some(without_ext.replace('/', "::"))
}

fn canonical_of(symbol: &Symbol, crate_name: &str) -> CanonicalId {
    let mut module = relative_module_path(symbol.module_path.as_deref());
    if module.is_empty() {
        // Distinguish same-name-different-module decoys even when the index
        // carries no module path: fall back to the file-derived module.
        if let Some(from_file) = module_from_file_path(&symbol.file_path) {
            module = from_file;
        }
    }
    CanonicalId {
        crate_name: crate_name.to_string(),
        module_path: module,
        name: symbol.name.to_string(),
        kind: symbol.kind,
    }
}

/// Read a dependent's external-use sidecar if present.
///
/// Sidecar path: `<index-dir>/external-uses.jsonl` or
/// `<workspace>/.codanna/index/external-uses.jsonl`.
/// Missing sidecar is not an error: the caller records a named gap.
pub fn read_external_sidecar(dep: &Path) -> Option<Vec<ExternalUse>> {
    for candidate in sidecar_candidates(dep) {
        if let Ok(text) = std::fs::read_to_string(&candidate) {
            let mut rows = Vec::new();
            for line in text.lines() {
                let line = line.trim();
                if line.is_empty() {
                    continue;
                }
                if let Ok(row) = serde_json::from_str::<ExternalUse>(line) {
                    rows.push(row);
                }
            }
            return Some(rows);
        }
    }
    None
}

fn sidecar_candidates(dep: &Path) -> Vec<PathBuf> {
    vec![
        dep.join("external-uses.jsonl"),
        dep.join(".codanna")
            .join("index")
            .join("external-uses.jsonl"),
        dep.join("index").join("external-uses.jsonl"),
    ]
}

/// Sidecar filename beside the index (same pattern as freshness receipts
/// and the decision registry: derived data beside the index, never inside
/// the relation graph).
pub fn sidecar_path_for_index(index_base: &Path) -> PathBuf {
    index_base.join("external-uses.jsonl")
}

/// Strip a `use` prefix, including visibility modifiers (`pub use`,
/// `pub(crate) use`, `pub(in path) use`). Returns the statement body.
/// Plain `use` and re-export `pub use` share one grammar home here so the
/// index-time collector and the report-time live scan cannot drift.
fn strip_use_prefix(line: &str) -> Option<&str> {
    // A `//` suffix is a comment, never path (`use` paths contain no `/`).
    let line = line.split("//").next().unwrap_or("").trim();
    let line = line.trim_end_matches(';').trim();
    if let Some(rest) = line.strip_prefix("use ") {
        let rest = rest.trim();
        if rest.is_empty() {
            return None;
        }
        return Some(rest);
    }
    let rest = line.strip_prefix("pub")?;
    // `pub` must be followed by a space or `(` — anything else (`publisher`,
    // `public`, …) is not a visibility prefix.
    match rest.chars().next() {
        Some(' ') | Some('(') => {}
        _ => return None,
    }
    let rest = rest.trim();
    let after_vis = if rest.starts_with('(') {
        rest.find(')').map(|i| rest[i + 1..].trim())?
    } else {
        rest
    };
    if let Some(body) = after_vis.strip_prefix("use ") {
        let body = body.trim();
        if body.is_empty() {
            return None;
        }
        return Some(body);
    }
    None
}

/// Join physical lines into `use` statements: accumulation starts on a
/// `use`/`pub` line and ends when braces balance and the buffer ends with
/// `;`. Multiline `use crate::{…}` blocks parse as one statement. Trailing
/// `//` comments are stripped so `use a::b; // reason` still terminates.
fn logical_use_statements(text: &str) -> Vec<String> {
    fn is_use_start(line: &str) -> bool {
        if line.starts_with("use ") {
            return true;
        }
        if let Some(rest) = line.strip_prefix("pub") {
            return matches!(rest.chars().next(), Some(' ') | Some('('));
        }
        false
    }
    let mut out = Vec::new();
    let mut buf = String::new();
    let mut depth: i32 = 0;
    for raw in text.lines() {
        let line = raw.trim();
        if line.is_empty() || line.starts_with("//") {
            continue;
        }
        // Strip trailing `//` comments (not valid inside a use path).
        let line = line.split("//").next().unwrap_or("").trim();
        if line.is_empty() {
            continue;
        }
        if buf.is_empty() && !is_use_start(line) {
            continue;
        }
        if !buf.is_empty() {
            buf.push(' ');
        }
        buf.push_str(line);
        depth += line.matches('{').count() as i32 - line.matches('}').count() as i32;
        if depth <= 0 && buf.trim_end().ends_with(';') {
            out.push(std::mem::take(&mut buf));
            depth = 0;
        }
    }
    out
}

/// Split a full `crate::path::Name` (or `crate::path::*`) into parts.
/// `self` members are kept verbatim (they never match a symbol identity).
fn split_use_full(full: &str) -> Option<(String, String, String, bool)> {
    let full = full.trim().trim_end_matches([';', ',', '}']).trim();
    if full.is_empty() || full == "*" {
        return None;
    }
    let (head, glob) = match full.strip_suffix("::*") {
        Some(h) => (h.trim(), true),
        None => (full, false),
    };
    let mut segments = head.split("::").map(str::trim);
    let crate_name = segments.next().unwrap_or("").to_string();
    if crate_name.is_empty() {
        return None;
    }
    let rest: Vec<&str> = segments.collect();
    if glob {
        let path = rest.join("::");
        return Some((crate_name, path, "*".to_string(), true));
    }
    if rest.is_empty() {
        return None;
    }
    let name = rest.last().unwrap_or(&"").trim().to_string();
    if name.is_empty() {
        return None;
    }
    let path = rest[..rest.len() - 1].join("::");
    Some((crate_name, path, name, false))
}

/// Parse one `use` statement body into `(crate, path, name, is_glob)` rows,
/// expanding `{a, b}` groups and stripping `as` aliases to the original name.
fn parse_use_body(body: &str) -> Vec<(String, String, String, bool)> {
    let mut rows = Vec::new();
    let body = body.trim().trim_end_matches(';').trim();
    if body.is_empty() {
        return rows;
    }
    if let Some(brace) = body.find('{') {
        let head = body[..brace].trim_end_matches([':', ' ']).trim();
        let tail = &body[brace..];
        for member in tail
            .trim_matches(|c| c == '{' || c == '}' || c == ';' || c == ' ')
            .split(',')
        {
            let member = member.trim().trim_end_matches(';').trim();
            if member.is_empty() {
                continue;
            }
            let first = member.split_whitespace().next().unwrap_or(member);
            if head.is_empty() {
                if let Some(parsed) = split_use_full(first) {
                    rows.push(parsed);
                }
                continue;
            }
            if first == "*" || first.starts_with("*") {
                if let Some(parsed) = split_use_full(&format!("{head}::*")) {
                    rows.push(parsed);
                }
                continue;
            }
            if let Some(parsed) = split_use_full(&format!("{head}::{first}")) {
                rows.push(parsed);
            }
        }
        return rows;
    }
    // No braces: strip any `as` alias, then split.
    let first = body.split_whitespace().next().unwrap_or(body);
    if let Some(parsed) = split_use_full(first) {
        rows.push(parsed);
    }
    rows
}

/// Roots that resolve locally and are never cross-crate rescues.
fn is_local_use_root(first: &str) -> bool {
    ["std", "core", "alloc", "self", "super", "crate"].contains(&first)
}

/// Collect external uses for one indexed root (all foreign crates).
///
/// Same `use <crate>::<path>` grammar the parser extracts, recorded on
/// crate-root mismatch (no resolution against the library, no cross-index
/// opens). Caller identities are crate-portable (`src/lib.rs`, never
/// absolute), so sidecars and JSON twins read identically on any machine.
/// Bounded: deduped, capped at 10_000 rows. Glob imports are skipped (they
/// name no single symbol); the report-time scan reports them as a gap.
pub fn collect_external_uses_for_root(root: &Path, local_crate: &str) -> Vec<ExternalUse> {
    let mut rows = Vec::new();
    let mut seen = HashSet::new();
    for file in walk_rs_files(root) {
        let text = match std::fs::read_to_string(&file) {
            Ok(t) => t,
            Err(_) => continue,
        };
        let portable = portable_path_under(root, &file);
        let caller_is_test = is_test_path(&portable);
        let caller = if caller_is_test {
            format!("{portable}::__test__")
        } else {
            portable.clone()
        };
        for stmt in logical_use_statements(&text) {
            let body = match strip_use_prefix(&stmt) {
                Some(b) => b,
                None => continue,
            };
            for (target_crate, target_path, target_name, is_glob) in parse_use_body(body) {
                if target_crate.is_empty()
                    || target_crate == local_crate
                    || is_local_use_root(&target_crate)
                {
                    continue;
                }
                if is_glob || target_name == "*" || target_name == "self" {
                    continue;
                }
                let key = format!("{target_crate}::{target_path}::{target_name}");
                if !seen.insert(key) {
                    continue;
                }
                rows.push(ExternalUse {
                    caller: caller.clone(),
                    caller_file: portable.clone(),
                    target_crate,
                    target_path,
                    target_name,
                });
                if rows.len() >= 10_000 {
                    return rows;
                }
            }
        }
    }
    rows
}

/// Normalize a sidecar row to crate-portable caller identities
/// (`src/lib.rs`, never absolute). Heals sidecars written before portable
/// identities: absolute paths under the indexed root are rebased via
/// [`Path::strip_prefix`] (no string-prefix confusion between `/tmp/rt`
/// and `/tmp/rtb`), so one reindex converges old rows instead of
/// duplicating them beside the new.
fn normalize_sidecar_row(root: &Path, mut row: ExternalUse) -> ExternalUse {
    const MARKER: &str = "/__test__";
    let file_path = Path::new(&row.caller_file);
    if let Ok(rel) = file_path.strip_prefix(root) {
        row.caller_file = rel.to_string_lossy().replace('\\', "/");
    }
    let (caller_base, test_marker) = match row.caller.strip_suffix(MARKER) {
        Some(base) => (base, true),
        None => (row.caller.as_str(), false),
    };
    if let Ok(rel) = Path::new(caller_base).strip_prefix(root) {
        let rel = rel.to_string_lossy().replace('\\', "/");
        row.caller = if test_marker {
            format!("{rel}{MARKER}")
        } else {
            rel
        };
    }
    row
}

/// Best-effort sidecar record at index time (never fails the index).
///
/// Merges new rows with any existing sidecar, dedupes, caps at 10_000.
pub fn record_external_uses(index_base: &Path, root: &Path) {
    let local_crate = crate_name_for(root, None);
    if local_crate == "unknown" {
        return;
    }
    let mut merged: HashMap<(String, String, String, String), ExternalUse> = HashMap::new();
    let path = sidecar_path_for_index(index_base);
    if let Ok(text) = std::fs::read_to_string(&path) {
        for line in text.lines() {
            if let Ok(row) = serde_json::from_str::<ExternalUse>(line.trim()) {
                let row = normalize_sidecar_row(root, row);
                merged.insert(
                    (
                        row.target_crate.clone(),
                        row.target_path.clone(),
                        row.target_name.clone(),
                        row.caller_file.clone(),
                    ),
                    row,
                );
            }
        }
    }
    for row in collect_external_uses_for_root(root, &local_crate) {
        merged.insert(
            (
                row.target_crate.clone(),
                row.target_path.clone(),
                row.target_name.clone(),
                row.caller_file.clone(),
            ),
            row,
        );
        if merged.len() >= 10_000 {
            break;
        }
    }
    // Bound even when the old sidecar was already large.
    let mut rows: Vec<ExternalUse> = merged.into_values().collect();
    rows.sort_by(|a, b| {
        (&a.target_crate, &a.target_path, &a.target_name).cmp(&(
            &b.target_crate,
            &b.target_path,
            &b.target_name,
        ))
    });
    rows.truncate(10_000);
    if let Some(parent) = path.parent() {
        if let Err(e) = std::fs::create_dir_all(parent) {
            eprintln!("Warning: cannot record cross-crate uses: {e}");
            return;
        }
    }
    let mut out = String::new();
    for row in &rows {
        if let Ok(line) = serde_json::to_string(row) {
            out.push_str(&line);
            out.push('\n');
        }
    }
    // Best-effort: a lost sidecar only costs the live-scan fallback (named
    // gap), never the index — but say so instead of failing silent.
    if let Err(e) = std::fs::write(&path, out) {
        eprintln!("Warning: cannot record cross-crate uses: {e}");
    }
}

/// Live-scan a dependent source tree for crate-rooted uses.
///
/// Best-effort fallback when no sidecar exists: walks `.rs` files through
/// the same `use` statement grammar the index-time collector uses (single
/// home: [`strip_use_prefix`] + [`parse_use_body`]). Callers that are
/// themselves test-attributed are marked so they never mis-rescue (a
/// test-only caller in B must not rescue dead code in A). Returns the rows
/// plus the glob count; globs name no single symbol and surface as a named
/// gap at the call site.
pub fn scan_dependent_uses_with_globs(
    dep_root: &Path,
    target_crate: &str,
) -> (Vec<ExternalUse>, usize) {
    let mut rows = Vec::new();
    let mut globs = 0usize;
    let walker = walk_rs_files(dep_root);
    for file in walker {
        let text = match std::fs::read_to_string(&file) {
            Ok(t) => t,
            Err(_) => continue,
        };
        let portable = portable_path_under(dep_root, &file);
        let caller_is_test = is_test_path(&portable);
        let caller = if caller_is_test {
            format!("{portable}::__test__")
        } else {
            portable.clone()
        };
        for stmt in logical_use_statements(&text) {
            let body = match strip_use_prefix(&stmt) {
                Some(b) => b,
                None => continue,
            };
            // Only crate-rooted imports for the target crate.
            let prefix = format!("{target_crate}::");
            let first = body.split("::").next().unwrap_or("").trim();
            if first != target_crate && !body.trim_start().starts_with(&prefix) {
                continue;
            }
            for (row_crate, target_path, target_name, is_glob) in parse_use_body(body) {
                if row_crate != target_crate {
                    continue;
                }
                if is_glob || target_name == "*" {
                    globs += 1;
                    continue;
                }
                push_use_row(
                    &mut rows,
                    &caller,
                    &portable,
                    target_crate,
                    &target_path,
                    &target_name,
                );
            }
        }
    }
    (rows, globs)
}

/// Live-scan a dependent source tree for crate-rooted uses (glob count
/// discarded; prefer [`scan_dependent_uses_with_globs`] when gaps matter).
pub fn scan_dependent_uses(dep_root: &Path, target_crate: &str) -> Vec<ExternalUse> {
    scan_dependent_uses_with_globs(dep_root, target_crate).0
}

fn push_use_row(
    rows: &mut Vec<ExternalUse>,
    caller: &str,
    caller_file: &str,
    target_crate: &str,
    target_path: &str,
    target_name: &str,
) {
    if target_name.is_empty() {
        return;
    }
    // Test-attributed callers are recorded with a marker the join skips:
    // they must never rescue (mirrors the in-crate test-only rule).
    // Identities stay crate-portable (never absolute) for deterministic twins.
    rows.push(ExternalUse {
        caller: caller.to_string(),
        caller_file: caller_file.to_string(),
        target_crate: target_crate.to_string(),
        target_path: target_path.to_string(),
        target_name: target_name.to_string(),
    });
}

fn walk_rs_files(root: &Path) -> Vec<PathBuf> {
    let mut out = Vec::new();
    let mut stack = vec![root.to_path_buf()];
    while let Some(dir) = stack.pop() {
        let entries = match std::fs::read_dir(&dir) {
            Ok(e) => e,
            Err(_) => continue,
        };
        for entry in entries.flatten() {
            let path = entry.path();
            if path.is_dir() {
                let name = path.file_name().and_then(|s| s.to_str()).unwrap_or("");
                if name == "target" || name == ".git" || name == ".codanna" {
                    continue;
                }
                stack.push(path);
            } else if path.extension().and_then(|e| e.to_str()) == Some("rs") {
                out.push(path);
            }
        }
    }
    out
}

/// Collect the dead-code report.
///
/// Pure enumeration over existing facade verbs; never writes. `dependents`
/// are workspace roots or index directories; missing/empty sidecars become
/// named gaps, never errors. `path_filter`, when non-empty, restricts
/// candidates to symbols under those paths. `crate_override`, when set,
/// wins over `Cargo.toml` and directory names for the canonical identity.
pub fn collect_report(
    facade: &IndexFacade,
    dependents: &[PathBuf],
    path_filter: Option<&[PathBuf]>,
) -> Result<Report, String> {
    collect_report_with_crate(facade, dependents, path_filter, None)
}

/// Same as [`collect_report`] with an explicit crate-name override.
pub fn collect_report_with_crate(
    facade: &IndexFacade,
    dependents: &[PathBuf],
    path_filter: Option<&[PathBuf]>,
    crate_override: Option<&str>,
) -> Result<Report, String> {
    // Resolve the local crate name once (override, else Cargo.toml, else dir).
    let local_crate = local_crate_name_with_override(facade, crate_override);
    // Load external uses: sidecar first, live scan fallback with gap.
    let mut external_uses: Vec<(String, ExternalUse)> = Vec::new();
    let mut gaps: Vec<String> = Vec::new();
    // Alias map: alias path -> canonical path (A-side `pub use`).
    let mut alias_map: HashMap<String, String> = HashMap::new();
    build_alias_map(facade, &mut alias_map);

    for dep in dependents {
        let dep_root = resolve_dep_root(dep);
        match read_external_sidecar(dep) {
            Some(rows) if !rows.is_empty() => {
                for row in rows {
                    external_uses.push((dep.to_string_lossy().to_string(), row));
                }
            }
            _ => {
                // An index dir without a sidecar holds segments, not sources:
                // scanning it would only harvest tantivy bytes. Say so and
                // skip the walk instead of reporting a vaguer empty scan.
                if is_index_dir(&dep_root) {
                    gaps.push(format!(
                        "dependent {} is an index dir without recorded uses — pass the workspace root or run `codanna index` there",
                        dep.to_string_lossy()
                    ));
                    continue;
                }
                // Fallback: live-scan the dependent tree (same `use` grammar).
                let (scanned, globs) = scan_dependent_uses_with_globs(&dep_root, &local_crate);
                if scanned.is_empty() {
                    gaps.push(format!(
                        "dependent {} has no recorded cross-crate edges — run `codanna index` there",
                        dep.to_string_lossy()
                    ));
                } else {
                    gaps.push(format!(
                        "dependent {} has no sidecar; used live scan ({} uses)",
                        dep.to_string_lossy(),
                        scanned.len()
                    ));
                    for row in scanned {
                        external_uses.push((dep.to_string_lossy().to_string(), row));
                    }
                }
                if globs > 0 {
                    gaps.push(format!(
                        "dependent {} has {globs} glob use(s) (not attributable to one symbol)",
                        dep.to_string_lossy()
                    ));
                }
            }
        }
    }

    // Index external uses by (crate, path, name) for exact join. Test
    // callers (marked `__test__`) never rescue.
    let mut rescue_index: HashMap<(String, String, String), Vec<(String, String)>> = HashMap::new();
    for (dep_label, row) in &external_uses {
        if row.caller.contains("__test__") {
            continue;
        }
        // Primary path plus alias-resolved alternates.
        let mut paths = vec![row.target_path.clone()];
        // If the row targets an alias, also index the canonical path.
        for (alias, canonical) in &alias_map {
            if row.target_path == *alias
                || format!("{}/{}", row.target_path, row.target_name) == *alias
            {
                paths.push(canonical.clone());
            }
        }
        for path in paths {
            rescue_index
                .entry((row.target_crate.clone(), path, row.target_name.clone()))
                .or_default()
                .push((dep_label.clone(), row.caller.clone()));
        }
    }

    let mut candidates = Vec::new();
    let mut excluded = 0usize;
    let mut live = 0usize;
    // Shared fallback file cache: the old-index live reads happen once per
    // backing file, not once per symbol (and again per caller).
    let mut file_cache = FileTextCache::default();

    for symbol in facade.get_all_symbols() {
        if symbol.kind != SymbolKind::Function && symbol.kind != SymbolKind::Method {
            continue;
        }
        if let Some(filter) = path_filter {
            if !filter.is_empty() {
                let fp = portable_path(facade, &symbol.file_path);
                if !filter.iter().any(|p| {
                    let needle = p.to_string_lossy().replace('\\', "/");
                    path_filter_matches(&fp, &needle)
                }) {
                    continue;
                }
            }
        }
        if is_excluded_cached(facade, &symbol, &mut file_cache) {
            excluded += 1;
            continue;
        }
        // Caller sets via the two persisted usage verbs (Calls + Uses).
        let mut caller_map: HashMap<u32, CallerInfo> = HashMap::new();
        for caller in facade
            .get_calling_functions(symbol.id)
            .into_iter()
            .chain(facade.get_used_by(symbol.id))
        {
            if caller_map.contains_key(&caller.id.value()) {
                continue;
            }
            caller_map.insert(
                caller.id.value(),
                CallerInfo {
                    name: caller.name.to_string(),
                    file_path: caller.file_path.to_string(),
                    is_test: is_test_caller_cached(facade, &caller, &mut file_cache),
                },
            );
        }
        let mut callers: Vec<CallerInfo> = caller_map.into_values().collect();
        callers.sort_by(|a, b| a.name.cmp(&b.name).then(a.file_path.cmp(&b.file_path)));
        let caller_count = callers.len();
        let prod_callers = callers.iter().filter(|c| !c.is_test).count();

        // Cross-crate rescues: exact canonical identity only.
        let canonical = canonical_of(&symbol, &local_crate);
        let mut rescues: Vec<ExternalRescue> = Vec::new();
        // Direct path plus alias alternates (re-export rescue): a symbol
        // reachable via an alias is rescued when B used the alias path, and
        // the bare-name root lookup covers `use krate::name` rows whose
        // canonical module is the alias target.
        let mut lookup_paths = vec![canonical.module_path.clone()];
        for (alias, canon) in &alias_map {
            // Symbol reachable via alias: B used the alias path.
            if canonical.module_path == *canon {
                lookup_paths.push(alias.clone());
            }
        }
        // Also try the bare-name root lookup for re-exported symbols:
        // B's `use fixture_a::reexported_api` records path "" while the
        // canonical module is `inner`. The alias map bridges them.
        let mut alias_hit_canonical: Option<String> = None;
        for (alias, canon) in &alias_map {
            if alias == &canonical.name || alias.ends_with(&format!("::{}", canonical.name)) {
                alias_hit_canonical = Some(canon.clone());
                break;
            }
        }
        if let Some(canon) = alias_hit_canonical {
            if canon == canonical.module_path {
                lookup_paths.push(String::new());
            }
        }
        for path in &lookup_paths {
            if let Some(hits) = rescue_index.get(&(
                canonical.crate_name.clone(),
                path.clone(),
                canonical.name.clone(),
            )) {
                for (dep_label, caller) in hits {
                    rescues.push(ExternalRescue {
                        dependent: dep_label.clone(),
                        caller: caller.clone(),
                        target_path: if path.is_empty() {
                            canonical.name.clone()
                        } else {
                            format!("{}::{}", path, canonical.name)
                        },
                    });
                }
            }
        }

        if !callers.is_empty() && prod_callers > 0 {
            live += 1;
            continue;
        }
        if !rescues.is_empty() {
            live += 1;
            continue;
        }
        // Zero production callers: classify.
        if callers.is_empty() {
            if symbol.kind == SymbolKind::Method {
                candidates.push(Candidate {
                    symbol,
                    severity: Severity::DispatchedUnknown,
                    callers,
                    caller_count,
                    external_rescues: rescues,
                    gaps: vec!["dispatch: Calls graph cannot see trait-object calls".to_string()],
                });
            } else if symbol.visibility == Visibility::Public {
                candidates.push(Candidate {
                    symbol,
                    severity: Severity::UnusedPublicApi,
                    callers,
                    caller_count,
                    external_rescues: rescues,
                    gaps: Vec::new(),
                });
            } else {
                candidates.push(Candidate {
                    symbol,
                    severity: Severity::DeadPrivate,
                    callers,
                    caller_count,
                    external_rescues: rescues,
                    gaps: Vec::new(),
                });
            }
        } else {
            // Has callers, all test-attributed.
            candidates.push(Candidate {
                symbol,
                severity: Severity::TestOnlyCalled,
                callers,
                caller_count,
                external_rescues: rescues,
                gaps: Vec::new(),
            });
        }
    }

    candidates.sort_by(|a, b| {
        (a.severity as u8)
            .cmp(&(b.severity as u8))
            .then(a.symbol.file_path.cmp(&b.symbol.file_path))
            .then(a.symbol.name.cmp(&b.symbol.name))
    });
    Ok(Report {
        candidates,
        excluded,
        live,
        gaps,
    })
}

fn local_crate_name_with_override(facade: &IndexFacade, override_name: Option<&str>) -> String {
    if let Some(name) = override_name {
        if !name.trim().is_empty() {
            return name.trim().to_string();
        }
    }
    // `crate_name_for` already walks upward to the enclosing Cargo.toml, so
    // the first resolvable root wins (indexed `src/` dirs included).
    for root in facade.get_indexed_paths() {
        let name = crate_name_for(root, None);
        if name != "unknown" {
            return name;
        }
    }
    // Fallback: first indexed root's dir name.
    facade
        .get_indexed_paths()
        .iter()
        .next()
        .and_then(|p| p.file_name().and_then(|s| s.to_str()))
        .unwrap_or("unknown")
        .to_string()
}

fn resolve_dep_root(dep: &Path) -> PathBuf {
    // Accept workspace root (Cargo.toml here) or index dir (whose parent or
    // grandparent holds the manifest: `<ws>/.codanna/index` or `<ws>/index`).
    if dep.join("Cargo.toml").exists() {
        return dep.to_path_buf();
    }
    if dep.file_name().and_then(|s| s.to_str()) == Some("index") {
        if let Some(parent) = dep.parent() {
            if parent.join("Cargo.toml").exists() {
                return parent.to_path_buf();
            }
            if let Some(grand) = parent.parent() {
                if grand.join("Cargo.toml").exists() {
                    return grand.to_path_buf();
                }
            }
        }
    }
    dep.to_path_buf()
}

/// True when `dir` looks like a built index (segments/sidecar/manifest)
/// rather than a source tree. The live-scan fallback must not walk one:
///
/// it would harvest tantivy bytes instead of `use` statements.
fn is_index_dir(dir: &Path) -> bool {
    dir.join("tantivy").join("meta.json").exists()
        || dir.join("external-uses.jsonl").exists()
        || dir.join("index.meta").exists()
}

/// Build the A-side `pub use` alias map (alias path -> canonical path).
///
/// Best-effort live scan of indexed roots through the shared `use`
/// statement grammar ([`strip_use_prefix`] + [`parse_use_body`]; multiline
/// included). Only same-crate relative re-exports are recorded
/// (`inner::x` or `crate::inner::x`); brace groups expand per member.
/// Failures yield an empty map plus no error: unresolved re-exports simply
/// do not rescue.
fn build_alias_map(facade: &IndexFacade, out: &mut HashMap<String, String>) {
    for root in facade.get_indexed_paths() {
        for file in walk_rs_files(root) {
            let text = match std::fs::read_to_string(&file) {
                Ok(t) => t,
                Err(_) => continue,
            };
            for stmt in logical_use_statements(&text) {
                let trimmed = stmt.trim();
                if !(trimmed.starts_with("pub ") || trimmed.starts_with("pub(")) {
                    continue;
                }
                let body = match strip_use_prefix(trimmed) {
                    Some(b) => b,
                    None => continue,
                };
                // Bare `pub use name;` re-exports a crate-root item. A trailing
                // `as alias` renames it: the alias is the rescue name.
                if !body.contains("::") && !body.contains('{') {
                    let mut tokens = body.split_whitespace();
                    let first = tokens.next().unwrap_or("").trim_end_matches(';').trim();
                    let name = if tokens.next() == Some("as") {
                        tokens.next().unwrap_or(first).trim_end_matches(';').trim()
                    } else {
                        first
                    };
                    if !name.is_empty() && name != "*" && name != "self" {
                        out.entry(name.to_string()).or_default();
                    }
                    continue;
                }
                for (head, path, name, is_glob) in parse_use_body(body) {
                    if is_glob || name == "*" || name == "self" || name.is_empty() {
                        continue;
                    }
                    // Same-crate only: `crate::a::b::x` -> `a::b`, relative
                    // `inner::x` -> `inner`. Deeper relative paths and other
                    // crate roots are not ours.
                    let canonical = if head == "crate" {
                        path.clone()
                    } else if path.is_empty() {
                        head.clone()
                    } else {
                        continue;
                    };
                    out.entry(name).or_insert(canonical);
                }
            }
        }
    }
}

/// Render text table + JSON twin from one candidate list.
pub fn render_text(report: &Report) -> String {
    use crate::display::tables::TableBuilder;
    if report.candidates.is_empty() {
        let mut s = "prune: no dead code found".to_string();
        if !report.gaps.is_empty() {
            s.push_str(&format!(" ({} gap(s))", report.gaps.len()));
        }
        return s;
    }
    let mut builder =
        TableBuilder::new().set_headers(vec!["Severity", "Symbol", "Location", "Callers"]);
    for candidate in &report.candidates {
        let callers = if candidate.callers.is_empty() {
            "none".to_string()
        } else {
            let shown: Vec<String> = candidate
                .callers
                .iter()
                .take(3)
                .map(|c| format!("{} ({})", c.name, c.file_path))
                .collect();
            let mut text = shown.join(", ");
            if candidate.caller_count > candidate.callers.len() {
                text.push_str(&format!(
                    " +{} more",
                    candidate.caller_count - candidate.callers.len()
                ));
            }
            text
        };
        builder = builder.add_row(vec![
            candidate.severity.as_str().to_string(),
            candidate.symbol.name.to_string(),
            candidate.symbol.file_path.to_string(),
            callers,
        ]);
    }
    let mut out = builder.build();
    out.push_str(&format!(
        "\nprune: {} candidate(s), {} live, {} excluded",
        report.candidates.len(),
        report.live,
        report.excluded
    ));
    if !report.gaps.is_empty() {
        out.push_str(&format!("\ngaps: {}", report.gaps.join("; ")));
    }
    out
}

pub fn render_json(report: &Report) -> serde_json::Value {
    serde_json::json!({
        "candidates": report.candidates,
        "excluded": report.excluded,
        "live": report.live,
        "gaps": report.gaps,
    })
}

/// Exit code mirrors `check`: nonzero iff actionable dead remains.
pub fn exit_code(report: &Report) -> crate::io::ExitCode {
    use crate::io::ExitCode;
    let actionable = report.candidates.iter().any(|c| {
        matches!(
            c.severity,
            Severity::DeadPrivate | Severity::UnusedPublicApi
        )
    });
    if actionable {
        ExitCode::GeneralError
    } else {
        ExitCode::Success
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_path_fallback_partitions() {
        assert!(is_test_path("tests/integration.rs"));
        assert!(is_test_path("src/tests/foo.rs"));
        assert!(is_test_path("benches/bench.rs"));
        assert!(is_test_path("examples/demo.rs"));
        assert!(is_test_path("src/foo_test.rs"));
        assert!(!is_test_path("src/lib.rs"));
        assert!(!is_test_path("src/parsing.rs"));
    }

    #[test]
    fn relative_module_strips_crate_root() {
        assert_eq!(relative_module_path(None), "");
        assert_eq!(relative_module_path(Some("crate")), "");
        assert_eq!(relative_module_path(Some("crate::inner")), "inner");
        assert_eq!(
            relative_module_path(Some("crate::a::b")),
            "a::b".to_string()
        );
    }

    #[test]
    fn use_prefix_accepts_visibility_forms() {
        assert_eq!(strip_use_prefix("use foo::bar;"), Some("foo::bar"));
        assert_eq!(strip_use_prefix("pub use foo::bar;"), Some("foo::bar"));
        assert_eq!(
            strip_use_prefix("pub(crate) use foo::bar;"),
            Some("foo::bar")
        );
        assert_eq!(
            strip_use_prefix("pub(in crate) use foo::bar;"),
            Some("foo::bar")
        );
        assert_eq!(
            strip_use_prefix("use foo::bar; // comment"),
            Some("foo::bar")
        );
        assert_eq!(strip_use_prefix("fn foo() {}"), None);
        // Not a visibility prefix: must not parse.
        assert_eq!(strip_use_prefix("publisher::x;"), None);
        assert_eq!(strip_use_prefix("use ;"), None);
    }

    #[test]
    fn logical_statements_join_multiline_and_pub_crate() {
        let text = "pub(crate) use crate_h::h_one;\nuse crate_h::h_two; // trailing\nuse crate_h::{\n    h_three\n};\nfn untouched() {}\n";
        let stmts = logical_use_statements(text);
        assert_eq!(stmts.len(), 3, "got {stmts:?}");
        assert!(stmts[0].contains("h_one"), "got {stmts:?}");
        assert!(stmts[2].contains("h_three"), "got {stmts:?}");
    }

    #[test]
    fn use_body_expands_aliases_braces_and_globs() {
        let rows = parse_use_body("crate_a::api_one as renamed");
        assert_eq!(
            rows,
            vec![(
                "crate_a".to_string(),
                "".to_string(),
                "api_one".to_string(),
                false
            )]
        );
        let mut rows = parse_use_body("crate_a::{api_two, api_three}");
        rows.sort();
        assert_eq!(rows.len(), 2);
        assert!(rows.iter().any(|r| r.2 == "api_two" && r.1.is_empty()));
        let rows = parse_use_body("crate_a::*");
        assert_eq!(rows.len(), 1);
        assert!(rows[0].3, "glob must be flagged");
        // Whitespace inside a path is trimmed per segment, never part of the
        // identity (covers odd `a ::b` spacing; rustfmt emits none).
        let rows = split_use_full("crate_a :: spaced");
        let (krate, _path, name, _glob) = rows.expect("spaced path parses");
        assert_eq!(krate, "crate_a");
        assert_eq!(name, "spaced");
    }

    #[test]
    fn path_filter_is_anchored() {
        assert!(path_filter_matches("src/other.rs", "other"));
        assert!(path_filter_matches("src/other.rs", "other.rs"));
        assert!(path_filter_matches("src/other.rs", "src/other"));
        assert!(path_filter_matches("src/other.rs", "src"));
        assert!(!path_filter_matches("src/another.rs", "other"));
        assert!(path_filter_matches("src/other.rs", "/tmp/rtf/src/other.rs"));
        assert!(!path_filter_matches(
            "src/other.rs",
            "/tmp/rtf/src/another.rs"
        ));
        assert!(path_filter_matches("src/other.rs", ""));
    }
}
