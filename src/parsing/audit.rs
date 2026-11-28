//! Shared grammar-audit harness.
//!
//! This module is the single source of truth for parser coverage auditing.
//! Per-language `audit.rs` files only declare their grammar, parser
//! constructor, and key-node list, then delegate here.
//!
//! Audit output is a task-value measure (how much of the language is
//! covered), not a producer-confidence signal. Results never gate indexing,
//! caching, or persistence; they stay diagnostic-only.

use crate::io::format::format_utc_timestamp;
use crate::parsing::parser::{LanguageParser, NodeTracker};
use crate::types::{FileId, SymbolCounter};
use std::collections::{HashMap, HashSet};
#[cfg(test)]
use std::fmt;
use thiserror::Error;
use tree_sitter::Node;

/// Errors that can occur while running a parser coverage audit.
#[derive(Error, Debug)]
#[non_exhaustive]
pub enum AuditError {
    /// File system errors.
    #[error("Failed to read file: {0}\nSuggestion: Check that the path exists and is readable")]
    FileRead(#[from] std::io::Error),

    /// Tree-sitter language setup errors.
    #[error(
        "Failed to set language: {0}\nSuggestion: Check the tree-sitter grammar version and ABI"
    )]
    LanguageSetup(String),

    /// Tree-sitter returned no parse tree.
    #[error("Failed to parse code\nSuggestion: Check for encoding issues or empty input")]
    ParseFailure,

    /// Concrete parser construction failed.
    #[error("Failed to create parser: {0}\nSuggestion: Check parser initialization")]
    ParserCreation(String),

    /// Escape hatch for a future language needing bespoke failure context.
    /// Existing languages never construct this variant.
    #[error("Language-specific audit failure for {language}: {source}")]
    LanguageSpecific {
        language: &'static str,
        #[source]
        source: Box<dyn std::error::Error + Send + Sync>,
    },
}

/// Result type alias for audit operations.
pub type AuditResult<T> = Result<T, AuditError>;

/// Diagnostic-only outcome of auditing one code sample.
///
/// Field names intentionally mirror the legacy per-language `*ParserAudit`
/// structs and `AuditData` in the exploration harness so migration is mechanical.
#[derive(Debug, Default, Clone)]
pub struct ParserAuditResult {
    /// Nodes found in the audited file.
    pub grammar_nodes: HashMap<String, u16>,
    /// Nodes the parser explicitly handles (via `NodeTracker`).
    pub implemented_nodes: HashSet<String>,
    /// Symbol kinds the parser extracted.
    pub extracted_symbol_kinds: HashSet<String>,
}

impl ParserAuditResult {
    /// Outcome-coverage measure: handled nodes over observed nodes.
    ///
    /// This is task-value (how much is covered), not producer confidence.
    /// A parser can succeed without error and still score low.
    #[must_use]
    pub fn coverage_percentage(&self) -> f64 {
        if self.grammar_nodes.is_empty() {
            return 0.0;
        }
        (self.implemented_nodes.len() as f64 / self.grammar_nodes.len() as f64) * 100.0
    }
}

/// Which report family to emit.
///
/// Family `Detailed` covers 11 languages (c, clojure, cpp, csharp, go,
/// javascript, lua, php, python, rust, typescript).
/// Family `Compact` covers 4 languages (gdscript, java, kotlin, swift).
/// The split preserves byte-identical legacy output modulo timestamps.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ReportStyle {
    /// `❌ not found`, long legend, `Priority 1/2` headings.
    Detailed,
    /// `⭕ not found`, short legend, `Implementation Gaps` / `Missing Samples`.
    Compact,
}

/// Language-varying audit inputs. Shared logic never branches on language
/// identity except through this config.
#[derive(Debug, Clone, Copy)]
pub struct AuditConfig {
    /// Full first Markdown line, e.g. `"# Go Parser Symbol Extraction Coverage Report"`.
    pub report_title: &'static str,
    /// Inner note text, e.g. `"Key nodes are symbol-producing constructs (...)."`.
    pub note_body: &'static str,
    /// Extension used in `comprehensive.<ext>` hints (Detailed style only).
    pub example_file_ext: &'static str,
    /// Path used in Compact recommendations, e.g. `"go/parser.rs"`.
    pub compact_parser_path: &'static str,
    /// Footer emitted when both gaps and missing are empty.
    pub success_footer: &'static str,
    /// Nodes that count toward coverage.
    pub key_nodes: &'static [&'static str],
    /// Selects Detailed vs Compact rendering.
    pub report_style: ReportStyle,
}

/// Narrow polymorphism point for audit.
///
/// Implementors supply only grammar, construction, and config. The default
/// `extra_report_sections` hook is the open extension point for a future
/// language needing extra sections without editing shared code.
pub trait AuditableParser: LanguageParser + NodeTracker + Sized {
    /// Tree-sitter grammar for this language (e.g. TypeScript uses `LANGUAGE_TSX`).
    fn ts_grammar() -> tree_sitter::Language;
    /// Construct a fresh parser for auditing.
    fn new_audited_parser() -> Result<Self, String>;
    /// Language-varying report inputs.
    fn audit_config() -> AuditConfig;
    /// Override to append language-specific sections after the core report.
    /// Default is a no-op so existing reports stay byte-identical.
    fn extra_report_sections(_result: &ParserAuditResult, _report: &mut String) {}
}

/// Walk a tree and collect every node kind with its ID.
///
/// Iterative with an explicit stack so large ASTs cannot overflow the call
/// stack (matches the historically safest per-language implementation).
pub fn discover_nodes(node: Node<'_>, registry: &mut HashMap<String, u16>) {
    let mut stack = vec![node];
    while let Some(current) = stack.pop() {
        registry.insert(current.kind().to_string(), current.kind_id());
        let mut cursor = current.walk();
        for child in current.children(&mut cursor) {
            stack.push(child);
        }
    }
}

/// Legacy-compatible coverage percentage as a free function.
#[must_use]
pub fn coverage_percentage(result: &ParserAuditResult) -> f64 {
    result.coverage_percentage()
}

/// Render a coverage report for `result` using `config`.
///
/// The `gaps` vs `missing` partition is an outcome-correctness gate:
/// `gap` = node present in the file but not handled (needs parser work);
/// `missing` = key node absent from the file (needs better fixtures).
/// It must never be read as a confidence signal and never gates indexing.
pub fn generate_report(result: &ParserAuditResult, config: &AuditConfig) -> String {
    let mut report = String::new();

    report.push_str(config.report_title);
    report.push_str("\n\n");
    report.push_str(&format!("*Generated: {}*\n\n", format_utc_timestamp()));

    let key_implemented = config
        .key_nodes
        .iter()
        .filter(|n| result.implemented_nodes.contains(**n))
        .count();
    // Integer division matches all legacy reports; guard empty key_nodes.
    let coverage_pct = if config.key_nodes.is_empty() {
        0
    } else {
        (key_implemented * 100) / config.key_nodes.len()
    };

    report.push_str("## Summary\n");
    report.push_str(&format!(
        "- Key nodes: {}/{} ({}%)\n",
        key_implemented,
        config.key_nodes.len(),
        coverage_pct
    ));
    report.push_str(&format!(
        "- Symbol kinds extracted: {}\n",
        result.extracted_symbol_kinds.len()
    ));
    report.push_str(&format!("\n> **Note:** {}\n\n", config.note_body));

    report.push_str("## Coverage Table\n\n");
    report.push_str("| Node Type | ID | Status |\n");
    report.push_str("|-----------|-----|--------|\n");

    let mut gaps: Vec<&&str> = Vec::new();
    let mut missing: Vec<&&str> = Vec::new();

    for node_name in config.key_nodes {
        let status = if let Some(id) = result.grammar_nodes.get(*node_name) {
            if result.implemented_nodes.contains(*node_name) {
                format!("{id} | ✅ implemented")
            } else {
                gaps.push(node_name);
                format!("{id} | ⚠️ gap")
            }
        } else {
            missing.push(node_name);
            match config.report_style {
                ReportStyle::Detailed => "- | ❌ not found".to_string(),
                ReportStyle::Compact => "- | ⭕ not found".to_string(),
            }
        };
        report.push_str(&format!("| {node_name} | {status} |\n"));
    }

    report.push_str("\n## Legend\n\n");
    match config.report_style {
        ReportStyle::Detailed => {
            report.push_str(
                "- ✅ **implemented**: Node type is recognized and handled by the parser\n",
            );
            report.push_str("- ⚠️ **gap**: Node type exists in the grammar but not handled by parser (needs implementation)\n");
            report.push_str("- ❌ **not found**: Node type not present in the example file (may need better examples)\n");
        }
        ReportStyle::Compact => {
            report.push_str("- ✅ **implemented**: node type is handled by the parser\n");
            report.push_str(
                "- ⚠️ **gap**: node exists in grammar but parser does not currently extract it\n",
            );
            report.push_str("- ⭕ **not found**: node isn't present in the audited sample; add fixtures to verify\n");
        }
    }

    report.push_str("\n## Recommended Actions\n\n");
    match config.report_style {
        ReportStyle::Detailed => {
            if !gaps.is_empty() {
                report.push_str("### Priority 1: Implementation Gaps\n");
                report.push_str("These nodes exist in your code but aren't being captured:\n\n");
                for gap in &gaps {
                    report.push_str(&format!("- `{gap}`: Add parsing logic in parser.rs\n"));
                }
                report.push('\n');
            }
            if !missing.is_empty() {
                report.push_str("### Priority 2: Missing Examples\n");
                report.push_str("These nodes aren't in the comprehensive example. Consider:\n\n");
                for node in &missing {
                    report.push_str(&format!(
                        "- `{node}`: Add example to comprehensive.{} or verify node name\n",
                        config.example_file_ext
                    ));
                }
                report.push('\n');
            }
            if gaps.is_empty() && missing.is_empty() {
                report.push_str(config.success_footer);
            }
        }
        ReportStyle::Compact => {
            if !gaps.is_empty() {
                report.push_str("### Implementation Gaps\n");
                for gap in &gaps {
                    report.push_str(&format!(
                        "- `{gap}`: add handling in `{}` if symbol extraction is required.\n",
                        config.compact_parser_path
                    ));
                }
                report.push('\n');
            }
            if !missing.is_empty() {
                report.push_str("### Missing Samples\n");
                for node in &missing {
                    report.push_str(&format!(
                        "- `{node}`: include representative code in audit fixtures to track coverage.\n"
                    ));
                }
                report.push('\n');
            }
            if gaps.is_empty() && missing.is_empty() {
                report.push_str(config.success_footer);
            }
        }
    }

    report
}

/// Run an audit over in-memory `code` with parser `P`.
pub fn audit_code<P: AuditableParser>(code: &str) -> AuditResult<ParserAuditResult> {
    let mut parser = tree_sitter::Parser::new();
    let language = P::ts_grammar();
    parser
        .set_language(&language)
        .map_err(|e| AuditError::LanguageSetup(e.to_string()))?;

    let tree = parser.parse(code, None).ok_or(AuditError::ParseFailure)?;

    let mut grammar_nodes = HashMap::new();
    discover_nodes(tree.root_node(), &mut grammar_nodes);

    let mut lang_parser = P::new_audited_parser().map_err(AuditError::ParserCreation)?;
    let file_id = FileId(1);
    let mut symbol_counter = SymbolCounter::new();
    let symbols = lang_parser.parse(code, file_id, &mut symbol_counter);

    let mut extracted_symbol_kinds = HashSet::new();
    for symbol in &symbols {
        extracted_symbol_kinds.insert(format!("{:?}", symbol.kind));
    }

    let implemented_nodes: HashSet<String> = lang_parser
        .get_handled_nodes()
        .iter()
        .map(|handled_node| handled_node.name.clone())
        .collect();

    Ok(ParserAuditResult {
        grammar_nodes,
        implemented_nodes,
        extracted_symbol_kinds,
    })
}

/// Run an audit over the file at `path` with parser `P`.
pub fn audit_file<P: AuditableParser>(path: &str) -> AuditResult<ParserAuditResult> {
    let code = std::fs::read_to_string(path)?;
    audit_code::<P>(&code)
}

/// Convenience error for bridging `fmt`-level failures in tests.
#[cfg(test)]
#[derive(Debug)]
pub(crate) struct TestBridgeError(pub String);

#[cfg(test)]
impl fmt::Display for TestBridgeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.0)
    }
}

#[cfg(test)]
impl std::error::Error for TestBridgeError {}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::parsing::parser::{HandledNode, LanguageParser};
    use crate::types::FileId;
    use std::collections::HashSet;

    // --- M1: error taxonomy ---

    #[test]
    fn audit_error_display_matches_legacy_prefixes() {
        let cases = [
            (
                AuditError::LanguageSetup("boom".to_string()).to_string(),
                "Failed to set language: boom",
            ),
            (
                AuditError::ParserCreation("boom".to_string()).to_string(),
                "Failed to create parser: boom",
            ),
            (AuditError::ParseFailure.to_string(), "Failed to parse code"),
        ];
        for (display, legacy_prefix) in cases {
            assert!(
                display.starts_with(legacy_prefix),
                "display {display:?} should start with legacy {legacy_prefix:?}"
            );
        }
        let io_err = std::io::Error::new(std::io::ErrorKind::NotFound, "nope");
        let display = AuditError::FileRead(io_err).to_string();
        assert!(display.starts_with("Failed to read file:"));
    }

    #[test]
    fn audit_error_from_io_works() {
        let io_err = std::io::Error::other("disk gone");
        let err: AuditError = io_err.into();
        assert!(matches!(err, AuditError::FileRead(_)));
    }

    #[test]
    fn audit_error_language_specific_preserves_source() {
        use std::error::Error;
        let err = AuditError::LanguageSpecific {
            language: "hypothetical",
            source: Box::new(TestBridgeError("inner".to_string())),
        };
        let display = err.to_string();
        assert!(display.contains("hypothetical"));
        assert!(err.source().is_some());
    }

    // --- M2: result / discovery / report core ---

    fn go_like_config() -> AuditConfig {
        AuditConfig {
            report_title: "# Go Parser Symbol Extraction Coverage Report",
            note_body: "Key nodes are symbol-producing constructs (functions, types, imports).",
            example_file_ext: "go",
            compact_parser_path: "go/parser.rs",
            success_footer: "✨ **Excellent coverage!** All key nodes are implemented.\n",
            key_nodes: &["package_clause", "nope_missing", "function_declaration"],
            report_style: ReportStyle::Detailed,
        }
    }

    fn compact_like_config() -> AuditConfig {
        AuditConfig {
            report_title: "# Swift Parser Symbol Extraction Coverage Report",
            note_body: "Key nodes are symbol-producing constructs (classes, protocols, functions).",
            example_file_ext: "swift",
            compact_parser_path: "swift/parser.rs",
            success_footer: "All tracked nodes are currently implemented\n",
            key_nodes: &["class_declaration", "nope_missing"],
            report_style: ReportStyle::Compact,
        }
    }

    fn sample_result() -> ParserAuditResult {
        ParserAuditResult {
            grammar_nodes: HashMap::from([
                ("package_clause".to_string(), 1),
                ("function_declaration".to_string(), 2),
            ]),
            implemented_nodes: HashSet::from(["package_clause".to_string()]),
            extracted_symbol_kinds: HashSet::from(["Function".to_string()]),
        }
    }

    #[test]
    fn gaps_and_missing_partition_key_nodes_without_overlap() {
        let config = go_like_config();
        let result = sample_result();
        let report = generate_report(&result, &config);
        // function_declaration present but unhandled -> gap; nope_missing absent -> missing.
        assert!(report.contains("| function_declaration | 2 | ⚠️ gap |"));
        assert!(report.contains("| nope_missing | - | ❌ not found |"));
        assert!(report.contains("| package_clause | 1 | ✅ implemented |"));
        assert!(report.contains("### Priority 1: Implementation Gaps"));
        assert!(report.contains("### Priority 2: Missing Examples"));
        assert!(report.contains("comprehensive.go"));
    }

    #[test]
    fn compact_style_uses_distinct_markers_and_paths() {
        let config = compact_like_config();
        let result = ParserAuditResult {
            grammar_nodes: HashMap::from([("class_declaration".to_string(), 7)]),
            implemented_nodes: HashSet::new(),
            extracted_symbol_kinds: HashSet::new(),
        };
        let report = generate_report(&result, &config);
        assert!(report.contains("| class_declaration | 7 | ⚠️ gap |"));
        assert!(report.contains("| nope_missing | - | ⭕ not found |"));
        assert!(!report.contains('❌'));
        assert!(report.contains("### Implementation Gaps"));
        assert!(report.contains("### Missing Samples"));
        assert!(report.contains("`swift/parser.rs`"));
        assert!(!report.contains("comprehensive."));
    }

    #[test]
    fn empty_grammar_yields_zero_coverage_without_panic() {
        let empty = ParserAuditResult::default();
        assert_eq!(empty.coverage_percentage(), 0.0);
        assert_eq!(coverage_percentage(&empty), 0.0);
        let config = go_like_config();
        let report = generate_report(&empty, &config);
        assert!(report.contains("- Key nodes: 0/3 (0%)"));
    }

    #[test]
    fn success_footer_used_when_no_gaps_or_missing() {
        let config = go_like_config();
        let result = ParserAuditResult {
            grammar_nodes: HashMap::from([("package_clause".to_string(), 1)]),
            implemented_nodes: HashSet::from(["package_clause".to_string()]),
            extracted_symbol_kinds: HashSet::new(),
        };
        let single = AuditConfig {
            key_nodes: &["package_clause"],
            ..config
        };
        let report = generate_report(&result, &single);
        assert!(report.contains("Excellent coverage"));
    }

    #[test]
    fn discover_nodes_collects_nested_kinds() {
        let mut parser = tree_sitter::Parser::new();
        let language: tree_sitter::Language = tree_sitter_go::LANGUAGE.into();
        parser.set_language(&language).unwrap();
        let tree = parser.parse("package main\n", None).unwrap();
        let mut registry = HashMap::new();
        discover_nodes(tree.root_node(), &mut registry);
        assert!(registry.contains_key("source_file"));
        assert!(registry.contains_key("package_clause"));
    }

    // --- M3: generic runner + trait ---

    struct FakeParser {
        state: crate::parsing::parser::NodeTrackingState,
    }

    impl LanguageParser for FakeParser {
        fn parse(
            &mut self,
            _code: &str,
            _file_id: FileId,
            _counter: &mut SymbolCounter,
        ) -> Vec<crate::Symbol> {
            use crate::parsing::parser::NodeTracker;
            self.register_handled_node("fake_node", 1);
            Vec::new()
        }
        fn as_any(&self) -> &dyn std::any::Any {
            self
        }
        fn extract_doc_comment(&self, _node: &tree_sitter::Node, _code: &str) -> Option<String> {
            None
        }
        fn find_calls<'a>(&mut self, _code: &'a str) -> Vec<(&'a str, &'a str, crate::Range)> {
            Vec::new()
        }
        fn find_implementations<'a>(
            &mut self,
            _code: &'a str,
        ) -> Vec<(&'a str, &'a str, crate::Range)> {
            Vec::new()
        }
        fn find_uses<'a>(&mut self, _code: &'a str) -> Vec<(&'a str, &'a str, crate::Range)> {
            Vec::new()
        }
        fn find_defines<'a>(&mut self, _code: &'a str) -> Vec<(&'a str, &'a str, crate::Range)> {
            Vec::new()
        }
        fn find_imports(&mut self, _code: &str, _file_id: FileId) -> Vec<crate::parsing::Import> {
            Vec::new()
        }
        fn language(&self) -> crate::parsing::Language {
            crate::parsing::Language::Go
        }
    }

    impl crate::parsing::parser::NodeTracker for FakeParser {
        fn get_handled_nodes(&self) -> &HashSet<HandledNode> {
            self.state.get_handled_nodes()
        }
        fn register_handled_node(&mut self, kind: &str, id: u16) {
            self.state.register_handled_node(kind, id);
        }
    }

    impl AuditableParser for FakeParser {
        fn ts_grammar() -> tree_sitter::Language {
            tree_sitter_go::LANGUAGE.into()
        }
        fn new_audited_parser() -> Result<Self, String> {
            Ok(Self {
                state: crate::parsing::parser::NodeTrackingState::new(),
            })
        }
        fn audit_config() -> AuditConfig {
            AuditConfig {
                report_title: "# Fake Parser Coverage Report",
                note_body: "Key nodes are fake.",
                example_file_ext: "fake",
                compact_parser_path: "fake/parser.rs",
                success_footer: "done\n",
                key_nodes: &["source_file"],
                report_style: ReportStyle::Detailed,
            }
        }
    }

    struct HookedFakeParser(FakeParser);

    impl LanguageParser for HookedFakeParser {
        fn parse(
            &mut self,
            code: &str,
            file_id: FileId,
            counter: &mut SymbolCounter,
        ) -> Vec<crate::Symbol> {
            self.0.parse(code, file_id, counter)
        }
        fn as_any(&self) -> &dyn std::any::Any {
            self
        }
        fn extract_doc_comment(&self, node: &tree_sitter::Node, code: &str) -> Option<String> {
            self.0.extract_doc_comment(node, code)
        }
        fn find_calls<'a>(&mut self, code: &'a str) -> Vec<(&'a str, &'a str, crate::Range)> {
            self.0.find_calls(code)
        }
        fn find_implementations<'a>(
            &mut self,
            code: &'a str,
        ) -> Vec<(&'a str, &'a str, crate::Range)> {
            self.0.find_implementations(code)
        }
        fn find_uses<'a>(&mut self, _code: &'a str) -> Vec<(&'a str, &'a str, crate::Range)> {
            Vec::new()
        }
        fn find_defines<'a>(&mut self, _code: &'a str) -> Vec<(&'a str, &'a str, crate::Range)> {
            Vec::new()
        }
        fn find_imports(&mut self, _code: &str, _file_id: FileId) -> Vec<crate::parsing::Import> {
            Vec::new()
        }
        fn language(&self) -> crate::parsing::Language {
            crate::parsing::Language::Go
        }
    }

    impl crate::parsing::parser::NodeTracker for HookedFakeParser {
        fn get_handled_nodes(&self) -> &HashSet<HandledNode> {
            self.0.get_handled_nodes()
        }
        fn register_handled_node(&mut self, kind: &str, id: u16) {
            self.0.register_handled_node(kind, id);
        }
    }

    impl AuditableParser for HookedFakeParser {
        fn ts_grammar() -> tree_sitter::Language {
            tree_sitter_go::LANGUAGE.into()
        }
        fn new_audited_parser() -> Result<Self, String> {
            Ok(Self(FakeParser {
                state: crate::parsing::parser::NodeTrackingState::new(),
            }))
        }
        fn audit_config() -> AuditConfig {
            FakeParser::audit_config()
        }
        fn extra_report_sections(_result: &ParserAuditResult, report: &mut String) {
            report.push_str("\n## Extra\n");
        }
    }

    #[test]
    fn generic_audit_code_collects_tracked_nodes() {
        let result = audit_code::<FakeParser>("package main\n").unwrap();
        assert!(result.grammar_nodes.contains_key("source_file"));
        assert!(result.implemented_nodes.contains("fake_node"));
    }

    #[test]
    fn generic_audit_file_round_trips_temp_file() {
        let dir = std::env::temp_dir();
        let path = dir.join("codanna_audit_smoke_tmp.go");
        std::fs::write(&path, "package main\n").unwrap();
        let result = audit_file::<FakeParser>(path.to_str().unwrap()).unwrap();
        assert!(result.grammar_nodes.contains_key("source_file"));
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn extra_report_sections_hook_is_invoked() {
        let mut report = String::from("base\n");
        HookedFakeParser::extra_report_sections(&ParserAuditResult::default(), &mut report);
        assert!(report.contains("## Extra"));
        let mut plain = String::from("base\n");
        FakeParser::extra_report_sections(&ParserAuditResult::default(), &mut plain);
        assert_eq!(plain, "base\n");
    }
}
