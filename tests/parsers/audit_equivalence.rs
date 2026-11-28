//! Equivalence calibration for the shared audit harness.
//!
//! Compares legacy per-language `*ParserAudit` output against the shared
//! `crate::parsing::audit` implementation. Timestamp lines are normalized
//! before comparison. This is the control gate before any migration.

use codanna::parsing::audit::{
    AuditConfig, AuditableParser, ParserAuditResult, ReportStyle, audit_code, generate_report,
};
use codanna::parsing::{GoParser, LanguageParser, NodeTracker, SwiftParser};
use std::collections::{HashMap, HashSet};

fn normalize_report(report: &str) -> String {
    report
        .lines()
        .map(|line| {
            if line.starts_with("*Generated:") {
                "*Generated: TIMESTAMP*"
            } else {
                line
            }
        })
        .collect::<Vec<_>>()
        .join("\n")
}

const GO_KEY_NODES: &[&str] = &[
    "package_clause",
    "import_declaration",
    "import_spec",
    "function_declaration",
    "method_declaration",
    "type_declaration",
    "type_spec",
    "type_alias",
    "struct_type",
    "interface_type",
    "var_declaration",
    "var_spec",
    "const_declaration",
    "const_spec",
    "field_declaration",
    "parameter_declaration",
    "short_var_declaration",
    "func_literal",
    "method_elem",
    "field_identifier",
    "type_identifier",
    "package_identifier",
];

const SWIFT_KEY_NODES: &[&str] = &[
    "class_declaration",
    "protocol_declaration",
    "function_declaration",
    "init_declaration",
    "infix_expression",
    "deinit_declaration",
    "property_declaration",
    "enum_entry",
    "typealias_declaration",
    "subscript_declaration",
    "import_declaration",
    "visibility_modifier",
    "modifiers",
    "inheritance_specifier",
    "type_constraint",
    "associatedtype_declaration",
    "where_keyword",
    "switch_statement",
    "switch_entry",
    "willset_didset_block",
    "as_expression",
    "dictionary_type",
    "boolean_literal",
    "ternary_expression",
    "while_statement",
    "opaque_type",
];

fn go_config() -> AuditConfig {
    AuditConfig {
        report_title: "# Go Parser Symbol Extraction Coverage Report",
        note_body: "Key nodes are symbol-producing constructs (functions, types, imports).",
        example_file_ext: "go",
        compact_parser_path: "go/parser.rs",
        success_footer: "✨ **Excellent coverage!** All key nodes are implemented.\n",
        key_nodes: GO_KEY_NODES,
        report_style: ReportStyle::Detailed,
    }
}

fn swift_config() -> AuditConfig {
    AuditConfig {
        report_title: "# Swift Parser Symbol Extraction Coverage Report",
        note_body: "Key nodes are symbol-producing constructs (classes, protocols, functions).",
        example_file_ext: "swift",
        compact_parser_path: "swift/parser.rs",
        success_footer: "All tracked nodes are currently implemented\n",
        key_nodes: SWIFT_KEY_NODES,
        report_style: ReportStyle::Compact,
    }
}

struct GoAdapter {
    inner: GoParser,
}

impl LanguageParser for GoAdapter {
    fn parse(
        &mut self,
        code: &str,
        file_id: codanna::FileId,
        counter: &mut codanna::types::SymbolCounter,
    ) -> Vec<codanna::Symbol> {
        self.inner.parse(code, file_id, counter)
    }
    fn as_any(&self) -> &dyn std::any::Any {
        self
    }
    fn extract_doc_comment(&self, node: &tree_sitter::Node, code: &str) -> Option<String> {
        self.inner.extract_doc_comment(node, code)
    }
    fn find_calls<'a>(&mut self, code: &'a str) -> Vec<(&'a str, &'a str, codanna::Range)> {
        self.inner.find_calls(code)
    }
    fn find_implementations<'a>(
        &mut self,
        code: &'a str,
    ) -> Vec<(&'a str, &'a str, codanna::Range)> {
        self.inner.find_implementations(code)
    }
    fn find_uses<'a>(&mut self, code: &'a str) -> Vec<(&'a str, &'a str, codanna::Range)> {
        self.inner.find_uses(code)
    }
    fn find_defines<'a>(&mut self, code: &'a str) -> Vec<(&'a str, &'a str, codanna::Range)> {
        self.inner.find_defines(code)
    }
    fn find_imports(
        &mut self,
        code: &str,
        file_id: codanna::FileId,
    ) -> Vec<codanna::parsing::Import> {
        self.inner.find_imports(code, file_id)
    }
    fn language(&self) -> codanna::parsing::Language {
        codanna::parsing::Language::Go
    }
}

impl NodeTracker for GoAdapter {
    fn get_handled_nodes(&self) -> &HashSet<codanna::parsing::parser::HandledNode> {
        self.inner.get_handled_nodes()
    }
    fn register_handled_node(&mut self, kind: &str, id: u16) {
        self.inner.register_handled_node(kind, id);
    }
}

impl AuditableParser for GoAdapter {
    fn ts_grammar() -> tree_sitter::Language {
        tree_sitter_go::LANGUAGE.into()
    }
    fn new_audited_parser() -> Result<Self, String> {
        Ok(Self {
            inner: GoParser::new()?,
        })
    }
    fn audit_config() -> AuditConfig {
        go_config()
    }
}

struct SwiftAdapter {
    inner: SwiftParser,
}

impl LanguageParser for SwiftAdapter {
    fn parse(
        &mut self,
        code: &str,
        file_id: codanna::FileId,
        counter: &mut codanna::types::SymbolCounter,
    ) -> Vec<codanna::Symbol> {
        self.inner.parse(code, file_id, counter)
    }
    fn as_any(&self) -> &dyn std::any::Any {
        self
    }
    fn extract_doc_comment(&self, node: &tree_sitter::Node, code: &str) -> Option<String> {
        self.inner.extract_doc_comment(node, code)
    }
    fn find_calls<'a>(&mut self, code: &'a str) -> Vec<(&'a str, &'a str, codanna::Range)> {
        self.inner.find_calls(code)
    }
    fn find_implementations<'a>(
        &mut self,
        code: &'a str,
    ) -> Vec<(&'a str, &'a str, codanna::Range)> {
        self.inner.find_implementations(code)
    }
    fn find_uses<'a>(&mut self, code: &'a str) -> Vec<(&'a str, &'a str, codanna::Range)> {
        self.inner.find_uses(code)
    }
    fn find_defines<'a>(&mut self, code: &'a str) -> Vec<(&'a str, &'a str, codanna::Range)> {
        self.inner.find_defines(code)
    }
    fn find_imports(
        &mut self,
        code: &str,
        file_id: codanna::FileId,
    ) -> Vec<codanna::parsing::Import> {
        self.inner.find_imports(code, file_id)
    }
    fn language(&self) -> codanna::parsing::Language {
        codanna::parsing::Language::Swift
    }
}

impl NodeTracker for SwiftAdapter {
    fn get_handled_nodes(&self) -> &HashSet<codanna::parsing::parser::HandledNode> {
        self.inner.get_handled_nodes()
    }
    fn register_handled_node(&mut self, kind: &str, id: u16) {
        self.inner.register_handled_node(kind, id);
    }
}

impl AuditableParser for SwiftAdapter {
    fn ts_grammar() -> tree_sitter::Language {
        tree_sitter_swift::LANGUAGE.into()
    }
    fn new_audited_parser() -> Result<Self, String> {
        Ok(Self {
            inner: SwiftParser::new()?,
        })
    }
    fn audit_config() -> AuditConfig {
        swift_config()
    }
}

fn to_shared(
    result_grammar: HashMap<String, u16>,
    implemented: HashSet<String>,
    kinds: HashSet<String>,
) -> ParserAuditResult {
    ParserAuditResult {
        grammar_nodes: result_grammar,
        implemented_nodes: implemented,
        extracted_symbol_kinds: kinds,
    }
}

#[test]
fn audit_equivalence_go_minimal_snippet() {
    use codanna::parsing::go::audit::GoParserAudit;
    let code = "package main\n\nimport \"fmt\"\n\nfunc main() {\n fmt.Println(\"Hello\")\n}\n";
    let legacy = GoParserAudit::audit_code(code).unwrap();
    let shared = audit_code::<GoAdapter>(code).unwrap();

    // Exact set equality: precision/recall 100% vs legacy.
    assert_eq!(legacy.grammar_nodes, shared.grammar_nodes);
    assert_eq!(legacy.implemented_nodes, shared.implemented_nodes);
    assert_eq!(legacy.extracted_symbol_kinds, shared.extracted_symbol_kinds);

    let legacy_report = normalize_report(&legacy.generate_report());
    let shared_report = normalize_report(&generate_report(
        &to_shared(
            legacy.grammar_nodes.clone(),
            legacy.implemented_nodes.clone(),
            legacy.extracted_symbol_kinds.clone(),
        ),
        &go_config(),
    ));
    assert_eq!(legacy_report, shared_report);
}

#[test]
fn audit_equivalence_go_empty_input_control_group() {
    use codanna::parsing::go::audit::GoParserAudit;
    let legacy = GoParserAudit::audit_code("").unwrap();
    let shared = audit_code::<GoAdapter>("").unwrap();
    assert_eq!(legacy.grammar_nodes, shared.grammar_nodes);
    assert_eq!(legacy.implemented_nodes, shared.implemented_nodes);

    // Control group that must NOT fire: empty input yields no implemented
    // key nodes and therefore zero gaps.
    let gaps: Vec<_> = go_config()
        .key_nodes
        .iter()
        .filter(|n| {
            legacy.grammar_nodes.contains_key(**n) && !legacy.implemented_nodes.contains(**n)
        })
        .collect();
    assert!(
        gaps.is_empty(),
        "empty input must not report gaps: {gaps:?}"
    );

    let legacy_report = normalize_report(&legacy.generate_report());
    let shared_report = normalize_report(&generate_report(
        &to_shared(
            legacy.grammar_nodes.clone(),
            legacy.implemented_nodes.clone(),
            legacy.extracted_symbol_kinds.clone(),
        ),
        &go_config(),
    ));
    assert_eq!(legacy_report, shared_report);
}

#[test]
fn audit_equivalence_swift_compact_family() {
    use codanna::parsing::swift::audit::SwiftParserAudit;
    let code =
        "import Foundation\n\nclass Greeter {\n func greet() -> String { return \"hi\" }\n}\n";
    let legacy = SwiftParserAudit::audit_code(code).unwrap();
    let shared = audit_code::<SwiftAdapter>(code).unwrap();

    assert_eq!(legacy.grammar_nodes, shared.grammar_nodes);
    assert_eq!(legacy.implemented_nodes, shared.implemented_nodes);
    assert_eq!(legacy.extracted_symbol_kinds, shared.extracted_symbol_kinds);

    // Absent key nodes must land in missing (⭕), never gap.
    for key in SWIFT_KEY_NODES {
        if !legacy.grammar_nodes.contains_key(*key) {
            assert!(
                !legacy.implemented_nodes.contains(*key),
                "absent node {key} must not be marked implemented"
            );
        }
    }

    let legacy_report = normalize_report(&legacy.generate_report());
    let shared_report = normalize_report(&generate_report(
        &to_shared(
            legacy.grammar_nodes.clone(),
            legacy.implemented_nodes.clone(),
            legacy.extracted_symbol_kinds.clone(),
        ),
        &swift_config(),
    ));
    assert_eq!(legacy_report, shared_report);
}
