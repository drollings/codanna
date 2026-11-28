//! Swift parser audit module (delegating shim).

use super::SwiftParser;
use crate::parsing::audit::{
    AuditConfig, AuditError, AuditableParser, ParserAuditResult, ReportStyle,
};
use std::collections::{HashMap, HashSet};

impl AuditableParser for SwiftParser {
    fn ts_grammar() -> tree_sitter::Language {
        tree_sitter_swift::LANGUAGE.into()
    }

    fn new_audited_parser() -> Result<Self, String> {
        SwiftParser::new()
    }

    fn audit_config() -> AuditConfig {
        AuditConfig {
            report_title: "# Swift Parser Symbol Extraction Coverage Report",
            note_body: "Key nodes are symbol-producing constructs (classes, protocols, functions).",
            example_file_ext: "swift",
            compact_parser_path: "swift/parser.rs",
            success_footer: "All tracked nodes are currently implemented\n",
            key_nodes: &[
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
            ],
            report_style: ReportStyle::Compact,
        }
    }
}

pub struct SwiftParserAudit {
    /// Nodes found in the grammar/file
    pub grammar_nodes: HashMap<String, u16>,
    /// Nodes our parser actually processes (from tracking parse calls)
    pub implemented_nodes: HashSet<String>,
    /// Symbols actually extracted
    pub extracted_symbol_kinds: HashSet<String>,
}

impl SwiftParserAudit {
    /// Run audit on a Swift source file
    pub fn audit_file(path: &str) -> Result<Self, AuditError> {
        let result = crate::parsing::audit::audit_file::<SwiftParser>(path)?;
        Ok(Self::from_shared(result))
    }

    /// Run audit on Swift source code
    pub fn audit_code(code: &str) -> Result<Self, AuditError> {
        let result = crate::parsing::audit::audit_code::<SwiftParser>(code)?;
        Ok(Self::from_shared(result))
    }

    /// Generate coverage report
    pub fn generate_report(&self) -> String {
        let result = ParserAuditResult {
            grammar_nodes: self.grammar_nodes.clone(),
            implemented_nodes: self.implemented_nodes.clone(),
            extracted_symbol_kinds: self.extracted_symbol_kinds.clone(),
        };
        let mut report =
            crate::parsing::audit::generate_report(&result, &SwiftParser::audit_config());
        SwiftParser::extra_report_sections(&result, &mut report);
        report
    }

    fn from_shared(result: ParserAuditResult) -> Self {
        Self {
            grammar_nodes: result.grammar_nodes,
            implemented_nodes: result.implemented_nodes,
            extracted_symbol_kinds: result.extracted_symbol_kinds,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_audit_simple_swift() {
        let code = r#"
import Foundation

public class MyClass {
    var property: Int = 42

    func myMethod() {
        print("Hello")
    }
}

struct MyStruct {
    let name: String
}

func topLevelFunction() {
    print("World")
}
"#;

        let audit = SwiftParserAudit::audit_code(code).expect("audit should succeed");

        assert!(
            audit.grammar_nodes.contains_key("class_declaration")
                || !audit.grammar_nodes.is_empty(),
            "Class declarations should be discovered or some nodes found"
        );

        // Check that we extracted some symbols
        assert!(
            !audit.extracted_symbol_kinds.is_empty(),
            "Should extract some symbol kinds"
        );

        let report = audit.generate_report();
        assert!(
            report.contains("Swift Parser"),
            "Report should contain header, got:\n{report}"
        );
    }
}
