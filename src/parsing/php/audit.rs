//! PHP parser audit module (delegating shim).

use super::PhpParser;
use crate::parsing::audit::{
    AuditConfig, AuditError, AuditableParser, ParserAuditResult, ReportStyle,
};
use std::collections::{HashMap, HashSet};

impl AuditableParser for PhpParser {
    fn ts_grammar() -> tree_sitter::Language {
        tree_sitter_php::LANGUAGE_PHP.into()
    }

    fn new_audited_parser() -> Result<Self, String> {
        PhpParser::new().map_err(|e| e.to_string())
    }

    fn audit_config() -> AuditConfig {
        AuditConfig {
            report_title: "# PHP Parser Coverage Report",
            note_body: "Key nodes are symbol-producing constructs (classes, functions, traits).",
            example_file_ext: "php",
            compact_parser_path: "php/parser.rs",
            success_footer: "✨ **Excellent coverage!** All key nodes are implemented.\n",
            key_nodes: &[
                "namespace_definition",
                "namespace_use_declaration",
                "class_declaration",
                "interface_declaration",
                "trait_declaration",
                "enum_declaration",
                "method_declaration",
                "function_definition",
                "property_declaration",
                "const_declaration",
                "simple_parameter",
                "property_promotion_parameter",
                "variadic_parameter",
                "anonymous_function",
                "arrow_function",
                "attribute_list",
                "attribute_group",
                "attribute",
                "function_call_expression",
                "member_call_expression",
                "scoped_call_expression",
            ],
            report_style: ReportStyle::Detailed,
        }
    }
}

pub struct PhpParserAudit {
    /// Nodes found in the grammar/file
    pub grammar_nodes: HashMap<String, u16>,
    /// Nodes our parser actually processes (from tracking parse calls)
    pub implemented_nodes: HashSet<String>,
    /// Symbols actually extracted
    pub extracted_symbol_kinds: HashSet<String>,
}

impl PhpParserAudit {
    /// Run audit on a PHP source file
    pub fn audit_file(file_path: &str) -> Result<Self, AuditError> {
        let result = crate::parsing::audit::audit_file::<PhpParser>(file_path)?;
        Ok(Self::from_shared(result))
    }

    /// Run audit on PHP source code
    pub fn audit_code(code: &str) -> Result<Self, AuditError> {
        let result = crate::parsing::audit::audit_code::<PhpParser>(code)?;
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
            crate::parsing::audit::generate_report(&result, &PhpParser::audit_config());
        PhpParser::extra_report_sections(&result, &mut report);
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
    fn test_audit_simple_php() {
        let code = r#"<?php
namespace App;

class Example {
    public function test() {
        echo "Hello";
    }
}
"#;

        let audit = PhpParserAudit::audit_code(code).unwrap();

        // Should find these nodes in the code
        assert!(audit.grammar_nodes.contains_key("namespace_definition"));
        assert!(audit.grammar_nodes.contains_key("class_declaration"));
        assert!(audit.grammar_nodes.contains_key("method_declaration"));

        // Should extract Class and Method symbols
        assert!(audit.extracted_symbol_kinds.contains("Class"));
        assert!(audit.extracted_symbol_kinds.contains("Method"));
    }
}
