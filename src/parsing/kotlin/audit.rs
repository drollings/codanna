//! Kotlin parser audit module (delegating shim).

use super::KotlinParser;
use crate::parsing::audit::{
    AuditConfig, AuditError, AuditableParser, ParserAuditResult, ReportStyle,
};
use std::collections::{HashMap, HashSet};

impl AuditableParser for KotlinParser {
    fn ts_grammar() -> tree_sitter::Language {
        tree_sitter_kotlin::language()
    }

    fn new_audited_parser() -> Result<Self, String> {
        KotlinParser::new()
    }

    fn audit_config() -> AuditConfig {
        AuditConfig {
            report_title: "# Kotlin Parser Symbol Extraction Coverage Report",
            note_body: "Key nodes are symbol-producing constructs (classes, functions, imports).",
            example_file_ext: "kt",
            compact_parser_path: "kotlin/parser.rs",
            success_footer: "All tracked nodes are currently implemented ✅\n",
            key_nodes: &[
                "class_declaration",
                "object_declaration",
                "interface",
                "function_declaration",
                "property_declaration",
                "secondary_constructor",
                "primary_constructor",
                "companion_object",
                "enum_class_body",
                "type_alias",
                "package_header",
                "import_header",
                "import_list",
                "delegation_specifier",
                "annotation",
                "modifiers",
                "infix_expression",
            ],
            report_style: ReportStyle::Compact,
        }
    }
}

/// Summary of grammar coverage for the Kotlin parser
pub struct KotlinParserAudit {
    /// All node kinds discovered in the sampled code
    pub grammar_nodes: HashMap<String, u16>,
    /// Node kinds that the parser marked as handled during extraction
    pub implemented_nodes: HashSet<String>,
    /// Symbol kinds that ended up in the index
    pub extracted_symbol_kinds: HashSet<String>,
}

impl KotlinParserAudit {
    /// Run audit on a source file
    pub fn audit_file(path: &str) -> Result<Self, AuditError> {
        let result = crate::parsing::audit::audit_file::<KotlinParser>(path)?;
        Ok(Self::from_shared(result))
    }

    /// Run audit directly on a source snippet
    pub fn audit_code(code: &str) -> Result<Self, AuditError> {
        let result = crate::parsing::audit::audit_code::<KotlinParser>(code)?;
        Ok(Self::from_shared(result))
    }

    /// Produce a Markdown coverage report for docs or CI artifacts
    pub fn generate_report(&self) -> String {
        let result = ParserAuditResult {
            grammar_nodes: self.grammar_nodes.clone(),
            implemented_nodes: self.implemented_nodes.clone(),
            extracted_symbol_kinds: self.extracted_symbol_kinds.clone(),
        };
        let mut report =
            crate::parsing::audit::generate_report(&result, &KotlinParser::audit_config());
        KotlinParser::extra_report_sections(&result, &mut report);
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
    fn test_audit_simple_kotlin() {
        let code = r#"
package com.example

class MyClass {
    val property: Int = 42

    fun myMethod() {
        println("Hello")
    }
}

fun topLevelFunction() {
    println("World")
}
"#;

        let audit = KotlinParserAudit::audit_code(code).expect("audit should succeed");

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
            report.contains("Kotlin Parser"),
            "Report should contain header, got:\n{report}"
        );
    }
}
