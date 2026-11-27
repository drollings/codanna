//! Rust parser audit module (delegating shim).

use super::RustParser;
use crate::parsing::audit::{
    AuditConfig, AuditError, AuditableParser, ParserAuditResult, ReportStyle,
};
use std::collections::{HashMap, HashSet};

impl AuditableParser for RustParser {
    fn ts_grammar() -> tree_sitter::Language {
        tree_sitter_rust::LANGUAGE.into()
    }

    fn new_audited_parser() -> Result<Self, String> {
        RustParser::new()
    }

    fn audit_config() -> AuditConfig {
        AuditConfig {
            report_title: "# Rust Parser Coverage Report",
            note_body: "Key nodes are symbol-producing constructs (functions, structs, traits).",
            example_file_ext: "rs",
            compact_parser_path: "rust/parser.rs",
            success_footer: "✨ **Excellent coverage!** All key nodes are implemented.\n",
            key_nodes: &[
                "function_item",
                "impl_item",
                "trait_item",
                "struct_item",
                "enum_item",
                "mod_item",
                "const_item",
                "static_item",
                "type_item",
                "macro_definition",
                "field_declaration",
                "enum_variant",
                "function_signature_item",
                "associated_type",
                "use_declaration",
                "use_as_clause",
                "use_wildcard",
                "use_list",
                "parameter",
                "type_parameter",
                "lifetime",
                "closure_expression",
                "async_block",
            ],
            report_style: ReportStyle::Detailed,
        }
    }
}

pub struct RustParserAudit {
    /// Nodes found in the grammar/file
    pub grammar_nodes: HashMap<String, u16>,
    /// Nodes our parser actually processes (from tracking parse calls)
    pub implemented_nodes: HashSet<String>,
    /// Symbols actually extracted
    pub extracted_symbol_kinds: HashSet<String>,
}

impl RustParserAudit {
    /// Run audit on a Rust source file
    pub fn audit_file(file_path: &str) -> Result<Self, AuditError> {
        let result = crate::parsing::audit::audit_file::<RustParser>(file_path)?;
        Ok(Self::from_shared(result))
    }

    /// Run audit on Rust source code
    pub fn audit_code(code: &str) -> Result<Self, AuditError> {
        let result = crate::parsing::audit::audit_code::<RustParser>(code)?;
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
            crate::parsing::audit::generate_report(&result, &RustParser::audit_config());
        RustParser::extra_report_sections(&result, &mut report);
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
    fn test_audit_simple_rust() {
        let code = r#"
pub struct Example {
    field: String,
}

impl Example {
    pub fn new() -> Self {
        Self { field: String::new() }
    }
}
"#;

        let audit = RustParserAudit::audit_code(code).unwrap();

        // Should find these nodes in the code
        assert!(audit.grammar_nodes.contains_key("struct_item"));
        assert!(audit.grammar_nodes.contains_key("impl_item"));
        assert!(audit.grammar_nodes.contains_key("function_item"));

        // Should extract Struct and Method symbols
        assert!(audit.extracted_symbol_kinds.contains("Struct"));
        assert!(audit.extracted_symbol_kinds.contains("Method"));
    }
}
