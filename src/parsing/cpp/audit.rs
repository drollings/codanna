//! C++ parser audit module (delegating shim).

use super::CppParser;
use crate::parsing::audit::{
    AuditConfig, AuditError, AuditableParser, ParserAuditResult, ReportStyle,
};
use std::collections::{HashMap, HashSet};

impl AuditableParser for CppParser {
    fn ts_grammar() -> tree_sitter::Language {
        tree_sitter_cpp::LANGUAGE.into()
    }

    fn new_audited_parser() -> Result<Self, String> {
        CppParser::new()
    }

    fn audit_config() -> AuditConfig {
        AuditConfig {
            report_title: "# C++ Parser Coverage Report",
            note_body: "Key nodes are symbol-producing constructs (classes, functions, templates).",
            example_file_ext: "cpp",
            compact_parser_path: "cpp/parser.rs",
            success_footer: "✨ **Excellent coverage!** All key nodes are implemented.\n",
            key_nodes: &[
                "translation_unit",
                "function_definition",
                "class_specifier",
                "struct_specifier",
                "union_specifier",
                "enum_specifier",
                "namespace_definition",
                "template_declaration",
                "template_function",
                "template_type",
                "function_declarator",
                "init_declarator",
                "parameter_declaration",
                "field_declaration",
                "type_definition",
                "alias_declaration",
                "access_specifier",
                "base_class_clause",
                "destructor_name",
                "operator_name",
                "field_initializer_list",
                "lambda_expression",
                "using_declaration",
                "call_expression",
                "field_expression",
                "qualified_identifier",
            ],
            report_style: ReportStyle::Detailed,
        }
    }
}

pub struct CppParserAudit {
    /// Nodes found in the grammar/file
    pub grammar_nodes: HashMap<String, u16>,
    /// Nodes our parser actually processes (from tracking parse calls)
    pub implemented_nodes: HashSet<String>,
    /// Symbols actually extracted
    pub extracted_symbol_kinds: HashSet<String>,
}

impl CppParserAudit {
    /// Run audit on a C++ source file
    pub fn audit_file(file_path: &str) -> Result<Self, AuditError> {
        let result = crate::parsing::audit::audit_file::<CppParser>(file_path)?;
        Ok(Self::from_shared(result))
    }

    /// Run audit on C++ source code
    pub fn audit_code(code: &str) -> Result<Self, AuditError> {
        let result = crate::parsing::audit::audit_code::<CppParser>(code)?;
        Ok(Self::from_shared(result))
    }

    /// Get coverage percentage (nodes implemented vs total)
    pub fn coverage_percentage(&self) -> f64 {
        let result = self.as_shared();
        crate::parsing::audit::coverage_percentage(&result)
    }

    /// Generate coverage report
    pub fn generate_report(&self) -> String {
        let result = self.as_shared();
        let mut report =
            crate::parsing::audit::generate_report(&result, &CppParser::audit_config());
        CppParser::extra_report_sections(&result, &mut report);
        report
    }

    fn as_shared(&self) -> ParserAuditResult {
        ParserAuditResult {
            grammar_nodes: self.grammar_nodes.clone(),
            implemented_nodes: self.implemented_nodes.clone(),
            extracted_symbol_kinds: self.extracted_symbol_kinds.clone(),
        }
    }

    fn from_shared(result: ParserAuditResult) -> Self {
        Self {
            grammar_nodes: result.grammar_nodes,
            implemented_nodes: result.implemented_nodes,
            extracted_symbol_kinds: result.extracted_symbol_kinds,
        }
    }
}
