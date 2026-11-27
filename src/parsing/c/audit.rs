//! C parser audit module (delegating shim).

use super::CParser;
use crate::parsing::audit::{
    AuditConfig, AuditError, AuditableParser, ParserAuditResult, ReportStyle,
};
use std::collections::{HashMap, HashSet};

impl AuditableParser for CParser {
    fn ts_grammar() -> tree_sitter::Language {
        tree_sitter_c::LANGUAGE.into()
    }

    fn new_audited_parser() -> Result<Self, String> {
        CParser::new()
    }

    fn audit_config() -> AuditConfig {
        AuditConfig {
            report_title: "# C Parser Coverage Report",
            note_body: "Key nodes are symbol-producing constructs (functions, structs, typedefs).",
            example_file_ext: "c",
            compact_parser_path: "c/parser.rs",
            success_footer: "✨ **Excellent coverage!** All key nodes are implemented.\n",
            key_nodes: &[
                "translation_unit",
                "function_definition",
                "declaration",
                "struct_specifier",
                "union_specifier",
                "enum_specifier",
                "typedef_declaration",
                "init_declarator",
                "parameter_declaration",
                "field_declaration",
                "enumerator",
                "macro_definition",
                "preproc_include",
                "compound_statement",
                "if_statement",
                "while_statement",
                "for_statement",
                "do_statement",
                "switch_statement",
                "case_statement",
                "expression_statement",
            ],
            report_style: ReportStyle::Detailed,
        }
    }
}

pub struct CParserAudit {
    /// Nodes found in the grammar/file
    pub grammar_nodes: HashMap<String, u16>,
    /// Nodes our parser actually processes (from tracking parse calls)
    pub implemented_nodes: HashSet<String>,
    /// Symbols actually extracted
    pub extracted_symbol_kinds: HashSet<String>,
}

impl CParserAudit {
    /// Run audit on a C source file
    pub fn audit_file(file_path: &str) -> Result<Self, AuditError> {
        let result = crate::parsing::audit::audit_file::<CParser>(file_path)?;
        Ok(Self::from_shared(result))
    }

    /// Run audit on C source code
    pub fn audit_code(code: &str) -> Result<Self, AuditError> {
        let result = crate::parsing::audit::audit_code::<CParser>(code)?;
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
        let mut report = crate::parsing::audit::generate_report(&result, &CParser::audit_config());
        CParser::extra_report_sections(&result, &mut report);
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
