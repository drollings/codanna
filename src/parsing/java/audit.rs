//! Java parser audit module (delegating shim).

use super::JavaParser;
use crate::parsing::audit::{
    AuditConfig, AuditError, AuditableParser, ParserAuditResult, ReportStyle,
};
use std::collections::{HashMap, HashSet};

impl AuditableParser for JavaParser {
    fn ts_grammar() -> tree_sitter::Language {
        tree_sitter_java::LANGUAGE.into()
    }

    fn new_audited_parser() -> Result<Self, String> {
        JavaParser::new()
    }

    fn audit_config() -> AuditConfig {
        AuditConfig {
            report_title: "# Java Parser Symbol Extraction Coverage Report",
            note_body: "Key nodes are symbol-producing constructs (classes, functions, imports).",
            example_file_ext: "java",
            compact_parser_path: "java/parser.rs",
            success_footer: "All tracked nodes are currently implemented ✅\n",
            key_nodes: &[
                "class_declaration",
                "interface_declaration",
                "enum_declaration",
                "annotation_type_declaration",
                "method_declaration",
                "constructor_declaration",
                "field_declaration",
                "package_declaration",
                "import_declaration",
                "modifiers",
                "formal_parameters",
                "type_parameters",
                "marker_annotation",
            ],
            report_style: ReportStyle::Compact,
        }
    }
}

pub struct JavaParserAudit {
    /// Nodes found in the grammar/file
    pub grammar_nodes: HashMap<String, u16>,
    /// Nodes our parser actually processes (from tracking parse calls)
    pub implemented_nodes: HashSet<String>,
    /// Symbols actually extracted
    pub extracted_symbol_kinds: HashSet<String>,
}

impl JavaParserAudit {
    /// Run audit on a Java source file
    pub fn audit_file(file_path: &str) -> Result<Self, AuditError> {
        let result = crate::parsing::audit::audit_file::<JavaParser>(file_path)?;
        Ok(Self::from_shared(result))
    }

    /// Run audit on Java source code
    pub fn audit_code(code: &str) -> Result<Self, AuditError> {
        let result = crate::parsing::audit::audit_code::<JavaParser>(code)?;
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
            crate::parsing::audit::generate_report(&result, &JavaParser::audit_config());
        JavaParser::extra_report_sections(&result, &mut report);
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
