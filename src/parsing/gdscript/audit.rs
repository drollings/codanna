//! GDScript parser audit module (delegating shim).

use super::GdscriptParser;
use crate::parsing::audit::{
    AuditConfig, AuditError, AuditableParser, ParserAuditResult, ReportStyle,
};
use std::collections::{HashMap, HashSet};

impl AuditableParser for GdscriptParser {
    fn ts_grammar() -> tree_sitter::Language {
        tree_sitter_gdscript::LANGUAGE.into()
    }

    fn new_audited_parser() -> Result<Self, String> {
        GdscriptParser::new()
    }

    fn audit_config() -> AuditConfig {
        AuditConfig {
            report_title: "# GDScript Parser Symbol Extraction Coverage Report",
            note_body: "Key nodes are symbol-producing constructs (classes, functions, signals).",
            example_file_ext: "gd",
            compact_parser_path: "gdscript/parser.rs",
            success_footer: "All tracked nodes are currently implemented ✅\n",
            key_nodes: &[
                "class_definition",
                "class_name_statement",
                "extends_statement",
                "function_definition",
                "constructor_definition",
                "signal_statement",
                "variable_statement",
                "const_statement",
                "enum_definition",
                "match_statement",
                "for_statement",
                "while_statement",
                "if_statement",
                "tool_statement",
                "export_variable_statement",
                "annotation",
                "annotations",
            ],
            report_style: ReportStyle::Compact,
        }
    }
}

pub struct GdscriptParserAudit {
    /// Nodes found in the grammar/file
    pub grammar_nodes: HashMap<String, u16>,
    /// Nodes our parser actually processes (from tracking parse calls)
    pub implemented_nodes: HashSet<String>,
    /// Symbols actually extracted
    pub extracted_symbol_kinds: HashSet<String>,
}

impl GdscriptParserAudit {
    /// Run audit on a GDScript source file
    pub fn audit_file(path: &str) -> Result<Self, AuditError> {
        let result = crate::parsing::audit::audit_file::<GdscriptParser>(path)?;
        Ok(Self::from_shared(result))
    }

    /// Run audit on GDScript source code
    pub fn audit_code(code: &str) -> Result<Self, AuditError> {
        let result = crate::parsing::audit::audit_code::<GdscriptParser>(code)?;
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
            crate::parsing::audit::generate_report(&result, &GdscriptParser::audit_config());
        GdscriptParser::extra_report_sections(&result, &mut report);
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
    fn test_audit_simple_gdscript() {
        let code = r#"
class_name Player

class Player:
    signal jumped()

    var speed := 10

    const MAX_HEALTH := 100

    func _init():
        speed = 20

    func move():
        pass

func helper(value):
    return value * 2
"#;

        let audit = GdscriptParserAudit::audit_code(code).expect("audit should succeed");

        assert!(
            audit.grammar_nodes.contains_key("class_definition"),
            "Class definitions should be discovered"
        );
        assert!(
            audit.grammar_nodes.contains_key("function_definition"),
            "Function definitions should be discovered"
        );

        assert!(
            audit.extracted_symbol_kinds.contains("Class"),
            "Class symbol kind should be extracted"
        );
        assert!(
            audit.extracted_symbol_kinds.contains("Method"),
            "Method symbol kind should be extracted"
        );
        assert!(
            audit.extracted_symbol_kinds.contains("Function"),
            "Free functions should be extracted"
        );

        let report = audit.generate_report();
        assert!(
            report.contains("GDScript Parser"),
            "Report should contain header, got:\n{report}"
        );
    }
}
