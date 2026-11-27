//! Python parser audit module (delegating shim).

use super::PythonParser;
use crate::parsing::audit::{
    AuditConfig, AuditError, AuditableParser, ParserAuditResult, ReportStyle,
};
use std::collections::{HashMap, HashSet};

impl AuditableParser for PythonParser {
    fn ts_grammar() -> tree_sitter::Language {
        tree_sitter_python::LANGUAGE.into()
    }

    fn new_audited_parser() -> Result<Self, String> {
        PythonParser::new().map_err(|e| e.to_string())
    }

    fn audit_config() -> AuditConfig {
        AuditConfig {
            report_title: "# Python Parser Symbol Extraction Coverage Report",
            note_body: "Key nodes are symbol-producing constructs (classes, functions, imports).",
            example_file_ext: "py",
            compact_parser_path: "python/parser.rs",
            success_footer: "✨ **Excellent coverage!** All key nodes are implemented.\n",
            key_nodes: &[
                "class_definition",
                "function_definition",
                "decorated_definition",
                "assignment",
                "augmented_assignment",
                "typed_parameter",
                "typed_default_parameter",
                "parameters",
                "import_statement",
                "import_from_statement",
                "aliased_import",
                "lambda",
                "list_comprehension",
                "dictionary_comprehension",
                "set_comprehension",
                "generator_expression",
                "decorator",
                "type",
                "global_statement",
                "nonlocal_statement",
                "with_statement",
                "for_statement",
                "while_statement",
            ],
            report_style: ReportStyle::Detailed,
        }
    }
}

pub struct PythonParserAudit {
    /// Nodes found in the grammar/file
    pub grammar_nodes: HashMap<String, u16>,
    /// Nodes our parser actually processes (from tracking parse calls)
    pub implemented_nodes: HashSet<String>,
    /// Symbols actually extracted
    pub extracted_symbol_kinds: HashSet<String>,
}

impl PythonParserAudit {
    /// Run audit on a Python source file
    pub fn audit_file(file_path: &str) -> Result<Self, AuditError> {
        let result = crate::parsing::audit::audit_file::<PythonParser>(file_path)?;
        Ok(Self::from_shared(result))
    }

    /// Run audit on Python source code
    pub fn audit_code(code: &str) -> Result<Self, AuditError> {
        let result = crate::parsing::audit::audit_code::<PythonParser>(code)?;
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
            crate::parsing::audit::generate_report(&result, &PythonParser::audit_config());
        PythonParser::extra_report_sections(&result, &mut report);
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
    fn test_audit_simple_python() {
        let code = r#"
class Example:
    def __init__(self):
        self.value = 42
    
    def get_value(self) -> int:
        return self.value

def main():
    example = Example()
    print(example.get_value())
"#;

        let audit = PythonParserAudit::audit_code(code).unwrap();

        // Should find these nodes in the code
        assert!(audit.grammar_nodes.contains_key("class_definition"));
        assert!(audit.grammar_nodes.contains_key("function_definition"));
        assert!(audit.grammar_nodes.contains_key("assignment"));

        // Should extract Class and Function symbols
        assert!(audit.extracted_symbol_kinds.contains("Class"));
        assert!(
            audit.extracted_symbol_kinds.contains("Function")
                || audit.extracted_symbol_kinds.contains("Method")
        );
    }
}
