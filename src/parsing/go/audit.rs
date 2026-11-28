//! Go parser audit module.
//!
//! Thin delegating shim over the shared harness in `crate::parsing::audit`.

use super::GoParser;
use crate::parsing::audit::{
    AuditConfig, AuditError, AuditableParser, ParserAuditResult, ReportStyle,
};
use std::collections::{HashMap, HashSet};

impl AuditableParser for GoParser {
    fn ts_grammar() -> tree_sitter::Language {
        tree_sitter_go::LANGUAGE.into()
    }

    fn new_audited_parser() -> Result<Self, String> {
        GoParser::new()
    }

    fn audit_config() -> AuditConfig {
        AuditConfig {
            report_title: "# Go Parser Symbol Extraction Coverage Report",
            note_body: "Key nodes are symbol-producing constructs (functions, types, imports).",
            example_file_ext: "go",
            compact_parser_path: "go/parser.rs",
            success_footer: "✨ **Excellent coverage!** All key nodes are implemented.\n",
            key_nodes: &[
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
            ],
            report_style: ReportStyle::Detailed,
        }
    }
}

pub struct GoParserAudit {
    /// Nodes found in the grammar/file
    pub grammar_nodes: HashMap<String, u16>,
    /// Nodes our parser actually processes (from tracking parse calls)
    pub implemented_nodes: HashSet<String>,
    /// Symbols actually extracted
    pub extracted_symbol_kinds: HashSet<String>,
}

impl GoParserAudit {
    /// Run audit on a Go source file
    pub fn audit_file(file_path: &str) -> Result<Self, AuditError> {
        let result = crate::parsing::audit::audit_file::<GoParser>(file_path)?;
        Ok(Self::from_shared(result))
    }

    /// Run audit on Go source code
    pub fn audit_code(code: &str) -> Result<Self, AuditError> {
        let result = crate::parsing::audit::audit_code::<GoParser>(code)?;
        Ok(Self::from_shared(result))
    }

    /// Generate coverage report
    pub fn generate_report(&self) -> String {
        let result = ParserAuditResult {
            grammar_nodes: self.grammar_nodes.clone(),
            implemented_nodes: self.implemented_nodes.clone(),
            extracted_symbol_kinds: self.extracted_symbol_kinds.clone(),
        };
        let mut report = crate::parsing::audit::generate_report(&result, &GoParser::audit_config());
        GoParser::extra_report_sections(&result, &mut report);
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
    fn test_audit_simple_go() {
        let code = r#"
package main

import "fmt"

func main() {
    fmt.Println("Hello")
}
"#;

        let audit = GoParserAudit::audit_code(code).unwrap();

        // Should find these nodes in the code
        assert!(audit.grammar_nodes.contains_key("package_clause"));
        assert!(audit.grammar_nodes.contains_key("import_declaration"));
        assert!(audit.grammar_nodes.contains_key("function_declaration"));

        // Should extract Function symbol
        assert!(audit.extracted_symbol_kinds.contains("Function"));
    }
}
