//! TypeScript parser audit module (delegating shim).

use super::TypeScriptParser;
use crate::parsing::audit::{
    AuditConfig, AuditError, AuditableParser, ParserAuditResult, ReportStyle,
};
use std::collections::{HashMap, HashSet};

impl AuditableParser for TypeScriptParser {
    fn ts_grammar() -> tree_sitter::Language {
        tree_sitter_typescript::LANGUAGE_TSX.into()
    }

    fn new_audited_parser() -> Result<Self, String> {
        TypeScriptParser::new()
    }

    fn audit_config() -> AuditConfig {
        AuditConfig {
            report_title: "# TypeScript Parser Coverage Report",
            note_body: "Key nodes are symbol-producing constructs (classes, functions, imports).",
            example_file_ext: "ts",
            compact_parser_path: "typescript/parser.rs",
            success_footer: "✨ **Excellent coverage!** All key nodes are implemented.\n",
            key_nodes: &[
                "class_declaration",
                "interface_declaration",
                "enum_declaration",
                "type_alias_declaration",
                "function_declaration",
                "method_definition",
                "public_field_definition",
                "accessibility_modifier",
                "variable_declaration",
                "lexical_declaration",
                "arrow_function",
                "function_expression",
                "generator_function_declaration",
                "import_statement",
                "export_statement",
                "namespace_import",
                "named_imports",
                "required_parameter",
                "optional_parameter",
                "rest_pattern",
                "type_parameter",
                "type_annotation",
                "predefined_type",
                "internal_module",
                "module",
                "ambient_declaration",
                "jsx_element",
                "jsx_self_closing_element",
            ],
            report_style: ReportStyle::Detailed,
        }
    }
}

pub struct TypeScriptParserAudit {
    /// Nodes found in the grammar/file
    pub grammar_nodes: HashMap<String, u16>,
    /// Nodes our parser actually processes (from tracking parse calls)
    pub implemented_nodes: HashSet<String>,
    /// Symbols actually extracted
    pub extracted_symbol_kinds: HashSet<String>,
}

impl TypeScriptParserAudit {
    /// Run audit on a TypeScript source file
    pub fn audit_file(file_path: &str) -> Result<Self, AuditError> {
        let result = crate::parsing::audit::audit_file::<TypeScriptParser>(file_path)?;
        Ok(Self::from_shared(result))
    }

    /// Run audit on TypeScript source code
    pub fn audit_code(code: &str) -> Result<Self, AuditError> {
        let result = crate::parsing::audit::audit_code::<TypeScriptParser>(code)?;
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
            crate::parsing::audit::generate_report(&result, &TypeScriptParser::audit_config());
        TypeScriptParser::extra_report_sections(&result, &mut report);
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
    fn test_audit_simple_typescript() {
        let code = r#"
interface Example {
    name: string;
    getValue(): number;
}

class MyClass implements Example {
    name: string = "test";
    
    getValue(): number {
        return 42;
    }
}
"#;

        let audit = TypeScriptParserAudit::audit_code(code).unwrap();

        // Should find these nodes in the code
        assert!(audit.grammar_nodes.contains_key("interface_declaration"));
        assert!(audit.grammar_nodes.contains_key("class_declaration"));
        assert!(audit.grammar_nodes.contains_key("method_definition"));

        // Should extract Interface and Class symbols
        assert!(audit.extracted_symbol_kinds.contains("Interface"));
        assert!(audit.extracted_symbol_kinds.contains("Class"));
    }
}
