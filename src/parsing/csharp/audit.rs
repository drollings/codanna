//! C# parser audit module (delegating shim).

use super::CSharpParser;
use crate::parsing::audit::{
    AuditConfig, AuditError, AuditableParser, ParserAuditResult, ReportStyle,
};
use std::collections::{HashMap, HashSet};

impl AuditableParser for CSharpParser {
    fn ts_grammar() -> tree_sitter::Language {
        tree_sitter_c_sharp::LANGUAGE.into()
    }

    fn new_audited_parser() -> Result<Self, String> {
        CSharpParser::new()
    }

    fn audit_config() -> AuditConfig {
        AuditConfig {
            report_title: "# C# Parser Coverage Report",
            note_body: "Key nodes are symbol-producing constructs (classes, methods, properties).",
            example_file_ext: "cs",
            compact_parser_path: "csharp/parser.rs",
            success_footer: "✨ **Excellent coverage!** All key nodes are implemented.\n",
            key_nodes: &[
                "class_declaration",
                "interface_declaration",
                "struct_declaration",
                "record_declaration",
                "enum_declaration",
                "enum_member_declaration",
                "delegate_declaration",
                "namespace_declaration",
                "file_scoped_namespace_declaration",
                "method_declaration",
                "constructor_declaration",
                "destructor_declaration",
                "property_declaration",
                "indexer_declaration",
                "event_declaration",
                "event_field_declaration",
                "field_declaration",
                "operator_declaration",
                "conversion_operator_declaration",
                "using_directive",
                "extern_alias_directive",
                "modifier",
                "parameter",
                "type_parameter",
                "type_parameter_list",
                "base_list",
                "invocation_expression",
                "object_creation_expression",
                "member_access_expression",
                "variable_declaration",
                "variable_declarator",
                "local_declaration_statement",
            ],
            report_style: ReportStyle::Detailed,
        }
    }
}

pub struct CSharpParserAudit {
    /// Nodes found in the grammar/file
    pub grammar_nodes: HashMap<String, u16>,
    /// Nodes our parser actually processes (from tracking parse calls)
    pub implemented_nodes: HashSet<String>,
    /// Symbols actually extracted
    pub extracted_symbol_kinds: HashSet<String>,
}

impl CSharpParserAudit {
    /// Run audit on a C# source file
    pub fn audit_file(file_path: &str) -> Result<Self, AuditError> {
        let result = crate::parsing::audit::audit_file::<CSharpParser>(file_path)?;
        Ok(Self::from_shared(result))
    }

    /// Run audit on C# source code
    pub fn audit_code(code: &str) -> Result<Self, AuditError> {
        let result = crate::parsing::audit::audit_code::<CSharpParser>(code)?;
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
            crate::parsing::audit::generate_report(&result, &CSharpParser::audit_config());
        CSharpParser::extra_report_sections(&result, &mut report);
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
    fn test_audit_simple_csharp() {
        let code = r#"
namespace TestNamespace
{
    /// <summary>
    /// Example interface
    /// </summary>
    public interface IExample
    {
        string Name { get; }
        int GetValue();
    }

    /// <summary>
    /// Example class implementation
    /// </summary>
    public class MyClass : IExample
    {
        public string Name { get; set; } = "test";

        public int GetValue()
        {
            return 42;
        }
    }
}
"#;

        let audit = CSharpParserAudit::audit_code(code).unwrap();

        // Should find these nodes in the code
        assert!(audit.grammar_nodes.contains_key("interface_declaration"));
        assert!(audit.grammar_nodes.contains_key("class_declaration"));
        assert!(audit.grammar_nodes.contains_key("method_declaration"));
        assert!(audit.grammar_nodes.contains_key("namespace_declaration"));

        // Should extract Interface and Class symbols
        assert!(audit.extracted_symbol_kinds.contains("Interface"));
        assert!(audit.extracted_symbol_kinds.contains("Class"));

        // Should track that we handled these nodes
        assert!(
            audit.implemented_nodes.contains("class_declaration"),
            "class_declaration should be tracked"
        );
        assert!(
            audit.implemented_nodes.contains("interface_declaration"),
            "interface_declaration should be tracked"
        );
        assert!(
            audit.implemented_nodes.contains("method_declaration"),
            "method_declaration should be tracked"
        );
    }
}
