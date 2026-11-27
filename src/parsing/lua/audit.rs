//! Lua parser audit module (delegating shim).

use super::LuaParser;
use crate::parsing::audit::{
    AuditConfig, AuditError, AuditableParser, ParserAuditResult, ReportStyle,
};
use std::collections::{HashMap, HashSet};

impl AuditableParser for LuaParser {
    fn ts_grammar() -> tree_sitter::Language {
        tree_sitter_lua::LANGUAGE.into()
    }

    fn new_audited_parser() -> Result<Self, String> {
        LuaParser::new()
    }

    fn audit_config() -> AuditConfig {
        AuditConfig {
            report_title: "# Lua Parser Symbol Extraction Coverage Report",
            note_body: "Key nodes are symbol-producing constructs (functions, tables, imports).",
            example_file_ext: "lua",
            compact_parser_path: "lua/parser.rs",
            success_footer: "✨ **Excellent coverage!** All key nodes are implemented.\n",
            key_nodes: &[
                "chunk",
                "function_declaration",
                "function_definition",
                "variable_declaration",
                "assignment_statement",
                "table_constructor",
                "field",
                "function_call",
                "method_index_expression",
                "dot_index_expression",
                "bracket_index_expression",
                "for_statement",
                "for_generic_clause",
                "for_numeric_clause",
                "while_statement",
                "repeat_statement",
                "if_statement",
                "do_statement",
                "block",
                "return_statement",
                "comment",
            ],
            report_style: ReportStyle::Detailed,
        }
    }
}

pub struct LuaParserAudit {
    /// Nodes found in the grammar/file
    pub grammar_nodes: HashMap<String, u16>,
    /// Nodes our parser actually processes (from tracking parse calls)
    pub implemented_nodes: HashSet<String>,
    /// Symbols actually extracted
    pub extracted_symbol_kinds: HashSet<String>,
}

impl LuaParserAudit {
    /// Run audit on a Lua source file
    pub fn audit_file(file_path: &str) -> Result<Self, AuditError> {
        let result = crate::parsing::audit::audit_file::<LuaParser>(file_path)?;
        Ok(Self::from_shared(result))
    }

    /// Run audit on Lua source code
    pub fn audit_code(code: &str) -> Result<Self, AuditError> {
        let result = crate::parsing::audit::audit_code::<LuaParser>(code)?;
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
            crate::parsing::audit::generate_report(&result, &LuaParser::audit_config());
        LuaParser::extra_report_sections(&result, &mut report);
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
    fn test_audit_simple_lua() {
        let code = r#"
-- A simple Lua module
local M = {}

function M.hello(name)
    print("Hello, " .. name)
end

local function helper()
    return 42
end

return M
"#;

        let audit = LuaParserAudit::audit_code(code).unwrap();

        assert!(audit.grammar_nodes.contains_key("function_declaration"));
        assert!(audit.grammar_nodes.contains_key("variable_declaration"));

        assert!(audit.extracted_symbol_kinds.contains("Function"));
    }

    #[test]
    fn test_control_flow_node_names() {
        let code = r#"
for i, v in ipairs(t) do print(v) end
for i = 1, 10 do print(i) end
while x > 0 do x = x - 1 end
repeat x = x + 1 until x > 10
do local scoped = true end
"#;

        let audit = LuaParserAudit::audit_code(code).unwrap();

        assert!(audit.grammar_nodes.contains_key("for_statement"));
        assert!(audit.grammar_nodes.contains_key("for_generic_clause"));
        assert!(audit.grammar_nodes.contains_key("for_numeric_clause"));
        assert!(audit.grammar_nodes.contains_key("while_statement"));
        assert!(audit.grammar_nodes.contains_key("repeat_statement"));
        assert!(audit.grammar_nodes.contains_key("do_statement"));
    }
}
