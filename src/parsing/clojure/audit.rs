//! Clojure parser audit module (delegating shim).

use super::ClojureParser;
use crate::parsing::audit::{
    AuditConfig, AuditError, AuditableParser, ParserAuditResult, ReportStyle,
};
use std::collections::{HashMap, HashSet};

impl AuditableParser for ClojureParser {
    fn ts_grammar() -> tree_sitter::Language {
        tree_sitter_clojure_orchard::LANGUAGE.into()
    }

    fn new_audited_parser() -> Result<Self, String> {
        ClojureParser::new().map_err(|e| e.to_string())
    }

    fn audit_config() -> AuditConfig {
        AuditConfig {
            report_title: "# Clojure Parser Symbol Extraction Coverage Report",
            note_body: "Key nodes are symbol-producing constructs (lists containing def forms).",
            example_file_ext: "clj",
            compact_parser_path: "clojure/parser.rs",
            success_footer: "✨ **Excellent coverage!** All key nodes are implemented.\n",
            key_nodes: &[
                "list_lit",
                "sym_lit",
                "vec_lit",
                "map_lit",
                "kwd_lit",
                "str_lit",
                "comment",
                "meta_lit",
                "num_lit",
                "nil_lit",
                "bool_lit",
                "set_lit",
                "anon_fn_lit",
                "regex_lit",
                "read_cond_lit",
            ],
            report_style: ReportStyle::Detailed,
        }
    }
}

pub struct ClojureParserAudit {
    /// Nodes found in the grammar/file
    pub grammar_nodes: HashMap<String, u16>,
    /// Nodes our parser actually processes (from tracking parse calls)
    pub implemented_nodes: HashSet<String>,
    /// Symbols actually extracted
    pub extracted_symbol_kinds: HashSet<String>,
}

impl ClojureParserAudit {
    /// Run audit on a Clojure source file
    pub fn audit_file(file_path: &str) -> Result<Self, AuditError> {
        let result = crate::parsing::audit::audit_file::<ClojureParser>(file_path)?;
        Ok(Self::from_shared(result))
    }

    /// Run audit on Clojure source code
    pub fn audit_code(code: &str) -> Result<Self, AuditError> {
        let result = crate::parsing::audit::audit_code::<ClojureParser>(code)?;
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
            crate::parsing::audit::generate_report(&result, &ClojureParser::audit_config());
        ClojureParser::extra_report_sections(&result, &mut report);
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
    fn test_audit_simple_clojure() {
        let code = r#"
(ns my.example
  (:require [clojure.string :as str]))

(def my-var 42)

(defn greet
  "Greets a person"
  [name]
  (str "Hello, " name "!"))

(defn- helper [x]
  (* x 2))

(defprotocol IAnimal
  (speak [this]))

(defrecord Dog [name breed])

(defmulti process :type)

(defmethod process :default [_]
  (println "Unknown"))
"#;

        let audit = ClojureParserAudit::audit_code(code).unwrap();

        // Should find these nodes in the code
        assert!(audit.grammar_nodes.contains_key("list_lit"));
        assert!(audit.grammar_nodes.contains_key("sym_lit"));
        assert!(audit.grammar_nodes.contains_key("vec_lit"));

        // Should extract various symbol kinds
        assert!(audit.extracted_symbol_kinds.contains("Function"));
        assert!(audit.extracted_symbol_kinds.contains("Variable"));
        assert!(audit.extracted_symbol_kinds.contains("Module"));
        assert!(audit.extracted_symbol_kinds.contains("Interface"));
        assert!(audit.extracted_symbol_kinds.contains("Struct"));
        assert!(audit.extracted_symbol_kinds.contains("Method"));
    }

    #[test]
    fn test_generate_report() {
        let code = r#"
(defn hello [] (println "Hello"))
"#;

        let audit = ClojureParserAudit::audit_code(code).unwrap();
        let report = audit.generate_report();

        assert!(report.contains("Clojure Parser"));
        assert!(report.contains("Coverage"));
    }
}
