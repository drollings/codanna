//! MCP tool request types.

use rmcp::schemars;
use serde::{Deserialize, Serialize};

#[derive(Debug, Deserialize, Serialize, schemars::JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct FindSymbolRequest {
    /// Name of the symbol to find (aliases: `symbol_name`, `function_name`)
    #[serde(alias = "symbol_name", alias = "function_name")]
    pub name: String,
    /// Symbol ID for direct lookup: a number, a numeric string, or the
    /// `symbol_id:<id>` form. Wins over `name` when the name is empty or
    /// agrees; a disagreeing name fails closed.
    #[serde(
        default,
        deserialize_with = "crate::mcp::service::deserialize_symbol_id",
        skip_serializing_if = "Option::is_none"
    )]
    pub symbol_id: Option<u32>,
    /// Filter by programming language (e.g., "rust", "python", "typescript", "php")
    #[serde(skip_serializing_if = "Option::is_none")]
    pub lang: Option<String>,
}

#[derive(Debug, Deserialize, Serialize, schemars::JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct GetCallsRequest {
    /// Name of the function to analyze (aliases: `name`, `symbol_name`; use symbol_id for unambiguous lookup)
    #[serde(alias = "name", alias = "symbol_name")]
    #[serde(skip_serializing_if = "Option::is_none")]
    pub function_name: Option<String>,
    /// Symbol ID for direct lookup (recommended to avoid ambiguity):
    /// a number, a numeric string, or the `symbol_id:<id>` form
    #[serde(
        default,
        deserialize_with = "crate::mcp::service::deserialize_symbol_id",
        skip_serializing_if = "Option::is_none"
    )]
    pub symbol_id: Option<u32>,
}

#[derive(Debug, Deserialize, Serialize, schemars::JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct FindCallersRequest {
    /// Name of the function to find callers for (aliases: `name`, `symbol_name`; use symbol_id for unambiguous lookup)
    #[serde(alias = "name", alias = "symbol_name")]
    #[serde(skip_serializing_if = "Option::is_none")]
    pub function_name: Option<String>,
    /// Symbol ID for direct lookup (recommended to avoid ambiguity):
    /// a number, a numeric string, or the `symbol_id:<id>` form
    #[serde(
        default,
        deserialize_with = "crate::mcp::service::deserialize_symbol_id",
        skip_serializing_if = "Option::is_none"
    )]
    pub symbol_id: Option<u32>,
}

#[derive(Debug, Deserialize, Serialize, schemars::JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct AnalyzeImpactRequest {
    /// Name of the symbol to analyze impact for (aliases: `name`, `function_name`; use symbol_id for unambiguous lookup)
    #[serde(alias = "name", alias = "function_name")]
    #[serde(skip_serializing_if = "Option::is_none")]
    pub symbol_name: Option<String>,
    /// Symbol ID for direct lookup (recommended to avoid ambiguity):
    /// a number, a numeric string, or the `symbol_id:<id>` form
    #[serde(
        default,
        deserialize_with = "crate::mcp::service::deserialize_symbol_id",
        skip_serializing_if = "Option::is_none"
    )]
    pub symbol_id: Option<u32>,
    /// Maximum depth to search (default: 3)
    #[serde(default = "default_depth", alias = "depth")]
    pub max_depth: u32,
}

#[derive(Debug, Deserialize, Serialize, schemars::JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct SearchSymbolsRequest {
    /// Search query (supports fuzzy matching)
    pub query: String,
    /// Maximum number of results (default: 10)
    #[serde(default = "default_limit")]
    pub limit: u32,
    /// Filter by symbol kind (e.g., "Function", "Struct", "Trait")
    #[serde(skip_serializing_if = "Option::is_none")]
    pub kind: Option<String>,
    /// Filter by module path
    #[serde(skip_serializing_if = "Option::is_none")]
    pub module: Option<String>,
    /// Filter by programming language (e.g., "rust", "python", "typescript", "php")
    #[serde(skip_serializing_if = "Option::is_none")]
    pub lang: Option<String>,
}

#[derive(Debug, Deserialize, Serialize, schemars::JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct SemanticSearchRequest {
    /// Natural language search query
    pub query: String,
    /// Maximum number of results (default: 10)
    #[serde(default = "default_limit")]
    pub limit: u32,
    /// Minimum similarity score (0-1)
    #[serde(skip_serializing_if = "Option::is_none")]
    pub threshold: Option<f32>,
    /// Filter by programming language (e.g., "rust", "python", "typescript", "php")
    #[serde(skip_serializing_if = "Option::is_none")]
    pub lang: Option<String>,
}

#[derive(Debug, Deserialize, Serialize, schemars::JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct SemanticSearchWithContextRequest {
    /// Natural language search query
    pub query: String,
    /// Maximum number of results (default: 5, as each includes full context)
    #[serde(default = "default_context_limit")]
    pub limit: u32,
    /// Minimum similarity score (0-1)
    #[serde(skip_serializing_if = "Option::is_none")]
    pub threshold: Option<f32>,
    /// Filter by programming language (e.g., "rust", "python", "typescript", "php")
    #[serde(skip_serializing_if = "Option::is_none")]
    pub lang: Option<String>,
}

#[derive(Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct GetIndexInfoRequest {}

impl schemars::JsonSchema for GetIndexInfoRequest {
    fn schema_name() -> std::borrow::Cow<'static, str> {
        std::borrow::Cow::Borrowed("GetIndexInfoRequest")
    }

    fn schema_id() -> std::borrow::Cow<'static, str> {
        std::borrow::Cow::Borrowed(concat!(module_path!(), "::GetIndexInfoRequest"))
    }

    fn json_schema(_generator: &mut schemars::SchemaGenerator) -> schemars::Schema {
        // MCP spec recommends `{"type":"object","additionalProperties":false}` for
        // no-parameter tools. We also include an empty `properties` map because
        // OpenAI's strict function-calling validation rejects object schemas that
        // lack `properties` entirely.
        schemars::Schema::from(
            serde_json::json!({
                "type": "object",
                "properties": {},
                "additionalProperties": false
            })
            .as_object()
            .unwrap()
            .clone(),
        )
    }
}

#[derive(Debug, Deserialize, Serialize, schemars::JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct SearchDocumentsRequest {
    /// Natural language search query
    pub query: String,
    /// Filter by collection name (optional)
    #[serde(skip_serializing_if = "Option::is_none")]
    pub collection: Option<String>,
    /// Maximum number of results (default: 5)
    #[serde(default = "default_context_limit")]
    pub limit: u32,
}

/// Ask a natural-language question about the codebase and get a composed,
/// cited answer in one call: intent-routed retrieval, judged relevance,
/// named gaps, explicit abstention. Read-only: holds `&IndexFacade`.
#[derive(Debug, Deserialize, Serialize, schemars::JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ExplainRequest {
    /// The question to answer (alias: `query`)
    #[serde(alias = "query")]
    pub question: String,
    /// Maximum evidence items served (default: 8, cap: 32)
    #[serde(skip_serializing_if = "Option::is_none")]
    pub limit: Option<u32>,
    /// Plan only: classify and report searches without collecting evidence
    #[serde(default)]
    pub plan: bool,
    /// Skip the chat model even when configured; serve the deterministic digest
    #[serde(default)]
    pub no_chat: bool,
    /// Include routing and judge provenance in the Markdown rendering
    #[serde(default)]
    pub trace: bool,
    /// Output rendering: "markdown" (default) or "json" (the machine twin)
    #[serde(default = "default_explain_format")]
    pub format: String,
}

fn default_explain_format() -> String {
    "markdown".to_string()
}

fn default_depth() -> u32 {
    3
}

fn default_limit() -> u32 {
    10
}

fn default_context_limit() -> u32 {
    5
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn unknown_keys_reject_across_request_structs() {
        assert!(
            serde_json::from_value::<FindSymbolRequest>(json!({"name": "x", "bogus": 1})).is_err()
        );
        assert!(serde_json::from_value::<GetCallsRequest>(json!({"bogus": 1})).is_err());
        assert!(serde_json::from_value::<FindCallersRequest>(json!({"langg": "rust"})).is_err());
        assert!(
            serde_json::from_value::<AnalyzeImpactRequest>(
                json!({"symbol_name": "x", "depths": 2})
            )
            .is_err()
        );
        assert!(
            serde_json::from_value::<SearchSymbolsRequest>(
                json!({"query": "q", "kindd": "function"})
            )
            .is_err()
        );
        assert!(
            serde_json::from_value::<SemanticSearchRequest>(json!({"query": "q", "treshold": 0.5}))
                .is_err()
        );
        assert!(
            serde_json::from_value::<SemanticSearchWithContextRequest>(
                json!({"query": "q", "x": 1})
            )
            .is_err()
        );
        assert!(serde_json::from_value::<GetIndexInfoRequest>(json!({"bogus": 1})).is_err());
        assert!(
            serde_json::from_value::<SearchDocumentsRequest>(
                json!({"query": "q", "collections": "a"})
            )
            .is_err()
        );
    }

    #[test]
    fn depth_aliases_max_depth() {
        let req: AnalyzeImpactRequest =
            serde_json::from_value(json!({"symbol_name": "x", "depth": 2})).expect("alias applies");
        assert_eq!(req.max_depth, 2);
        let req: AnalyzeImpactRequest =
            serde_json::from_value(json!({"symbol_name": "x"})).expect("default applies");
        assert_eq!(req.max_depth, 3);
    }

    #[test]
    fn name_spellings_alias_across_symbol_tools() {
        // Every symbol-targeting tool accepts every name spelling; the
        // canonical key wins the schema, aliases the leniency.
        let req: FindSymbolRequest =
            serde_json::from_value(json!({"symbol_name": "x"})).expect("symbol_name alias");
        assert_eq!(req.name, "x");
        let req: FindSymbolRequest =
            serde_json::from_value(json!({"function_name": "x"})).expect("function_name alias");
        assert_eq!(req.name, "x");

        let req: GetCallsRequest =
            serde_json::from_value(json!({"name": "f"})).expect("name alias");
        assert_eq!(req.function_name.as_deref(), Some("f"));
        let req: FindCallersRequest =
            serde_json::from_value(json!({"symbol_name": "f"})).expect("symbol_name alias");
        assert_eq!(req.function_name.as_deref(), Some("f"));

        let req: AnalyzeImpactRequest =
            serde_json::from_value(json!({"name": "x"})).expect("name alias");
        assert_eq!(req.symbol_name.as_deref(), Some("x"));
        let req: AnalyzeImpactRequest =
            serde_json::from_value(json!({"function_name": "x"})).expect("function_name alias");
        assert_eq!(req.symbol_name.as_deref(), Some("x"));
    }

    #[test]
    fn conflicting_name_spellings_reject() {
        // Both spellings at once is contradictory input: serde treats the
        // alias as the same field and fails closed on the duplicate.
        assert!(
            serde_json::from_value::<FindSymbolRequest>(
                json!({"name": "a", "symbol_name": "b"})
            )
            .is_err()
        );
        assert!(
            serde_json::from_value::<AnalyzeImpactRequest>(
                json!({"symbol_name": "a", "name": "b"})
            )
            .is_err()
        );
    }

    #[test]
    fn explain_request_defaults_and_alias() {
        let req: ExplainRequest =
            serde_json::from_value(json!({"query": "what calls main"}))
                .expect("query aliases question");
        assert_eq!(req.question, "what calls main");
        assert_eq!(req.format, "markdown");
        assert_eq!(req.limit, None);
        assert!(!req.plan && !req.no_chat && !req.trace);
        let req: ExplainRequest =
            serde_json::from_value(json!({"question": "q", "format": "json", "limit": 4}))
                .expect("explicit values");
        assert_eq!(req.format, "json");
        assert_eq!(req.limit, Some(4));
        assert!(serde_json::from_value::<ExplainRequest>(json!({"limit": 4})).is_err());
        assert!(serde_json::from_value::<ExplainRequest>(json!({"question": "q", "bogus": 1})).is_err());
    }

    #[test]
    fn rejection_names_the_field_and_accepted_keys() {
        let err = serde_json::from_value::<GetCallsRequest>(json!({"bogus": 1})).unwrap_err();
        let msg = err.to_string();
        assert!(
            msg.contains("bogus") && msg.contains("function_name"),
            "rejection must name the offending field and the accepted set: {msg}"
        );
    }

    #[test]
    fn symbol_id_accepts_every_spelling() {
        // Number, numeric string, and the hint-emitted `symbol_id:` form
        // mean the same id in every id slot.
        for value in [
            json!(7),
            json!("7"),
            json!("  7  "),
            json!("symbol_id:7"),
            json!("symbol_id: 7"),
        ] {
            let req: GetCallsRequest =
                serde_json::from_value(json!({"function_name": "f", "symbol_id": value}))
                    .unwrap_or_else(|e| panic!("spelling {value} applies: {e}"));
            assert_eq!(req.symbol_id, Some(7), "spelling {value}");
            let req: AnalyzeImpactRequest =
                serde_json::from_value(json!({"symbol_name": "x", "symbol_id": value}))
                    .unwrap_or_else(|e| panic!("spelling {value} applies: {e}"));
            assert_eq!(req.symbol_id, Some(7), "spelling {value}");
            let req: FindSymbolRequest = serde_json::from_value(
                json!({"name": "symbol_id:7", "symbol_id": value}),
            )
            .unwrap_or_else(|e| panic!("agreeing spellings apply: {e}"));
            assert_eq!(req.symbol_id, Some(7), "spelling {value}");
        }
        // Absent and null both mean "no id".
        let req: GetCallsRequest =
            serde_json::from_value(json!({"function_name": "f"})).expect("absent ok");
        assert_eq!(req.symbol_id, None);
        let req: GetCallsRequest = serde_json::from_value(
            json!({"function_name": "f", "symbol_id": null}),
        )
        .expect("null ok");
        assert_eq!(req.symbol_id, None);
    }

    #[test]
    fn symbol_id_rejects_garbage_fail_closed() {
        for value in [
            json!("abc"),
            json!("symbol_id:abc"),
            json!(""),
            json!(-1),
            json!(4294967296i64),
            json!(5.5),
            json!(true),
            json!([1]),
        ] {
            let err = serde_json::from_value::<GetCallsRequest>(
                json!({"function_name": "f", "symbol_id": value}),
            )
            .unwrap_err();
            assert!(
                err.to_string().contains("symbol_id"),
                "rejection names the field for {value}: {err}"
            );
        }
        // A disagreeing explicit id and embedded name form deserializes —
        // the disagreement fails closed one layer up, in reconcile.
        let req: FindSymbolRequest = serde_json::from_value(
            json!({"name": "symbol_id:8", "symbol_id": 7}),
        )
        .expect("disagreement is reconcile's verdict, not serde's");
        assert_eq!(req.symbol_id, Some(7));
    }
}
