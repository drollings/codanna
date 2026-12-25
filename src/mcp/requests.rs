//! MCP tool request types.

use rmcp::schemars;
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Deserialize, Serialize, schemars::JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct FindSymbolRequest {
    /// Who to find: a symbol `name` (a bare name, a bare numeric id, or the
    /// `symbol_id:<id>` form) and/or `symbol_id` (a number, a numeric
    /// string, or the same form). An explicit `symbol_id` wins over an
    /// empty or agreeing `name`; a disagreeing name fails closed.
    #[serde(flatten)]
    pub target: crate::mcp::service::SymbolTarget,
    /// Filter by programming language (e.g., "rust", "python", "typescript", "php")
    #[serde(skip_serializing_if = "Option::is_none")]
    pub lang: Option<String>,
}

#[derive(Debug, Clone, Deserialize, Serialize, schemars::JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct GetCallsRequest {
    /// Whose calls to list: one `name` (a symbol name, a bare numeric id,
    /// or the `symbol_id:<id>` form) and/or `symbol_id` (a number). An
    /// explicit `symbol_id` wins over an empty or agreeing `name`; a
    /// disagreeing name fails closed. At least one is required.
    #[serde(flatten)]
    pub target: crate::mcp::service::SymbolTarget,
}

#[derive(Debug, Clone, Deserialize, Serialize, schemars::JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct FindCallersRequest {
    /// Whose callers to find: one `name` (a symbol name, a bare numeric
    /// id, or the `symbol_id:<id>` form) and/or `symbol_id` (a number). An
    /// explicit `symbol_id` wins over an empty or agreeing `name`; a
    /// disagreeing name fails closed. At least one is required.
    #[serde(flatten)]
    pub target: crate::mcp::service::SymbolTarget,
}

#[derive(Debug, Clone, Deserialize, Serialize, schemars::JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct AnalyzeImpactRequest {
    /// What to analyze: one `name` (a symbol name, a bare numeric id, or
    /// the `symbol_id:<id>` form) and/or `symbol_id` (a number). An
    /// explicit `symbol_id` wins over an empty or agreeing `name`; a
    /// disagreeing name fails closed. At least one is required.
    #[serde(flatten)]
    pub target: crate::mcp::service::SymbolTarget,
    /// Maximum depth to search (default: 3)
    #[serde(default = "default_depth", alias = "depth")]
    pub max_depth: u32,
}

#[derive(Debug, Clone, Deserialize, Serialize, schemars::JsonSchema)]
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

#[derive(Debug, Clone, Deserialize, Serialize, schemars::JsonSchema)]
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

#[derive(Debug, Clone, Deserialize, Serialize, schemars::JsonSchema)]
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

#[derive(Debug, Clone, Deserialize, Serialize)]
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

#[derive(Debug, Clone, Deserialize, Serialize, schemars::JsonSchema)]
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
#[derive(Debug, Clone, Deserialize, Serialize, schemars::JsonSchema)]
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
    /// Force the chat stages on for this request when configured; when
    /// false, CLI/MCP callers resolve the default from `[models.chat]`
    /// configuration (true when configured, else false).
    #[serde(default)]
    pub chat: bool,
    /// Include routing and judge provenance in the Markdown rendering
    #[serde(default)]
    pub trace: bool,
    /// Output rendering: "markdown" (default) or "json" (the machine twin)
    #[serde(default)]
    pub format: ExplainFormat,
    /// Maximum investigation rounds (1 = single pass, up to 3); opts into
    /// the bounded drill-down loop for this request
    #[serde(skip_serializing_if = "Option::is_none")]
    pub rounds: Option<u32>,
    /// Raw retrieval character budget per follow-up round (default 2500)
    #[serde(skip_serializing_if = "Option::is_none")]
    pub round_chars: Option<u32>,
}

/// The `explain` output rendering. A closed vocabulary so the emitted
/// schema can enumerate it and anything else fails at deserialization —
/// never silently served as the wrong rendering.
#[derive(
    Debug, Clone, Copy, Default, PartialEq, Eq, Deserialize, Serialize, schemars::JsonSchema,
)]
#[serde(rename_all = "lowercase")]
pub enum ExplainFormat {
    #[default]
    Markdown,
    Json,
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
            serde_json::from_value::<AnalyzeImpactRequest>(json!({"name": "x", "depths": 2}))
                .is_err()
        );
        // Dropped key aliases are unknown fields now.
        assert!(serde_json::from_value::<FindSymbolRequest>(json!({"symbol_name": "x"})).is_err());
        assert!(serde_json::from_value::<GetCallsRequest>(json!({"function_name": "f"})).is_err());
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
            serde_json::from_value(json!({"name": "x", "depth": 2})).expect("alias applies");
        assert_eq!(req.max_depth, 2);
        let req: AnalyzeImpactRequest =
            serde_json::from_value(json!({"name": "x"})).expect("default applies");
        assert_eq!(req.max_depth, 3);
    }

    #[test]
    fn canonical_name_key_across_symbol_tools() {
        // One canonical key `name` on all four tools; the dropped sibling
        // spellings reject as unknown fields.
        let req: FindSymbolRequest =
            serde_json::from_value(json!({"name": "x"})).expect("canonical key");
        assert_eq!(req.target.name.as_deref(), Some("x"));
        assert!(req.target.symbol_id.is_none());

        let req: GetCallsRequest =
            serde_json::from_value(json!({"name": "f"})).expect("canonical key");
        assert_eq!(req.target.name.as_deref(), Some("f"));
        let req: FindCallersRequest =
            serde_json::from_value(json!({"name": "f"})).expect("canonical key");
        assert_eq!(req.target.name.as_deref(), Some("f"));

        let req: AnalyzeImpactRequest =
            serde_json::from_value(json!({"name": "x"})).expect("canonical key");
        assert_eq!(req.target.name.as_deref(), Some("x"));

        // `find_symbol` accepts the id alone: `name` is optional.
        let req: FindSymbolRequest =
            serde_json::from_value(json!({"symbol_id": 7})).expect("id alone");
        assert_eq!(req.target.name, None);
        assert_eq!(req.target.symbol_id.map(|id| id.0), Some(7));
    }

    #[test]
    fn explain_request_defaults_and_alias() {
        let req: ExplainRequest = serde_json::from_value(json!({"query": "what calls main"}))
            .expect("query aliases question");
        assert_eq!(req.question, "what calls main");
        assert_eq!(req.format, ExplainFormat::Markdown);
        assert_eq!(req.limit, None);
        assert!(!req.plan && !req.chat && !req.trace);
        let req: ExplainRequest =
            serde_json::from_value(json!({"question": "q", "format": "json", "limit": 4}))
                .expect("explicit values");
        assert_eq!(req.format, ExplainFormat::Json);
        assert_eq!(req.limit, Some(4));
        assert!(serde_json::from_value::<ExplainRequest>(json!({"limit": 4})).is_err());
        assert!(
            serde_json::from_value::<ExplainRequest>(json!({"question": "q", "bogus": 1})).is_err()
        );
    }

    #[test]
    fn rejection_names_the_field_and_accepted_keys() {
        // Flattened targets report the offending field without enumerating
        // the accepted set; the hint line carries the vocabulary instead.
        let err = serde_json::from_value::<GetCallsRequest>(json!({"bogus": 1})).unwrap_err();
        let msg = err.to_string();
        assert!(
            msg.contains("bogus"),
            "rejection must name the offending field: {msg}"
        );
        assert!(
            crate::mcp::service::accepted_params_line("get_calls").contains("name"),
            "hint names the accepted set"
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
                serde_json::from_value(json!({"name": "f", "symbol_id": value}))
                    .unwrap_or_else(|e| panic!("spelling {value} applies: {e}"));
            assert_eq!(
                req.target.symbol_id.map(|id| id.0),
                Some(7),
                "spelling {value}"
            );
            let req: AnalyzeImpactRequest =
                serde_json::from_value(json!({"name": "x", "symbol_id": value}))
                    .unwrap_or_else(|e| panic!("spelling {value} applies: {e}"));
            assert_eq!(
                req.target.symbol_id.map(|id| id.0),
                Some(7),
                "spelling {value}"
            );
            let req: FindSymbolRequest =
                serde_json::from_value(json!({"name": "symbol_id:7", "symbol_id": value}))
                    .unwrap_or_else(|e| panic!("agreeing spellings apply: {e}"));
            assert_eq!(
                req.target.symbol_id.map(|id| id.0),
                Some(7),
                "spelling {value}"
            );
        }
        // Absent and null both mean "no id".
        let req: GetCallsRequest = serde_json::from_value(json!({"name": "f"})).expect("absent ok");
        assert_eq!(req.target.symbol_id, None);
        let req: GetCallsRequest =
            serde_json::from_value(json!({"name": "f", "symbol_id": null})).expect("null ok");
        assert_eq!(req.target.symbol_id, None);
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
            let err =
                serde_json::from_value::<GetCallsRequest>(json!({"name": "f", "symbol_id": value}))
                    .unwrap_err();
            assert!(
                err.to_string().contains("symbol_id"),
                "rejection names the field for {value}: {err}"
            );
        }
        // A disagreeing explicit id and embedded name form deserializes —
        // the disagreement fails closed one layer up, in reconcile.
        let req: FindSymbolRequest =
            serde_json::from_value(json!({"name": "symbol_id:8", "symbol_id": 7}))
                .expect("disagreement is reconcile's verdict, not serde's");
        assert_eq!(req.target.symbol_id.map(|id| id.0), Some(7));
    }
}
