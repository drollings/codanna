//! MCP direct tool invocation command.

use crate::Symbol;
use crate::config::Settings;
use crate::indexing::facade::IndexFacade;
use crate::io::args::parse_positional_args_full;
use crate::io::envelope::EntityType;
use crate::mcp::service::{
    SymbolResolution, accepted_params_line, missing_param_message, resolve_symbol_or_id,
};
use crate::mcp::{
    AnalyzeImpactRequest, ExplainRequest, FindCallersRequest, FindSymbolRequest, GetCallsRequest,
    GetIndexInfoRequest, SearchDocumentsRequest, SearchSymbolsRequest, SemanticSearchRequest,
    SemanticSearchWithContextRequest,
};
use serde::Serialize;

/// Print a terminal envelope and exit with the envelope's own exit_code.
/// The single choke point keeping the declared `exit_code` field and the
/// delivered process exit synchronized on every JSON error path.
fn emit_envelope_and_exit<T: Serialize>(envelope: crate::io::envelope::Envelope<T>) -> ! {
    println!("{}", envelope.to_json().expect("envelope serialization"));
    std::process::exit(envelope.exit_code.into());
}

/// Render an envelope as JSON, applying --fields projection when requested.
/// An unknown projection field emits an InvalidQuery error envelope and
/// exits 2, mirroring the unknown-argument rejection register.
pub(crate) fn render_envelope_json<T: Serialize>(
    envelope: &crate::io::envelope::Envelope<T>,
    fields: Option<&Vec<String>>,
) -> String {
    use crate::io::envelope::{Envelope, FieldProjectionError, ResultCode};
    match fields {
        None => envelope.to_json().expect("envelope serialization"),
        Some(f) => match envelope.to_json_with_fields(f) {
            Ok(json) => json,
            Err(FieldProjectionError::UnknownField { field, available }) => {
                let err: Envelope<()> = Envelope::error(
                    ResultCode::InvalidQuery,
                    format!("Unknown field '{field}' in --fields"),
                )
                .with_hint(format!(
                    "Available top-level fields: {}",
                    available.join(", ")
                ));
                emit_envelope_and_exit(err);
            }
            Err(FieldProjectionError::Serde(e)) => panic!("envelope serialization: {e}"),
        },
    }
}

/// Print an INVALID_QUERY envelope for an ambiguous symbol name and exit 2.
/// Mirrors the MCP handlers' refuse-and-list policy: JSON mode must never
/// merge relationships across same-named symbols.
fn exit_ambiguous(entity_type: EntityType, name: &str, candidates: Vec<Symbol>) -> ! {
    use crate::io::envelope::{Envelope, ResultCode};
    let count = candidates.len();
    let mut envelope = Envelope::error(
        ResultCode::InvalidQuery,
        format!("Ambiguous: found {count} symbol(s) named '{name}'"),
    )
    .with_entity_type(entity_type)
    .with_query(name)
    .with_count(count)
    .with_hint(
        "Ambiguous name: re-run with symbol_id set to the candidate id, e.g. symbol_id: 3 (from data)",
    );
    envelope.data = Some(candidates);
    emit_envelope_and_exit(envelope);
}

/// Print an INDEX_ERROR envelope and exit 2. A backend failure must be
/// distinguishable from a legitimate zero-match result.
fn exit_index_error(entity_type: EntityType, query: &str, error: impl std::fmt::Display) -> ! {
    use crate::io::envelope::{Envelope, ResultCode};
    let envelope: Envelope<()> = Envelope::error(
        ResultCode::IndexError,
        format!("Index query failed: {error}"),
    )
    .with_entity_type(entity_type)
    .with_query(query);
    emit_envelope_and_exit(envelope);
}

/// Whether a one-shot key names a string-typed request field. Bare
/// numbers and booleans for these keys stay typed JSON so the request
/// struct rejects them (quote to send a numeric string); numeric, bool,
/// and lenient-id keys coerce the way the serve JSON layer types them.
fn is_one_shot_string_field(tool: &str, key: &str) -> bool {
    match tool {
        "find_symbol" => matches!(key, "name" | "lang"),
        "get_calls" | "find_callers" => matches!(key, "name"),
        "analyze_impact" => matches!(key, "name"),
        "search_symbols" => matches!(key, "query" | "kind" | "module" | "lang"),
        "semantic_search_docs" | "semantic_search_with_context" => {
            matches!(key, "query" | "lang")
        }
        "search_documents" => matches!(key, "query" | "collection"),
        "explain" => matches!(key, "question" | "query" | "format"),
        _ => false,
    }
}

/// Name the string field that received a bare non-string, if any, so the
/// rejection can hint the quoted form.
fn string_field_got_non_string(
    tool: &str,
    value: &serde_json::Value,
) -> Option<String> {
    let obj = value.as_object()?;
    for (key, val) in obj {
        if is_one_shot_string_field(tool, key)
            && (val.is_number() || val.is_boolean())
        {
            return Some(key.clone());
        }
    }
    None
}

/// Reject an invalid argument set: INVALID_QUERY envelope (JSON) or stderr
/// message (text), exit 2 in both modes. One emitter for missing required
/// params and unknown keys alike — the two failure directions of the same
/// parsing layer. The hint derives from the request schema, never a table.
fn exit_invalid_args(tool: &str, message: &str, json: bool) -> ! {
    let accepted_list = accepted_params_line(tool);
    if json {
        use crate::io::envelope::{Envelope, ResultCode};
        let envelope: Envelope<()> =
            Envelope::error(ResultCode::InvalidQuery, message).with_hint(accepted_list);
        emit_envelope_and_exit(envelope);
    } else {
        eprintln!("Error: {message}");
        eprintln!("{accepted_list}");
        std::process::exit(2);
    }
}

// MCP tool JSON output structures
#[derive(Debug, Serialize)]
struct IndexInfo {
    symbol_count: usize,
    file_count: usize,
    relationship_count: usize,
    /// Commit of the binary that last wrote this index, `-dirty` when built
    /// from a modified tree. Absent for indexes written before the stamp
    /// existed and for binaries built without a work tree.
    #[serde(skip_serializing_if = "Option::is_none")]
    builder_commit: Option<String>,
    symbol_kinds: std::collections::BTreeMap<String, usize>,
    /// Per-language symbol counts (schema `indexInfo.languages`)
    languages: std::collections::BTreeMap<String, usize>,
    semantic_search: SemanticSearchInfo,
    #[serde(skip_serializing_if = "Option::is_none")]
    documents: Option<DocumentsInfo>,
}

#[derive(Debug, Serialize)]
struct DocumentsInfo {
    enabled: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    collections: Option<Vec<CollectionInfo>>,
}

#[derive(Debug, Serialize)]
struct CollectionInfo {
    name: String,
    chunk_count: usize,
    file_count: usize,
}

#[derive(Debug, Serialize)]
struct SemanticSearchInfo {
    enabled: bool,
    model_name: Option<String>,
    embeddings: Option<usize>,
    dimensions: Option<usize>,
    created: Option<String>,
    updated: Option<String>,
}

/// Flattened call/caller info combining symbol with call site metadata.
/// Avoids tuple waste like `[[symbol, null], ...]` in JSON output.
#[derive(Debug, Serialize)]
struct CallRelation {
    #[serde(flatten)]
    symbol: Symbol,
    /// Line number of the call site (1-indexed)
    #[serde(skip_serializing_if = "Option::is_none")]
    call_line: Option<u32>,
    /// Column of the call site
    #[serde(skip_serializing_if = "Option::is_none")]
    call_column: Option<u16>,
}

/// Symbol info extracted from search result for consistent JSON shape.
/// Matches the nested `symbol: {...}` pattern used by semantic_search_docs.
#[derive(Debug, Serialize)]
struct SymbolInfo {
    id: crate::types::SymbolId,
    name: String,
    kind: crate::types::SymbolKind,
    file_path: String,
    line: u32,
    column: u16,
    #[serde(skip_serializing_if = "Option::is_none")]
    doc_comment: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    signature: Option<String>,
    module_path: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    language_id: Option<String>,
}

/// Search result with nested symbol for consistent JSON output.
/// Standardizes on `symbol: {...}` rather than flat `symbol_id: ...`.
#[derive(Debug, Serialize)]
struct SearchSymbolResult {
    symbol: SymbolInfo,
    score: f32,
    highlights: Vec<crate::storage::tantivy::TextHighlight>,
    #[serde(skip_serializing_if = "Option::is_none")]
    context: Option<String>,
    /// Present only for gated rows the deterministic gate demoted.
    #[serde(skip_serializing_if = "Option::is_none")]
    relevance: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    citation: Option<crate::query::Citation>,
    #[serde(skip_serializing_if = "Option::is_none")]
    gaps: Option<Vec<crate::query::Gap>>,
}

impl SearchSymbolResult {
    fn demoted(mut self) -> Self {
        self.relevance = Some(crate::query::DEMOTED_RELEVANCE.to_string());
        self
    }
}

impl From<crate::storage::tantivy::SearchResult> for SearchSymbolResult {
    fn from(sr: crate::storage::tantivy::SearchResult) -> Self {
        Self {
            symbol: SymbolInfo {
                id: sr.symbol_id,
                name: sr.name,
                kind: sr.kind,
                file_path: sr.file_path,
                line: sr.line,
                column: sr.column,
                doc_comment: sr.doc_comment,
                signature: sr.signature,
                module_path: sr.module_path,
                language_id: sr.language_id,
            },
            score: sr.score,
            highlights: sr.highlights,
            context: sr.context,
            relevance: None,
            citation: None,
            gaps: None,
        }
    }
}

/// Collect data for semantic_search_docs if JSON output is requested
#[derive(serde::Serialize)]
struct SemanticSearchResult {
    symbol: Symbol,
    score: f32,
    /// Present only for gated rows the deterministic gate demoted.
    #[serde(skip_serializing_if = "Option::is_none")]
    relevance: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    citation: Option<crate::query::Citation>,
    #[serde(skip_serializing_if = "Option::is_none")]
    gaps: Option<Vec<crate::query::Gap>>,
}

/// Context without the symbol (avoids duplication since symbol is at top level)
#[derive(serde::Serialize)]
struct ContextWithoutSymbol {
    file_path: String,
    relationships: crate::symbol::context::SymbolRelationships,
}

#[derive(serde::Serialize)]
struct SemanticSearchWithContextResult {
    symbol: Symbol,
    score: f32,
    context: ContextWithoutSymbol,
    /// Present only for gated rows the deterministic gate demoted.
    #[serde(skip_serializing_if = "Option::is_none")]
    relevance: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    citation: Option<crate::query::Citation>,
    #[serde(skip_serializing_if = "Option::is_none")]
    gaps: Option<Vec<crate::query::Gap>>,
}

/// One deserialization of the assembled argument map into the same request
/// struct the serve path extracts over the wire. A single serde pass
/// produces every type error, unknown-key error, and missing-field error —
/// byte-identical to serve by construction. There is no second parse: the
/// JSON renderers and the text dispatch arms below all read from this value.
#[allow(clippy::large_enum_variant)]
enum OneShotRequest {
    FindSymbol(FindSymbolRequest),
    GetCalls(GetCallsRequest),
    FindCallers(FindCallersRequest),
    AnalyzeImpact(AnalyzeImpactRequest),
    GetIndexInfo(GetIndexInfoRequest),
    SearchSymbols(SearchSymbolsRequest),
    SemanticSearchDocs(SemanticSearchRequest),
    SemanticSearchWithContext(SemanticSearchWithContextRequest),
    SearchDocuments(SearchDocumentsRequest),
    Explain(ExplainRequest),
}

/// Deserialize the assembled map once through the serve request struct.
/// Type errors, unknown keys, and missing fields all surface here as serde
/// errors, rendered with the same `failed to deserialize parameters` shape
/// the wire path returns — the one-shot/serve parity the matrix pins.
fn deserialize_request(
    tool: &str,
    map: serde_json::Map<String, serde_json::Value>,
    json: bool,
) -> OneShotRequest {
    let value = serde_json::Value::Object(map);
    let non_string_field = string_field_got_non_string(tool, &value);
    // Local alias so every arm reports failures through the one emitter.
    macro_rules! parse {
        ($t:ty) => {
            match serde_json::from_value::<$t>(value) {
                Ok(req) => req,
                Err(e) => {
                    let sanitized = crate::mcp::service::sanitize_tool_param_error(&e.to_string());
                    let mut message =
                        format!("failed to deserialize parameters: {sanitized}");
                    if let Some(ref field) = non_string_field {
                        message.push_str(&format!(
                            " (field `{field}` expects a string; quote it, e.g. {field}:\"42\")"
                        ));
                    }
                    exit_invalid_args(tool, &message, json)
                }
            }
        };
    }
    // The cross-field rules (at least one of `name` / `symbol_id`, and the
    // id-vs-name reconcile) live in `resolve_symbol_or_id`: every arm below
    // only parses, and every reader reports the shared verdicts.
    match tool {
        "find_symbol" => OneShotRequest::FindSymbol(parse!(FindSymbolRequest)),
        "get_calls" => OneShotRequest::GetCalls(parse!(GetCallsRequest)),
        "find_callers" => OneShotRequest::FindCallers(parse!(FindCallersRequest)),
        "analyze_impact" => OneShotRequest::AnalyzeImpact(parse!(AnalyzeImpactRequest)),
        "get_index_info" => OneShotRequest::GetIndexInfo(parse!(GetIndexInfoRequest)),
        "search_symbols" => OneShotRequest::SearchSymbols(parse!(SearchSymbolsRequest)),
        "semantic_search_docs" => OneShotRequest::SemanticSearchDocs(parse!(SemanticSearchRequest)),
        "semantic_search_with_context" => {
            OneShotRequest::SemanticSearchWithContext(parse!(SemanticSearchWithContextRequest))
        }
        "search_documents" => OneShotRequest::SearchDocuments(parse!(SearchDocumentsRequest)),
        "explain" => OneShotRequest::Explain(parse!(ExplainRequest)),
        _ => unreachable!("unknown tool rejected upstream: {tool}"),
    }
}

/// Display name for a resolved-or-not target: the typed name, or the
/// `symbol_id:<id>` form when the id alone carries the lookup.
fn target_display_name(target: &crate::mcp::service::SymbolTarget) -> String {
    target.name.clone().unwrap_or_else(|| {
        target
            .symbol_id
            .map(|id| format!("symbol_id:{}", id.0))
            .unwrap_or_else(|| "unknown".to_string())
    })
}

/// Run the MCP direct tool invocation command.
pub async fn run(
    tool: String,
    positional: Vec<String>,
    args: Option<String>,
    json: bool,
    fields: Option<Vec<String>>,
    facade: IndexFacade,
    config: &Settings,
) {
    // The unknown-tool check runs before any positional handling, so a bad
    // tool name reports itself instead of printing a spurious positional
    // warning first.
    const KNOWN_TOOLS: &[&str] = &[
        "find_symbol",
        "get_calls",
        "find_callers",
        "analyze_impact",
        "get_index_info",
        "search_symbols",
        "semantic_search_docs",
        "semantic_search_with_context",
        "search_documents",
        "explain",
    ];
    if !KNOWN_TOOLS.contains(&tool.as_str()) {
        if json {
            use crate::io::exit_code::ExitCode;
            use crate::io::format::JsonResponse;
            let response = JsonResponse::error(
                ExitCode::GeneralError,
                &format!("Unknown tool: {tool}"),
                vec![
                    "Available tools: find_symbol, get_calls, find_callers, analyze_impact, get_index_info, search_symbols, semantic_search_docs, semantic_search_with_context, search_documents, explain",
                ],
            );
            println!("{}", serde_json::to_string_pretty(&response).unwrap());
        } else {
            eprintln!("Unknown tool: {tool}");
            eprintln!(
                "Available tools: find_symbol, get_calls, find_callers, analyze_impact, get_index_info, search_symbols, semantic_search_docs, semantic_search_with_context, search_documents, explain"
            );
        }
        std::process::exit(1);
    }

    // Build arguments from both positional and --args
    let mut arguments = if let Some(args_str) = &args {
        // Parse JSON arguments if provided (backward compatibility)
        match serde_json::from_str::<serde_json::Value>(args_str) {
            Ok(serde_json::Value::Object(map)) => Some(map),
            Ok(_) => exit_invalid_args(&tool, "Arguments must be a JSON object", json),
            Err(e) => exit_invalid_args(&tool, &format!("Failed to parse --args: {e}"), json),
        }
    } else {
        // Start with empty map if no --args
        Some(serde_json::Map::new())
    };

    // Process positional arguments with the full parser: first positional,
    // any extras, key:value pairs, and which keys arrived quoted (a
    // shell-literal quote marks the value a string, so it must not coerce).
    if !positional.is_empty() {
        if let Some(ref mut args_map) = arguments {
            let (first_positional, extras, params, quoted) =
                parse_positional_args_full(&positional);

            // Every fixed-arity tool rejects extra positionals instead of
            // warning and dropping them; only `explain` joins its words,
            // matching the CLI surface.
            if !extras.is_empty() && tool != "explain" {
                exit_invalid_args(
                    &tool,
                    &format!(
                        "Unexpected positional argument(s): {}; {tool} takes at most one positional",
                        extras.join(", ")
                    ),
                    json,
                );
            }

            // Handle the positional argument based on tool type. One
            // canonical key `name` on every symbol tool; `explain` joins
            // every positional word.
            let mut positionals = Vec::new();
            if let Some(pos_arg) = first_positional {
                positionals.push(pos_arg);
            }
            positionals.extend(extras);
            if !positionals.is_empty() {
                if tool == "get_index_info" {
                    exit_invalid_args(
                        &tool,
                        &format!(
                            "Unexpected positional argument(s): {}; get_index_info takes no positional arguments",
                            positionals.join(", ")
                        ),
                        json,
                    );
                } else if tool == "explain" {
                    args_map.insert(
                        "question".to_string(),
                        serde_json::Value::String(positionals.join(" ")),
                    );
                } else {
                    let key = match tool.as_str() {
                        "find_symbol" | "get_calls" | "find_callers" | "analyze_impact" => "name",
                        _ => "query",
                    };
                    args_map.insert(
                        key.to_string(),
                        serde_json::Value::String(positionals.remove(0)),
                    );
                }
            }

            // Add all key:value pairs from params. Schema-directed: quoted
            // values stay strings (the explicit escape hatch); string-field
            // bare numbers stay typed JSON so the struct rejects them with
            // a quoted-form hint instead of silently searching for "42";
            // numeric, bool, and lenient-id leaves coerce as serve types them.
            for (key, value) in params {
                let json_value = if quoted.contains(&key) {
                    serde_json::Value::String(value)
                } else if is_one_shot_string_field(&tool, &key) {
                    if let Ok(n) = value.parse::<i64>() {
                        serde_json::Value::Number(n.into())
                    } else if let Ok(f) = value.parse::<f64>() {
                        serde_json::Value::Number(
                            serde_json::Number::from_f64(f)
                                .unwrap_or_else(|| serde_json::Number::from(0)),
                        )
                    } else if let Ok(b) = value.parse::<bool>() {
                        serde_json::Value::Bool(b)
                    } else {
                        serde_json::Value::String(value)
                    }
                } else if let Ok(n) = value.parse::<i64>() {
                    serde_json::Value::Number(n.into())
                } else if let Ok(f) = value.parse::<f64>() {
                    serde_json::Value::Number(
                        serde_json::Number::from_f64(f)
                            .unwrap_or_else(|| serde_json::Number::from(0)),
                    )
                } else if let Ok(b) = value.parse::<bool>() {
                    serde_json::Value::Bool(b)
                } else {
                    serde_json::Value::String(value)
                };
                args_map.insert(key, json_value);
            }
        }
    }

    // Convert to a plain map for the single deserialization below.
    let mut arguments = arguments.unwrap_or_default();

    // The JSON twin is explain's own machine contract: an explicit `format:`
    // key wins, otherwise --json implies the twin. Defaulted here so the
    // single deserialization below sees it like any caller-supplied key.
    if json && tool == "explain" {
        arguments
            .entry("format".to_string())
            .or_insert_with(|| serde_json::Value::String("json".to_string()));
    }

    // Deserialize once through the serve request struct. Every type error,
    // unknown key, and missing field diverges here as a serde error,
    // byte-identical to serve by construction; the renderers and dispatch
    // below only read the typed value.
    let request = deserialize_request(&tool, arguments, json);

    // Collect data for find_symbol if JSON output is requested
    let find_symbol_data = match &request {
        OneShotRequest::FindSymbol(req) if json => {
            use crate::symbol::context::ContextIncludes;
            match resolve_symbol_or_id(&facade, &req.target, req.lang.as_deref()) {
                SymbolResolution::Resolved { symbol, .. } => {
                    let context =
                        facade.get_symbol_context(symbol.id, ContextIncludes::SYMBOL_CARD);
                    Some(vec![context.unwrap_or_else(|| {
                        let file_path = facade
                            .get_file_path(symbol.file_id)
                            .unwrap_or_else(|| "unknown".to_string());
                        crate::symbol::context::SymbolContext {
                            symbol,
                            file_path,
                            relationships: Default::default(),
                        }
                    })])
                }
                SymbolResolution::Ambiguous { candidates, .. } => {
                    let mut results = Vec::new();
                    for symbol in candidates {
                        if let Some(ctx) =
                            facade.get_symbol_context(symbol.id, ContextIncludes::SYMBOL_CARD)
                        {
                            results.push(ctx);
                        } else {
                            let file_path = facade
                                .get_file_path(symbol.file_id)
                                .unwrap_or_else(|| "unknown".to_string());
                            results.push(crate::symbol::context::SymbolContext {
                                symbol,
                                file_path,
                                relationships: Default::default(),
                            });
                        }
                    }
                    Some(results)
                }
                SymbolResolution::NotFoundById(_)
                | SymbolResolution::NotFoundByName(_)
                | SymbolResolution::InvalidId(_) => Some(Vec::new()),
                SymbolResolution::MissingParam => exit_invalid_args(
                    &tool,
                    &missing_param_message(&tool),
                    json,
                ),
                SymbolResolution::Conflict(detail) => {
                    exit_invalid_args(&tool, &detail, json)
                }
            }
        }
        _ => None,
    };

    // Collect data for get_calls if JSON output is requested.
    // Resolution goes through the shared service layer: ambiguous names
    // refuse-and-list (exit 2) exactly like the MCP handler, never aggregate.
    let get_calls_data = match &request {
        OneShotRequest::GetCalls(req) if json => {
            use crate::symbol::context::ContextIncludes;
            match resolve_symbol_or_id(&facade, &req.target, None) {
                SymbolResolution::Resolved { symbol, .. } => {
                    let mut all_calls = Vec::new();
                    if let Some(ctx) = facade.get_symbol_context(symbol.id, ContextIncludes::CALLS)
                    {
                        if let Some(calls) = ctx.relationships.calls {
                            for (called, metadata) in calls {
                                all_calls.push(CallRelation {
                                    symbol: called,
                                    call_line: metadata
                                        .as_ref()
                                        .and_then(|m| m.line)
                                        .map(|l| l + 1),
                                    call_column: metadata.as_ref().and_then(|m| m.column),
                                });
                            }
                        }
                    }
                    Some(all_calls)
                }
                SymbolResolution::NotFoundById(_)
                | SymbolResolution::NotFoundByName(_)
                | SymbolResolution::InvalidId(_) => None,
                SymbolResolution::Ambiguous { name, candidates } => {
                    exit_ambiguous(EntityType::Calls, &name, candidates)
                }
                SymbolResolution::MissingParam => exit_invalid_args(
                    &tool,
                    &missing_param_message(&tool),
                    json,
                ),
                SymbolResolution::Conflict(detail) => {
                    exit_invalid_args(&tool, &detail, json)
                }
            }
        }
        _ => None,
    };

    // Collect data for find_callers if JSON output is requested.
    // Same shared resolution policy as get_calls: refuse-and-list on
    // ambiguity, never merge callers of unrelated same-named symbols.
    let find_callers_data = match &request {
        OneShotRequest::FindCallers(req) if json => {
            match resolve_symbol_or_id(&facade, &req.target, None) {
                SymbolResolution::Resolved { symbol, .. } => {
                    let callers = facade.get_calling_functions_with_metadata(symbol.id);
                    let all_callers: Vec<_> = callers
                        .into_iter()
                        .map(|(caller, metadata)| CallRelation {
                            symbol: caller,
                            call_line: metadata.as_ref().and_then(|m| m.line).map(|l| l + 1),
                            call_column: metadata.as_ref().and_then(|m| m.column),
                        })
                        .collect();
                    Some(all_callers)
                }
                SymbolResolution::NotFoundById(_)
                | SymbolResolution::NotFoundByName(_)
                | SymbolResolution::InvalidId(_) => None,
                SymbolResolution::Ambiguous { name, candidates } => {
                    exit_ambiguous(EntityType::Callers, &name, candidates)
                }
                SymbolResolution::MissingParam => exit_invalid_args(
                    &tool,
                    &missing_param_message(&tool),
                    json,
                ),
                SymbolResolution::Conflict(detail) => {
                    exit_invalid_args(&tool, &detail, json)
                }
            }
        }
        _ => None,
    };

    // Collect data for analyze_impact if JSON output is requested
    let analyze_impact_data = match &request {
        OneShotRequest::AnalyzeImpact(req) if json => {
            match resolve_symbol_or_id(&facade, &req.target, None) {
                SymbolResolution::Resolved { symbol, .. } => {
                    let max_depth = req.max_depth as usize;
                    let impacted_ids = facade.get_impact_radius(symbol.id, Some(max_depth));

                    // Convert SymbolIds to full Symbols
                    let mut impacted_symbols = Vec::new();
                    for impact_id in impacted_ids {
                        if let Some(sym) = facade.get_symbol(impact_id) {
                            impacted_symbols.push(sym);
                        }
                    }

                    Some(impacted_symbols)
                }
                SymbolResolution::NotFoundById(_)
                | SymbolResolution::NotFoundByName(_)
                | SymbolResolution::InvalidId(_) => None,
                SymbolResolution::Ambiguous { name, candidates } => {
                    exit_ambiguous(EntityType::ImpactGraph, &name, candidates)
                }
                SymbolResolution::MissingParam => exit_invalid_args(
                    &tool,
                    &missing_param_message(&tool),
                    json,
                ),
                SymbolResolution::Conflict(detail) => {
                    exit_invalid_args(&tool, &detail, json)
                }
            }
        }
        _ => None,
    };

    // Collect data for search_symbols if JSON output is requested
    let search_symbols_data = match &request {
        OneShotRequest::SearchSymbols(req) if json => {
            let q = req.query.as_str();
            let limit = req.limit;
            let kind = req.kind.clone();
            let module = req.module.as_deref();
            let language = req.lang.as_deref();

            // One kind vocabulary (SymbolKind::from_str); unknown kinds
            // error instead of silently returning unfiltered results.
            let kind_filter = match kind.as_deref().map(str::parse::<crate::SymbolKind>) {
                None => None,
                Some(Ok(k)) => Some(k),
                Some(Err(e)) => {
                    use crate::io::envelope::{Envelope, ResultCode};
                    let envelope: Envelope<()> =
                        Envelope::error(ResultCode::InvalidQuery, format!("{e}"))
                            .with_entity_type(EntityType::SearchResult)
                            .with_query(q);
                    emit_envelope_and_exit(envelope);
                }
            };

            match facade.search_gated(q, limit as usize, kind_filter, module, language) {
                Ok(gated) => {
                    let gap = if gated.doctrine_abstained {
                        Some(format!(
                            "No verified results for '{q}'. Serving unfiltered matches.\n{}",
                            gated
                                .doctrine_reasons
                                .iter()
                                .map(|r| format!("- {r}"))
                                .collect::<Vec<_>>()
                                .join("\n")
                        ))
                    } else {
                        None
                    };
                    let mut rows: Vec<SearchSymbolResult> = Vec::with_capacity(
                        gated.kept.len() + gated.demoted.len() + gated.unjudged.len(),
                    );
                    rows.extend(gated.kept.into_iter().map(SearchSymbolResult::from));
                    rows.extend(
                        gated
                            .demoted
                            .into_iter()
                            .map(|row| SearchSymbolResult::from(row).demoted()),
                    );
                    rows.extend(gated.unjudged.into_iter().map(SearchSymbolResult::from));
                    let root = facade.settings().workspace_root.as_deref();
                    for row in &mut rows {
                        let (citation, gaps, _) = crate::query::cite_live(
                            root,
                            &row.symbol.file_path,
                            &row.symbol.name,
                            row.symbol.id.value(),
                            &format!("{:?}", row.symbol.kind),
                            row.symbol.signature.as_deref(),
                            row.symbol.doc_comment.as_deref(),
                        );
                        row.citation = Some(citation);
                        row.gaps = if gaps.is_empty() { None } else { Some(gaps) };
                    }
                    Some((rows, gap))
                }
                Err(e) => exit_index_error(EntityType::SearchResult, q, e),
            }
        }
        _ => None,
    };

    // Get guidance config before moving indexer
    let guidance_config = facade.settings().guidance.clone();

    // Check semantic search status before moving indexer
    let has_semantic_search = facade.has_semantic_search();

    let semantic_search_docs_data = match &request {
        OneShotRequest::SemanticSearchDocs(req) if json => {
            if !facade.has_semantic_search() {
                None // Semantic search not enabled
            } else {
                let q = req.query.as_str();
                let limit = req.limit as usize;
                let threshold = req.threshold;
                let language = req.lang.as_deref();

                match facade.semantic_search_docs_gated(q, limit, threshold, language) {
                    Ok(gated) => {
                        let gap = if gated.doctrine_abstained {
                            Some(format!(
                                "No verified results for '{q}'. Serving unfiltered matches.\n{}",
                                gated
                                    .doctrine_reasons
                                    .iter()
                                    .map(|r| format!("- {r}"))
                                    .collect::<Vec<_>>()
                                    .join("\n")
                            ))
                        } else {
                            None
                        };
                        let mut semantic_results = Vec::with_capacity(
                            gated.kept.len() + gated.demoted.len() + gated.unjudged.len(),
                        );
                        let root = facade.settings().workspace_root.as_deref();
                        for (symbol, score) in gated.kept {
                            let (citation, gaps, _) = crate::query::cite_live(
                                root,
                                &symbol.file_path,
                                &symbol.name,
                                symbol.id.value(),
                                &format!("{:?}", symbol.kind),
                                symbol.signature.as_deref(),
                                symbol.doc_comment.as_deref(),
                            );
                            semantic_results.push(SemanticSearchResult {
                                symbol,
                                score,
                                relevance: None,
                                citation: Some(citation),
                                gaps: if gaps.is_empty() { None } else { Some(gaps) },
                            });
                        }
                        for (symbol, score) in gated.demoted {
                            let (citation, gaps, _) = crate::query::cite_live(
                                root,
                                &symbol.file_path,
                                &symbol.name,
                                symbol.id.value(),
                                &format!("{:?}", symbol.kind),
                                symbol.signature.as_deref(),
                                symbol.doc_comment.as_deref(),
                            );
                            semantic_results.push(SemanticSearchResult {
                                symbol,
                                score,
                                relevance: Some(crate::query::DEMOTED_RELEVANCE.to_string()),
                                citation: Some(citation),
                                gaps: if gaps.is_empty() { None } else { Some(gaps) },
                            });
                        }
                        for (symbol, score) in gated.unjudged {
                            let (citation, gaps, _) = crate::query::cite_live(
                                root,
                                &symbol.file_path,
                                &symbol.name,
                                symbol.id.value(),
                                &format!("{:?}", symbol.kind),
                                symbol.signature.as_deref(),
                                symbol.doc_comment.as_deref(),
                            );
                            semantic_results.push(SemanticSearchResult {
                                symbol,
                                score,
                                relevance: None,
                                citation: Some(citation),
                                gaps: if gaps.is_empty() { None } else { Some(gaps) },
                            });
                        }
                        Some((semantic_results, gap))
                    }
                    Err(e) => exit_index_error(EntityType::SearchResult, q, e),
                }
            }
        }
        _ => None,
    };

    // Orientation answers come from the project card on every surface.
    let swc_card_data = match &request {
        OneShotRequest::SemanticSearchWithContext(req) if json => {
            let q = req.query.as_str();
            if crate::query::should_serve_card(&facade.settings().recall, q) {
                let root = crate::query::workspace_dir(facade.settings().workspace_root.as_deref());
                Some(crate::query::build_card(&root))
            } else {
                None
            }
        }
        _ => None,
    };

    // Collect data for semantic_search_with_context if JSON output is requested
    let semantic_search_with_context_data = match &request {
        OneShotRequest::SemanticSearchWithContext(req) if json => {
            // Card serves instead of code recall, never alongside it.
            if swc_card_data.is_some() || !facade.has_semantic_search() {
                None
            } else {
                let q = req.query.as_str();
                let limit = req.limit;
                let threshold = req.threshold;
                let language = req.lang.as_deref();

                // First, route by intent: steer exact classes to one symbol,
                // otherwise run the gated ladder (never starves on fallback).
                let steered: Option<(crate::Symbol, f32)> =
                    match crate::mcp::service::steer_fused_search(&facade, q) {
                        crate::mcp::service::SteerPlan::Single(symbol) => Some((symbol, 1.0)),
                        crate::mcp::service::SteerPlan::Ladder => None,
                    };
                let gated = match steered {
                    Some(single) => crate::indexing::facade::GatedRows::legacy(vec![single]),
                    None => match facade.semantic_search_docs_gated(
                        q,
                        limit as usize,
                        threshold,
                        language,
                    ) {
                        Ok(gated) => gated,
                        Err(e) => exit_index_error(EntityType::SearchResult, q, e),
                    },
                };
                {
                    use crate::symbol::context::ContextIncludes;
                    let gap = if gated.doctrine_abstained {
                        Some(format!(
                            "No verified results for '{q}'. Serving unfiltered matches.\n{}",
                            gated
                                .doctrine_reasons
                                .iter()
                                .map(|r| format!("- {r}"))
                                .collect::<Vec<_>>()
                                .join("\n")
                        ))
                    } else {
                        None
                    };
                    let mut context_results: Vec<SemanticSearchWithContextResult> =
                        Vec::with_capacity(
                            gated.kept.len() + gated.demoted.len() + gated.unjudged.len(),
                        );
                    let mut ordered = Vec::new();
                    for row in gated.kept {
                        ordered.push((row, None));
                    }
                    for row in gated.demoted {
                        ordered.push((row, Some(crate::query::DEMOTED_RELEVANCE.to_string())));
                    }
                    for row in gated.unjudged {
                        ordered.push((row, None));
                    }
                    let root = facade.settings().workspace_root.as_deref();
                    for ((symbol, score), relevance) in ordered {
                        let (citation, gaps, _) = crate::query::cite_live(
                            root,
                            &symbol.file_path,
                            &symbol.name,
                            symbol.id.value(),
                            &format!("{:?}", symbol.kind),
                            symbol.signature.as_deref(),
                            symbol.doc_comment.as_deref(),
                        );
                        // Get full context for each symbol
                        if let Some(ctx) = facade.get_symbol_context(
                            symbol.id,
                            ContextIncludes::SYMBOL_CARD | ContextIncludes::CALLS,
                        ) {
                            context_results.push(SemanticSearchWithContextResult {
                                symbol,
                                score,
                                context: ContextWithoutSymbol {
                                    file_path: ctx.file_path,
                                    relationships: ctx.relationships,
                                },
                                relevance,
                                citation: Some(citation),
                                gaps: if gaps.is_empty() { None } else { Some(gaps) },
                            });
                        }
                    }
                    Some((context_results, gap))
                }
            }
        }
        _ => None,
    };

    // Only load document store for tools that need it (search_documents)
    // This is expensive (~1s to load ML model) so we skip it for other tools
    let needs_document_store = tool == "search_documents";
    let document_store = if needs_document_store {
        crate::documents::load_from_settings(config)
    } else {
        None
    };

    // If we need JSON output for get_index_info, collect data before moving indexer
    let index_info_data = if json && tool == "get_index_info" {
        let symbol_count = facade.symbol_count();
        let file_count = facade.file_count();
        let relationship_count = facade.relationship_count();

        let (symbol_kinds, languages) = facade.symbol_stats();

        // Get semantic search info
        let semantic_search = if let Some(metadata) = facade.get_semantic_metadata() {
            SemanticSearchInfo {
                enabled: true,
                model_name: Some(metadata.model_name),
                embeddings: Some(metadata.embedding_count),
                dimensions: Some(metadata.dimension),
                created: Some(crate::mcp::format_relative_time(metadata.created_at)),
                updated: Some(crate::mcp::format_relative_time(metadata.updated_at)),
            }
        } else {
            SemanticSearchInfo {
                enabled: false,
                model_name: None,
                embeddings: None,
                dimensions: None,
                created: None,
                updated: None,
            }
        };

        // Document collections info is skipped for performance
        // Loading DocumentStore requires ML model (~1s) which defeats fast index info
        // TODO: Add fast stats-only document store loader
        let documents: Option<DocumentsInfo> = None;

        let builder_commit = crate::storage::IndexMetadata::load(&config.index_path)
            .ok()
            .and_then(|m| m.builder_commit);

        Some(IndexInfo {
            symbol_count,
            file_count: file_count as usize,
            relationship_count,
            builder_commit,
            symbol_kinds,
            languages,
            semantic_search,
            documents,
        })
    } else {
        None
    };

    // Pre-collect search_documents data for JSON output
    let search_documents_data = match &request {
        OneShotRequest::SearchDocuments(req) if json => {
            if let Some(ref store_arc) = document_store {
                let query = req.query.clone();
                let collection = req.collection.clone();
                let limit = req.limit as usize;

                let mut store = store_arc.write().await;
                let search_query = crate::documents::SearchQuery {
                    text: query.clone(),
                    collection,
                    document: None,
                    limit,
                    preview_config: Some(config.documents.search.clone()),
                };

                // Sync is opt-in: only when `sync_on_read` is set, and
                // only collections whose inputs moved. Default reads
                // never persist; staleness is named by the handler.
                if config.documents.sync_on_read {
                    for (name, coll_config) in &config.documents.collections {
                        if !store.collection_has_changes(name, coll_config) {
                            continue;
                        }
                        if let Err(e) =
                            store.index_collection(name, coll_config, &config.documents.defaults)
                        {
                            tracing::warn!(target: "rag", "auto-sync failed for collection '{}': {}", name, e);
                        }
                    }
                }

                match store.search(search_query) {
                    Ok(results) => Some((query, results)),
                    Err(e) => exit_index_error(EntityType::Document, &query, e),
                }
            } else {
                None
            }
        }
        _ => None,
    };

    // Text mode plans its exit code before the facade moves into the
    // server: the outcome comes from the same shared resolution service
    // the JSON path uses (not_found -> 1, ambiguous -> 2); the handler
    // still renders the text. Search-class tools keep exit 0 on empty
    // text results — they declare no envelope to contradict.
    let mut text_exit: i32 = if json {
        0
    } else {
        match &request {
            OneShotRequest::FindSymbol(req) => {
                match resolve_symbol_or_id(&facade, &req.target, req.lang.as_deref()) {
                    SymbolResolution::Resolved { .. } | SymbolResolution::Ambiguous { .. } => 0,
                    SymbolResolution::NotFoundById(_) | SymbolResolution::NotFoundByName(_) => 1,
                    SymbolResolution::InvalidId(raw) => exit_invalid_args(
                        &tool,
                        &format!("Invalid symbol_id format: {raw}"),
                        json,
                    ),
                    SymbolResolution::MissingParam => exit_invalid_args(
                        &tool,
                        &missing_param_message(&tool),
                        json,
                    ),
                    SymbolResolution::Conflict(detail) => {
                        exit_invalid_args(&tool, &detail, json)
                    }
                }
            }
            OneShotRequest::GetCalls(req) => {
                match resolve_symbol_or_id(&facade, &req.target, None) {
                    SymbolResolution::Resolved { .. } => 0,
                    SymbolResolution::NotFoundById(_)
                    | SymbolResolution::NotFoundByName(_)
                    | SymbolResolution::InvalidId(_) => 1,
                    SymbolResolution::Ambiguous { .. } => 2,
                    SymbolResolution::MissingParam => exit_invalid_args(
                        &tool,
                        &missing_param_message(&tool),
                        json,
                    ),
                    SymbolResolution::Conflict(detail) => {
                        exit_invalid_args(&tool, &detail, json)
                    }
                }
            }
            OneShotRequest::FindCallers(req) => {
                match resolve_symbol_or_id(&facade, &req.target, None) {
                    SymbolResolution::Resolved { .. } => 0,
                    SymbolResolution::NotFoundById(_)
                    | SymbolResolution::NotFoundByName(_)
                    | SymbolResolution::InvalidId(_) => 1,
                    SymbolResolution::Ambiguous { .. } => 2,
                    SymbolResolution::MissingParam => exit_invalid_args(
                        &tool,
                        &missing_param_message(&tool),
                        json,
                    ),
                    SymbolResolution::Conflict(detail) => {
                        exit_invalid_args(&tool, &detail, json)
                    }
                }
            }
            OneShotRequest::AnalyzeImpact(req) => {
                match resolve_symbol_or_id(&facade, &req.target, None) {
                    SymbolResolution::Resolved { .. } => 0,
                    SymbolResolution::NotFoundById(_)
                    | SymbolResolution::NotFoundByName(_)
                    | SymbolResolution::InvalidId(_) => 1,
                    SymbolResolution::Ambiguous { .. } => 2,
                    SymbolResolution::MissingParam => exit_invalid_args(
                        &tool,
                        &missing_param_message(&tool),
                        json,
                    ),
                    SymbolResolution::Conflict(detail) => {
                        exit_invalid_args(&tool, &detail, json)
                    }
                }
            }
            _ => 0,
        }
    };

    // Embedded mode - use already loaded facade directly
    let server = {
        let server = crate::mcp::CodeIntelligenceServer::new(facade);

        // Add DocumentStore if documents are enabled and indexed
        if let Some(store_arc) = document_store {
            server.with_document_store_arc(store_arc)
        } else {
            server
        }
    };

    use rmcp::handler::server::wrapper::Parameters;

    // JSON mode already collected everything above through the shared
    // service layer — one execution per invocation. The JSON emit arms
    // below use only pre-collected data; handler dispatch is text-only.
    let result = if json {
        Ok(rmcp::model::CallToolResult::success(vec![]))
    } else {
        // The text arms take the already-deserialized request: no second
        // parse, no `.expect()` — the type cannot lose a key.
        match &request {
            OneShotRequest::FindSymbol(req) => server.find_symbol(Parameters(req.clone())).await,
            OneShotRequest::GetCalls(req) => server.get_calls(Parameters(req.clone())).await,
            OneShotRequest::FindCallers(req) => server.find_callers(Parameters(req.clone())).await,
            OneShotRequest::AnalyzeImpact(req) => {
                server.analyze_impact(Parameters(req.clone())).await
            }
            OneShotRequest::GetIndexInfo(req) => {
                server.get_index_info(Parameters(req.clone())).await
            }
            OneShotRequest::SearchSymbols(req) => {
                server.search_symbols(Parameters(req.clone())).await
            }
            OneShotRequest::SemanticSearchDocs(req) => {
                server.semantic_search_docs(Parameters(req.clone())).await
            }
            OneShotRequest::SemanticSearchWithContext(req) => {
                server
                    .semantic_search_with_context(Parameters(req.clone()))
                    .await
            }
            OneShotRequest::SearchDocuments(req) => {
                server.search_documents(Parameters(req.clone())).await
            }
            OneShotRequest::Explain(req) => server.explain(Parameters(req.clone())).await,
        }
    };

    // Explain names hard failures (missing embeddings) as tool-error
    // content: exit 2, mirroring the CLI's refusal rather than printing
    // an error as a success.
    if tool == "explain" && !json {
        if let Ok(ref call_result) = result {
            if call_result.is_error.unwrap_or(false) {
                text_exit = 2;
            }
        }
    }

    // Print result
    match result {
        Ok(call_result) => {
            if json && tool == "get_index_info" {
                use crate::io::envelope::Envelope;
                use crate::io::guidance_engine::generate_guidance_from_config;

                if let Some(index_info) = index_info_data {
                    let mut envelope =
                        Envelope::success(index_info).with_message("Index statistics");

                    if let Some(hint) =
                        generate_guidance_from_config(&guidance_config, "get_index_info", None, 1)
                    {
                        envelope = envelope.with_hint(hint);
                    }

                    let output = render_envelope_json(&envelope, fields.as_ref());
                    println!("{output}");
                    if envelope.exit_code != 0 {
                        std::process::exit(envelope.exit_code.into());
                    }
                }
            } else if json && tool == "find_symbol" {
                // Use pre-collected data for JSON output
                if let Some(symbol_contexts) = find_symbol_data {
                    use crate::io::envelope::{EntityType, Envelope};
                    use crate::io::guidance_engine::generate_guidance_from_config;

                    let OneShotRequest::FindSymbol(req) = &request else {
                        unreachable!("request variant follows tool")
                    };
                    let name = target_display_name(&req.target);
                    let name = name.as_str();
                    let language = req.lang.as_deref();

                    if symbol_contexts.is_empty() {
                        let mut envelope: Envelope<()> =
                            Envelope::not_found(format!("Symbol '{name}' not found"))
                                .with_entity_type(EntityType::Symbol)
                                .with_query(name);

                        if let Some(lang) = language {
                            envelope = envelope.with_lang(lang);
                        }

                        if let Some(hint) = generate_guidance_from_config(
                            &guidance_config,
                            "find_symbol",
                            Some(name),
                            0,
                        ) {
                            envelope = envelope.with_hint(hint);
                        }

                        // Envelope serialization is infallible for simple types
                        emit_envelope_and_exit(envelope);
                    } else {
                        let count = symbol_contexts.len();
                        let mut envelope = Envelope::success(symbol_contexts)
                            .with_entity_type(EntityType::Symbol)
                            .with_count(count)
                            .with_query(name)
                            .with_message(format!("Found {count} symbol(s)"));

                        if let Some(lang) = language {
                            envelope = envelope.with_lang(lang);
                        }

                        if let Some(hint) = generate_guidance_from_config(
                            &guidance_config,
                            "find_symbol",
                            Some(name),
                            count,
                        ) {
                            envelope = envelope.with_hint(hint);
                        }

                        let output = render_envelope_json(&envelope, fields.as_ref());
                        println!("{output}");
                    }
                }
            } else if json && tool == "get_calls" {
                use crate::io::envelope::{EntityType, Envelope};
                use crate::io::guidance_engine::generate_guidance_from_config;

                let OneShotRequest::GetCalls(req) = &request else {
                    unreachable!("request variant follows tool")
                };
                let identifier = if let Some(id) = req.target.symbol_id {
                    format!("symbol_id:{}", id.0)
                } else {
                    target_display_name(&req.target)
                };
                let language: Option<&str> = None;

                if let Some(calls) = get_calls_data {
                    let count = calls.len();
                    let mut envelope = Envelope::success(calls)
                        .with_entity_type(EntityType::Calls)
                        .with_count(count)
                        .with_query(&identifier)
                        .with_message(format!("Calls {count} function(s)"));

                    if let Some(lang) = language {
                        envelope = envelope.with_lang(lang);
                    }

                    if let Some(hint) = generate_guidance_from_config(
                        &guidance_config,
                        "get_calls",
                        Some(&identifier),
                        count,
                    ) {
                        envelope = envelope.with_hint(hint);
                    }

                    let output = render_envelope_json(&envelope, fields.as_ref());
                    println!("{output}");
                    if envelope.exit_code != 0 {
                        std::process::exit(envelope.exit_code.into());
                    }
                } else {
                    let mut envelope: Envelope<()> =
                        Envelope::not_found(format!("Function '{identifier}' not found"))
                            .with_entity_type(EntityType::Calls)
                            .with_query(&identifier);

                    if let Some(lang) = language {
                        envelope = envelope.with_lang(lang);
                    }

                    if let Some(hint) = generate_guidance_from_config(
                        &guidance_config,
                        "get_calls",
                        Some(&identifier),
                        0,
                    ) {
                        envelope = envelope.with_hint(hint);
                    }

                    emit_envelope_and_exit(envelope);
                }
            } else if json && tool == "find_callers" {
                use crate::io::envelope::{EntityType, Envelope};
                use crate::io::guidance_engine::generate_guidance_from_config;

                let OneShotRequest::FindCallers(req) = &request else {
                    unreachable!("request variant follows tool")
                };
                let identifier = if let Some(id) = req.target.symbol_id {
                    format!("symbol_id:{}", id.0)
                } else {
                    target_display_name(&req.target)
                };
                let language: Option<&str> = None;

                if let Some(callers) = find_callers_data {
                    let count = callers.len();
                    let mut envelope = Envelope::success(callers)
                        .with_entity_type(EntityType::Callers)
                        .with_count(count)
                        .with_query(&identifier)
                        .with_message(format!("Called by {count} function(s)"));

                    if let Some(lang) = language {
                        envelope = envelope.with_lang(lang);
                    }

                    if let Some(hint) = generate_guidance_from_config(
                        &guidance_config,
                        "find_callers",
                        Some(&identifier),
                        count,
                    ) {
                        envelope = envelope.with_hint(hint);
                    }

                    let output = render_envelope_json(&envelope, fields.as_ref());
                    println!("{output}");
                    if envelope.exit_code != 0 {
                        std::process::exit(envelope.exit_code.into());
                    }
                } else {
                    let mut envelope: Envelope<()> =
                        Envelope::not_found(format!("Function '{identifier}' not found"))
                            .with_entity_type(EntityType::Callers)
                            .with_query(&identifier);

                    if let Some(lang) = language {
                        envelope = envelope.with_lang(lang);
                    }

                    if let Some(hint) = generate_guidance_from_config(
                        &guidance_config,
                        "find_callers",
                        Some(&identifier),
                        0,
                    ) {
                        envelope = envelope.with_hint(hint);
                    }

                    emit_envelope_and_exit(envelope);
                }
            } else if json && tool == "analyze_impact" {
                use crate::io::envelope::{EntityType, Envelope};
                use crate::io::guidance_engine::generate_guidance_from_config;

                // Get identifier for messages
                let OneShotRequest::AnalyzeImpact(req) = &request else {
                    unreachable!("request variant follows tool")
                };
                let identifier = if let Some(id) = req.target.symbol_id {
                    format!("symbol_id:{}", id.0)
                } else {
                    target_display_name(&req.target)
                };

                let max_depth = req.max_depth;

                if let Some(impacted) = analyze_impact_data {
                    let count = impacted.len();
                    let mut envelope = Envelope::success(impacted)
                        .with_entity_type(EntityType::ImpactGraph)
                        .with_count(count)
                        .with_query(&identifier)
                        .with_depth(max_depth)
                        .with_message(format!("{count} symbol(s) would be impacted"));

                    if let Some(hint) = generate_guidance_from_config(
                        &guidance_config,
                        "analyze_impact",
                        Some(&identifier),
                        count,
                    ) {
                        envelope = envelope.with_hint(hint);
                    }

                    let output = render_envelope_json(&envelope, fields.as_ref());
                    println!("{output}");
                    if envelope.exit_code != 0 {
                        std::process::exit(envelope.exit_code.into());
                    }
                } else {
                    // Symbol not found
                    let mut envelope: Envelope<()> =
                        Envelope::not_found(format!("Symbol '{identifier}' not found"))
                            .with_entity_type(EntityType::ImpactGraph)
                            .with_query(&identifier);

                    if let Some(hint) = generate_guidance_from_config(
                        &guidance_config,
                        "analyze_impact",
                        Some(&identifier),
                        0,
                    ) {
                        envelope = envelope.with_hint(hint);
                    }

                    emit_envelope_and_exit(envelope);
                }
            } else if json && tool == "search_symbols" {
                use crate::io::envelope::{EntityType, Envelope, ResultCode};
                use crate::io::guidance_engine::generate_guidance_from_config;

                let OneShotRequest::SearchSymbols(req) = &request else {
                    unreachable!("request variant follows tool")
                };
                let query = req.query.as_str();
                let language = req.lang.as_deref();

                if let Some((transformed, gap)) = search_symbols_data {
                    let count = transformed.len();

                    let mut envelope = if count == 0 {
                        Envelope::<Vec<SearchSymbolResult>>::not_found(format!(
                            "No symbols found for '{query}'"
                        ))
                        .with_entity_type(EntityType::SearchResult)
                        .with_query(query)
                    } else {
                        Envelope::success(transformed)
                            .with_entity_type(EntityType::SearchResult)
                            .with_count(count)
                            .with_query(query)
                            .with_message(format!("Found {count} symbol(s)"))
                    };

                    if let Some(lang) = language {
                        envelope = envelope.with_lang(lang);
                    }

                    let mut hint_parts = Vec::new();
                    if let Some(gap) = gap {
                        hint_parts.push(gap);
                    }
                    if let Some(hint) = generate_guidance_from_config(
                        &guidance_config,
                        "search_symbols",
                        Some(query),
                        count,
                    ) {
                        hint_parts.push(hint);
                    }
                    if !hint_parts.is_empty() {
                        envelope = envelope.with_hint(hint_parts.join("\n"));
                    }

                    let output = render_envelope_json(&envelope, fields.as_ref());
                    println!("{output}");
                    if envelope.exit_code != 0 {
                        std::process::exit(envelope.exit_code.into());
                    }
                } else {
                    let envelope: Envelope<()> = Envelope::error(
                        ResultCode::InvalidQuery,
                        format!("Failed to search for '{query}'"),
                    )
                    .with_entity_type(EntityType::SearchResult)
                    .with_query(query)
                    .with_hint("Check query syntax");

                    emit_envelope_and_exit(envelope);
                }
            } else if json && tool == "semantic_search_docs" {
                use crate::io::envelope::{EntityType, Envelope, ResultCode};
                use crate::io::guidance_engine::generate_guidance_from_config;

                let OneShotRequest::SemanticSearchDocs(req) = &request else {
                    unreachable!("request variant follows tool")
                };
                let query = req.query.as_str();
                let language = req.lang.as_deref();

                if let Some((results, gap)) = semantic_search_docs_data {
                    let count = results.len();

                    let mut envelope = if count == 0 {
                        Envelope::<Vec<SemanticSearchResult>>::not_found(format!(
                            "No similar documentation found for '{query}'"
                        ))
                        .with_entity_type(EntityType::Symbol)
                        .with_query(query)
                    } else {
                        Envelope::success(results)
                            .with_entity_type(EntityType::Symbol)
                            .with_count(count)
                            .with_query(query)
                            .with_message(format!("Found {count} similar symbol(s)"))
                    };

                    if let Some(lang) = language {
                        envelope = envelope.with_lang(lang);
                    }

                    let mut hint_parts = Vec::new();
                    if let Some(gap) = gap {
                        hint_parts.push(gap);
                    }
                    if let Some(hint) = generate_guidance_from_config(
                        &guidance_config,
                        "semantic_search_docs",
                        Some(query),
                        count,
                    ) {
                        hint_parts.push(hint);
                    }
                    if !hint_parts.is_empty() {
                        envelope = envelope.with_hint(hint_parts.join("\n"));
                    }

                    let output = render_envelope_json(&envelope, fields.as_ref());
                    println!("{output}");
                    if envelope.exit_code != 0 {
                        std::process::exit(envelope.exit_code.into());
                    }
                } else if !has_semantic_search {
                    let envelope: Envelope<()> =
                        Envelope::error(ResultCode::IndexError, "Semantic search is not enabled")
                            .with_entity_type(EntityType::Symbol)
                            .with_query(query)
                            .with_hint(
                                "Enable semantic search in settings.toml and rebuild the index",
                            );

                    emit_envelope_and_exit(envelope);
                } else {
                    let envelope: Envelope<()> = Envelope::error(
                        ResultCode::InvalidQuery,
                        format!("Failed to search for '{query}'"),
                    )
                    .with_entity_type(EntityType::Symbol)
                    .with_query(query)
                    .with_hint("Check query syntax");

                    emit_envelope_and_exit(envelope);
                }
            } else if json && tool == "semantic_search_with_context" {
                use crate::io::envelope::{EntityType, Envelope, ResultCode};
                use crate::io::guidance_engine::generate_guidance_from_config;

                let OneShotRequest::SemanticSearchWithContext(req) = &request else {
                    unreachable!("request variant follows tool")
                };
                let query = req.query.as_str();
                let language = req.lang.as_deref();

                if let Some(card) = swc_card_data {
                    let mut envelope = Envelope::success(card)
                        .with_entity_type(EntityType::Document)
                        .with_query(query)
                        .with_message(format!("Project card for '{query}'"));
                    if let Some(hint) = generate_guidance_from_config(
                        &guidance_config,
                        "semantic_search_with_context",
                        Some(query),
                        1,
                    ) {
                        envelope = envelope.with_hint(hint);
                    }
                    let output = render_envelope_json(&envelope, fields.as_ref());
                    println!("{output}");
                    if envelope.exit_code != 0 {
                        std::process::exit(envelope.exit_code.into());
                    }
                } else if let Some((results, gap)) = semantic_search_with_context_data {
                    let count = results.len();

                    let mut envelope = if count == 0 {
                        Envelope::<Vec<SemanticSearchWithContextResult>>::not_found(format!(
                            "No similar symbols found for '{query}'"
                        ))
                        .with_entity_type(EntityType::Symbol)
                        .with_query(query)
                    } else {
                        Envelope::success(results)
                            .with_entity_type(EntityType::Symbol)
                            .with_count(count)
                            .with_query(query)
                            .with_message(format!("Found {count} symbol(s) with context"))
                    };

                    if let Some(lang) = language {
                        envelope = envelope.with_lang(lang);
                    }

                    let mut hint_parts = Vec::new();
                    if let Some(gap) = gap {
                        hint_parts.push(gap);
                    }
                    if let Some(hint) = generate_guidance_from_config(
                        &guidance_config,
                        "semantic_search_with_context",
                        Some(query),
                        count,
                    ) {
                        hint_parts.push(hint);
                    }
                    if !hint_parts.is_empty() {
                        envelope = envelope.with_hint(hint_parts.join("\n"));
                    }

                    let output = render_envelope_json(&envelope, fields.as_ref());
                    println!("{output}");
                    if envelope.exit_code != 0 {
                        std::process::exit(envelope.exit_code.into());
                    }
                } else if !has_semantic_search {
                    let envelope: Envelope<()> =
                        Envelope::error(ResultCode::IndexError, "Semantic search is not enabled")
                            .with_entity_type(EntityType::Symbol)
                            .with_query(query)
                            .with_hint(
                                "Enable semantic search in settings.toml and rebuild the index",
                            );

                    emit_envelope_and_exit(envelope);
                } else {
                    let envelope: Envelope<()> = Envelope::error(
                        ResultCode::InvalidQuery,
                        format!("Failed to search for '{query}'"),
                    )
                    .with_entity_type(EntityType::Symbol)
                    .with_query(query)
                    .with_hint("Check query syntax");

                    emit_envelope_and_exit(envelope);
                }
            } else if json && tool == "search_documents" {
                use crate::io::envelope::{EntityType, Envelope};

                let OneShotRequest::SearchDocuments(req) = &request else {
                    unreachable!("request variant follows tool")
                };
                let query = req.query.as_str();

                if let Some((query_text, results)) = search_documents_data {
                    let count = results.len();

                    // Convert to serializable format
                    let data: Vec<_> = results
                        .iter()
                        .map(|r| {
                            serde_json::json!({
                                "chunk_id": r.chunk_id,
                                "collection": r.collection,
                                "source_path": r.source_path,
                                "heading_context": r.heading_context,
                                "content_preview": r.content_preview,
                                "byte_range": r.byte_range,
                                "similarity": r.similarity
                            })
                        })
                        .collect();

                    let envelope = if count == 0 {
                        Envelope::<Vec<serde_json::Value>>::not_found(format!(
                            "No documents found for '{query_text}'"
                        ))
                        .with_entity_type(EntityType::Document)
                        .with_query(&query_text)
                    } else {
                        Envelope::success(data)
                            .with_entity_type(EntityType::Document)
                            .with_count(count)
                            .with_query(&query_text)
                            .with_message(format!("Found {count} matching documents"))
                            .with_hint(
                                "Use the file paths and byte ranges to read specific sections",
                            )
                    };

                    let output = render_envelope_json(&envelope, fields.as_ref());
                    println!("{output}");
                    if envelope.exit_code != 0 {
                        std::process::exit(envelope.exit_code.into());
                    }
                } else {
                    let envelope: Envelope<()> = Envelope::error(
                        crate::io::envelope::ResultCode::IndexError,
                        "Document search not available",
                    )
                    .with_entity_type(EntityType::Document)
                    .with_query(query)
                    .with_hint("Run 'codanna documents index' to create the index");

                    emit_envelope_and_exit(envelope);
                }
            } else if json && tool == "explain" {
                // The JSON twin is explain's own machine contract: the body
                // block is the single stdout value while note blocks ride
                // stderr, so stdout stays one parseable JSON value.
                let OneShotRequest::Explain(req) = &request else {
                    unreachable!("request variant follows tool")
                };
                match server.explain(Parameters(req.clone())).await {
                    Ok(call_result) => {
                        let mut first = true;
                        for content in &call_result.content {
                            if let rmcp::model::ContentBlock::Text(text_content) = content {
                                if first {
                                    println!("{}", text_content.text);
                                    first = false;
                                } else {
                                    eprintln!("{}", text_content.text);
                                }
                            }
                        }
                        if call_result.is_error.unwrap_or(false) {
                            std::process::exit(2);
                        }
                    }
                    Err(e) => {
                        use crate::io::envelope::{Envelope, ResultCode};
                        let envelope: Envelope<()> =
                            Envelope::error(ResultCode::InternalError, e.message.to_string());
                        emit_envelope_and_exit(envelope);
                    }
                }
            } else {
                // Default text output
                for content in &call_result.content {
                    match content {
                        rmcp::model::ContentBlock::Text(text_content) => {
                            println!("{}", text_content.text);
                        }
                        _ => {
                            eprintln!("Warning: Non-text content returned");
                        }
                    }
                }
                if text_exit != 0 {
                    std::process::exit(text_exit);
                }
            }
        }
        Err(e) => {
            if json {
                use crate::io::envelope::{Envelope, ResultCode};
                let envelope: Envelope<()> =
                    Envelope::error(ResultCode::InternalError, e.message.to_string())
                        .with_hint("Check the tool name and arguments");

                emit_envelope_and_exit(envelope);
            } else {
                eprintln!("Error calling tool: {}", e.message);
                std::process::exit(2);
            }
        }
    }
}
