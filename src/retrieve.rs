//! Retrieve command implementations using Envelope schema for JSON output.
//!
//! This module uses QueryContext to reduce duplication across retrieve functions.

use crate::Symbol;
use crate::indexing::facade::IndexFacade;
use crate::io::{
    ExitCode, OutputFormat,
    envelope::{EntityType as EnvelopeEntityType, Envelope, FieldProjectionError, ResultCode},
};
use crate::symbol::context::SymbolContext;
use serde::Serialize;
use std::fmt::Display;

// =============================================================================
// QueryContext - Shared abstraction for retrieve commands
// =============================================================================

/// Result of symbol resolution.
pub enum ResolveResult {
    /// Found exactly one symbol
    Found(Symbol),
    /// Symbol not found
    NotFound,
    /// Multiple symbols match (ambiguous)
    Ambiguous(Vec<Symbol>),
    /// Invalid symbol_id format
    InvalidId(String),
    /// Name and explicit id disagree; fail closed.
    Conflict(String),
}

// =============================================================================
// Pure typed core: no printing, no exit codes, no process or index writes.
// CLI wrappers below are thin envelope adapters over these functions;
// in-process consumers (explain) use the typed data directly.
// =============================================================================

/// Hard cap on explicit page materialization in the typed core.
pub const RETRIEVE_CORE_MAX_LIMIT: usize = 256;

/// Typed-core failure: an unusable target, or an index search fault.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum RetrieveCoreError {
    /// The target names nothing, disagrees with itself, or is malformed.
    InvalidTarget(String),
    /// The underlying symbol search failed.
    Search(String),
}

impl Display for RetrieveCoreError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::InvalidTarget(detail) => write!(f, "invalid target: {detail}"),
            Self::Search(detail) => write!(f, "search failed: {detail}"),
        }
    }
}

impl std::error::Error for RetrieveCoreError {}

/// Resolution outcome for a raw symbol lookup.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SymbolLookupStatus {
    /// Exactly one symbol matched.
    Resolved,
    /// Several symbols matched; the caller decides, never merges.
    Ambiguous,
    /// No symbol matched (a valid empty result, not an error).
    NotFound,
}

/// Raw symbols from one lookup, before any context projection.
#[derive(Debug, Clone)]
pub struct SymbolLookupSet {
    /// Resolved, ambiguous, or not-found.
    pub status: SymbolLookupStatus,
    /// Every matching raw symbol, deterministically ordered.
    pub symbols: Vec<Symbol>,
    /// Display identifier: the queried name, or `symbol_id:<id>`.
    pub identifier: String,
}

/// One bounded neighbor page with exact total/truncation accounting.
#[derive(Debug, Clone)]
pub struct SymbolNeighborPage {
    /// Relation that was read (`Calls` or `CalledBy`).
    pub relation: crate::RelationKind,
    /// `(neighbor, call-site metadata)` pairs, deterministically ordered.
    pub entries: Vec<(Symbol, Option<crate::relationship::RelationshipMetadata>)>,
    /// Total neighbors before paging.
    pub total: usize,
    /// Whether `entries` is a strict prefix of the full neighbor set.
    pub truncated: bool,
}

/// Bounded trait implementation page.
#[derive(Debug, Clone)]
pub struct TraitImplementationPage {
    /// Target symbol when it resolves.
    pub target: Option<Symbol>,
    /// Whether the target kind is `Trait`/`Interface` (kind truthfulness).
    pub target_is_trait_like: bool,
    /// Bounded implementor symbols, deterministically ordered.
    pub implementors: Vec<Symbol>,
    /// Total implementors before paging.
    pub total: usize,
    /// Whether `implementors` is a strict prefix of the full set.
    pub truncated: bool,
}

/// Lexical symbol search request for the typed core.
#[derive(Debug, Clone)]
pub struct SymbolSearchRequest {
    /// Free-text / name query.
    pub query: String,
    /// Maximum hits to materialize (clamped to the core cap).
    pub limit: usize,
    /// Optional kind filter (`SymbolKind::from_str` at the boundary).
    pub kind: Option<crate::SymbolKind>,
    /// Optional module-path filter.
    pub module: Option<String>,
    /// Optional language filter.
    pub language: Option<String>,
}

/// Deterministic symbol order for paging, independent of index doc order.
pub fn sort_symbols_for_page(symbols: &mut [Symbol]) {
    symbols.sort_by(|a, b| {
        (a.is_test == Some(true))
            .cmp(&(b.is_test == Some(true)))
            .then_with(|| a.file_path.cmp(&b.file_path))
            .then_with(|| a.range.start_line.cmp(&b.range.start_line))
            .then_with(|| a.id.value().cmp(&b.id.value()))
    });
}

/// Build a name-only target for one raw name/id spelling.
#[must_use]
pub fn name_target(name: &str) -> crate::query::resolve::SymbolTarget {
    crate::query::resolve::SymbolTarget {
        name: Some(name.to_string()),
        symbol_id: None,
    }
}

/// Resolve a target to raw symbols via the shared resolution owner.
///
/// Returns every match (ambiguous sets stay whole for the caller);
/// conflicting or malformed targets are `InvalidTarget` errors.
pub fn lookup_symbols_core(
    indexer: &IndexFacade,
    target: &crate::query::resolve::SymbolTarget,
    language: Option<&str>,
) -> Result<SymbolLookupSet, RetrieveCoreError> {
    use crate::query::resolve::SymbolResolution;
    match crate::query::resolve::resolve_symbol_or_id(indexer, target, language) {
        SymbolResolution::Resolved { symbol, identifier } => Ok(SymbolLookupSet {
            status: SymbolLookupStatus::Resolved,
            symbols: vec![symbol],
            identifier,
        }),
        SymbolResolution::Ambiguous {
            name,
            mut candidates,
        } => {
            sort_symbols_for_page(&mut candidates);
            Ok(SymbolLookupSet {
                status: SymbolLookupStatus::Ambiguous,
                symbols: candidates,
                identifier: name,
            })
        }
        SymbolResolution::NotFoundById(id) => Ok(SymbolLookupSet {
            status: SymbolLookupStatus::NotFound,
            symbols: Vec::new(),
            identifier: format!("symbol_id:{id}"),
        }),
        SymbolResolution::NotFoundByName(name) => Ok(SymbolLookupSet {
            status: SymbolLookupStatus::NotFound,
            symbols: Vec::new(),
            identifier: name,
        }),
        SymbolResolution::InvalidId(raw) => Err(RetrieveCoreError::InvalidTarget(format!(
            "Invalid symbol_id format: '{raw}'"
        ))),
        SymbolResolution::Conflict(detail) => Err(RetrieveCoreError::InvalidTarget(detail)),
        SymbolResolution::MissingParam => Err(RetrieveCoreError::InvalidTarget(
            crate::query::resolve::SymbolTarget::missing_message("retrieve"),
        )),
    }
}

/// Bounded call-graph neighbors preserving call-site metadata.
pub fn symbol_neighbors(
    indexer: &IndexFacade,
    symbol_id: crate::SymbolId,
    relation: crate::RelationKind,
    limit: usize,
) -> Result<SymbolNeighborPage, RetrieveCoreError> {
    let mut entries = match relation {
        crate::RelationKind::Calls => indexer.get_called_functions_with_metadata(symbol_id),
        crate::RelationKind::CalledBy => indexer.get_calling_functions_with_metadata(symbol_id),
        other => {
            return Err(RetrieveCoreError::InvalidTarget(format!(
                "unsupported neighbor relation {other:?}; use Calls or CalledBy"
            )));
        }
    };
    entries.sort_by(|a, b| {
        let (sa, sb) = (&a.0, &b.0);
        (sa.is_test == Some(true))
            .cmp(&(sb.is_test == Some(true)))
            .then_with(|| sa.file_path.cmp(&sb.file_path))
            .then_with(|| sa.range.start_line.cmp(&sb.range.start_line))
            .then_with(|| sa.id.value().cmp(&sb.id.value()))
    });
    let total = entries.len();
    let limit = limit.min(RETRIEVE_CORE_MAX_LIMIT);
    entries.truncate(limit);
    Ok(SymbolNeighborPage {
        relation,
        truncated: entries.len() < total,
        entries,
        total,
    })
}

/// Bounded implementations of one target symbol.
pub fn trait_implementations(
    indexer: &IndexFacade,
    symbol_id: crate::SymbolId,
    limit: usize,
) -> Result<TraitImplementationPage, RetrieveCoreError> {
    let target = indexer.get_symbol(symbol_id);
    let target_is_trait_like = target.as_ref().is_some_and(|symbol| {
        matches!(
            symbol.kind,
            crate::SymbolKind::Trait | crate::SymbolKind::Interface
        )
    });
    let mut implementors = indexer.get_implementations(symbol_id);
    sort_symbols_for_page(&mut implementors);
    let total = implementors.len();
    implementors.truncate(limit.min(RETRIEVE_CORE_MAX_LIMIT));
    Ok(TraitImplementationPage {
        truncated: implementors.len() < total,
        implementors,
        total,
        target,
        target_is_trait_like,
    })
}

/// Lexical symbol search; index faults propagate as `Search` errors.
pub fn lexical_symbol_search(
    indexer: &IndexFacade,
    request: &SymbolSearchRequest,
) -> Result<Vec<crate::storage::SearchResult>, RetrieveCoreError> {
    indexer
        .search(
            &request.query,
            request.limit.min(RETRIEVE_CORE_MAX_LIMIT),
            request.kind,
            request.module.as_deref(),
            request.language.as_deref(),
        )
        .map_err(|error| RetrieveCoreError::Search(error.to_string()))
}

/// Full symbol context for one already-resolved symbol.
#[must_use]
pub fn describe_symbol(indexer: &IndexFacade, symbol: &Symbol) -> SymbolContext {
    full_symbol_context(indexer, symbol)
}

/// Shared query execution context for retrieve commands.
///
/// Reduces code duplication by centralizing:
/// - Symbol resolution (name or symbol_id:XXX)
/// - Not-found / ambiguous handling
/// - Envelope construction for JSON output
/// - Text formatting for terminal output
pub struct QueryContext<'a> {
    indexer: &'a IndexFacade,
    format: OutputFormat,
    fields: Option<Vec<String>>,
    entity_type: EnvelopeEntityType,
    command_name: &'static str,
}

impl<'a> QueryContext<'a> {
    /// Create a new query context.
    pub fn new(
        indexer: &'a IndexFacade,
        format: OutputFormat,
        fields: Option<Vec<String>>,
        entity_type: EnvelopeEntityType,
        command_name: &'static str,
    ) -> Self {
        Self {
            indexer,
            format,
            fields,
            entity_type,
            command_name,
        }
    }

    /// Resolve a symbol through the shared resolution owner (name,
    /// bare numeric id, `symbol_id:<id>`, dotted and `::` forms).
    pub fn resolve_symbol(&self, query: &str, language: Option<&str>) -> ResolveResult {
        match lookup_symbols_core(self.indexer, &name_target(query), language) {
            Ok(set) => match set.status {
                SymbolLookupStatus::Resolved => {
                    ResolveResult::Found(set.symbols.into_iter().next().expect("resolved set"))
                }
                SymbolLookupStatus::Ambiguous => ResolveResult::Ambiguous(set.symbols),
                SymbolLookupStatus::NotFound => ResolveResult::NotFound,
            },
            Err(RetrieveCoreError::InvalidTarget(detail)) => ResolveResult::Conflict(detail),
            Err(RetrieveCoreError::Search(detail)) => ResolveResult::Conflict(detail),
        }
    }

    /// Handle resolution errors and return appropriate exit code.
    pub fn handle_resolve_error(&self, result: ResolveResult, query: &str) -> ExitCode {
        match result {
            ResolveResult::Found(_) => ExitCode::Success, // Should not happen
            ResolveResult::NotFound => self.output_not_found(query),
            ResolveResult::Ambiguous(symbols) => self.output_ambiguous(query, &symbols),
            ResolveResult::InvalidId(id) => self.output_invalid_id(&id),
            ResolveResult::Conflict(detail) => self.output_conflict(&detail),
        }
    }

    /// Output not-found result.
    pub fn output_not_found(&self, query: &str) -> ExitCode {
        if self.format == OutputFormat::Json {
            let envelope: Envelope<()> = Envelope::not_found(format!(
                "No symbol found for '{query}'"
            ))
            .with_entity_type(self.entity_type)
            .with_query(query)
            .with_hint(
                "Use codanna retrieve symbol <name> to search, or try semantic_search_with_context"
                    .to_string(),
            );

            println!("{}", envelope.to_json().expect("envelope serialization"));
            ExitCode::NotFound
        } else {
            eprintln!("Not found: '{query}'");
            ExitCode::NotFound
        }
    }

    /// Output ambiguous match result.
    pub fn output_ambiguous(&self, query: &str, symbols: &[Symbol]) -> ExitCode {
        if self.format == OutputFormat::Json {
            // In JSON mode, return an error with suggestions
            let suggestions: Vec<String> = symbols
                .iter()
                .take(10)
                .map(|s| format!("symbol_id:{}", s.id.value()))
                .collect();

            let envelope: Envelope<()> = Envelope::error(
                ResultCode::InvalidQuery,
                format!(
                    "Ambiguous: found {} symbol(s) named '{query}'",
                    symbols.len()
                ),
            )
            .with_entity_type(self.entity_type)
            .with_query(query)
            .with_hint(format!(
                "Use: codanna retrieve {} symbol_id:<id>",
                self.command_name
            ));

            // Add context with symbol details
            let context: Vec<serde_json::Value> = symbols
                .iter()
                .take(10)
                .map(|s| {
                    serde_json::json!({
                        "symbol_id": s.id.value(),
                        "kind": format!("{:?}", s.kind),
                        "file_path": s.file_path,
                        "line": s.range.start_line + 1
                    })
                })
                .collect();

            let envelope = envelope.with_error_details(crate::io::envelope::ErrorDetails {
                suggestions,
                context: Some(serde_json::json!(context)),
            });

            println!("{}", envelope.to_json().expect("envelope serialization"));
            ExitCode::GeneralError
        } else {
            // Text mode - print to stderr
            eprintln!(
                "Ambiguous: found {} symbol(s) named '{}':",
                symbols.len(),
                query
            );
            for (i, sym) in symbols.iter().take(10).enumerate() {
                eprintln!(
                    "  {}. symbol_id:{} - {:?} at {}:{}",
                    i + 1,
                    sym.id.value(),
                    sym.kind,
                    sym.file_path,
                    sym.range.start_line + 1
                );
            }
            if symbols.len() > 10 {
                eprintln!("  ... and {} more", symbols.len() - 10);
            }
            eprintln!(
                "\nUse: codanna retrieve {} symbol_id:<id>",
                self.command_name
            );
            ExitCode::GeneralError
        }
    }

    /// Output invalid symbol_id error.
    pub fn output_invalid_id(&self, id: &str) -> ExitCode {
        if self.format == OutputFormat::Json {
            let envelope: Envelope<()> = Envelope::error(
                ResultCode::InvalidQuery,
                format!("Invalid symbol_id format: '{id}'"),
            )
            .with_hint("symbol_id must be a positive integer");

            println!("{}", envelope.to_json().expect("envelope serialization"));
        } else {
            eprintln!("Invalid symbol_id format: {id}");
        }
        ExitCode::GeneralError
    }

    /// Output a conflicting/malformed target as an InvalidQuery envelope.
    pub fn output_conflict(&self, detail: &str) -> ExitCode {
        if self.format == OutputFormat::Json {
            let envelope: Envelope<()> =
                Envelope::error(ResultCode::InvalidQuery, detail.to_string());
            println!("{}", envelope.to_json().expect("envelope serialization"));
        } else {
            eprintln!("{detail}");
        }
        ExitCode::GeneralError
    }

    /// Output success with data items.
    pub fn output_success<T: Serialize + Display>(
        &self,
        data: Vec<T>,
        query: &str,
        hint: Option<&str>,
    ) -> ExitCode {
        let count = data.len();

        if self.format == OutputFormat::Json {
            let mut envelope = Envelope::success(data)
                .with_entity_type(self.entity_type)
                .with_count(count)
                .with_query(query)
                .with_message(format!("Found {count} result(s)"));

            if let Some(h) = hint {
                envelope = envelope.with_hint(h);
            }

            emit_envelope_json(&envelope, self.fields.as_ref())
        } else {
            // Text mode - use Display trait
            for item in &data {
                println!("{item}");
            }
            ExitCode::Success
        }
    }

    /// Output empty success (symbol found but no results).
    pub fn output_empty(&self, query: &str, message: &str) -> ExitCode {
        if self.format == OutputFormat::Json {
            let envelope: Envelope<Vec<()>> = Envelope::success(vec![])
                .with_entity_type(self.entity_type)
                .with_count(0)
                .with_query(query)
                .with_message(message);

            println!("{}", envelope.to_json().expect("envelope serialization"));
        } else {
            println!("{message}");
        }
        ExitCode::Success
    }
}

/// Execute retrieve symbol command
///
/// Unlike callers/calls, this returns ALL matching symbols (not ambiguous error).
/// Print an envelope as JSON, applying --fields projection when requested.
/// An unknown projection field emits an InvalidQuery error envelope and
/// exits 2, mirroring the unknown-argument rejection register.
fn emit_envelope_json<T: Serialize>(
    envelope: &Envelope<T>,
    fields: Option<&Vec<String>>,
) -> ExitCode {
    let Some(f) = fields else {
        println!("{}", envelope.to_json().expect("envelope serialization"));
        return ExitCode::Success;
    };
    match envelope.to_json_with_fields(f) {
        Ok(json) => {
            println!("{json}");
            ExitCode::Success
        }
        Err(FieldProjectionError::UnknownField { field, available }) => {
            let err: Envelope<()> = Envelope::error(
                ResultCode::InvalidQuery,
                format!("Unknown field '{field}' in --fields"),
            )
            .with_hint(format!(
                "Available top-level fields: {}",
                available.join(", ")
            ));
            println!("{}", err.to_json().expect("envelope serialization"));
            ExitCode::BlockingError
        }
        Err(FieldProjectionError::Serde(e)) => {
            panic!("envelope serialization: {e}")
        }
    }
}

pub fn retrieve_symbol(
    indexer: &IndexFacade,
    name: &str,
    language: Option<&str>,
    format: OutputFormat,
    fields: Option<Vec<String>>,
) -> ExitCode {
    use crate::symbol::context::ContextIncludes;

    // Shared resolution: name, bare numeric id, `symbol_id:<id>`,
    // dotted `Class.member`, and `module::member` forms all reconcile
    // through the one owner; every match is returned (never ambiguous-error).
    let symbols = match lookup_symbols_core(indexer, &name_target(name), language) {
        Ok(set) => set.symbols,
        Err(error @ RetrieveCoreError::InvalidTarget(_)) => {
            if format == OutputFormat::Json {
                let envelope: Envelope<()> =
                    Envelope::error(ResultCode::InvalidQuery, error.to_string())
                        .with_hint("symbol_id must be a positive integer");
                println!("{}", envelope.to_json().expect("envelope serialization"));
            } else {
                eprintln!("{error}");
            }
            return ExitCode::GeneralError;
        }
        Err(error) => {
            if format == OutputFormat::Json {
                let envelope: Envelope<()> =
                    Envelope::error(ResultCode::InvalidQuery, error.to_string());
                println!("{}", envelope.to_json().expect("envelope serialization"));
            } else {
                eprintln!("{error}");
            }
            return ExitCode::GeneralError;
        }
    };

    if symbols.is_empty() {
        // Not found
        if format == OutputFormat::Json {
            let envelope: Envelope<()> = Envelope::not_found(format!("No symbol found for '{name}'"))
                .with_entity_type(EnvelopeEntityType::Symbol)
                .with_query(name)
                .with_hint("Use codanna retrieve search <query> for fuzzy matching, or try semantic_search_with_context");
            println!("{}", envelope.to_json().expect("envelope serialization"));
        } else {
            eprintln!("Not found: '{name}'");
        }
        return ExitCode::NotFound;
    }

    // Transform symbols to SymbolContext with file paths and relationships
    let symbols_with_context: Vec<SymbolContext> = symbols
        .into_iter()
        .filter_map(|symbol| indexer.get_symbol_context(symbol.id, ContextIncludes::SYMBOL_CARD))
        .collect();

    let count = symbols_with_context.len();

    if format == OutputFormat::Json {
        let mut envelope = Envelope::success(symbols_with_context)
            .with_entity_type(EnvelopeEntityType::Symbol)
            .with_count(count)
            .with_query(name)
            .with_message(format!("Found {count} symbol(s)"))
            .with_hint("Use symbol_id for precise lookup in subsequent queries");

        // Include language filter in metadata if specified
        if let Some(lang) = language {
            envelope = envelope.with_lang(lang);
        }

        emit_envelope_json(&envelope, fields.as_ref())
    } else {
        // Text output
        for ctx in &symbols_with_context {
            println!("{ctx}");
        }
        ExitCode::Success
    }
}

/// Execute retrieve callers command
///
/// Uses QueryContext for symbol resolution with ambiguous handling.
pub fn retrieve_callers(
    indexer: &IndexFacade,
    function: &str,
    language: Option<&str>,
    format: OutputFormat,
    fields: Option<Vec<String>>,
) -> ExitCode {
    use crate::symbol::context::ContextIncludes;

    // Use QueryContext for symbol resolution
    let ctx = QueryContext::new(
        indexer,
        format,
        fields.clone(),
        EnvelopeEntityType::Callers,
        "callers",
    );

    // Resolve symbol (handles not-found, ambiguous, invalid id)
    let symbol = match ctx.resolve_symbol(function, language) {
        ResolveResult::Found(s) => s,
        other => return ctx.handle_resolve_error(other, function),
    };

    // Get callers for this specific symbol
    let callers = indexer.get_calling_functions_with_metadata(symbol.id);

    // Handle empty results: symbol exists but has no callers
    if callers.is_empty() {
        return ctx.output_empty(function, &format!("No functions call '{function}'"));
    }

    // Transform to SymbolContext with relationships
    let callers_with_context: Vec<SymbolContext> = callers
        .into_iter()
        .filter_map(|(caller, _metadata)| {
            indexer.get_symbol_context(
                caller.id,
                ContextIncludes::CALLS | ContextIncludes::DEFINITIONS,
            )
        })
        .collect();

    let count = callers_with_context.len();

    if format == OutputFormat::Json {
        let mut envelope = Envelope::success(callers_with_context)
            .with_entity_type(EnvelopeEntityType::Callers)
            .with_count(count)
            .with_query(function)
            .with_message(format!("Found {count} caller(s)"))
            .with_hint("Use symbol_id for precise lookup");

        if let Some(lang) = language {
            envelope = envelope.with_lang(lang);
        }

        emit_envelope_json(&envelope, fields.as_ref())
    } else {
        // Text output
        for ctx in &callers_with_context {
            println!("{ctx}");
        }
        ExitCode::Success
    }
}

/// Execute retrieve calls command
///
/// Uses QueryContext for symbol resolution with ambiguous handling.
pub fn retrieve_calls(
    indexer: &IndexFacade,
    function: &str,
    language: Option<&str>,
    format: OutputFormat,
    fields: Option<Vec<String>>,
) -> ExitCode {
    use crate::symbol::context::ContextIncludes;

    // Use QueryContext for symbol resolution
    let ctx = QueryContext::new(
        indexer,
        format,
        fields.clone(),
        EnvelopeEntityType::Calls,
        "calls",
    );

    // Resolve symbol (handles not-found, ambiguous, invalid id)
    let symbol = match ctx.resolve_symbol(function, language) {
        ResolveResult::Found(s) => s,
        other => return ctx.handle_resolve_error(other, function),
    };

    // Get calls for this specific symbol
    let calls = indexer.get_called_functions_with_metadata(symbol.id);

    // Handle empty results: symbol exists but makes no calls
    if calls.is_empty() {
        return ctx.output_empty(function, &format!("'{function}' makes no function calls"));
    }

    // Transform to SymbolContext with relationships
    let calls_with_context: Vec<SymbolContext> = calls
        .into_iter()
        .filter_map(|(called, _metadata)| {
            indexer.get_symbol_context(
                called.id,
                ContextIncludes::CALLERS | ContextIncludes::DEFINITIONS,
            )
        })
        .collect();

    let count = calls_with_context.len();

    if format == OutputFormat::Json {
        let mut envelope = Envelope::success(calls_with_context)
            .with_entity_type(EnvelopeEntityType::Calls)
            .with_count(count)
            .with_query(function)
            .with_message(format!("Found {count} call(s)"))
            .with_hint("Use symbol_id for precise lookup");

        if let Some(lang) = language {
            envelope = envelope.with_lang(lang);
        }

        emit_envelope_json(&envelope, fields.as_ref())
    } else {
        // Text output
        for ctx in &calls_with_context {
            println!("{ctx}");
        }
        ExitCode::Success
    }
}

/// Execute retrieve implementations command
///
/// Uses QueryContext for symbol resolution with ambiguous handling.
pub fn retrieve_implementations(
    indexer: &IndexFacade,
    trait_name: &str,
    language: Option<&str>,
    format: OutputFormat,
    fields: Option<Vec<String>>,
) -> ExitCode {
    use crate::symbol::context::ContextIncludes;

    // Use QueryContext for symbol resolution
    let ctx = QueryContext::new(
        indexer,
        format,
        fields.clone(),
        EnvelopeEntityType::Symbol, // Implementations are symbols
        "implementations",
    );

    // Resolve trait symbol (handles not-found, ambiguous, invalid id)
    let trait_symbol = match ctx.resolve_symbol(trait_name, language) {
        ResolveResult::Found(s) => s,
        other => return ctx.handle_resolve_error(other, trait_name),
    };

    // Get implementations for this trait
    let implementations = indexer.get_implementations(trait_symbol.id);

    // Handle empty results
    if implementations.is_empty() {
        return ctx.output_empty(
            trait_name,
            &format!("No implementations found for '{trait_name}'"),
        );
    }

    // Transform to SymbolContext with relationships
    let impls_with_context: Vec<SymbolContext> = implementations
        .into_iter()
        .filter_map(|symbol| {
            indexer.get_symbol_context(
                symbol.id,
                ContextIncludes::DEFINITIONS | ContextIncludes::CALLERS,
            )
        })
        .collect();

    let count = impls_with_context.len();

    if format == OutputFormat::Json {
        let mut envelope = Envelope::success(impls_with_context)
            .with_entity_type(EnvelopeEntityType::Symbol)
            .with_count(count)
            .with_query(trait_name)
            .with_message(format!("Found {count} implementation(s)"))
            .with_hint("Use symbol_id for precise lookup");

        if let Some(lang) = language {
            envelope = envelope.with_lang(lang);
        }

        emit_envelope_json(&envelope, fields.as_ref())
    } else {
        // Text output
        for ctx in &impls_with_context {
            println!("{ctx}");
        }
        ExitCode::Success
    }
}

/// Execute retrieve search command
///
/// Full-text search with optional filters. Uses Envelope for JSON output.
pub fn retrieve_search(
    indexer: &IndexFacade,
    query: &str,
    limit: usize,
    kind: Option<&str>,
    module: Option<&str>,
    language: Option<&str>,
    format: OutputFormat,
    fields: Option<Vec<String>>,
) -> ExitCode {
    use crate::symbol::context::ContextIncludes;

    // One kind vocabulary (SymbolKind::from_str) shared with the MCP and
    // CLI JSON surfaces; retrieve keeps its warn-and-ignore policy.
    let kind_filter = kind.and_then(|k| match k.parse::<crate::SymbolKind>() {
        Ok(parsed) => Some(parsed),
        Err(e) => {
            eprintln!("Warning: {e}, ignoring filter");
            None
        }
    });

    let search_results = match lexical_symbol_search(
        indexer,
        &SymbolSearchRequest {
            query: query.to_string(),
            limit,
            kind: kind_filter,
            module: module.map(str::to_string),
            language: language.map(str::to_string),
        },
    ) {
        Ok(results) => results,
        Err(error) => {
            // Index faults propagate as an error envelope, never fake empty.
            if format == OutputFormat::Json {
                let envelope: Envelope<()> =
                    Envelope::error(ResultCode::InvalidQuery, error.to_string());
                println!("{}", envelope.to_json().expect("envelope serialization"));
            } else {
                eprintln!("Error: {error}");
            }
            return ExitCode::GeneralError;
        }
    };

    // Transform search results to SymbolContext with relationships
    let results_with_context: Vec<SymbolContext> = search_results
        .into_iter()
        .filter_map(|result| {
            indexer.get_symbol_context(result.symbol_id, ContextIncludes::SYMBOL_CARD)
        })
        .collect();

    let count = results_with_context.len();

    if format == OutputFormat::Json {
        // Build envelope
        let envelope = if results_with_context.is_empty() {
            Envelope::not_found(format!("No results for '{query}'"))
                .with_entity_type(EnvelopeEntityType::SearchResult)
                .with_query(query)
                .with_hint("Try broader search terms or use semantic_search_with_context")
        } else {
            let mut env = Envelope::success(results_with_context)
                .with_entity_type(EnvelopeEntityType::SearchResult)
                .with_count(count)
                .with_query(query)
                .with_message(format!("Found {count} result(s)"))
                .with_hint("Use symbol_id for precise lookup");

            if let Some(lang) = language {
                env = env.with_lang(lang);
            }
            env
        };

        let emitted = emit_envelope_json(&envelope, fields.as_ref());
        if emitted != ExitCode::Success {
            emitted
        } else if count == 0 {
            ExitCode::NotFound
        } else {
            ExitCode::Success
        }
    } else {
        // Text output
        if results_with_context.is_empty() {
            eprintln!("No results for '{query}'");
            ExitCode::NotFound
        } else {
            for ctx in &results_with_context {
                println!("{ctx}");
            }
            ExitCode::Success
        }
    }
}

/// Build the full symbol/relationship context shared by `retrieve describe`
/// and single-symbol `explain` lookups.
pub fn full_symbol_context(indexer: &IndexFacade, symbol: &Symbol) -> SymbolContext {
    // Build rich context with all relationships
    let file_path = SymbolContext::symbol_location(symbol);

    let mut context = SymbolContext {
        symbol: symbol.clone(),
        file_path,
        relationships: Default::default(),
    };

    // Get calls for this specific symbol
    let calls = indexer.get_called_functions_with_metadata(symbol.id);
    if !calls.is_empty() {
        context.relationships.calls = Some(calls);
    }

    // Get callers for this specific symbol
    let callers = indexer.get_calling_functions_with_metadata(symbol.id);
    if !callers.is_empty() {
        context.relationships.called_by = Some(callers);
    }

    // Get defines for this specific symbol
    let deps = indexer.get_dependencies(symbol.id);
    if let Some(defines) = deps.get(&crate::RelationKind::Defines) {
        context.relationships.defines = Some(defines.clone());
    }

    // Load implementations (for traits/interfaces) and implements (for types)
    use crate::SymbolKind;
    match symbol.kind {
        SymbolKind::Trait | SymbolKind::Interface => {
            let implementations = indexer.get_implementations(symbol.id);
            if !implementations.is_empty() {
                context.relationships.implemented_by = Some(implementations);
            }
        }
        SymbolKind::Struct | SymbolKind::Enum | SymbolKind::Class => {
            // What traits does this type implement?
            let impls = indexer.get_implemented_traits(symbol.id);
            if !impls.is_empty() {
                context.relationships.implements = Some(impls);
            }
        }
        _ => {}
    }

    // Load extends relationships (for classes)
    match symbol.kind {
        SymbolKind::Class | SymbolKind::Struct => {
            // What does this class extend?
            let extends = indexer.get_extends(symbol.id);
            if !extends.is_empty() {
                context.relationships.extends = Some(extends);
            }

            // What classes extend this class?
            let extended_by = indexer.get_extended_by(symbol.id);
            if !extended_by.is_empty() {
                context.relationships.extended_by = Some(extended_by);
            }
        }
        _ => {}
    }

    // Load uses relationships (for all symbols)
    let uses = indexer.get_uses(symbol.id);
    if !uses.is_empty() {
        context.relationships.uses = Some(uses);
    }

    let used_by = indexer.get_used_by(symbol.id);
    if !used_by.is_empty() {
        context.relationships.used_by = Some(used_by);
    }

    context
}

/// Execute retrieve describe command
///
/// Uses QueryContext for symbol resolution with ambiguous handling.
/// Returns full symbol context with all relationships.
pub fn retrieve_describe(
    indexer: &IndexFacade,
    symbol_name: &str,
    language: Option<&str>,
    format: OutputFormat,
    fields: Option<Vec<String>>,
) -> ExitCode {
    // Use QueryContext for symbol resolution
    let ctx = QueryContext::new(
        indexer,
        format,
        fields.clone(),
        EnvelopeEntityType::Symbol,
        "describe",
    );

    // Resolve symbol (handles not-found, ambiguous, invalid id)
    let symbol = match ctx.resolve_symbol(symbol_name, language) {
        ResolveResult::Found(s) => s,
        other => return ctx.handle_resolve_error(other, symbol_name),
    };

    let context = full_symbol_context(indexer, &symbol);

    // Output
    if format == OutputFormat::Json {
        let mut envelope = Envelope::success(context)
            .with_entity_type(EnvelopeEntityType::Symbol)
            .with_count(1)
            .with_query(symbol_name)
            .with_message(format!("Symbol '{}' described", symbol.name))
            .with_hint("Use callers/calls commands to explore relationships further");

        if let Some(lang) = language {
            envelope = envelope.with_lang(lang);
        }

        emit_envelope_json(&envelope, fields.as_ref())
    } else {
        // Text output
        println!("{context}");
        ExitCode::Success
    }
}
