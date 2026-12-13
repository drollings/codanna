//! Shared query layer for MCP handlers and CLI JSON output.
//!
//! One resolution policy and one receiver-metadata codec, consumed by both
//! renderings (MCP text, CLI JSON envelopes) so the two cannot drift. The
//! ambiguity policy is refuse-and-list, never aggregate: relationships from
//! same-named but unrelated symbols must not merge into one result.

use crate::Symbol;
use crate::indexing::facade::IndexFacade;
use rmcp::schemars;

/// Outcome of resolving a tool's target symbol from `symbol_id` or name.
pub enum SymbolResolution {
    Resolved {
        symbol: Symbol,
        /// Display identifier: the queried name, or `symbol_id:<id>`.
        identifier: String,
    },
    NotFoundById(u32),
    NotFoundByName(String),
    /// A `symbol_id:`-prefixed name whose remainder is not numeric.
    /// Fail-closed: the input names an id lookup it cannot complete.
    InvalidId(String),
    Ambiguous {
        name: String,
        candidates: Vec<Symbol>,
    },
    MissingParam,
    /// A name and an explicit id that cannot both be right.
    Conflict(String),
}

/// One symbol-target vocabulary for every symbol-targeting tool: an
/// optional name plus an optional id, with one reconcile rule. Embedded
/// (flattened) into each request struct so the wire shape stays flat.
#[derive(Debug, Clone, Default, serde::Deserialize, serde::Serialize, schemars::JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct SymbolTarget {
    /// Symbol name: a bare name, a bare numeric id, or the
    /// `symbol_id:<id>` form. Optional when `symbol_id` carries the lookup.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
    /// Direct id lookup: a number, a numeric string, or the
    /// `symbol_id:<id>` form. Wins over an empty or agreeing name;
    /// a disagreeing name fails closed.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub symbol_id: Option<LenientId>,
}

/// A `symbol_id` argument spelling: a JSON number, a numeric string, or
/// the `symbol_id:<id>` form — all meaning the same id. One lenient value
/// type so the emitted schema can promise exactly what the deserializer
/// accepts. Explicit `null` and absent keys both mean "no id" via the
/// surrounding `Option`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize)]
pub struct LenientId(pub u32);

impl<'de> serde::Deserialize<'de> for LenientId {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        use serde::de::Error as _;
        match serde_json::Value::deserialize(deserializer)? {
            serde_json::Value::Number(n) => n
                .as_u64()
                .filter(|v| *v <= u32::MAX as u64)
                .map(|v| LenientId(v as u32))
                .ok_or_else(|| {
                    D::Error::custom(format!(
                        "invalid symbol_id {n}: expected a non-negative integer fitting u32, a numeric string, or \"symbol_id:<id>\""
                    ))
                }),
            serde_json::Value::String(s) => parse_symbol_id_text(&s).map(LenientId).ok_or_else(|| {
                D::Error::custom(format!(
                    "invalid symbol_id {s:?}: expected a non-negative integer fitting u32, a numeric string, or \"symbol_id:<id>\""
                ))
            }),
            other => Err(D::Error::custom(format!(
                "invalid symbol_id {other}: expected a non-negative integer, a numeric string, or \"symbol_id:<id>\""
            ))),
        }
    }
}

impl schemars::JsonSchema for LenientId {
    fn schema_name() -> std::borrow::Cow<'static, str> {
        std::borrow::Cow::Borrowed("SymbolId")
    }

    fn json_schema(_generator: &mut schemars::SchemaGenerator) -> schemars::Schema {
        schemars::Schema::from(
            serde_json::json!({
                "anyOf": [{"type": "integer"}, {"type": "string"}],
                "description": "Symbol id: a number, a numeric string, or the \"symbol_id:<id>\" form",
            })
            .as_object()
            .expect("schema literal is an object")
            .clone(),
        )
    }
}

/// A reconciled target: either a direct id lookup or a name lookup.
#[derive(Debug, PartialEq, Eq)]
pub enum TargetRef<'a> {
    Id(u32),
    Name(&'a str),
}

impl SymbolTarget {
    /// Whether the target names nothing at all: no id and a blank or
    /// absent name. The caller reports the missing-param message.
    pub fn is_empty(&self) -> bool {
        self.symbol_id.is_none() && self.name.as_deref().is_none_or(|n| n.trim().is_empty())
    }

    /// The one hand-written cross-field message: serde cannot express
    /// "at least one of `name` / `symbol_id`", so this method — not a
    /// table — owns the wording on every surface.
    pub fn missing_message(tool: &str) -> String {
        format!("{tool} requires either 'name' or 'symbol_id' parameter")
    }

    /// Split the target into an id lookup or a name lookup. `None` means
    /// the target is empty; `Err` is a name/id disagreement naming both
    /// sides. The `symbol_id:`-prefixed and bare-numeric name forms both
    /// resolve by id here, on every tool.
    pub fn reconcile(&self) -> Option<Result<TargetRef<'_>, String>> {
        let id = self.symbol_id.map(|id| id.0);
        match (self.name.as_deref(), id) {
            (None, None) => None,
            (None, Some(id)) => Some(Ok(TargetRef::Id(id))),
            (Some(name), None) => {
                if name.trim().is_empty() {
                    None
                } else {
                    Some(parse_name(name))
                }
            }
            (Some(name), Some(id)) => {
                if name.trim().is_empty() {
                    Some(Ok(TargetRef::Id(id)))
                } else {
                    match parse_symbol_id_text(name) {
                        Some(embedded) if embedded == id => Some(Ok(TargetRef::Id(id))),
                        _ => Some(Err(format!(
                            "conflicting symbol lookup: name {name:?} disagrees with symbol_id:{id}; specify either a name or a symbol_id"
                        ))),
                    }
                }
            }
        }
    }
}

/// Parse one name slot: the `symbol_id:` form resolves by id (or fails
/// closed when the remainder is not numeric), a bare numeric string is an
/// id too, and anything else is a literal name.
fn parse_name(name: &str) -> Result<TargetRef<'_>, String> {
    let trimmed = name.trim();
    if let Some(rest) = trimmed.strip_prefix("symbol_id:") {
        return match rest.trim().parse::<u32>() {
            Ok(id) => Ok(TargetRef::Id(id)),
            Err(_) => Err(format!("Invalid symbol_id format: {}", rest.trim())),
        };
    }
    if let Some(id) = parse_symbol_id_text(trimmed) {
        return Ok(TargetRef::Id(id));
    }
    Ok(TargetRef::Name(name))
}

/// Parse one symbol-id spelling: a bare number or the `symbol_id:` form
/// the ambiguity hints emit. Surrounding whitespace tolerated; anything
/// else is not an id. Shared by the name-slot parser and the lenient
/// value deserializer above — one spelling table.
pub fn parse_symbol_id_text(raw: &str) -> Option<u32> {
    let trimmed = raw.trim();
    let digits = trimmed
        .strip_prefix("symbol_id:")
        .map(str::trim)
        .unwrap_or(trimmed);
    digits.parse::<u32>().ok()
}

/// Resolve a target symbol by `symbol_id` (unambiguous) or by name.
/// More than one name match is `Ambiguous` — callers present the candidate
/// list instead of picking or merging. `find_symbol` shares this exact
/// resolution and differs only in rendering multiple matches.
pub fn resolve_symbol_or_id(
    facade: &IndexFacade,
    target: &SymbolTarget,
    lang: Option<&str>,
) -> SymbolResolution {
    let Some(reconciled) = target.reconcile() else {
        return SymbolResolution::MissingParam;
    };
    match reconciled {
        Err(detail) => SymbolResolution::Conflict(detail),
        Ok(TargetRef::Id(id)) => match facade.get_symbol(crate::SymbolId(id)) {
            Some(symbol) => SymbolResolution::Resolved {
                symbol,
                identifier: format!("symbol_id:{id}"),
            },
            None => SymbolResolution::NotFoundById(id),
        },
        Ok(TargetRef::Name(name)) => {
            let mut symbols = facade.find_symbols_by_name(name, lang);
            if symbols.is_empty() {
                symbols = find_dotted_members(name, |n| facade.find_symbols_by_name(n, lang));
            }
            match symbols.len() {
                0 => SymbolResolution::NotFoundByName(name.to_string()),
                1 => SymbolResolution::Resolved {
                    symbol: symbols.pop().expect("len checked"),
                    identifier: name.to_string(),
                },
                _ => SymbolResolution::Ambiguous {
                    name: name.to_string(),
                    candidates: symbols,
                },
            }
        }
    }
}

/// Per-tool argument vocabulary, derived — never hand-mirrored: the
/// accepted-keys hint names exactly the schemars top-level properties of
/// each tool's request type (flattened `SymbolTarget` included), so the hint
/// cannot go stale when a field is added. Serde owns validation — the
/// unknown-key and required-parameter checks live in the request structs
/// and the shared target method, not here.
pub fn tool_param_keys(tool: &str) -> Vec<String> {
    fn props<T: schemars::JsonSchema>() -> Vec<String> {
        let schema = schemars::schema_for!(T);
        let value = serde_json::to_value(&schema).unwrap_or_default();
        value
            .get("properties")
            .and_then(|p| p.as_object())
            .map(|m| m.keys().cloned().collect())
            .unwrap_or_default()
    }
    use crate::mcp::requests::*;
    match tool {
        "find_symbol" => props::<FindSymbolRequest>(),
        "get_calls" => props::<GetCallsRequest>(),
        "find_callers" => props::<FindCallersRequest>(),
        "analyze_impact" => props::<AnalyzeImpactRequest>(),
        "get_index_info" => props::<GetIndexInfoRequest>(),
        "search_symbols" => props::<SearchSymbolsRequest>(),
        "semantic_search_docs" => props::<SemanticSearchRequest>(),
        "semantic_search_with_context" => props::<SemanticSearchWithContextRequest>(),
        "search_documents" => props::<SearchDocumentsRequest>(),
        "explain" => props::<ExplainRequest>(),
        _ => Vec::new(),
    }
}

/// Message for a call missing its target: one wording for both transports,
/// owned by the shared target type rather than a table.
pub fn missing_param_message(tool: &str) -> String {
    SymbolTarget::missing_message(tool)
}

/// Trailing "Accepted parameters" line on argument errors, both renderings.
pub fn accepted_params_line(tool: &str) -> String {
    let accepted = tool_param_keys(tool);
    if accepted.is_empty() {
        format!("{tool} accepts no key:value parameters")
    } else {
        format!("Accepted parameters for {tool}: {}", accepted.join(", "))
    }
}

/// Strip serde's `, expected ...` detail from a tool-parameter error.
///
/// A bad argument must name the offending field so the caller can
/// self-correct, but it must not leak the tool's full internal schema
/// (the accepted-key list lives in the hint line the handlers append, not
/// in the serde detail). `unknown field `bogus`, expected one of ...`
/// becomes `unknown field `bogus``; `unknown variant `yaml`, expected ...`
/// becomes `unknown variant `yaml``. Messages without that suffix pass
/// through untouched. One implementation for every transport: the MCP
/// `call_tool` choke point and the one-shot CLI both use this.
pub fn sanitize_tool_param_error(message: &str) -> String {
    // Both serde shapes join the detail with `, expected`.
    if let Some((head, _)) = message.split_once(", expected") {
        head.to_string()
    } else {
        message.to_string()
    }
}

/// Class-scoped fallback for dotted queries: "Class.method" resolves the
/// method within the named type when no symbol matches the literal name.
/// Uniform across languages; `find` supplies name candidates (typically a
/// `find_symbols_by_name` closure so language filters carry through).
pub fn find_dotted_members(name: &str, find: impl Fn(&str) -> Vec<Symbol>) -> Vec<Symbol> {
    let Some((class, member)) = name.rsplit_once('.') else {
        return Vec::new();
    };
    if class.is_empty() || member.is_empty() {
        return Vec::new();
    }
    find(member)
        .into_iter()
        .filter(|sym| is_member_of(sym, class))
        .collect()
}

/// Whether `sym` is a member of type `class`: ClassMember scope with a
/// matching class name (rightmost segment matches for nested classes), or
/// a member-kind symbol whose module_path ends in the type for languages
/// that record the containing type there (mirrors the
/// `is_receiver_compatible` default). The kind bound keeps the vocabulary
/// at Type.member: without it, module-scoped queries like
/// "components.Button" resolve by accident of the suffix predicate.
fn is_member_of(sym: &Symbol, class: &str) -> bool {
    if let Some(crate::symbol::ScopeContext::ClassMember {
        class_name: Some(c),
    }) = &sym.scope_context
    {
        if c.as_ref() == class || c.rsplit('.').next() == Some(class) {
            return true;
        }
    }
    matches!(
        sym.kind,
        crate::SymbolKind::Method | crate::SymbolKind::Field | crate::SymbolKind::Constant
    ) && sym.module_path.as_deref().is_some_and(|mp| {
        mp.strip_suffix(class)
            .is_some_and(|rest| rest.ends_with("::") || rest.ends_with('.'))
    })
}

/// Text rendering of the ambiguity listing. `tool` appears in the trailing
/// usage hint; output must stay byte-identical across the three handlers.
pub fn render_ambiguity(tool: &str, name: &str, candidates: &[Symbol]) -> String {
    let mut msg = format!(
        "Ambiguous: found {} symbol(s) named '{}':\n",
        candidates.len(),
        name
    );
    for (i, sym) in candidates.iter().take(10).enumerate() {
        msg.push_str(&format!(
            "  {}. symbol_id:{} - {:?} at {}:{}\n",
            i + 1,
            sym.id.value(),
            sym.kind,
            sym.file_path,
            sym.range.start_line + 1
        ));
    }
    if candidates.len() > 10 {
        msg.push_str(&format!("  ... and {} more\n", candidates.len() - 10));
    }
    msg.push_str(&format!(
        "\nNarrow it down: pass the candidate id as symbol_id, e.g. {tool} symbol_id: 3"
    ));
    msg
}

/// Parse the `receiver:{r},static:{s}` relationship context written by the
/// parsers. Returns `None` when the context lacks the pattern or the
/// receiver is empty.
pub fn parse_receiver_context(context: &str) -> Option<(&str, bool)> {
    if !(context.contains("receiver:") && context.contains("static:")) {
        return None;
    }
    let mut receiver = "";
    let mut is_static = false;
    for part in context.split(',') {
        if let Some(r) = part.strip_prefix("receiver:") {
            receiver = r;
        } else if let Some(s) = part.strip_prefix("static:") {
            is_static = s == "true";
        }
    }
    if receiver.is_empty() {
        None
    } else {
        Some((receiver, is_static))
    }
}

/// `Receiver::method` for static calls, `receiver.method` for instance calls.
pub fn qualified_call(receiver: &str, is_static: bool, name: &str) -> String {
    if is_static {
        format!("{receiver}::{name}")
    } else {
        format!("{receiver}.{name}")
    }
}

/// Fused-query routing plan: exact steering or the gated ladder.
pub enum SteerPlan {
    /// One resolved symbol; render the fused card for it directly.
    Single(Symbol),
    /// Run the gated ladder as usual; steering found nothing to aim at.
    Ladder,
}

/// Route a fused NL query: caller/definition intents with a resolvable
/// target steer to that symbol; everything else runs the gated ladder.
/// Gated fallback replays the ladder so steering never starves.
pub fn steer_fused_search(facade: &IndexFacade, query: &str) -> SteerPlan {
    use crate::query::{Intent, classify, steering_target};
    let cfg = &facade.settings().recall;
    let debug = cfg.debug_flow;
    let emit = |key: &str, value: String| {
        crate::query::debug_emit(debug, "intent.route", query, &[(key, value)]);
    };
    if !cfg.is_enforce() || !cfg.intent {
        emit("decision", "ladder (shadow or intent off)".to_string());
        return SteerPlan::Ladder;
    }
    if crate::query::is_exact_id_query(query) {
        emit("decision", "bypass-exact".to_string());
        return SteerPlan::Ladder;
    }
    let verdict = classify(query);
    emit(
        "verdict",
        format!("{:?}@{:.2}", verdict.intent, verdict.confidence),
    );
    if verdict.confidence < cfg.steer_threshold {
        emit("decision", "ladder (below steering bar)".to_string());
        return SteerPlan::Ladder;
    }
    match verdict.intent {
        Intent::CallerSeeking | Intent::Definition => match steering_target(query) {
            Some(target) => match resolve_symbol_or_id(
                facade,
                &SymbolTarget {
                    name: Some(target.clone()),
                    symbol_id: None,
                },
                None,
            ) {
                SymbolResolution::Resolved { symbol, .. } => {
                    emit("decision", format!("steer single-symbol target={target}"));
                    SteerPlan::Single(symbol)
                }
                _ => {
                    emit(
                        "decision",
                        "ladder (unresolved or ambiguous target)".to_string(),
                    );
                    SteerPlan::Ladder
                }
            },
            None => SteerPlan::Ladder,
        },
        _ => SteerPlan::Ladder,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn receiver_context_parses_both_forms() {
        assert_eq!(
            parse_receiver_context("receiver:Foo,static:true"),
            Some(("Foo", true))
        );
        assert_eq!(
            parse_receiver_context("receiver:bar,static:false"),
            Some(("bar", false))
        );
        assert_eq!(parse_receiver_context("receiver:,static:true"), None);
        assert_eq!(parse_receiver_context("unrelated context"), None);
    }

    #[test]
    fn qualified_call_separator_follows_static_flag() {
        assert_eq!(qualified_call("Foo", true, "new"), "Foo::new");
        assert_eq!(qualified_call("foo", false, "run"), "foo.run");
    }

    fn method_symbol(id: u32, name: &str, class: Option<&str>, module_path: &str) -> Symbol {
        let mut sym = Symbol::new(
            crate::SymbolId::new(id).unwrap(),
            name,
            crate::SymbolKind::Method,
            crate::FileId::new(1).unwrap(),
            crate::Range::new(1, 0, 1, 10),
        );
        sym.scope_context = Some(crate::symbol::ScopeContext::ClassMember {
            class_name: class.map(Into::into),
        });
        sym.module_path = Some(module_path.into());
        sym
    }

    #[test]
    fn dotted_lookup_filters_by_class_member() {
        let a = method_symbol(1, "model_dump", Some("BaseModel"), "pydantic.main");
        let b = method_symbol(2, "model_dump", Some("RootModel"), "pydantic.root_model");
        let found = find_dotted_members("BaseModel.model_dump", |n| {
            if n == "model_dump" {
                vec![a.clone(), b.clone()]
            } else {
                vec![]
            }
        });
        assert_eq!(found.len(), 1);
        assert_eq!(found[0].id, a.id);
    }

    #[test]
    fn dotted_lookup_matches_module_path_suffix() {
        // Languages recording the containing type via module_path
        let mut sym = method_symbol(1, "new", None, "crate::types::RawSymbol");
        sym.scope_context = None;
        let found = find_dotted_members("RawSymbol.new", |n| {
            if n == "new" {
                vec![sym.clone()]
            } else {
                vec![]
            }
        });
        assert_eq!(found.len(), 1);
    }

    #[test]
    fn dotted_lookup_rejects_module_scoped_symbols() {
        // "components.Button" where Button is a class in module
        // src.components: module-scoped queries are not Type.member
        // vocabulary and stay NOT_FOUND.
        let mut sym = method_symbol(1, "Button", None, "src.components");
        sym.scope_context = None;
        sym.kind = crate::SymbolKind::Class;
        let found = find_dotted_members("components.Button", |n| {
            if n == "Button" {
                vec![sym.clone()]
            } else {
                vec![]
            }
        });
        assert!(found.is_empty());
    }

    #[test]
    fn dotted_lookup_ignores_undotted_and_empty_segments() {
        assert!(find_dotted_members("plain", |_| unreachable!("no dot, no lookup")).is_empty());
        assert!(find_dotted_members(".x", |_| Vec::new()).is_empty());
        assert!(find_dotted_members("x.", |_| Vec::new()).is_empty());
    }

    #[test]
    fn param_vocabulary_messages_are_stable() {
        assert_eq!(
            SymbolTarget::missing_message("get_calls"),
            "get_calls requires either 'name' or 'symbol_id' parameter"
        );
        assert_eq!(
            SymbolTarget::missing_message("find_symbol"),
            "find_symbol requires either 'name' or 'symbol_id' parameter"
        );
        assert_eq!(
            missing_param_message("get_calls"),
            "get_calls requires either 'name' or 'symbol_id' parameter"
        );
        assert_eq!(
            missing_param_message("analyze_impact"),
            "analyze_impact requires either 'name' or 'symbol_id' parameter"
        );
        // Hints derive from the request schemas, so they name exactly the
        // top-level properties (flattened targets included, aliases excluded).
        assert_eq!(
            accepted_params_line("get_calls"),
            "Accepted parameters for get_calls: name, symbol_id"
        );
        assert_eq!(
            accepted_params_line("analyze_impact"),
            "Accepted parameters for analyze_impact: max_depth, name, symbol_id"
        );
        assert_eq!(
            accepted_params_line("explain"),
            "Accepted parameters for explain: format, limit, no_chat, plan, question, trace"
        );
        assert_eq!(
            accepted_params_line("get_index_info"),
            "get_index_info accepts no key:value parameters"
        );
    }

    #[test]
    fn parse_symbol_id_text_accepts_every_spelling() {
        assert_eq!(parse_symbol_id_text("7"), Some(7));
        assert_eq!(parse_symbol_id_text("  42 "), Some(42));
        assert_eq!(parse_symbol_id_text("symbol_id:7"), Some(7));
        assert_eq!(parse_symbol_id_text("symbol_id: 7"), Some(7));
        assert_eq!(parse_symbol_id_text("0"), Some(0));
        assert_eq!(parse_symbol_id_text("4294967295"), Some(u32::MAX));
        assert_eq!(parse_symbol_id_text("abc"), None);
        assert_eq!(parse_symbol_id_text("symbol_id:abc"), None);
        assert_eq!(parse_symbol_id_text(""), None);
        assert_eq!(parse_symbol_id_text("symbol_id:"), None);
        assert_eq!(parse_symbol_id_text("-1"), None);
        assert_eq!(parse_symbol_id_text("4294967296"), None);
    }

    #[test]
    fn target_reconcile_prefers_agreement_fails_disagreement() {
        fn target(name: Option<&str>, id: Option<u32>) -> SymbolTarget {
            SymbolTarget {
                name: name.map(str::to_string),
                symbol_id: id.map(LenientId),
            }
        }
        fn resolved(target: &SymbolTarget) -> Option<TargetRef<'_>> {
            target
                .reconcile()
                .expect("non-empty target reconciles")
                .ok()
        }
        // Empty target: nothing to reconcile.
        assert!(target(None, None).reconcile().is_none());
        assert!(target(Some("   "), None).reconcile().is_none());
        // No explicit id: the name decides — id spellings become ids.
        assert!(matches!(
            resolved(&target(Some("foo"), None)),
            Some(TargetRef::Name("foo"))
        ));
        assert!(matches!(
            resolved(&target(Some("symbol_id:7"), None)),
            Some(TargetRef::Id(7))
        ));
        assert!(matches!(
            resolved(&target(Some(" 7 "), None)),
            Some(TargetRef::Id(7))
        ));
        // Empty name: the explicit id carries the lookup.
        assert!(matches!(
            resolved(&target(Some("   "), Some(5))),
            Some(TargetRef::Id(5))
        ));
        // Agreeing embedded form resolves by id.
        assert!(matches!(
            resolved(&target(Some("symbol_id:5"), Some(5))),
            Some(TargetRef::Id(5))
        ));
        assert!(matches!(
            resolved(&target(Some("6"), Some(6))),
            Some(TargetRef::Id(6))
        ));
        // A prefixed id with a non-numeric remainder fails closed.
        assert!(
            target(Some("symbol_id:abc"), None)
                .reconcile()
                .expect("non-empty target reconciles")
                .is_err()
        );
        // Disagreement fails closed, naming both sides.
        for name in ["foo", "symbol_id:6", "6"] {
            let err = target(Some(name), Some(5))
                .reconcile()
                .expect("non-empty target reconciles")
                .unwrap_err();
            assert!(
                err.contains("symbol_id:5") && err.contains(name.trim()),
                "conflict names both sides for {name:?}: {err}"
            );
        }
    }

    #[test]
    fn symbol_kind_vocabulary_is_complete() {
        use crate::types::SymbolKind;
        for (input, expected) in [
            ("class", SymbolKind::Class),
            ("enum", SymbolKind::Enum),
            ("interface", SymbolKind::Interface),
            ("variable", SymbolKind::Variable),
            ("typealias", SymbolKind::TypeAlias),
            ("Function", SymbolKind::Function),
        ] {
            assert_eq!(input.parse::<SymbolKind>().unwrap(), expected);
        }
        assert!("widget".parse::<SymbolKind>().is_err());
    }
}
