//! Shared query layer for MCP handlers and CLI JSON output.
//!
//! One resolution policy and one receiver-metadata codec, consumed by both
//! renderings (MCP text, CLI JSON envelopes) so the two cannot drift. The
//! ambiguity policy is refuse-and-list, never aggregate: relationships from
//! same-named but unrelated symbols must not merge into one result.

use crate::Symbol;
use crate::indexing::facade::IndexFacade;
use serde::Deserialize as _;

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
    /// Fail-closed like find_symbol's own InvalidId: the input names an
    /// id lookup it cannot complete.
    InvalidId(String),
    Ambiguous {
        name: String,
        candidates: Vec<Symbol>,
    },
    MissingParam,
}

/// Parse one symbol-id spelling: a bare number or the `symbol_id:` form
/// the ambiguity hints emit. Surrounding whitespace tolerated; anything
/// else is not an id. Shared by the request deserializer, the one-shot
/// coercion, and the reconcile rule below — one spelling table.
pub fn parse_symbol_id_text(raw: &str) -> Option<u32> {
    let trimmed = raw.trim();
    let digits = trimmed
        .strip_prefix("symbol_id:")
        .map(str::trim)
        .unwrap_or(trimmed);
    digits.parse::<u32>().ok()
}

/// Lenient `symbol_id` deserializer for every request struct: a JSON
/// number, a numeric string, or the `symbol_id:` form — all meaning the
/// same id. Anything else fails closed naming the expected forms.
/// Explicit `null` and absent keys both mean "no id".
pub fn deserialize_symbol_id<'de, D>(deserializer: D) -> Result<Option<u32>, D::Error>
where
    D: serde::Deserializer<'de>,
{
    use serde::de::Error as _;
    match serde_json::Value::deserialize(deserializer)? {
        serde_json::Value::Null => Ok(None),
        serde_json::Value::Number(n) => n
            .as_u64()
            .filter(|v| *v <= u32::MAX as u64)
            .map(|v| Some(v as u32))
            .ok_or_else(|| {
                D::Error::custom(format!(
                    "invalid symbol_id {n}: expected a non-negative integer fitting u32, a numeric string, or \"symbol_id:<id>\""
                ))
            }),
        serde_json::Value::String(s) => parse_symbol_id_text(&s).map(Some).ok_or_else(|| {
            D::Error::custom(format!(
                "invalid symbol_id {s:?}: expected a non-negative integer fitting u32, a numeric string, or \"symbol_id:<id>\""
            ))
        }),
        other => Err(D::Error::custom(format!(
            "invalid symbol_id {other}: expected a non-negative integer, a numeric string, or \"symbol_id:<id>\""
        ))),
    }
}

/// Reconcile find_symbol's two id spellings: the dedicated `symbol_id`
/// field and the `symbol_id:NNN` name form. An explicit id wins when the
/// name is empty or agrees; disagreement fails closed — a name and an id
/// that cannot both be right are contradictory input.
pub fn reconcile_find_symbol_id(name: &str, symbol_id: Option<u32>) -> Result<String, String> {
    let Some(id) = symbol_id else {
        return Ok(name.to_string());
    };
    if name.trim().is_empty() {
        return Ok(format!("symbol_id:{id}"));
    }
    match parse_symbol_id_text(name) {
        Some(embedded) if embedded == id => Ok(format!("symbol_id:{id}")),
        _ => Err(format!(
            "conflicting symbol lookup: name {name:?} disagrees with symbol_id:{id}; specify either a name or a symbol_id"
        )),
    }
}

/// Resolve a target symbol by `symbol_id` (unambiguous) or by name.
/// More than one name match is `Ambiguous` — callers present the candidate
/// list instead of picking or merging. The `symbol_id:` form the hints
/// emit resolves by id in every name slot, not just find_symbol's.
pub fn resolve_symbol_or_id(
    facade: &IndexFacade,
    symbol_id: Option<u32>,
    name: Option<String>,
) -> SymbolResolution {
    if let Some(id) = symbol_id {
        match facade.get_symbol(crate::SymbolId(id)) {
            Some(symbol) => SymbolResolution::Resolved {
                symbol,
                identifier: format!("symbol_id:{id}"),
            },
            None => SymbolResolution::NotFoundById(id),
        }
    } else if let Some(name) = name {
        if let Some(rest) = name.strip_prefix("symbol_id:") {
            return match rest.trim().parse::<u32>() {
                Ok(id) => match facade.get_symbol(crate::SymbolId(id)) {
                    Some(symbol) => SymbolResolution::Resolved {
                        symbol,
                        identifier: format!("symbol_id:{id}"),
                    },
                    None => SymbolResolution::NotFoundById(id),
                },
                Err(_) => SymbolResolution::InvalidId(rest.trim().to_string()),
            };
        }
        let mut symbols = facade.find_symbols_by_name(&name, None);
        if symbols.is_empty() {
            symbols = find_dotted_members(&name, |n| facade.find_symbols_by_name(n, None));
        }
        match symbols.len() {
            0 => SymbolResolution::NotFoundByName(name),
            1 => SymbolResolution::Resolved {
                symbol: symbols.pop().expect("len checked"),
                identifier: name,
            },
            _ => SymbolResolution::Ambiguous {
                name,
                candidates: symbols,
            },
        }
    } else {
        SymbolResolution::MissingParam
    }
}

/// Outcome of resolving a `find_symbol` query string: `symbol_id:<id>`
/// resolves by direct id lookup, anything else by name with the
/// dotted-member fallback.
pub enum FindSymbolTarget {
    /// Matches, possibly empty. `label` is the queried name, or the
    /// resolved symbol's own name for the `symbol_id:` form.
    Symbols { symbols: Vec<Symbol>, label: String },
    /// `symbol_id:` prefix with a non-numeric id.
    InvalidId(String),
}

/// Resolve a `find_symbol` target. One policy for the MCP handler, the
/// CLI JSON collection, and the CLI text-mode exit plan — the id-lookup
/// arm must not diverge between renderings.
pub fn resolve_find_symbol_target(
    facade: &IndexFacade,
    name: &str,
    lang: Option<&str>,
) -> FindSymbolTarget {
    if let Some(id_str) = name.strip_prefix("symbol_id:") {
        let Ok(id) = id_str.parse::<u32>() else {
            return FindSymbolTarget::InvalidId(id_str.to_string());
        };
        let symbols: Vec<Symbol> = facade.get_symbol(crate::SymbolId(id)).into_iter().collect();
        let label = symbols
            .first()
            .map(|s| s.name.to_string())
            .unwrap_or_else(|| name.to_string());
        FindSymbolTarget::Symbols { symbols, label }
    } else {
        let mut symbols = facade.find_symbols_by_name(name, lang);
        if symbols.is_empty() {
            symbols = find_dotted_members(name, |n| facade.find_symbols_by_name(n, lang));
        }
        FindSymbolTarget::Symbols {
            symbols,
            label: name.to_string(),
        }
    }
}

/// Per-tool argument vocabulary: accepted keys plus the required subset
/// (at least one must be present). One table for the CLI validation
/// surface and the serve-side handler arms. `find_symbol`'s `symbol_id`
/// and `analyze_impact`'s `depth` are CLI/alias sugar: the serve schema
/// carries them as the `name` string form and a serde alias respectively.
pub fn tool_param_spec(tool: &str) -> (&'static [&'static str], &'static [&'static str]) {
    match tool {
        "find_symbol" => (
            &[
                "name",
                "symbol_name",
                "function_name",
                "symbol_id",
                "lang",
            ],
            &["name", "symbol_name", "function_name", "symbol_id"],
        ),
        "get_calls" | "find_callers" => (
            &["function_name", "name", "symbol_name", "symbol_id"],
            &["function_name", "name", "symbol_name", "symbol_id"],
        ),
        "analyze_impact" => (
            &[
                "symbol_name",
                "name",
                "function_name",
                "symbol_id",
                "max_depth",
                "depth",
            ],
            &["symbol_name", "name", "function_name", "symbol_id"],
        ),
        "get_index_info" => (&[], &[]),
        "search_symbols" => (&["query", "limit", "kind", "module", "lang"], &["query"]),
        "semantic_search_docs" | "semantic_search_with_context" => {
            (&["query", "limit", "threshold", "lang"], &["query"])
        }
        "search_documents" => (&["query", "collection", "limit"], &["query"]),
        "explain" => (
            &[
                "question", "query", "limit", "plan", "no_chat", "trace", "format",
            ],
            &["question", "query"],
        ),
        _ => (&[], &[]),
    }
}

/// Alias spellings to their canonical key, per tool. The serve schema
/// documents the canonical key; aliases are leniency for humans and agents
/// typing a sibling tool's spelling. Mirrors the serde `alias` attributes
/// on the request structs — the two lists must agree.
pub fn param_aliases(tool: &str) -> &'static [(&'static str, &'static str)] {
    match tool {
        "find_symbol" => &[("symbol_name", "name"), ("function_name", "name")],
        "get_calls" | "find_callers" => &[("name", "function_name"), ("symbol_name", "function_name")],
        "analyze_impact" => &[("name", "symbol_name"), ("function_name", "symbol_name")],
        "explain" => &[("query", "question")],
        _ => &[],
    }
}

/// Rewrite alias spellings to their canonical key in-place, coerce
/// `symbol_id` strings to numbers, and fold find_symbol's explicit id into
/// the `symbol_id:NNN` name form the resolution policy already speaks.
/// Unknown keys are the caller's problem (validated upstream). A canonical
/// key plus its alias, an unparseable id, or a name disagreeing with an
/// explicit id all fail closed here — before any index read. `depth`
/// keeps its own block in the CLI flow, not this table.
pub fn normalize_tool_args(
    tool: &str,
    map: &mut serde_json::Map<String, serde_json::Value>,
) -> Result<(), String> {
    for (alias, canonical) in param_aliases(tool) {
        if map.contains_key(*alias) {
            if map.contains_key(*canonical) {
                return Err(format!(
                    "{tool} accepts either '{canonical}' or '{alias}', not both"
                ));
            }
            if let Some(value) = map.remove(*alias) {
                map.insert((*canonical).to_string(), value);
            }
        }
    }
    if let Some(value) = map.get("symbol_id").cloned() {
        if value.is_null() {
            // Explicit null is absent, matching the serde default.
            map.remove("symbol_id");
        } else {
            let id = match &value {
                serde_json::Value::Number(n) => n
                    .as_u64()
                    .filter(|v| *v <= u32::MAX as u64)
                    .map(|v| v as u32),
                serde_json::Value::String(s) => parse_symbol_id_text(s),
                _ => None,
            }
            .ok_or_else(|| {
                format!(
                    "invalid symbol_id {value}: expected a non-negative integer fitting u32, a numeric string, or \"symbol_id:<id>\""
                )
            })?;
            map.insert(
                "symbol_id".to_string(),
                serde_json::Value::Number(serde_json::Number::from(id)),
            );
        }
    }
    if tool == "find_symbol" && map.contains_key("symbol_id") {
        let id = map
            .get("symbol_id")
            .and_then(|v| v.as_u64())
            .expect("coerced above");
        let name = map
            .get("name")
            .and_then(|v| v.as_str())
            .unwrap_or_default();
        let effective = reconcile_find_symbol_id(name, Some(id as u32))?;
        map.remove("symbol_id");
        map.insert("name".to_string(), serde_json::Value::String(effective));
    }
    Ok(())
}

/// Message for a call missing its required parameter(s); one wording for
/// both transports.
pub fn missing_param_message(tool: &str) -> String {
    let (_, requires_one_of) = tool_param_spec(tool);
    if requires_one_of.len() == 1 {
        format!("{tool} requires '{}' parameter", requires_one_of[0])
    } else {
        format!(
            "{tool} requires either '{}' parameter",
            requires_one_of.join("' or '")
        )
    }
}

/// Trailing "Accepted parameters" line on argument errors, both renderings.
pub fn accepted_params_line(tool: &str) -> String {
    let (accepted, _) = tool_param_spec(tool);
    if accepted.is_empty() {
        format!("{tool} accepts no key:value parameters")
    } else {
        format!("Accepted parameters for {tool}: {}", accepted.join(", "))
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
    msg.push_str(&format!("\nUse: {tool} symbol_id:<id> for specific symbol"));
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
            Some(target) => match resolve_symbol_or_id(facade, None, Some(target.clone())) {
                SymbolResolution::Resolved { symbol, .. } => {
                    emit("decision", format!("steer single-symbol target={target}"));
                    SteerPlan::Single(symbol)
                }
                _ => {
                    emit("decision", "ladder (unresolved or ambiguous target)".to_string());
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
            missing_param_message("get_calls"),
            "get_calls requires either 'function_name' or 'name' or 'symbol_name' or 'symbol_id' parameter"
        );
        assert_eq!(
            missing_param_message("find_symbol"),
            "find_symbol requires either 'name' or 'symbol_name' or 'function_name' or 'symbol_id' parameter"
        );
        assert_eq!(
            missing_param_message("explain"),
            "explain requires either 'question' or 'query' parameter"
        );
        assert_eq!(
            accepted_params_line("get_calls"),
            "Accepted parameters for get_calls: function_name, name, symbol_name, symbol_id"
        );
        assert_eq!(
            accepted_params_line("explain"),
            "Accepted parameters for explain: question, query, limit, plan, no_chat, trace, format"
        );
        assert_eq!(
            accepted_params_line("get_index_info"),
            "get_index_info accepts no key:value parameters"
        );
    }

    #[test]
    fn normalize_tool_args_rewrites_aliases_to_canonical() {
        use serde_json::json;
        let mut map = json!({"symbol_name": "x", "lang": "rust"})
            .as_object()
            .unwrap()
            .clone();
        normalize_tool_args("find_symbol", &mut map).expect("alias rewrites");
        assert_eq!(map.get("name").and_then(|v| v.as_str()), Some("x"));
        assert!(!map.contains_key("symbol_name"));

        let mut map = json!({"name": "f"})
            .as_object()
            .unwrap()
            .clone();
        normalize_tool_args("get_calls", &mut map).expect("alias rewrites");
        assert_eq!(map.get("function_name").and_then(|v| v.as_str()), Some("f"));

        let mut map = json!({"query": "why slow"})
            .as_object()
            .unwrap()
            .clone();
        normalize_tool_args("explain", &mut map).expect("alias rewrites");
        assert_eq!(
            map.get("question").and_then(|v| v.as_str()),
            Some("why slow")
        );

        // Canonical keys pass through untouched.
        let mut map = json!({"function_name": "f", "symbol_id": 7})
            .as_object()
            .unwrap()
            .clone();
        normalize_tool_args("get_calls", &mut map).expect("canonical survives");
        assert_eq!(map.get("function_name").and_then(|v| v.as_str()), Some("f"));

        // Unknown tools: nothing to rewrite, never an error.
        let mut map = json!({"name": "x"}).as_object().unwrap().clone();
        normalize_tool_args("no_such_tool", &mut map).expect("unknown tool is a no-op");

        // Both spellings at once is contradictory input: fail closed.
        let mut map = json!({"name": "a", "symbol_name": "b"})
            .as_object()
            .unwrap()
            .clone();
        let err = normalize_tool_args("analyze_impact", &mut map).unwrap_err();
        assert!(
            err.contains("either 'symbol_name' or 'name'"),
            "conflict names both spellings: {err}"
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
    fn reconcile_find_symbol_id_prefers_agreement_fails_disagreement() {
        // No explicit id: the name passes through untouched.
        assert_eq!(
            reconcile_find_symbol_id("foo", None).as_deref(),
            Ok("foo")
        );
        // Empty name: the explicit id carries the lookup.
        assert_eq!(
            reconcile_find_symbol_id("", Some(5)).as_deref(),
            Ok("symbol_id:5")
        );
        assert_eq!(
            reconcile_find_symbol_id("   ", Some(5)).as_deref(),
            Ok("symbol_id:5")
        );
        // Agreeing embedded form: canonicalized to the same lookup.
        assert_eq!(
            reconcile_find_symbol_id("symbol_id:5", Some(5)).as_deref(),
            Ok("symbol_id:5")
        );
        // Disagreement fails closed, naming both sides.
        for name in ["foo", "symbol_id:6", "6"] {
            let err = reconcile_find_symbol_id(name, Some(5)).unwrap_err();
            assert!(
                err.contains("symbol_id:5") && err.contains(name.trim()),
                "conflict names both sides for {name:?}: {err}"
            );
        }
    }

    #[test]
    fn normalize_tool_args_coerces_and_folds_symbol_ids() {
        use serde_json::json;
        // Numeric strings and the hint form become numbers.
        for value in [json!("7"), json!("symbol_id:7")] {
            let mut map = json!({"function_name": "f", "symbol_id": value})
                .as_object()
                .unwrap()
                .clone();
            normalize_tool_args("get_calls", &mut map).expect("id coerces");
            assert_eq!(
                map.get("symbol_id"),
                Some(&json!(7)),
                "spelling {value} coerces"
            );
        }
        // Null stays absent.
        let mut map = json!({"function_name": "f", "symbol_id": serde_json::Value::Null})
            .as_object()
            .unwrap()
            .clone();
        normalize_tool_args("get_calls", &mut map).expect("null drops");
        assert!(!map.contains_key("symbol_id"));
        // Garbage fails closed before any index read.
        let mut map = json!({"function_name": "f", "symbol_id": "abc"})
            .as_object()
            .unwrap()
            .clone();
        let err = normalize_tool_args("get_calls", &mut map).unwrap_err();
        assert!(err.contains("invalid symbol_id"), "{err}");
        let mut map = json!({"function_name": "f", "symbol_id": -1})
            .as_object()
            .unwrap()
            .clone();
        assert!(normalize_tool_args("get_calls", &mut map).is_err());
        // find_symbol folds the explicit id into the name form.
        let mut map = json!({"symbol_id": 7}).as_object().unwrap().clone();
        normalize_tool_args("find_symbol", &mut map).expect("fold applies");
        assert_eq!(
            map.get("name").and_then(|v| v.as_str()),
            Some("symbol_id:7")
        );
        assert!(!map.contains_key("symbol_id"));
        // Disagreement fails closed.
        let mut map = json!({"name": "foo", "symbol_id": 7})
            .as_object()
            .unwrap()
            .clone();
        let err = normalize_tool_args("find_symbol", &mut map).unwrap_err();
        assert!(err.contains("disagrees"), "{err}");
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
