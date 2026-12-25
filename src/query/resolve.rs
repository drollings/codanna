//! Shared symbol-target resolution, transport-neutral.
//!
//! One resolution owner for CLI, MCP, retrieve, and explain: an optional
//! name plus an optional id with one reconcile rule. Ambiguity is
//! refuse-and-list, never aggregate.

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
            serde_json::Value::Number(n) => fluent_mcp::tool::parse_symbol_id_number(&n)
                .map(LenientId)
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
    /// resolve by id here, on every tool. Branching lives in the shared
    /// `fluent_mcp::tool` home; this maps its outcome onto the local
    /// vocabulary.
    pub fn reconcile(&self) -> Option<Result<TargetRef<'_>, String>> {
        match fluent_mcp::tool::reconcile_borrowed(
            self.name.as_deref(),
            self.symbol_id.map(|id| id.0),
        ) {
            None => None,
            Some(Ok(fluent_mcp::tool::TargetRef::Id(id))) => Some(Ok(TargetRef::Id(id))),
            Some(Ok(fluent_mcp::tool::TargetRef::Name(name))) => Some(Ok(TargetRef::Name(name))),
            Some(Err(detail)) => Some(Err(detail)),
        }
    }
}

/// Parse one symbol-id spelling: a bare number or the `symbol_id:` form
/// the ambiguity hints emit. Surrounding whitespace tolerated; anything
/// else is not an id. Shared by the name-slot parser and the lenient
/// value deserializer above — one spelling table.
pub fn parse_symbol_id_text(raw: &str) -> Option<u32> {
    fluent_mcp::tool::parse_symbol_id_text(raw)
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
            if symbols.is_empty()
                && let Some((owner, member)) = name.rsplit_once("::")
            {
                symbols = facade
                    .find_symbols_by_name(member, lang)
                    .into_iter()
                    .filter(|symbol| {
                        is_member_of(symbol, owner)
                            || symbol.module_path.as_deref().is_some_and(|path| {
                                path == owner
                                    || path
                                        .strip_suffix(owner)
                                        .is_some_and(|prefix| prefix.ends_with("::"))
                            })
                    })
                    .collect();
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
