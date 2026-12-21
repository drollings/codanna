//! Deterministic capability tags for problem-domain routing.
//!
//! A checked-in domain table; matching is evidence-graded, never a guess.

use std::collections::HashMap;

/// Checked-in domain table; the only scorer input.
pub const CAPABILITIES_JSON: &str = include_str!("capabilities.json");

/// Evidence weights: module segments beat names beat docs.
pub const MODULE_WEIGHT: f32 = 2.0;
/// Evidence weights: symbol names beat doc prose.
pub const NAME_WEIGHT: f32 = 1.0;
/// Evidence weights: doc prose is the weakest signal.
pub const DOC_WEIGHT: f32 = 0.5;

/// One problem domain.
#[derive(Debug, Clone)]
pub struct CapabilityDomain {
    /// Stable id for tests and logs.
    pub id: String,
    /// Human label.
    pub label: String,
    /// Lowercase match terms.
    pub terms: Vec<String>,
    /// Lowercase module path segments.
    pub modules: Vec<String>,
}

/// The checked-in capability table.
#[derive(Debug, Clone)]
pub struct CapabilityTable {
    /// Domains in file order.
    pub domains: Vec<CapabilityDomain>,
}

#[derive(serde::Deserialize)]
struct CapabilityFile {
    version: u32,
    domains: Vec<CapabilityEntry>,
}

#[derive(serde::Deserialize)]
struct CapabilityEntry {
    id: String,
    label: String,
    terms: Vec<String>,
    modules: Vec<String>,
}

/// Load and validate the checked-in capability table.
pub fn load_capabilities() -> Result<CapabilityTable, String> {
    let file: CapabilityFile =
        serde_json::from_str(CAPABILITIES_JSON).map_err(|e| format!("capabilities parse: {e}"))?;
    if file.version != 1 {
        return Err(format!("capabilities version {} unsupported", file.version));
    }
    let mut domains = Vec::with_capacity(file.domains.len());
    let mut seen = HashMap::new();
    for entry in file.domains {
        if entry.id.trim().is_empty() || entry.terms.is_empty() {
            return Err(format!(
                "capability {:?} has blank id or no terms",
                entry.id
            ));
        }
        if seen.insert(entry.id.clone(), true).is_some() {
            return Err(format!("duplicate capability id {:?}", entry.id));
        }
        domains.push(CapabilityDomain {
            id: entry.id,
            label: entry.label,
            terms: entry.terms,
            modules: entry.modules,
        });
    }
    if domains.is_empty() {
        return Err("capabilities table is empty".to_string());
    }
    Ok(CapabilityTable { domains })
}

/// Whole-word morphological matching between one token and one domain term.
///
/// Exact tokens, plural/inflection stems, and derivational prefixes only:
/// substring containment would let `blast` match the parser tag `ast` and
/// `client` match the CLI tag `cli`. Short roots require an exact stem match
/// so their prefixes cannot fire on unrelated words.
fn token_matches_term(token: &str, term: &str) -> bool {
    let token = token.to_lowercase();
    let term = term.to_lowercase();
    if token == term {
        return true;
    }
    let term_stems = super::vocabulary::stem_variants(&term);
    if term_stems.iter().any(|stem| stem == &token) {
        return true;
    }
    let token_stems = super::vocabulary::stem_variants(&token);
    if token_stems.iter().any(|stem| stem == &term) {
        return true;
    }
    const MIN_PREFIX: usize = 4;
    if term.chars().count() >= MIN_PREFIX && token.starts_with(&term) {
        return true;
    }
    if token.chars().count() >= MIN_PREFIX && term.starts_with(&token) {
        return true;
    }
    for token_form in std::iter::once(&token).chain(token_stems.iter()) {
        for term_form in std::iter::once(&term).chain(term_stems.iter()) {
            if token_form == term_form {
                return true;
            }
            let token_len = token_form.chars().count();
            let term_len = term_form.chars().count();
            if token_len >= MIN_PREFIX
                && term_len >= MIN_PREFIX
                && (token_form.starts_with(term_form.as_str())
                    || term_form.starts_with(token_form.as_str()))
            {
                return true;
            }
        }
    }
    false
}

/// Score one text field against a domain term set.
fn field_score(tokens: &[String], terms: &[String], weight: f32) -> f32 {
    let mut hits = 0u32;
    for term in terms {
        if tokens.iter().any(|token| token_matches_term(token, term)) {
            hits += 1;
        }
    }
    hits as f32 * weight
}

/// Rank domains for a symbol; empty when nothing matches.
#[must_use]
pub fn classify_symbol(
    table: &CapabilityTable,
    name: &str,
    module_path: &str,
    doc: &str,
) -> Vec<(String, f32)> {
    use super::vocabulary::tokens_with_camel_subtokens;
    let name_tokens = tokens_with_camel_subtokens(name);
    let module_tokens: Vec<String> = module_path
        .split(|c: char| !c.is_alphanumeric())
        .filter(|s| !s.is_empty())
        .map(|s| s.to_lowercase())
        .collect();
    let doc_tokens = tokens_with_camel_subtokens(doc);
    let mut scored: Vec<(String, f32)> = Vec::new();
    for domain in &table.domains {
        let score = field_score(&module_tokens, &domain.modules, MODULE_WEIGHT)
            + field_score(&name_tokens, &domain.terms, NAME_WEIGHT)
            + field_score(&doc_tokens, &domain.terms, DOC_WEIGHT);
        if score > 0.0 {
            scored.push((domain.id.clone(), score));
        }
    }
    scored.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    scored
}

/// Rank domains for a query from its significant terms.
///
/// Each matching query term votes with its own specificity (character
/// length, split across every domain it can name). A longer, more specific
/// term such as `configuration` outweighs a short generic noun, while a
/// term shared by several domains is diluted instead of routing the whole
/// query to one of them.
#[must_use]
pub fn capability_of_query(table: &CapabilityTable, terms: &[String]) -> Vec<(String, f32)> {
    let mut scores = vec![0.0f32; table.domains.len()];
    for term in terms {
        let matched: Vec<usize> = table
            .domains
            .iter()
            .enumerate()
            .filter(|(_, domain)| {
                domain
                    .terms
                    .iter()
                    .any(|domain_term| token_matches_term(term, domain_term))
            })
            .map(|(index, _)| index)
            .collect();
        if matched.is_empty() {
            continue;
        }
        let weight = (term.chars().count().max(1) as f32) / (matched.len() as f32);
        for index in matched {
            scores[index] += weight;
        }
    }
    let mut scored: Vec<(String, f32)> = scores
        .into_iter()
        .enumerate()
        .filter(|(_, score)| *score > 0.0)
        .map(|(index, score)| (table.domains[index].id.clone(), score))
        .collect();
    scored.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    scored
}

/// Stable capability boost: rows sharing a query domain float up.
///
/// Deterministic and order-preserving within equal overlap; never filters.
#[must_use]
pub fn boost_by_capability(
    order: &[usize],
    row_domains: &[Vec<String>],
    query_domains: &[String],
) -> Vec<usize> {
    let mut ranked: Vec<(usize, usize)> = order
        .iter()
        .map(|index| {
            let overlap = row_domains
                .get(*index)
                .map(|domains| {
                    domains
                        .iter()
                        .filter(|d| query_domains.iter().any(|q| q == *d))
                        .count()
                })
                .unwrap_or(0);
            (*index, overlap)
        })
        .collect();
    ranked.sort_by_key(|b| std::cmp::Reverse(b.1));
    ranked.into_iter().map(|(index, _)| index).collect()
}

/// Process-wide table, parsed once; a corrupt checkout degrades to empty.
pub fn table() -> &'static CapabilityTable {
    static TABLE: std::sync::OnceLock<CapabilityTable> = std::sync::OnceLock::new();
    TABLE.get_or_init(|| {
        load_capabilities().unwrap_or(CapabilityTable {
            domains: Vec::new(),
        })
    })
}

/// Checked-in capability goldens; the only scorer input for table tuning.
pub const CAPABILITY_GOLDENS_JSON: &str = include_str!("capability_goldens.json");

#[derive(serde::Deserialize)]
struct CapabilityGoldensFile {
    version: u32,
    symbols: Vec<GoldenCapSymbolRaw>,
    queries: Vec<GoldenCapQueryRaw>,
}

#[derive(serde::Deserialize)]
struct GoldenCapSymbolRaw {
    id: String,
    name: String,
    module: String,
    doc: String,
    expected: Vec<String>,
}

#[derive(serde::Deserialize)]
struct GoldenCapQueryRaw {
    id: String,
    query: String,
    expected: Vec<String>,
}

/// One frozen symbol-tagging case.
#[derive(Debug, Clone)]
pub struct GoldenCapSymbol {
    /// Stable id.
    pub id: String,
    /// Symbol name.
    pub name: String,
    /// Module path.
    pub module: String,
    /// Doc comment.
    pub doc: String,
    /// Expected top-1 domain, empty when nothing should match.
    pub expected: Vec<String>,
}

/// One frozen query-mapping case.
#[derive(Debug, Clone)]
pub struct GoldenCapQuery {
    /// Stable id.
    pub id: String,
    /// Natural-language query.
    pub query: String,
    /// Expected top-1 domain, empty when nothing should match.
    pub expected: Vec<String>,
}

/// Load and validate the frozen capability goldens.
pub fn load_capability_goldens() -> Result<(Vec<GoldenCapSymbol>, Vec<GoldenCapQuery>), String> {
    let file: CapabilityGoldensFile = serde_json::from_str(CAPABILITY_GOLDENS_JSON)
        .map_err(|e| format!("capability goldens parse: {e}"))?;
    if file.version != 1 {
        return Err(format!(
            "capability goldens version {} unsupported",
            file.version
        ));
    }
    let symbols = file
        .symbols
        .into_iter()
        .map(|s| GoldenCapSymbol {
            id: s.id,
            name: s.name,
            module: s.module,
            doc: s.doc,
            expected: s.expected,
        })
        .collect();
    let queries = file
        .queries
        .into_iter()
        .map(|q| GoldenCapQuery {
            id: q.id,
            query: q.query,
            expected: q.expected,
        })
        .collect();
    Ok((symbols, queries))
}
