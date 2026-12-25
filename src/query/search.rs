//! Hybrid search request/scoring owner for the Tantivy symbol index.
//!
//! One pure vocabulary and scoring layer shared by index search, explain
//! recall, and tool surfaces. Tantivy owns term dictionaries and channel
//! execution; this module owns filter parsing, candidate identity, and the
//! deterministic task-value post-score. It is candidate acquisition upstream
//! of `explain::rank`, not a second final ranker.

use std::collections::HashSet;

use super::vocabulary::{
    extract_search_terms, normalize_search_token, query_term_groups, significant_terms,
    split_identifier_segments, text_token_forms,
};

/// Channel that acquired or matched one candidate.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum SearchChannel {
    Exact,
    Prefix,
    Segment,
    Compound,
    Fts,
    Infix,
}

/// Structured field filters parsed from a query.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct SearchFilters {
    /// Canonical `SymbolKind` debug names (OR'd).
    pub kinds: Vec<String>,
    /// Canonical language ids (OR'd).
    pub languages: Vec<String>,
    /// Case-insensitive file-path substrings (OR'd).
    pub paths: Vec<String>,
    /// Case-insensitive symbol-name substrings (OR'd).
    pub names: Vec<String>,
}

/// One parsed hybrid search request.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct SearchRequest {
    /// Free text after removing recognized field filters.
    pub text: String,
    /// Extracted search terms (shared vocabulary + morphology).
    pub terms: Vec<String>,
    /// Structured field filters.
    pub filters: SearchFilters,
    /// Maximum served rows.
    pub limit: usize,
}

impl SearchRequest {
    /// Parse raw query text and field-qualified filters.
    #[must_use]
    pub fn parse(raw: &str, limit: usize) -> Self {
        let (text, filters) = parse_search_filters(raw);
        let terms = extract_search_terms(&text);
        Self {
            text,
            terms,
            filters,
            limit: limit.max(1),
        }
    }

    /// True when the request has neither text nor structured filters.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.text.trim().is_empty()
            && self.filters.kinds.is_empty()
            && self.filters.languages.is_empty()
            && self.filters.paths.is_empty()
            && self.filters.names.is_empty()
    }
}

/// One merged candidate before/after deterministic post-scoring.
#[derive(Debug, Clone, PartialEq)]
pub struct SearchCandidate {
    /// Stable symbol identity.
    pub symbol_id: u32,
    /// Display name.
    pub name: String,
    /// Stored kind debug label.
    pub kind: String,
    /// Workspace-relative/portable file path.
    pub file_path: String,
    /// Module path, when stored.
    pub module_path: String,
    /// Signature text.
    pub signature: String,
    /// Documentation comment text.
    pub doc: String,
    /// Test attribution when stored.
    pub is_test: Option<bool>,
    /// Stored visibility code (0 public, 1 crate, 2 module, 3 private).
    pub visibility: u8,
    /// Task-value score after channel merge/post-score.
    pub score: f32,
    /// Channels that acquired this identity, in enum order.
    pub channels: Vec<SearchChannel>,
}

/// Named task-value constants for hybrid candidate acquisition/scoring.
/// These are deterministic policy constants, never model confidence.
pub const EXACT_CHANNEL_WEIGHT: f32 = 100.0;
pub const PREFIX_CHANNEL_WEIGHT: f32 = 70.0;
pub const SEGMENT_CHANNEL_WEIGHT: f32 = 55.0;
pub const COMPOUND_CHANNEL_WEIGHT: f32 = 65.0;
pub const FTS_CHANNEL_WEIGHT: f32 = 25.0;
pub const INFIX_CHANNEL_WEIGHT: f32 = 40.0;
pub const FTS_NAME_LOWER_BOOST: f32 = 8.0;
pub const FTS_NAME_TEXT_BOOST: f32 = 4.0;
pub const FTS_DOC_COMMENT_BOOST: f32 = 2.0;
pub const FTS_SIGNATURE_BOOST: f32 = 2.0;
pub const FTS_CONTEXT_BOOST: f32 = 1.0;
pub const FTS_MODULE_TEXT_BOOST: f32 = 2.0;
pub const BM25_SCALE: f32 = 0.05;
pub const COOCCURRENCE_BOOST: f32 = 6.0;
pub const PATH_FILENAME_BOOST: f32 = 8.0;
pub const PATH_DIRECTORY_BOOST: f32 = 2.0;
pub const PROJECT_NAME_PENALTY: f32 = 4.0;
pub const TEST_PATH_PENALTY: f32 = 15.0;
pub const MIN_PREFIX_CHARS: usize = 4;
pub const DEFAULT_MAX_CHANNEL_CANDIDATES: usize = 256;
pub const DEFAULT_MAX_INFIX_TERMS: usize = 4;

/// Hybrid acquisition/scoring configuration; every policy weight and cap
/// is exposed here for calibration and rollback.
#[derive(Debug, Clone, PartialEq)]
pub struct HybridSearchConfig {
    pub exact_weight: f32,
    pub prefix_weight: f32,
    pub segment_weight: f32,
    pub compound_weight: f32,
    pub fts_weight: f32,
    pub infix_weight: f32,
    pub fts_name_lower_boost: f32,
    pub fts_name_text_boost: f32,
    pub fts_doc_comment_boost: f32,
    pub fts_signature_boost: f32,
    pub fts_context_boost: f32,
    pub fts_module_text_boost: f32,
    pub bm25_scale: f32,
    pub cooccurrence_boost: f32,
    pub path_filename_boost: f32,
    pub path_directory_boost: f32,
    pub project_name_penalty: f32,
    pub test_path_penalty: f32,
    pub min_prefix_chars: usize,
    pub max_channel_candidates: usize,
    pub max_infix_terms: usize,
    /// Project-name tokens supplied by the workspace manifest owner.
    pub project_name_tokens: Vec<String>,
    /// Whether stored test attribution participates in post-scoring.
    pub is_test_attribution: bool,
}

impl Default for HybridSearchConfig {
    fn default() -> Self {
        Self {
            exact_weight: EXACT_CHANNEL_WEIGHT,
            prefix_weight: PREFIX_CHANNEL_WEIGHT,
            segment_weight: SEGMENT_CHANNEL_WEIGHT,
            compound_weight: COMPOUND_CHANNEL_WEIGHT,
            fts_weight: FTS_CHANNEL_WEIGHT,
            infix_weight: INFIX_CHANNEL_WEIGHT,
            fts_name_lower_boost: FTS_NAME_LOWER_BOOST,
            fts_name_text_boost: FTS_NAME_TEXT_BOOST,
            fts_doc_comment_boost: FTS_DOC_COMMENT_BOOST,
            fts_signature_boost: FTS_SIGNATURE_BOOST,
            fts_context_boost: FTS_CONTEXT_BOOST,
            fts_module_text_boost: FTS_MODULE_TEXT_BOOST,
            bm25_scale: BM25_SCALE,
            cooccurrence_boost: COOCCURRENCE_BOOST,
            path_filename_boost: PATH_FILENAME_BOOST,
            path_directory_boost: PATH_DIRECTORY_BOOST,
            project_name_penalty: PROJECT_NAME_PENALTY,
            test_path_penalty: TEST_PATH_PENALTY,
            min_prefix_chars: MIN_PREFIX_CHARS,
            max_channel_candidates: DEFAULT_MAX_CHANNEL_CANDIDATES,
            max_infix_terms: DEFAULT_MAX_INFIX_TERMS,
            project_name_tokens: Vec::new(),
            is_test_attribution: false,
        }
    }
}

fn tokenize_query(raw: &str) -> Vec<String> {
    let chars: Vec<char> = raw.chars().collect();
    let mut tokens = Vec::new();
    let mut index = 0usize;
    while index < chars.len() {
        while index < chars.len() && chars[index].is_whitespace() {
            index += 1;
        }
        if index >= chars.len() {
            break;
        }
        let mut token = String::new();
        while index < chars.len() && !chars[index].is_whitespace() {
            let ch = chars[index];
            token.push(ch);
            index += 1;
            if ch == '"' {
                while index < chars.len() {
                    let next = chars[index];
                    token.push(next);
                    index += 1;
                    if next == '"' {
                        break;
                    }
                }
            }
        }
        tokens.push(token);
    }
    tokens
}

fn unquote(value: &str) -> &str {
    if value.len() >= 2 && value.starts_with('"') && value.ends_with('"') {
        &value[1..value.len() - 1]
    } else {
        value
    }
}

/// Parse field-qualified filters from a raw query.
///
/// Recognized fields: `kind:`, `lang:`/`language:`, `path:`, `name:`.
/// Values are joined into the corresponding filter lists; unknown or
/// invalid field values pass through as free text. Quoted values keep
/// internal whitespace.
#[must_use]
pub fn parse_search_filters(raw: &str) -> (String, SearchFilters) {
    use crate::parsing::Language;

    let mut filters = SearchFilters::default();
    let mut text_parts = Vec::new();
    for token in tokenize_query(raw) {
        let Some(colon) = token.find(':') else {
            text_parts.push(token);
            continue;
        };
        if colon == 0 || colon + 1 >= token.len() {
            text_parts.push(token);
            continue;
        }
        let key = token[..colon].to_lowercase();
        let value = unquote(&token[colon + 1..]);
        if value.is_empty() {
            text_parts.push(token);
            continue;
        }
        match key.as_str() {
            "kind" => match value.parse::<crate::SymbolKind>() {
                Ok(kind) => filters.kinds.push(format!("{kind:?}")),
                Err(_) => text_parts.push(token),
            },
            "lang" | "language" => match Language::from_str_id(value) {
                Some(language) => filters
                    .languages
                    .push(language.to_language_id().as_str().to_string()),
                None => text_parts.push(token),
            },
            "path" => filters.paths.push(value.to_string()),
            "name" => filters.names.push(value.to_string()),
            _ => text_parts.push(token),
        }
    }
    (text_parts.join(" ").trim().to_string(), filters)
}

/// True for test/fixture/example/bench/generated paths; shared by explain
/// ranking/rescue and hybrid scoring.
#[must_use]
pub fn is_fixture_path(file: &str) -> bool {
    file.starts_with("tests/")
        || file.starts_with("examples/")
        || file.starts_with("benches/")
        || file.split('/').any(|part| {
            matches!(
                part,
                "tests" | "fixtures" | "examples" | "benches" | "generated"
            )
        })
        || file
            .rsplit('/')
            .next()
            .is_some_and(|name| name.starts_with("test_") || name.contains("_test."))
}

/// Kinds that define behaviour or a type: what a question about how
/// something works is answered by. Members, constants, and locals
/// describe a definition rather than being one.
#[must_use]
pub fn is_definition_kind(kind: &str) -> bool {
    matches!(
        kind,
        "Function"
            | "Method"
            | "Struct"
            | "Enum"
            | "Trait"
            | "Interface"
            | "Class"
            | "Module"
            | "Macro"
            | "TypeAlias"
    )
}

/// One shared test/fixture/production attribution over stored metadata and
/// the legacy path/name heuristics. Pure over `(file, name, is_test)`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TestAttribution {
    /// Fixture/test path without a direct test name or stored attribution.
    Fixture,
    /// Test-attributed symbol (stored flag or test-shaped name).
    Test,
    /// Production code.
    Production,
}

impl TestAttribution {
    /// Legacy pool-junk penalty signal: 2 test, 1 fixture, 0 production.
    #[must_use]
    pub fn penalty(self) -> u8 {
        match self {
            Self::Test => 2,
            Self::Fixture => 1,
            Self::Production => 0,
        }
    }

    /// True for test or fixture attribution.
    #[must_use]
    pub fn is_test_or_fixture(self) -> bool {
        !matches!(self, Self::Production)
    }
}

/// Single test/production attribution owner. Stored `is_test` wins when
/// present (true = test, false = production unless on a fixture path);
/// absence falls back to the historical path/name heuristics.
#[must_use]
pub fn test_attribution(file: &str, name: &str, is_test: Option<bool>) -> TestAttribution {
    let lower = name.to_lowercase();
    let test_named =
        lower.starts_with("test_") || lower.ends_with("_test") || lower.starts_with("tests_");
    let fixture_path = is_fixture_path(file);
    match is_test {
        Some(true) => TestAttribution::Test,
        Some(false) => {
            if fixture_path {
                TestAttribution::Fixture
            } else {
                TestAttribution::Production
            }
        }
        None => {
            if test_named {
                TestAttribution::Test
            } else if fixture_path {
                TestAttribution::Fixture
            } else {
                TestAttribution::Production
            }
        }
    }
}

/// Pool-junk signal: 2 for test-named rows, 1 for test/fixture paths,
/// 0 for production code. Lower is better; ordering inverts it. Legacy
/// wrapper over [`test_attribution`] with no stored attribution.
#[must_use]
pub fn path_penalty(file: &str, name: &str) -> u8 {
    test_attribution(file, name, None).penalty()
}

/// Attribution penalty with explicit stored test metadata, optionally
/// gated: disabled reproduces [`path_penalty`] byte-for-byte.
#[must_use]
pub fn path_penalty_with_attribution(
    file: &str,
    name: &str,
    is_test: Option<bool>,
    use_stored: bool,
) -> u8 {
    if use_stored {
        test_attribution(file, name, is_test).penalty()
    } else {
        path_penalty(file, name)
    }
}

fn compact_identifier(value: &str) -> String {
    normalize_search_token(value)
        .chars()
        .filter(|c| c.is_alphanumeric())
        .collect()
}

fn query_words(request: &SearchRequest) -> Vec<Vec<String>> {
    request
        .text
        .split_whitespace()
        .map(split_identifier_segments)
        .filter(|segments| !segments.is_empty())
        .collect()
}

fn query_requests_tests(request: &SearchRequest) -> bool {
    request.terms.iter().any(|term| {
        matches!(
            term.as_str(),
            "test" | "tests" | "spec" | "specs" | "fixture" | "fixtures"
        )
    })
}

/// True when a query term matches a whole identifier segment or a
/// deliberate segment prefix of at least four characters. Shared with the
/// storage side for bounded FTS/infix validation.
#[must_use]
pub fn identifier_segment_match(term: &str, identifier: &str) -> bool {
    let term = normalize_search_token(term);
    let length = term.chars().count();
    split_identifier_segments(identifier)
        .iter()
        .any(|segment| segment == &term || (length >= 4 && segment.starts_with(&term)))
}

/// Deterministic post-scoring and ordering of merged channel candidates.
///
/// Applies the task-value features (co-occurrence, path witness, project
/// name downweight, test/fixture demotion) and deterministic tie breaks
/// (kind/visibility/name/file/id). Producer confidence never enters.
pub fn score_search_candidates(
    request: &SearchRequest,
    candidates: &mut [SearchCandidate],
    config: &HybridSearchConfig,
) {
    if candidates.is_empty() {
        return;
    }
    let groups = query_term_groups(&request.terms);
    let all_words = query_words(request);
    let project_tokens: HashSet<String> = config
        .project_name_tokens
        .iter()
        .map(|token| compact_identifier(token))
        .filter(|token| !token.is_empty())
        .collect();
    let raw_compacts: Vec<String> = request
        .text
        .split_whitespace()
        .map(compact_identifier)
        .collect();
    let filtered_words: Vec<(Vec<String>, String)> = request
        .text
        .split_whitespace()
        .zip(raw_compacts.iter())
        .filter(|(_, compact)| !project_tokens.contains(*compact))
        .map(|(word, _)| (split_identifier_segments(word), compact_identifier(word)))
        .filter(|(segments, _)| !segments.is_empty())
        .collect();
    let effective_words: Vec<Vec<String>> = if filtered_words.is_empty() {
        all_words
    } else {
        filtered_words
            .into_iter()
            .map(|(segments, _)| segments)
            .collect()
    };
    let has_non_project_words = effective_words.len() < raw_compacts.len();
    let test_requested = query_requests_tests(request);

    for candidate in candidates.iter_mut() {
        let candidate_tokens = text_token_forms(&format!(
            "{} {} {} {} {}",
            candidate.name,
            candidate.signature,
            candidate.doc,
            candidate.module_path,
            candidate.file_path
        ));
        let matched_groups = groups
            .iter()
            .filter(|group| group.iter().any(|form| candidate_tokens.contains(form)))
            .count();
        candidate.score += matched_groups as f32 * config.cooccurrence_boost;

        let name_tokens = text_token_forms(&candidate.name);
        let name_has_witness = groups
            .iter()
            .any(|group| group.iter().any(|form| name_tokens.contains(form)));
        if name_has_witness && !effective_words.is_empty() {
            let file_name = candidate
                .file_path
                .rsplit('/')
                .next()
                .unwrap_or(&candidate.file_path);
            let dir = candidate
                .file_path
                .rsplit_once('/')
                .map_or("", |(parent, _)| parent);
            let file_segments = split_identifier_segments(file_name);
            let dir_segments = split_identifier_segments(dir);
            for word_segments in &effective_words {
                if word_segments
                    .iter()
                    .any(|word| file_segments.contains(word))
                {
                    candidate.score += config.path_filename_boost;
                } else if word_segments.iter().any(|word| dir_segments.contains(word)) {
                    candidate.score += config.path_directory_boost;
                }
            }
        }

        if has_non_project_words && !project_tokens.is_empty() {
            let candidate_segments = split_identifier_segments(&candidate.name)
                .into_iter()
                .chain(split_identifier_segments(&candidate.file_path))
                .chain(split_identifier_segments(&candidate.module_path))
                .collect::<HashSet<_>>();
            if project_tokens.iter().any(|token| {
                candidate_segments
                    .iter()
                    .any(|segment| segment == token || segment.contains(token.as_str()))
            }) {
                candidate.score -= config.project_name_penalty;
            }
        }

        let is_test_candidate = if config.is_test_attribution {
            test_attribution(&candidate.file_path, &candidate.name, candidate.is_test)
                .is_test_or_fixture()
        } else {
            candidate.is_test == Some(true)
                || path_penalty(&candidate.file_path, &candidate.name) > 0
                || is_fixture_path(&candidate.file_path)
        };
        if is_test_candidate && !test_requested {
            candidate.score -= config.test_path_penalty;
        }
    }

    candidates.sort_by(|left, right| {
        right
            .score
            .total_cmp(&left.score)
            .then_with(|| is_definition_kind(&right.kind).cmp(&is_definition_kind(&left.kind)))
            .then_with(|| left.visibility.cmp(&right.visibility))
            .then_with(|| left.name.cmp(&right.name))
            .then_with(|| left.file_path.cmp(&right.file_path))
            .then_with(|| left.symbol_id.cmp(&right.symbol_id))
    });
}

/// Query-side word witnesses for tests and callers that need the same
/// normalization as path relevance without re-parsing.
#[must_use]
pub fn query_segments(request: &SearchRequest) -> Vec<String> {
    split_identifier_segments(&request.text)
}

/// Query terms used by the segment/compound channels: content terms only.
#[must_use]
pub fn segment_terms(request: &SearchRequest) -> Vec<String> {
    let mut out = Vec::new();
    for term in significant_terms(&request.text) {
        if !out.contains(&term) {
            out.push(term);
        }
    }
    for term in split_identifier_segments(&request.text) {
        if !out.contains(&term) {
            out.push(term);
        }
    }
    out
}
