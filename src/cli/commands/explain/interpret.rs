//! Docs-grounded question interpretation with a bounded file cache.
//!
//! The chat model restates a question as search terms drawn verbatim
//! from project docs; the cache stores the grounded result keyed by
//! normalized question, pinned to the generating model. A repeat (or a
//! related follow-up round) reuses the entry instead of redialing.
//! Card changes invalidate through a content hash; model swaps through
//! the fingerprint. Nothing here judges relevance or steers routing.

use std::path::PathBuf;

use indexmap::IndexMap;
use sha2::{Digest, Sha256};

use crate::config::Settings;
use crate::decision::{model_fingerprint, truncate_excerpt};
use crate::query::{Gap, build_card, render_card, significant_terms, workspace_dir};

use super::synthesize::{split_sections, split_terms};

/// Cache file beside the index directory, never inside it.
const CACHE_FILENAME: &str = "interpret-cache.json";
/// Format version; a mismatch heals by starting over.
const CACHE_VERSION: u32 = 1;
/// Bounded entries; oldest inserted goes first when full.
pub const INTERPRET_CACHE_CAP: usize = 128;

/// One cached interpretation: grounded terms plus the pins that
/// validate reuse.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
struct CacheEntry {
    terms: Vec<String>,
    model_fp: String,
    card_hash: String,
}

#[derive(Debug, Default)]
struct InterpretationCache {
    entries: IndexMap<String, CacheEntry>,
}

impl InterpretationCache {
    fn load(path: &std::path::Path) -> Self {
        let body = std::fs::read_to_string(path).unwrap_or_default();
        if body.trim().is_empty() {
            return Self::default();
        }
        #[derive(serde::Deserialize)]
        struct File {
            version: u32,
            entries: Vec<(String, CacheEntry)>,
        }
        let Ok(file) = serde_json::from_str::<File>(&body) else {
            return Self::default();
        };
        if file.version != CACHE_VERSION {
            return Self::default();
        }
        let mut cache = Self::default();
        for (key, entry) in file.entries.into_iter().take(INTERPRET_CACHE_CAP) {
            cache.entries.insert(key, entry);
        }
        cache
    }

    fn save(&self, path: &std::path::Path) {
        let entries: Vec<(&String, &CacheEntry)> = self.entries.iter().collect();
        let body = serde_json::json!({"version": CACHE_VERSION, "entries": entries}).to_string();
        let tmp = path.with_extension("json.tmp");
        if std::fs::write(&tmp, body.as_bytes()).is_ok() {
            let _ = std::fs::rename(&tmp, path);
        }
    }
}

/// Cache file beside the index directory, never inside it.
#[must_use]
pub fn cache_path(settings: &Settings) -> PathBuf {
    let index_dir = match &settings.workspace_root {
        Some(root) => root.join(&settings.index_path),
        None => settings.index_path.clone(),
    };
    index_dir.parent().map_or_else(
        || PathBuf::from(CACHE_FILENAME),
        |dir| dir.join(CACHE_FILENAME),
    )
}

/// Normalize a question for cache identity: case-folded, single-spaced.
#[must_use]
pub fn normalize_question(query: &str) -> String {
    query
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
        .to_lowercase()
}

/// Related-question key: sorted significant terms, so phrasings that share
/// vocabulary reuse one entry. Prefixed by the caller with the intent.
#[must_use]
pub fn terms_key(terms: &[String]) -> String {
    let mut sorted = terms.to_vec();
    sorted.sort();
    sorted.join(" ")
}

/// Project card text (capped) plus a content hash for cache validation.
/// The card reads live files at call time, so the context is fresh by
/// construction and the hash only gates reuse of stored terms.
#[must_use]
pub fn card_context(config: &Settings) -> (String, String) {
    let root = workspace_dir(config.workspace_root.as_deref());
    let (text, _) = render_card(&build_card(&root));
    let capped = truncate_excerpt(&text, 1_200);
    let hash: String = hex::encode(Sha256::digest(capped.as_bytes()))[..16].to_string();
    (capped, hash)
}

/// Keep response terms that occur verbatim in the cited context.
/// Significant terms minus routing noise, plus case-carrying short
/// tokens the vocabulary drops; every survivor names something the
/// retriever actually showed the model.
#[must_use]
pub fn ground_terms(reply: &str, context: &str) -> Vec<String> {
    let lower = context.to_lowercase();
    let mut out: Vec<String> = split_terms(reply)
        .into_iter()
        .flat_map(|token| {
            let mut atoms = significant_terms(&token);
            // Path identities keep their whole shape when shown verbatim;
            // atoms still serve recall, the whole serves routing.
            if token.contains('/') && lower.contains(&token.to_lowercase()) {
                atoms.push(token.to_lowercase());
            }
            atoms
        })
        .filter(|term| term.len() >= 2 && lower.contains(term.as_str()))
        .collect();
    for token in reply.split(|c: char| !(c.is_alphanumeric() || c == '_')) {
        let lowered = token.to_lowercase();
        if token.len() >= 2
            && token != lowered.as_str()
            && !out.iter().any(|kept| kept == &lowered)
            && lower.contains(&lowered)
        {
            out.push(lowered);
        }
    }
    out.sort();
    out.dedup();
    out.truncate(super::evidence::EXPLAIN_NAME_TERMS);
    out
}

/// Look a normalized question up in the file cache. Returns grounded
/// terms on a pinned hit (model fingerprint and card hash both match);
/// anything else is a miss, never a stale serve.
#[must_use]
pub fn lookup_cached(config: &Settings, intent: &str, query: &str) -> Option<Vec<String>> {
    let path = cache_path(config);
    if !path.is_file() {
        return None;
    }
    let mut cache = InterpretationCache::load(&path);
    let model_fp = model_fingerprint(&config.models.chat.model);
    let (_, card_hash) = card_context(config);
    let keys = [
        format!("{intent}::{query}", query = normalize_question(query)),
        format!(
            "{intent}::{query}",
            query = terms_key(&significant_terms(query))
        ),
    ];
    for key in keys {
        let hit = cache.entries.get(&key).cloned();
        if let Some(entry) = hit {
            if entry.model_fp == model_fp && entry.card_hash == card_hash {
                let terms = entry.terms.clone();
                cache.entries.shift_remove(&key);
                cache.entries.insert(key, entry);
                cache.save(&path);
                return Some(terms);
            }
        }
    }
    None
}

/// Store grounded terms under the normalized question key. Empty term
/// lists store too: a negative result is still an answer, and it keeps
/// repeat questions from redialing.
pub fn store_terms(config: &Settings, intent: &str, query: &str, terms: &[String]) {
    let path = cache_path(config);
    let mut cache = InterpretationCache::load(&path);
    let (_, card_hash) = card_context(config);
    let entry = CacheEntry {
        terms: terms.to_vec(),
        model_fp: model_fingerprint(&config.models.chat.model),
        card_hash,
    };
    let primary = format!("{intent}::{query}", query = normalize_question(query));
    cache.entries.shift_remove(&primary);
    while cache.entries.len() >= INTERPRET_CACHE_CAP {
        cache.entries.shift_remove_index(0);
    }
    cache.entries.insert(primary.clone(), entry.clone());
    let secondary = format!(
        "{intent}::{query}",
        query = terms_key(&significant_terms(query))
    );
    if secondary != primary {
        while cache.entries.len() >= INTERPRET_CACHE_CAP {
            cache.entries.shift_remove_index(0);
        }
        cache.entries.insert(secondary, entry);
    }
    cache.save(&path);
}

/// Keep phrases that occur verbatim in the docs context, shredded to
/// recall atoms. Whole-phrase containment gates first (the unit that
/// differs from `ground_terms`); surviving phrases shred through the
/// shared significant-term rule under the same cap, so one merged set
/// feeds recall. The `/`-tolerant charset is the file-identity lane's
/// future splitter: no second one will be built.
#[must_use]
pub fn ground_phrases(reply: &str, context: &str) -> Vec<String> {
    let lower = context.to_lowercase();
    let mut out = Vec::new();
    for piece in reply.split([',', '\n']) {
        let phrase = piece.split_whitespace().collect::<Vec<_>>().join(" ");
        if phrase.len() < 2
            || phrase.len() > 64
            || !phrase
                .chars()
                .all(|c| c.is_alphanumeric() || matches!(c, ' ' | '_' | '-' | '.' | '/'))
        {
            continue;
        }
        if !lower.contains(phrase.to_lowercase().as_str()) {
            continue;
        }
        if phrase.contains('/') {
            out.push(phrase.to_lowercase());
        }
        out.extend(
            significant_terms(&phrase)
                .into_iter()
                .filter(|term| term.len() >= 2),
        );
    }
    out.sort();
    out.dedup();
    out.truncate(super::evidence::EXPLAIN_NAME_TERMS);
    out
}

/// Dial the chat model once and ground the reply, without touching the
/// cache. One dial returns two labeled sections; identifiers ground
/// against verbatim code, phrases against card/docs, and the merged
/// atoms feed recall. Ungrounded replies yield no terms, never rows.
#[must_use]
pub fn interpret_live(
    config: &Settings,
    query: &str,
    llm_context: &str,
    code_context: &str,
    docs_context: &str,
) -> (Vec<String>, bool, Option<Gap>) {
    let (reply, gap) = super::synthesize::interpret_terms(config, query, llm_context);
    if gap.is_some() {
        return (Vec::new(), true, gap);
    }
    let dialed = !reply.trim().is_empty();
    let (identifiers, phrases) = split_sections(&reply);
    let mut terms = ground_terms(&identifiers, code_context);
    let mut phrased = ground_phrases(&phrases, docs_context);
    terms.append(&mut phrased);
    terms.sort();
    terms.dedup();
    terms.truncate(super::evidence::EXPLAIN_NAME_TERMS);
    if terms.is_empty() && dialed {
        return (
            Vec::new(),
            true,
            Some(Gap {
                kind: "followup-uncited".to_string(),
                detail: "model terms matched no retrieved context; proceeding without them"
                    .to_string(),
            }),
        );
    }
    (terms, dialed, None)
}
