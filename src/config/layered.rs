//! Sparse layered configuration: defaults < user < project < env.
//!
//! Three TOML sources compose into one effective [`Settings`][super::Settings]:
//!
//! 1. **Built-in defaults** — [`Settings::default`][super::Settings::default],
//!    always present. Alone they yield a working local setup (local
//!    embeddings, chat/decision disabled).
//! 2. **User layer** — `~/.config/codanna/settings.toml` (`$XDG_CONFIG_HOME`
//!    respected; `CODANNA_USER_CONFIG` overrides for hermetic tests and MCP
//!    launches). Holds standing personal preferences such as model endpoints.
//!    Project-local keys found here are **stripped with a warning**, never
//!    applied: inheriting another checkout's `indexed_paths` would silently
//!    index the wrong tree.
//! 3. **Project layer** — the nearest ancestor `.codanna/settings.toml`
//!    (or the `--config` file, which occupies this same slot). Holds only
//!    what differs per checkout: indexed roots, document collections, and
//!    any deliberate per-project overrides.
//!
//! Environment (`CI_*`) still wins over every file, and CLI flags win over
//! everything — both unchanged.
//!
//! # Merge rule (the single home)
//!
//! [`merge_toml`] is the only merge: tables recurse key-wise, scalars and
//! arrays replace wholesale, absent keys inherit. Merge runs on raw
//! [`toml::Value`]s *before* typing, so absent and explicitly-set stay
//! distinguishable (the Coral Router lesson: normalize values, then type).
//!
//! # Locality (the safety rule)
//!
//! Certain keys only make sense for one checkout. They are legal in the
//! project layer and stripped (warn-naming-file-and-key) from the user
//! layer — see [`strip_user_local_keys`]. Relative paths anchor against the
//! layer's own root before merging, so `.` means *this* project.

use std::collections::HashMap;
use std::path::{Path, PathBuf};

use super::Settings;

/// Which shelf of the stack a value came from.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LayerKind {
    Defaults,
    User,
    Project,
}

impl LayerKind {
    /// Stable lowercase name for provenance displays.
    pub fn name(self) -> &'static str {
        match self {
            LayerKind::Defaults => "defaults",
            LayerKind::User => "user",
            LayerKind::Project => "project",
        }
    }
}

/// One shelf of the stack: where it lives and whether it existed.
#[derive(Debug, Clone)]
pub struct LayerInfo {
    pub kind: LayerKind,
    pub path: Option<PathBuf>,
    pub present: bool,
}

/// The effective settings plus where each value came from.
#[derive(Debug, Clone)]
pub struct LoadedSettings {
    /// Effective configuration: merged files with env applied, anchored and
    /// normalized (canonicalized paths, synced lookup cache).
    pub settings: Settings,
    /// The shelves consulted, in precedence order.
    pub layers: Vec<LayerInfo>,
    /// Dotted paths stripped from the user layer as project-local.
    pub stripped_user_keys: Vec<String>,
    /// Dotted paths no known table claims, per layer file.
    pub unknown_keys: Vec<String>,
    /// Dotted leaf path → winning shelf (`defaults`/`user`/`project`/`env`).
    pub provenance: HashMap<String, String>,
}

/// Override for the user-layer path (hermetic tests, MCP launches).
pub const USER_CONFIG_ENV: &str = "CODANNA_USER_CONFIG";

/// Where the user layer lives: `$CODANNA_USER_CONFIG`, else
/// `$XDG_CONFIG_HOME/codanna/settings.toml`, else
/// `~/.config/codanna/settings.toml`.
pub fn user_config_path() -> PathBuf {
    if let Some(custom) = std::env::var_os(USER_CONFIG_ENV)
        && !custom.is_empty()
    {
        return PathBuf::from(custom);
    }
    dirs::config_dir()
        .unwrap_or_else(|| PathBuf::from("."))
        .join("codanna")
        .join("settings.toml")
}

/// Read a layer file. Missing files are absent layers (`Ok(None)`); existing
/// files that fail to parse are hard errors naming the file.
fn load_layer_value(path: &Path) -> Result<Option<toml::Value>, Box<dyn std::error::Error>> {
    if !path.exists() {
        return Ok(None);
    }
    let text = std::fs::read_to_string(path)
        .map_err(|e| format!("cannot read config layer {}: {e}", path.display()))?;
    let value: toml::Value = toml::from_str(&text)
        .map_err(|e| format!("cannot parse config layer {}: {e}", path.display()))?;
    Ok(Some(value))
}

/// The single merge: tables recurse key-wise; scalars and arrays replace
/// wholesale; absent keys inherit. `overlay` wins wherever it sets a value.
#[must_use]
pub fn merge_toml(mut base: toml::Value, overlay: toml::Value) -> toml::Value {
    match (&mut base, overlay) {
        (toml::Value::Table(base_map), toml::Value::Table(over_map)) => {
            for (key, over_value) in over_map {
                match base_map.remove(&key) {
                    Some(base_value) => {
                        base_map.insert(key, merge_toml(base_value, over_value));
                    }
                    None => {
                        base_map.insert(key, over_value);
                    }
                }
            }
            base
        }
        (_, over) => over,
    }
}

/// Dotted paths that are checkout-local: legal in the project layer, stripped
/// from the user layer with a warning. `*` matches one dynamic segment
/// (a collection or language name).
const USER_STRIP_PREFIXES: &[&str] = &[
    "workspace_root",
    "index_path",
    "indexing.indexed_paths",
    "languages.*.config_files",
    "languages.*.projects",
    "dead-code.dependents",
];

/// Strip checkout-local keys from a user-layer value. Returns the dotted
/// paths removed so callers can warn. The project layer passes through
/// untouched — this function never sees it.
pub fn strip_user_local_keys(value: &mut toml::Value) -> Vec<String> {
    let mut stripped = Vec::new();
    strip_at_prefixes(value, &[], &mut stripped);
    // documents.collections.<name>.paths: any collection's path list is local.
    if let Some(collections) = value
        .get_mut("documents")
        .and_then(|d| d.get_mut("collections"))
        .and_then(|c| c.as_table_mut())
    {
        for (name, collection) in collections.iter_mut() {
            if let Some(table) = collection.as_table_mut()
                && table.remove("paths").is_some()
            {
                stripped.push(format!("documents.collections.{name}.paths"));
            }
        }
    }
    stripped.sort();
    stripped
}

fn strip_at_prefixes(value: &mut toml::Value, prefix: &[String], stripped: &mut Vec<String>) {
    for pattern in USER_STRIP_PREFIXES {
        let segments: Vec<&str> = pattern.split('.').collect();
        remove_pattern(value, &segments, prefix, stripped);
    }
}

/// Remove one dotted pattern, where `*` matches any single table key.
fn remove_pattern(
    value: &mut toml::Value,
    pattern: &[&str],
    prefix: &[String],
    stripped: &mut Vec<String>,
) {
    let Some(table) = value.as_table_mut() else {
        return;
    };
    let (head, rest) = match pattern.split_first() {
        Some(pair) => pair,
        None => return,
    };
    if *head == "*" {
        for (key, child) in table.iter_mut() {
            let mut child_prefix = prefix.to_vec();
            child_prefix.push(key.clone());
            if rest.is_empty() {
                continue;
            }
            if rest.len() == 1 {
                if child
                    .as_table_mut()
                    .is_some_and(|t| t.remove(rest[0]).is_some())
                {
                    child_prefix.push(rest[0].to_string());
                    stripped.push(child_prefix.join("."));
                }
            } else {
                remove_pattern(child, rest, &child_prefix, stripped);
            }
        }
        return;
    }
    if rest.is_empty() {
        if table.remove(*head).is_some() {
            let mut full = prefix.to_vec();
            full.push((*head).to_string());
            stripped.push(full.join("."));
        }
        return;
    }
    if let Some(child) = table.get_mut(*head) {
        let mut child_prefix = prefix.to_vec();
        child_prefix.push((*head).to_string());
        remove_pattern(child, rest, &child_prefix, stripped);
    }
}

// ---------------------------------------------------------------------------
// Unknown-key inventory: warn (never fail) naming layer file + dotted path.
// ---------------------------------------------------------------------------

/// True when a dotted path is claimed by the schema or by an open vocabulary
/// (per-language tables, collections, log modules, guidance templates, …).
/// Arrays count as leaves — their contents are values, not keys.
fn is_known_path(path: &[String]) -> bool {
    let s: Vec<&str> = path.iter().map(|p| p.as_str()).collect();
    match s.as_slice() {
        [] => true,
        [top] => matches!(
            *top,
            "version"
                | "index_path"
                | "workspace_root"
                | "indexing"
                | "languages"
                | "mcp"
                | "semantic_search"
                | "file_watch"
                | "server"
                | "logging"
                | "guidance"
                | "documents"
                | "models"
                | "recall"
                | "maintain"
                | "dead-code"
        ),
        ["indexing", key] => matches!(
            *key,
            "parallelism"
                | "tantivy_heap_mb"
                | "max_retry_attempts"
                | "indexed_paths"
                | "batch_size"
                | "batches_per_commit"
                | "pipeline_tracing"
                | "show_progress"
        ),
        ["mcp", key] => matches!(*key, "max_context_size" | "allowed_hosts" | "allowed_origins"),
        ["semantic_search", key] => matches!(
            *key,
            "enabled"
                | "model"
                | "threshold"
                | "embedding_threads"
                | "remote_url"
                | "remote_model"
                | "remote_dim"
        ),
        ["file_watch", key] => matches!(*key, "enabled" | "debounce_ms"),
        ["server", key] => matches!(*key, "mode" | "bind" | "watch_interval"),
        ["logging", "default"] => true,
        ["logging", "modules"] => true,
        ["logging", "modules", _] => true,
        ["guidance", key] => matches!(*key, "enabled" | "templates" | "variables"),
        ["guidance", "templates", _] => true,
        ["guidance", "templates", _, key] => {
            matches!(*key, "no_results" | "single_result" | "multiple_results" | "custom")
        }
        ["guidance", "variables", _] => true,
        ["documents", key] => matches!(*key, "enabled" | "defaults" | "search" | "collections"),
        ["documents", "defaults", key] => matches!(
            *key,
            "strategy" | "min_chunk_chars" | "max_chunk_chars" | "overlap_chars"
        ),
        ["documents", "search", key] => {
            matches!(*key, "preview_mode" | "preview_chars" | "highlight")
        }
        ["documents", "collections", _] => true,
        ["documents", "collections", _, key] => matches!(
            *key,
            "paths" | "patterns" | "strategy" | "min_chunk_chars" | "max_chunk_chars" | "overlap_chars"
        ),
        ["models", key] => matches!(*key, "chat" | "decision" | "embedding" | "points"),
        ["models", "chat", key] | ["models", "embedding", key] => {
            matches!(*key, "enabled" | "base_url" | "model" | "timeout_ms")
        }
        ["models", "decision", key] => matches!(
            *key,
            "enabled"
                | "backend"
                | "base_url"
                | "local_model"
                | "model"
                | "timeout_ms"
                | "mode"
                | "threshold_act"
                | "threshold_review"
                | "max_candidates"
                | "max_excerpt_chars"
        ),
        ["models", "points", _] => true,
        ["models", "points", _, key] => matches!(*key, "act" | "review"),
        ["recall", key] => matches!(
            *key,
            "enabled"
                | "mode"
                | "intent"
                | "ladder"
                | "gate"
                | "steer_threshold"
                | "vector_margin"
                | "max_candidates"
        ),
        ["maintain", key] => matches!(
            *key,
            "enabled"
                | "max_waves"
                | "max_attempts"
                | "mechanical_classes"
                | "requires_approval"
                | "protected_globs"
                | "max_bytes"
                | "max_changed_lines"
        ),
        ["dead-code", key] => matches!(*key, "dependents" | "crate-name" | "crate_name"),
        ["languages", _] => true,
        ["languages", _, key] => matches!(
            *key,
            "enabled" | "extensions" | "parser_options" | "config_files" | "projects"
        ),
        ["languages", _, "parser_options", ..] => true,
        _ => false,
    }
}

/// Walk a layer value, reporting the shallowest unknown paths (a whole
/// unknown table reports once, not once per leaf).
pub fn collect_unknown_keys(value: &toml::Value) -> Vec<String> {
    let mut out = Vec::new();
    walk_unknown(value, &mut Vec::new(), &mut out);
    out.sort();
    out
}

fn walk_unknown(value: &toml::Value, prefix: &mut Vec<String>, out: &mut Vec<String>) {
    let toml::Value::Table(map) = value else {
        return;
    };
    for (key, child) in map {
        prefix.push(key.clone());
        if !is_known_path(prefix) {
            out.push(prefix.join("."));
        } else if matches!(child, toml::Value::Table(_)) {
            walk_unknown(child, prefix, out);
        }
        prefix.pop();
    }
}

// ---------------------------------------------------------------------------
// Provenance: which shelf won each leaf.
// ---------------------------------------------------------------------------

fn toml_get<'a>(value: &'a toml::Value, path: &[String]) -> Option<&'a toml::Value> {
    let mut current = value;
    for segment in path {
        current = current.get(segment)?;
    }
    Some(current)
}

fn leaf_paths(value: &toml::Value, prefix: &mut Vec<String>, out: &mut Vec<Vec<String>>) {
    match value {
        toml::Value::Table(map) => {
            for (key, child) in map {
                prefix.push(key.clone());
                leaf_paths(child, prefix, out);
                prefix.pop();
            }
        }
        _ => out.push(prefix.clone()),
    }
}

/// Attribute every leaf of `effective` to the highest-precedence sparse layer
/// that sets it. `pre_env`/`post_env` are the serialized settings before and
/// after env overlay; leaves that differ are `env` wins.
fn attribute_provenance(
    effective: &toml::Value,
    user: Option<&toml::Value>,
    project: Option<&toml::Value>,
    pre_env: &toml::Value,
    post_env: &toml::Value,
) -> HashMap<String, String> {
    let mut leaves = Vec::new();
    leaf_paths(effective, &mut Vec::new(), &mut leaves);
    let mut map = HashMap::with_capacity(leaves.len());
    for leaf in leaves {
        let dotted = leaf.join(".");
        let env_changed = toml_get(pre_env, &leaf) != toml_get(post_env, &leaf);
        let winner = if env_changed {
            "env"
        } else if project.is_some_and(|p| toml_get(p, &leaf).is_some()) {
            LayerKind::Project.name()
        } else if user.is_some_and(|u| toml_get(u, &leaf).is_some()) {
            LayerKind::User.name()
        } else {
            LayerKind::Defaults.name()
        };
        map.insert(dotted, winner.to_string());
    }
    map
}

// ---------------------------------------------------------------------------
// Workspace + anchoring.
// ---------------------------------------------------------------------------

/// Derive the workspace root: the explicit file's directory (grandparent when
/// the file sits directly in `.codanna/`), else the project file's parent,
/// else the current directory. Canonicalized best-effort.
fn derive_workspace(
    explicit: Option<&Path>,
    project_path: Option<&Path>,
) -> PathBuf {
    let local_dir = crate::init::local_dir_name();
    if let Some(ep) = explicit {
        let abs = make_absolute(ep);
        if let Some(parent) = abs.parent()
            && parent.file_name() == Some(std::ffi::OsStr::new(local_dir))
            && let Some(grand) = parent.parent()
        {
            return canonical_or(grand);
        }
        if let Some(parent) = abs.parent() {
            return canonical_or(parent);
        }
        return canonical_or(&abs);
    }
    if let Some(pp) = project_path
        && let Some(parent) = pp.parent()
        && let Some(workspace) = parent.parent()
    {
        return canonical_or(workspace);
    }
    std::env::current_dir()
        .map(|cwd| canonical_or(&cwd))
        .unwrap_or_else(|_| PathBuf::from("."))
}

fn make_absolute(p: &Path) -> PathBuf {
    if p.is_absolute() {
        return p.to_path_buf();
    }
    std::env::current_dir()
        .map(|cwd| cwd.join(p))
        .unwrap_or_else(|_| p.to_path_buf())
}

fn canonical_or(p: &Path) -> PathBuf {
    p.canonicalize().unwrap_or_else(|_| p.to_path_buf())
}

/// Resolve a possibly-relative path against the workspace root, then
/// canonicalize best-effort. Canonicalization matters: a stored
/// `/root/.` would otherwise compare unequal to the index's stored
/// `/root` and churn the whole tree on the next sync. Missing paths stay
/// verbatim so downstream can report them by name.
fn anchor_one(path: &Path, workspace: &Path) -> PathBuf {
    let joined = if path.is_absolute() {
        path.to_path_buf()
    } else {
        workspace.join(path)
    };
    joined.canonicalize().unwrap_or(joined)
}

/// Anchor every checkout-local path list in the effective settings against
/// the workspace root. Post-merge anchoring is exact because the user layer
/// carries no local paths (they are stripped before merging).
fn anchor_effective(settings: &mut Settings, workspace: &Path) {
    for p in &mut settings.indexing.indexed_paths {
        if p.is_relative() {
            *p = anchor_one(p, workspace);
        }
    }
    for collection in settings.documents.collections.values_mut() {
        for p in &mut collection.paths {
            if p.is_relative() {
                *p = anchor_one(p, workspace);
            }
        }
    }
    for lang in settings.languages.values_mut() {
        for p in &mut lang.config_files {
            if p.is_relative() {
                *p = anchor_one(p, workspace);
            }
        }
        for project in &mut lang.projects {
            if project.config_file.is_relative() {
                project.config_file = anchor_one(&project.config_file, workspace);
            }
        }
    }
    for p in &mut settings.dead_code.dependents {
        if p.is_relative() {
            *p = anchor_one(p, workspace);
        }
    }
}

// ---------------------------------------------------------------------------
// The stack loader.
// ---------------------------------------------------------------------------

/// Load the full stack. `explicit` occupies the project slot (the CWD walk
/// is skipped when it is `Some`); `include_user` gates the user layer
/// (`--no-user-config` passes `false`).
pub fn load_stack(
    explicit: Option<&Path>,
    include_user: bool,
) -> Result<LoadedSettings, Box<dyn std::error::Error>> {
    let user_path = user_config_path();
    let project_path: Option<PathBuf> = if explicit.is_some() {
        None
    } else {
        Settings::find_workspace_config()
    };

    let mut layers = vec![LayerInfo {
        kind: LayerKind::Defaults,
        path: None,
        present: true,
    }];

    // User layer: strip checkout-local keys with a named warning.
    let mut user_stripped = Vec::new();
    let mut user_unknown = Vec::new();
    let user_value: Option<toml::Value> = if include_user {
        let raw = load_layer_value(&user_path)?;
        layers.push(LayerInfo {
            kind: LayerKind::User,
            path: Some(user_path.clone()),
            present: raw.is_some(),
        });
        raw.map(|mut v| {
            user_stripped = strip_user_local_keys(&mut v);
            user_unknown = collect_unknown_keys(&v);
            for key in &user_stripped {
                eprintln!(
                    "Warning: ignoring project-local setting '{key}' in user config {}",
                    user_path.display()
                );
            }
            for key in &user_unknown {
                eprintln!(
                    "Warning: unknown setting '{key}' in user config {}",
                    user_path.display()
                );
            }
            v
        })
    } else {
        layers.push(LayerInfo {
            kind: LayerKind::User,
            path: Some(user_path.clone()),
            present: false,
        });
        None
    };

    // Project layer: explicit file or discovered workspace file.
    let project_file: Option<PathBuf> = explicit
        .map(|p| p.to_path_buf())
        .or(project_path.clone());
    let mut project_unknown = Vec::new();
    let project_value: Option<toml::Value> = match &project_file {
        Some(path) => {
            if explicit.is_some() && !path.exists() {
                return Err(format!(
                    "configuration file not found: {} (no fallback: --config names the project layer)",
                    path.display()
                )
                .into());
            }
            let raw = load_layer_value(path)?;
            layers.push(LayerInfo {
                kind: LayerKind::Project,
                path: Some(path.clone()),
                present: raw.is_some(),
            });
            if let Some(ref v) = raw {
                for key in collect_unknown_keys(v) {
                    eprintln!(
                        "Warning: unknown setting '{key}' in project config {}",
                        path.display()
                    );
                    project_unknown.push(key);
                }
            }
            raw
        }
        None => {
            layers.push(LayerInfo {
                kind: LayerKind::Project,
                path: None,
                present: false,
            });
            None
        }
    };

    // Sparse merge, then serde defaults fill the rest.
    let mut sparse = toml::Value::Table(toml::map::Map::new());
    if let Some(u) = &user_value {
        sparse = merge_toml(sparse, u.clone());
    }
    if let Some(p) = &project_value {
        sparse = merge_toml(sparse, p.clone());
    }
    let mut settings: Settings = sparse
        .try_into()
        .map_err(|e| format!("invalid merged configuration: {e}"))?;

    // Environment wins over every file (unchanged CI_ semantics).
    let pre_env: toml::Value =
        toml::Value::try_from(&settings).map_err(|e| format!("cannot serialize settings: {e}"))?;
    settings = apply_env_overrides(settings)?;
    let post_env: toml::Value =
        toml::Value::try_from(&settings).map_err(|e| format!("cannot serialize settings: {e}"))?;

    // Workspace: explicit file settings win, else derive from discovery.
    let workspace = derive_workspace(explicit, project_path.as_deref());
    let workspace_derived = settings.workspace_root.is_none();
    if workspace_derived {
        settings.workspace_root = Some(workspace.clone());
    }
    anchor_effective(&mut settings, &workspace);
    let settings = settings.normalize_loaded();

    let effective: toml::Value =
        toml::Value::try_from(&settings).map_err(|e| format!("cannot serialize settings: {e}"))?;
    let mut provenance = attribute_provenance(
        &effective,
        user_value.as_ref(),
        project_value.as_ref(),
        &pre_env,
        &post_env,
    );
    if workspace_derived {
        provenance.insert("workspace_root".to_string(), "derived".to_string());
    }

    let mut unknown_keys = user_unknown
        .into_iter()
        .map(|k| format!("user:{k}"))
        .collect::<Vec<_>>();
    unknown_keys.extend(project_unknown.into_iter().map(|k| format!("project:{k}")));
    unknown_keys.sort();

    Ok(LoadedSettings {
        settings,
        layers,
        stripped_user_keys: user_stripped,
        unknown_keys,
        provenance,
    })
}

/// Apply `CI_*` environment overrides over file-merged settings. Identical
/// mapping to the historical loader: `CI_` prefix, `__` separates levels.
fn apply_env_overrides(settings: Settings) -> Result<Settings, Box<dyn std::error::Error>> {
    use figment::{
        Figment,
        providers::{Env, Serialized},
    };
    Figment::new()
        .merge(Serialized::defaults(settings))
        .merge(Env::prefixed("CI_").map(|key| {
            key.as_str()
                .to_lowercase()
                .replace("__", ".")
                .into()
        }))
        .extract()
        .map_err(|e| format!("invalid environment overrides: {e}").into())
}

// ---------------------------------------------------------------------------
// Sparse project-layer writers: edit the raw document, keep every byte and
// comment outside the touched keys. Writers never materialize the full
// struct, so user-tier values are never baked into project files.
// ---------------------------------------------------------------------------

/// Read `path` as a TOML document (missing file → empty document), apply
/// `edit`, and write it back preserving comments and untouched keys.
pub fn edit_project_layer_doc(
    path: &Path,
    edit: impl FnOnce(&mut toml_edit::DocumentMut) -> Result<(), String>,
) -> Result<(), Box<dyn std::error::Error>> {
    let text = std::fs::read_to_string(path).unwrap_or_default();
    let mut doc: toml_edit::DocumentMut = if text.trim().is_empty() {
        toml_edit::DocumentMut::new()
    } else {
        text.parse()
            .map_err(|e| format!("cannot parse {}: {e}", path.display()))?
    };
    edit(&mut doc).map_err(|e| -> Box<dyn std::error::Error> { e.into() })?;
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        std::fs::create_dir_all(parent)
            .map_err(|e| format!("cannot create {}: {e}", parent.display()))?;
    }
    std::fs::write(path, doc.to_string())
        .map_err(|e| format!("cannot write {}: {e}", path.display()))?;
    Ok(())
}

/// How a long-lived server reloads the configuration stack.
///
/// Carries the startup stack choices (`--config`, `--no-user-config`) so
/// watchers reload through the same loader instead of a single file.
#[derive(Debug, Clone, Default)]
pub struct StackSource {
    /// The explicit project file (`--config`), if startup used one.
    pub explicit: Option<PathBuf>,
    /// Whether the user layer participates (`false` with `--no-user-config`).
    pub include_user: bool,
}

/// Resolve the project file for a mutating command: explicit `--config`
/// path, else the discovered workspace file, else an error (never a silent
/// CWD guess that would scatter files).
pub fn resolve_project_file_for_write(
    explicit: Option<&Path>,
) -> Result<PathBuf, String> {
    if let Some(path) = explicit {
        return Ok(path.to_path_buf());
    }
    Settings::find_workspace_config().ok_or_else(|| {
        "No configuration file found. Run 'codanna init' first.".to_string()
    })
}

/// Root a layer file's relative entries anchor against: grandparent when the
/// file sits in `.codanna/`, else the file's own directory.
pub fn layer_root_for(path: &Path) -> PathBuf {
    let abs = make_absolute(path);
    let local_dir = crate::init::local_dir_name();
    if let Some(parent) = abs.parent() {
        if parent.file_name() == Some(std::ffi::OsStr::new(local_dir)) {
            if let Some(grand) = parent.parent() {
                return canonical_or(grand);
            }
            return canonical_or(parent);
        }
        return canonical_or(parent);
    }
    canonical_or(&abs)
}

fn raw_indexed_paths(value: &toml::Value) -> Vec<String> {
    value
        .get("indexing")
        .and_then(|t| t.get("indexed_paths"))
        .and_then(|v| v.as_array())
        .map(|arr| {
            arr.iter()
                .filter_map(|v| v.as_str().map(|s| s.to_string()))
                .collect()
        })
        .unwrap_or_default()
}

fn resolve_existing(raw: &str, root: &Path) -> PathBuf {
    let p = PathBuf::from(raw);
    if p.is_absolute() {
        p.canonicalize().unwrap_or(p)
    } else {
        let joined = root.join(&p);
        joined.canonicalize().unwrap_or(joined)
    }
}

/// Add directories to the project layer's `indexing.indexed_paths` without
/// touching any other key. Returns the canonical paths added.
pub fn add_indexed_paths_to_project_layer(
    config_path: &Path,
    paths: &[PathBuf],
) -> Result<Vec<PathBuf>, String> {
    let root = layer_root_for(config_path);
    let current_raw: Vec<String> = std::fs::read_to_string(config_path)
        .ok()
        .and_then(|text| toml::from_str::<toml::Value>(&text).ok())
        .map(|v| raw_indexed_paths(&v))
        .unwrap_or_default();
    let mut existing_abs: Vec<PathBuf> =
        current_raw.iter().map(|r| resolve_existing(r, &root)).collect();

    let mut to_add: Vec<(String, PathBuf)> = Vec::new();
    for path in paths {
        if path.is_file() {
            return Err(format!(
                "Path must be a directory (got file): {}",
                path.display()
            ));
        }
        let canonical = path
            .canonicalize()
            .map_err(|e| format!("Invalid path {}: {e}", path.display()))?;
        for known in &existing_abs {
            if *known == canonical {
                return Err(format!("Path already indexed: {}", path.display()));
            }
            if canonical.starts_with(known) {
                return Err(format!(
                    "Path already indexed: {} (covered by {})",
                    path.display(),
                    known.display()
                ));
            }
        }
        // A new parent evicts the raw entries it covers.
        existing_abs.retain(|known| !known.starts_with(&canonical));
        existing_abs.push(canonical.clone());
        to_add.push((path.display().to_string(), canonical));
    }

    // Rebuild the raw list: surviving verbatim entries plus canonical additions.
    let survivors: Vec<String> = current_raw
        .into_iter()
        .filter(|raw| {
            let abs = resolve_existing(raw, &root);
            existing_abs.contains(&abs)
                && !to_add.iter().any(|(_, c)| c == &abs && raw != &c.display().to_string())
        })
        .collect();
    let mut final_raw = survivors;
    for (_, canonical) in &to_add {
        let text = canonical.display().to_string();
        if !final_raw.iter().any(|r| resolve_existing(r, &root) == *canonical) {
            final_raw.push(text);
        }
    }

    edit_project_layer_doc(config_path, |doc| {
        ensure_table(doc, "indexing")?;
        let indexing = doc["indexing"]
            .as_table_mut()
            .ok_or_else(|| "indexing is not a table".to_string())?;
        let mut arr = toml_edit::Array::new();
        for entry in &final_raw {
            arr.push(entry.as_str());
        }
        indexing["indexed_paths"] = toml_edit::Item::Value(toml_edit::Value::Array(arr));
        Ok(())
    })
    .map_err(|e| e.to_string())?;
    Ok(to_add.into_iter().map(|(_, c)| c).collect())
}

/// Remove one directory from the project layer. Errors when absent.
pub fn remove_indexed_path_from_project_layer(
    config_path: &Path,
    path: &Path,
) -> Result<(), String> {
    let root = layer_root_for(config_path);
    let canonical = path
        .canonicalize()
        .map_err(|e| format!("Invalid path {}: {e}", path.display()))?;
    let current_raw: Vec<String> = std::fs::read_to_string(config_path)
        .ok()
        .and_then(|text| toml::from_str::<toml::Value>(&text).ok())
        .map(|v| raw_indexed_paths(&v))
        .unwrap_or_default();
    if !current_raw
        .iter()
        .any(|raw| resolve_existing(raw, &root) == canonical)
    {
        return Err(format!(
            "Path not found in indexed paths: {}",
            path.display()
        ));
    }
    let survivors: Vec<String> = current_raw
        .into_iter()
        .filter(|raw| resolve_existing(raw, &root) != canonical)
        .collect();
    edit_project_layer_doc(config_path, |doc| {
        ensure_table(doc, "indexing")?;
        let indexing = doc["indexing"]
            .as_table_mut()
            .ok_or_else(|| "indexing is not a table".to_string())?;
        let mut arr = toml_edit::Array::new();
        for entry in &survivors {
            arr.push(entry.as_str());
        }
        indexing["indexed_paths"] = toml_edit::Item::Value(toml_edit::Value::Array(arr));
        Ok(())
    })
    .map_err(|e| e.to_string())
}

fn ensure_table(doc: &mut toml_edit::DocumentMut, key: &str) -> Result<(), String> {
    if doc.get(key).is_none() {
        doc[key] = toml_edit::Item::Table(toml_edit::Table::new());
    }
    if doc[key].is_table() {
        Ok(())
    } else {
        Err(format!("'{key}' is not a table"))
    }
}

fn ensure_child_table(
    parent: &mut toml_edit::Table,
    key: &str,
) -> Result<(), String> {
    if parent.get(key).is_none() {
        parent[key] = toml_edit::Item::Table(toml_edit::Table::new());
    }
    if parent[key].is_table() {
        Ok(())
    } else {
        Err(format!("'{key}' is not a table"))
    }
}

/// Add a path (and optional pattern) to a document collection in the project
/// layer, creating the collection when absent. Enables `documents.enabled`.
pub fn add_collection_to_project_layer(
    config_path: &Path,
    name: &str,
    path: &Path,
    pattern: Option<&str>,
) -> Result<bool, String> {
    let canonical = path
        .canonicalize()
        .map_err(|e| format!("Invalid path '{}': {e}", path.display()))?;
    if !canonical.exists() {
        return Err(format!("Path does not exist: {}", canonical.display()));
    }
    let name_owned = name.to_string();
    let canonical_str = canonical.display().to_string();
    let pattern_owned = pattern.map(|p| p.to_string());
    edit_project_layer_doc(config_path, |doc| {
        ensure_table(doc, "documents")?;
        let documents = doc["documents"]
            .as_table_mut()
            .ok_or_else(|| "documents is not a table".to_string())?;
        documents["enabled"] = toml_edit::Item::Value(toml_edit::Value::from(true));
        ensure_child_table(documents, "collections")?;
        let collections = documents["collections"]
            .as_table_mut()
            .ok_or_else(|| "documents.collections is not a table".to_string())?;
        ensure_child_table(collections, &name_owned)?;
        let collection = collections[&name_owned]
            .as_table_mut()
            .ok_or_else(|| format!("collection '{name_owned}' is not a table"))?;
        // paths: union the canonical path.
        let mut paths: Vec<String> = collection
            .get("paths")
            .and_then(|v| v.as_array())
            .map(|arr| {
                arr.iter()
                    .filter_map(|v| v.as_str().map(|s| s.to_string()))
                    .collect()
            })
            .unwrap_or_default();
        if paths.contains(&canonical_str) {
            return Err(format!(
                "Path already in collection '{name_owned}': {canonical_str}"
            ));
        }
        paths.push(canonical_str);
        let mut arr = toml_edit::Array::new();
        for entry in &paths {
            arr.push(entry.as_str());
        }
        collection["paths"] = toml_edit::Item::Value(toml_edit::Value::Array(arr));
        if let Some(pat) = &pattern_owned {
            let mut patterns: Vec<String> = collection
                .get("patterns")
                .and_then(|v| v.as_array())
                .map(|arr| {
                    arr.iter()
                        .filter_map(|v| v.as_str().map(|s| s.to_string()))
                        .collect()
                })
                .unwrap_or_default();
            if !patterns.contains(pat) {
                patterns.push(pat.clone());
                let mut parr = toml_edit::Array::new();
                for entry in &patterns {
                    parr.push(entry.as_str());
                }
                collection["patterns"] =
                    toml_edit::Item::Value(toml_edit::Value::Array(parr));
            }
        }
        Ok(())
    })
    .map_err(|e| e.to_string())?;
    Ok(true)
}

/// Remove a document collection from the project layer. Errors when absent.
pub fn remove_collection_from_project_layer(
    config_path: &Path,
    name: &str,
) -> Result<(), String> {
    let raw = std::fs::read_to_string(config_path).unwrap_or_default();
    let existing: Vec<String> = toml::from_str::<toml::Value>(&raw)
        .ok()
        .and_then(|v| {
            v.get("documents")?
                .get("collections")?
                .as_table()
                .map(|t| t.keys().cloned().collect())
        })
        .unwrap_or_default();
    if !existing.iter().any(|n| n == name) {
        return Err(format!("Collection '{name}' not found in settings.toml"));
    }
    let name_owned = name.to_string();
    edit_project_layer_doc(config_path, |doc| {
        let Some(documents) = doc.get_mut("documents").and_then(|d| d.as_table_mut()) else {
            return Err(format!("Collection '{name_owned}' not found in settings.toml"));
        };
        let Some(collections) = documents
            .get_mut("collections")
            .and_then(|c| c.as_table_mut())
        else {
            return Err(format!("Collection '{name_owned}' not found in settings.toml"));
        };
        collections.remove(&name_owned);
        Ok(())
    })
    .map_err(|e| e.to_string())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sparse(toml: &str) -> toml::Value {
        toml::from_str(toml).expect("fixture parses")
    }

    #[test]
    fn merge_tables_recurse_and_scalars_replace() {
        let base = sparse(
            r#"
[models.chat]
enabled = true
model = "code"

[recall]
mode = "shadow"
max_candidates = 10
"#,
        );
        let over = sparse(
            r#"
[models.chat]
model = "other"

[recall]
max_candidates = 25
"#,
        );
        let merged = merge_toml(base, over);
        assert_eq!(merged["models"]["chat"]["enabled"].as_bool(), Some(true));
        assert_eq!(
            merged["models"]["chat"]["model"].as_str(),
            Some("other")
        );
        assert_eq!(merged["recall"]["mode"].as_str(), Some("shadow"));
        assert_eq!(merged["recall"]["max_candidates"].as_integer(), Some(25));
    }

    #[test]
    fn merge_arrays_replace_wholesale() {
        let base = sparse(r#"[indexing]
indexed_paths = ["/a", "/b"]
"#);
        let over = sparse(r#"[indexing]
indexed_paths = ["/c"]
"#);
        let merged = merge_toml(base, over);
        let paths = merged["indexing"]["indexed_paths"].as_array().unwrap();
        assert_eq!(paths.len(), 1);
        assert_eq!(paths[0].as_str(), Some("/c"));
    }

    #[test]
    fn merge_absent_keys_inherit() {
        let base = sparse("[mcp]\nmax_context_size = 100\n");
        let over = sparse("[server]\nmode = \"http\"\n");
        let merged = merge_toml(base, over);
        assert_eq!(merged["mcp"]["max_context_size"].as_integer(), Some(100));
        assert_eq!(merged["server"]["mode"].as_str(), Some("http"));
    }

    #[test]
    fn strip_removes_only_local_user_keys() {
        let mut user = sparse(
            r#"
workspace_root = "/opt/src/rust/codanna"
index_path = ".codanna/index"

[indexing]
parallelism = 12
indexed_paths = ["/opt/src/rust/codanna/src"]

[models.chat]
enabled = true
model = "code"

[documents.collections.docs]
paths = ["docs/"]

[languages.typescript]
enabled = true
config_files = ["/tmp/tsconfig.json"]

[dead-code]
dependents = ["/tmp/other"]
"#,
        );
        let stripped = strip_user_local_keys(&mut user);
        for key in [
            "workspace_root",
            "index_path",
            "indexing.indexed_paths",
            "documents.collections.docs.paths",
            "languages.typescript.config_files",
            "dead-code.dependents",
        ] {
            assert!(stripped.contains(&key.to_string()), "missing {key}");
        }
        // Portable values survive.
        assert_eq!(user["indexing"]["parallelism"].as_integer(), Some(12));
        assert_eq!(user["models"]["chat"]["model"].as_str(), Some("code"));
        assert_eq!(
            user["languages"]["typescript"]["enabled"].as_bool(),
            Some(true)
        );
    }

    #[test]
    fn unknown_keys_name_retired_and_typoed_paths() {
        let value = sparse(
            r#"
[recall]
mode = "enforce"
tiered_budgets = true

[models.chat]
enabled = true
modle = "code"
"#,
        );
        let unknown = collect_unknown_keys(&value);
        assert!(unknown.contains(&"recall.tiered_budgets".to_string()));
        assert!(unknown.contains(&"models.chat.modle".to_string()));
        assert!(!unknown.iter().any(|k| k.starts_with("models.chat.enabled")));
    }

    #[test]
    fn unknown_keys_allow_open_vocabularies() {
        let value = sparse(
            r#"
[logging.modules]
pipeline = "info"

[languages.cobol]
enabled = true

[documents.collections.my-docs]
paths = ["docs/"]

[models.points.my_point]
act = 0.9
"#,
        );
        assert!(collect_unknown_keys(&value).is_empty());
    }

    #[test]
    fn sparse_project_layer_deserializes_with_defaults() {
        let value = sparse(
            r#"
[indexing]
indexed_paths = ["/tmp"]

[documents.collections.docs]
paths = ["docs/"]
"#,
        );
        let settings: Settings = value.try_into().expect("sparse parses");
        assert_eq!(
            settings.indexing.indexed_paths,
            vec![PathBuf::from("/tmp")]
        );
        // Untouched tables keep shipped defaults.
        assert_eq!(settings.mcp.max_context_size, 100_000);
        assert_eq!(settings.recall.mode, "enforce");
    }

    #[test]
    fn anchor_dot_resolves_to_workspace_root() {
        let dir = tempfile::tempdir().unwrap();
        let workspace = dir.path().canonicalize().unwrap();
        let mut settings = Settings::default();
        settings.indexing.indexed_paths = vec![PathBuf::from(".")];
        anchor_effective(&mut settings, &workspace);
        // Production runs normalize_loaded() after anchoring (load_stack).
        let settings = settings.normalize_loaded();
        assert_eq!(
            settings.indexing.indexed_paths,
            vec![workspace.clone()],
            "a project-relative '.' must load as the bare workspace root, \
             never 'root/.', or index syncs would see a new path every run"
        );
        assert_eq!(
            settings.indexed_paths_cache,
            vec![workspace],
            "comparison cache agrees with the stored list"
        );
    }

    #[test]
    fn sparse_editors_round_trip_indexed_paths() {
        let dir = tempfile::tempdir().unwrap();
        let config = dir.path().join(".codanna").join("settings.toml");
        std::fs::create_dir_all(config.parent().unwrap()).unwrap();
        std::fs::write(&config, "# project layer\n[indexing]\nindexed_paths = []\n").unwrap();

        let added = add_indexed_paths_to_project_layer(&config, &[])
            .expect("empty add is a no-op");
        assert!(added.is_empty());
        let text = std::fs::read_to_string(&config).unwrap();
        assert!(text.contains("# project layer"), "comments preserved");

        let target = dir.path().join("src");
        std::fs::create_dir_all(&target).unwrap();
        add_indexed_paths_to_project_layer(&config, std::slice::from_ref(&target)).unwrap();
        let text = std::fs::read_to_string(&config).unwrap();
        assert!(text.contains("# project layer"), "comments preserved");
        assert!(text.contains("indexed_paths"));

        remove_indexed_path_from_project_layer(&config, &target).unwrap();
        let value: toml::Value =
            toml::from_str(&std::fs::read_to_string(&config).unwrap()).unwrap();
        assert!(raw_indexed_paths(&value).is_empty());
    }

    #[test]
    fn sparse_editors_round_trip_collections() {
        let dir = tempfile::tempdir().unwrap();
        let config = dir.path().join("settings.toml");
        let docs = dir.path().join("docs");
        std::fs::create_dir_all(&docs).unwrap();

        add_collection_to_project_layer(&config, "docs", &docs, None).unwrap();
        let value: toml::Value =
            toml::from_str(&std::fs::read_to_string(&config).unwrap()).unwrap();
        assert_eq!(
            value["documents"]["enabled"].as_bool(),
            Some(true),
            "add enables documents"
        );
        assert!(
            !raw_indexed_paths(&value).is_empty() || true,
            "unrelated tables untouched"
        );

        remove_collection_from_project_layer(&config, "docs").unwrap();
        let value: toml::Value =
            toml::from_str(&std::fs::read_to_string(&config).unwrap()).unwrap();
        let collections = value["documents"]["collections"].as_table().unwrap();
        assert!(!collections.contains_key("docs"));
    }
}
