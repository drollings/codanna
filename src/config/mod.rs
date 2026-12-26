//! Configuration module for the codebase intelligence system.
//!
//! This module provides a layered configuration system that supports:
//! - Built-in defaults (always present)
//! - User layer (`~/.config/codanna/settings.toml`, overridable via
//!   `CODANNA_USER_CONFIG`)
//! - Project layer (`./.codanna/settings.toml`, or the `--config` file)
//! - Environment variable overrides (`CI_*`)
//! - CLI argument overrides
//!
//! Precedence climbs in that order; see [`layered`] for the merge rule
//! (tables recurse, scalars/arrays replace wholesale), the project-local
//! strip applied to the user layer, and per-key provenance.
//!
//! # Environment Variables
//!
//! Environment variables must be prefixed with `CI_` and use double underscores
//! to separate nested levels:
//! - `CI_INDEXING__PARALLELISM=8` sets `indexing.parallelism`
//! - `CI_LOGGING__DEFAULT=debug` sets `logging.default`
//! - `CI_INDEXING__INCLUDE_TESTS=false` sets `indexing.include_tests`
//!
//! For logging, use `RUST_LOG` environment variable directly (standard Rust pattern).

use figment::{
    Figment,
    providers::{Env, Format, Serialized, Toml},
};
use indexmap::IndexMap;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::path::PathBuf;

pub(crate) mod defaults;
mod init;
pub mod layered;
pub(crate) mod models;
mod paths;

use defaults::*;

pub use layered::{LayerInfo, LayerKind, LoadedSettings, StackSource};
pub use models::{
    DecisionGates, DecisionModelConfig, ModelEndpoint, ModelsConfig, PointThresholds,
};

#[derive(Debug, Deserialize, Serialize, Clone)]
pub struct Settings {
    /// Version of the configuration schema
    #[serde(default = "default_version")]
    pub version: u32,

    /// Path to the index directory
    #[serde(default = "default_index_path")]
    pub index_path: PathBuf,

    /// Workspace root directory (where .codanna is located)
    #[serde(skip_serializing_if = "Option::is_none")]
    pub workspace_root: Option<PathBuf>,

    /// Indexing configuration
    #[serde(default)]
    pub indexing: IndexingConfig,

    /// Cached canonicalized paths for fast lookups (not serialized)
    #[serde(skip)]
    pub indexed_paths_cache: Vec<PathBuf>,

    /// Language-specific settings (IndexMap preserves insertion order)
    #[serde(default)]
    pub languages: IndexMap<String, LanguageConfig>,

    /// MCP server settings
    #[serde(default)]
    pub mcp: McpConfig,

    /// Semantic search settings
    #[serde(default)]
    pub semantic_search: SemanticSearchConfig,

    /// File watching settings
    #[serde(default)]
    pub file_watch: FileWatchConfig,

    /// Server settings (stdio/http mode)
    #[serde(default)]
    pub server: ServerConfig,

    /// Logging configuration
    #[serde(default)]
    pub logging: LoggingConfig,

    /// AI guidance settings for multi-hop queries
    #[serde(default)]
    pub guidance: GuidanceConfig,

    /// Document embedding settings for RAG
    #[serde(default)]
    pub documents: crate::documents::DocumentsConfig,

    /// One endpoint record per model role. The decision record stands
    /// alone; the embedding record falls back to legacy remote keys.
    #[serde(default)]
    pub models: ModelsConfig,

    /// Recall ladder and grounding gate (participate by default, shadow until earned)
    #[serde(default)]
    pub recall: RecallConfig,

    /// Capability-tree serving gates. Every gate starts off until calibrated.
    #[serde(default)]
    pub capability_tree: CapabilityTreeConfig,

    /// Mechanical fix loop (explicit `fix` command only, never MCP)
    #[serde(default)]
    pub maintain: MaintainConfig,

    /// Dead-code report dependents (`prune --deadcode --dep …`).
    #[serde(rename = "dead-code", default)]
    pub dead_code: DeadCodeConfig,

    /// Presentation gates for Markdown/JSON diagnostics. Every gate starts
    /// off until calibrated; gate-off output bytes stay unchanged.
    #[serde(default)]
    pub presentation: PresentationConfig,
}

#[derive(Debug, Deserialize, Serialize, Clone)]
pub struct IndexingConfig {
    /// CPU cores to use for indexing (0 = auto-detect all cores)
    /// Thread counts for each stage are derived from this value
    #[serde(default = "default_parallelism")]
    pub parallelism: usize,

    /// Tantivy heap size in megabytes
    /// Controls memory usage before flushing to disk
    #[serde(default = "default_tantivy_heap_mb")]
    pub tantivy_heap_mb: usize,

    /// Maximum retry attempts for transient file system errors
    /// Handles permission delays from antivirus, SELinux, etc.
    #[serde(default = "default_max_retry_attempts")]
    pub max_retry_attempts: u32,

    /// List of directories to index
    /// This list is managed by the add-dir and remove-dir commands
    #[serde(default)]
    pub indexed_paths: Vec<PathBuf>,

    // Pipeline settings (parallel indexer)
    /// Symbols per batch before flushing to Tantivy
    #[serde(default = "default_batch_size")]
    pub batch_size: usize,

    /// Batches to accumulate before Tantivy commit
    #[serde(default = "default_batches_per_commit")]
    pub batches_per_commit: usize,

    /// Enable detailed pipeline stage tracing (timing, memory, throughput)
    /// Set logging.modules.pipeline = "info" to see output
    #[serde(default)]
    pub pipeline_tracing: bool,

    /// Show progress bars during indexing (default: true)
    #[serde(default = "default_true")]
    pub show_progress: bool,

    /// How long `explain` waits for an in-progress index operation before
    /// refusing with the distinct still-running message (milliseconds).
    /// Resource-liveness bound, not a correctness threshold: measured
    /// index-operation latencies on the calibration corpus cluster under a
    /// second, so the 30s default holds generous headroom for slow disks
    /// while capping caller latency. Tune per orchestrator without a rebuild.
    #[serde(default = "default_index_activity_wait_ms")]
    pub index_activity_wait_ms: u64,
}

/// Source layout for project resolution
/// Determines how source roots are discovered from build configuration files
#[derive(Debug, Deserialize, Serialize, Clone, Copy, PartialEq, Eq, Default)]
#[serde(rename_all = "kebab-case")]
pub enum SourceLayout {
    /// Standard JVM layout: src/main/{lang}, src/test/{lang}
    #[default]
    Jvm,
    /// Standard Kotlin Multiplatform: src/commonMain/kotlin, src/jvmMain/kotlin, etc.
    StandardKmp,
    /// Flat KMP layout (ktor-style): common/src/, jvm/src/, posix/src/
    FlatKmp,
}

/// Per-project configuration with explicit source layout
#[derive(Debug, Deserialize, Serialize, Clone)]
pub struct ProjectConfig {
    /// Path to the project configuration file (e.g., build.gradle.kts)
    pub config_file: PathBuf,

    /// Source layout for this project
    #[serde(default)]
    pub source_layout: SourceLayout,
}

#[derive(Debug, Deserialize, Serialize, Clone)]
pub struct LanguageConfig {
    /// Whether this language is enabled
    #[serde(default = "default_true")]
    pub enabled: bool,

    /// File extensions for this language
    #[serde(default)]
    pub extensions: Vec<String>,

    /// Additional parser options
    #[serde(default, skip_serializing_if = "HashMap::is_empty")]
    pub parser_options: HashMap<String, serde_json::Value>,

    /// Project configuration files to monitor (e.g., tsconfig.json, pyproject.toml)
    /// Empty by default - project resolution is opt-in
    /// For simple cases where auto-detection works
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub config_files: Vec<PathBuf>,

    /// Per-project configuration with explicit source layout
    /// Use when auto-detection fails (e.g., custom build plugins)
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub projects: Vec<ProjectConfig>,
}

#[derive(Debug, Deserialize, Serialize, Clone)]
pub struct McpConfig {
    /// Maximum context size in bytes
    #[serde(default = "default_max_context_size")]
    pub max_context_size: usize,

    /// `Host` allowlist for Streamable HTTP inbound. None ⇒ loopback-only default.
    #[serde(default)]
    pub allowed_hosts: Option<Vec<String>>,

    /// `Origin` allowlist for Streamable HTTP inbound. None ⇒ no Origin check.
    #[serde(default)]
    pub allowed_origins: Option<Vec<String>>,
}

#[derive(Debug, Deserialize, Serialize, Clone)]
pub struct SemanticSearchConfig {
    /// Enable semantic search
    #[serde(default = "default_true")]
    pub enabled: bool,

    /// Model to use for embeddings
    #[serde(default = "default_embedding_model")]
    pub model: String,

    /// Similarity threshold for search results
    #[serde(default = "default_similarity_threshold")]
    pub threshold: f32,

    /// Number of local embedding model instances and the size of the
    /// process-wide ONNX Runtime thread pool they share, so about `2N-1`
    /// threads are busy at peak (`N-1` pool threads plus the `N` workers
    /// calling into it). Clamped to `1..=available_parallelism`. Fixed at
    /// the first embedding in a process; a reload under `serve --watch`
    /// takes effect after a restart.
    #[serde(default = "default_embedding_threads")]
    pub embedding_threads: usize,

    /// Remote embedding server URL (OpenAI-compatible, e.g. http://host:8100).
    /// When set, local fastembed is bypassed and this endpoint is used instead.
    /// Overrideable via CODANNA_EMBED_URL env var.
    #[serde(default)]
    pub remote_url: Option<String>,

    /// Model name to send to the remote embedding server.
    /// Overrideable via CODANNA_EMBED_MODEL env var.
    #[serde(default)]
    pub remote_model: Option<String>,

    /// Output dimension of the remote embedding model.
    /// Required when remote_url is set. Overrideable via CODANNA_EMBED_DIM env var.
    #[serde(default)]
    pub remote_dim: Option<usize>,
    // API key: set CODANNA_EMBED_API_KEY environment variable.
    // Intentionally not a config field -- secrets must not live in shared config files.
}

#[derive(Debug, Deserialize, Serialize, Clone)]
pub struct FileWatchConfig {
    /// Enable automatic file watching for indexed files
    #[serde(default = "default_true")]
    pub enabled: bool,

    /// Debounce interval in milliseconds (default: 500ms)
    #[serde(default = "default_debounce_ms")]
    pub debounce_ms: u64,
}

#[derive(Debug, Deserialize, Serialize, Clone)]
pub struct ServerConfig {
    /// Default server mode: "stdio" or "http"
    #[serde(default = "default_server_mode")]
    pub mode: String,

    /// HTTP server bind address
    #[serde(default = "default_bind_address")]
    pub bind: String,

    /// Bearer token for the HTTP(S) MCP endpoint. When unset, the server
    /// mints a per-process token and prints it once at startup. Either way
    /// the OAuth stub never issues credentials. Also settable as
    /// `CODANNA_MCP_TOKEN`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub token: Option<String>,

    /// Watch interval for stdio mode (seconds)
    #[serde(default = "default_watch_interval")]
    pub watch_interval: u64,
}

#[derive(Debug, Deserialize, Serialize, Clone)]
pub struct LoggingConfig {
    /// Default log level for all modules
    /// Valid values: "error", "warn", "info", "debug", "trace"
    #[serde(default = "default_log_level")]
    pub default: String,

    /// Per-module log level overrides (IndexMap preserves insertion order)
    /// Example: { "tantivy" = "warn", "watcher" = "debug" }
    #[serde(default)]
    pub modules: IndexMap<String, String>,
}

impl Default for LoggingConfig {
    fn default() -> Self {
        Self {
            default: default_log_level(),
            modules: default_logging_modules(),
        }
    }
}

impl LoggingConfig {
    /// Fail-closed validation: an invalid level makes `EnvFilter`
    /// construction fail, which today silently disables all logging.
    pub fn validate(&self) -> Result<(), String> {
        if !is_valid_log_level(&self.default) {
            return Err(format!(
                "logging.default must be a valid log level (got {:?}); expected one of 'error', 'warn', 'info', 'debug', 'trace'",
                self.default
            ));
        }
        for (module, level) in &self.modules {
            if !is_valid_log_level(level) {
                return Err(format!(
                    "logging.modules.{module} must be a valid log level (got {level:?}); expected one of 'error', 'warn', 'info', 'debug', 'trace'"
                ));
            }
        }
        Ok(())
    }
}

/// Levels `EnvFilter` accepts as bare directives (case-insensitive),
/// matching the documented `logging` contract.
fn is_valid_log_level(level: &str) -> bool {
    matches!(
        level.to_ascii_lowercase().as_str(),
        "error" | "warn" | "info" | "debug" | "trace"
    )
}

#[derive(Debug, Deserialize, Serialize, Clone)]
pub struct GuidanceConfig {
    /// Enable AI guidance system
    #[serde(default = "default_true")]
    pub enabled: bool,

    /// Templates for specific tools
    #[serde(default)]
    pub templates: IndexMap<String, GuidanceTemplate>,

    /// Global template variables
    #[serde(default)]
    pub variables: IndexMap<String, String>,
}

#[derive(Debug, Deserialize, Serialize, Clone)]
pub struct GuidanceTemplate {
    /// Template for no results
    #[serde(skip_serializing_if = "Option::is_none")]
    pub no_results: Option<String>,

    /// Template for single result
    #[serde(skip_serializing_if = "Option::is_none")]
    pub single_result: Option<String>,

    /// Template for multiple results
    #[serde(skip_serializing_if = "Option::is_none")]
    pub multiple_results: Option<String>,

    /// Custom templates for specific count ranges
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub custom: Vec<GuidanceRange>,
}

#[derive(Debug, Deserialize, Serialize, Clone)]
pub struct GuidanceRange {
    /// Minimum count (inclusive)
    pub min: usize,
    /// Maximum count (inclusive, None = unbounded)
    pub max: Option<usize>,
    /// Template to use
    pub template: String,
}

#[derive(Debug, Deserialize, Serialize, Clone)]
pub struct RecallConfig {
    /// Master switch for intent routing, ladder, and grounding gate
    #[serde(default = "default_recall_enabled")]
    pub enabled: bool,

    /// Harness posture: `shadow` measures only, `enforce` routes and filters
    #[serde(default = "default_recall_mode")]
    pub mode: String,

    /// Route queries by closed intent table (shadow until earned)
    #[serde(default = "default_recall_flag")]
    pub intent: bool,

    /// Recall through the ordered ladder instead of single-shape search
    #[serde(default = "default_recall_flag")]
    pub ladder: bool,

    /// Apply the deterministic grounding gate to ladder hits
    #[serde(default = "default_recall_flag")]
    pub gate: bool,

    /// Deprecated no-op: hybrid serving composition was retired after
    /// both replacement and supplement modes measured negative at
    /// battery scale. Key remains parseable; the storage-level hybrid
    /// channel API (`search_hybrid`) and the name-segment supplement
    /// (`name_segment_lookup`) are unaffected.
    #[serde(default = "default_recall_hybrid_search")]
    pub hybrid_search: bool,

    /// AST member/outline navigation cue. Default preserves existing
    /// working-tree behavior; calibration may narrow or disable it.
    #[serde(default = "default_recall_syntax_navigation")]
    pub syntax_navigation: bool,

    /// Deterministic prose substantiation gate (relevant-row floor,
    /// deferred for unjudged pools). Calibrated on by default
    /// (192-cell zero-regression + judge-enabled arm); roll back with
    /// explicit `false`.
    #[serde(default = "default_recall_prose_gate")]
    pub prose_gate: bool,

    /// Orientation-route fallback to code search; default off until calibrated.
    #[serde(default = "default_recall_policy_gate")]
    pub orientation_fallback: bool,

    /// Route whole-answer overview/capability asks to the project overview
    /// card. Default on: the card documents the tool in one call; set false
    /// to keep symbol recall for those asks.
    #[serde(default = "default_recall_overview_card")]
    pub overview_card: bool,

    /// Apply the artifact-shape guard to every orientation/tour rule so
    /// concrete code questions never route to the project card; default off
    /// until calibrated.
    #[serde(default = "default_recall_policy_gate")]
    pub orientation_artifact_guard: bool,

    /// Allow interrogative-boundary focus extraction for long single-sentence
    /// preambles; default off until calibrated.
    #[serde(default = "default_recall_policy_gate")]
    pub focus_clause_interrogative: bool,

    /// Use the structural overview/capability predicate for card routing;
    /// default off until calibrated.
    #[serde(default = "default_recall_policy_gate")]
    pub overview_card_structural: bool,

    /// When both a project card and recall rows exist on the orientation
    /// route, serve one body instead of card plus related rows; default off
    /// until calibrated.
    #[serde(default = "default_recall_policy_gate")]
    pub orientation_card_single_body: bool,

    /// Use stored `is_test` attribution in scoring/ranking instead of
    /// re-deriving test/fixture status from paths and names; default off
    /// until calibrated.
    #[serde(default = "default_recall_policy_gate")]
    pub is_test_attribution: bool,

    /// Match name-supplement and subject probes by shared whole-token
    /// vocabulary forms rather than substring containment; default off until
    /// calibrated.
    #[serde(default = "default_recall_policy_gate")]
    pub name_supplement_whole_token: bool,

    /// Use the bounded existing-field name-segment supplement query instead
    /// of scanning every symbol; default off until calibrated.
    #[serde(default = "default_recall_policy_gate")]
    pub name_segment_lookup: bool,

    /// Deprecated no-op: the probe-depth experiment was retired after
    /// its calibration bracket regressed (4 fixes / 15 regressions).
    /// Key remains parseable; depth stays the legacy expression.
    #[serde(default = "default_recall_policy_gate")]
    pub explain_probe_depth: bool,

    /// Shadow-only governed analyst-probe lane: one bounded chat turn
    /// proposes probes validated verbatim against retained context and
    /// executed with bounded core reads for trace/debug telemetry only;
    /// never changes served rows, order, citations, gaps, or persistence.
    /// Default off until calibrated.
    #[serde(default = "default_recall_policy_gate")]
    pub analyst_probes_shadow: bool,

    /// Allow documentation-only synthesis over live-verified docs through
    /// the existing evidence-only composer when chat is explicitly enabled;
    /// default off until calibrated.
    #[serde(default = "default_recall_policy_gate")]
    pub doc_synthesis: bool,

    /// Use the bounded existing-field purpose lookup with a reduced live
    /// verification shortlist; default off until calibrated.
    #[serde(default = "default_recall_policy_gate")]
    pub purpose_lookup_bounded: bool,

    /// Allow purpose docs as low-precedence docs candidates beside grounded
    /// code through existing docs admission/arbitration; default off until
    /// calibrated.
    #[serde(default = "default_recall_policy_gate")]
    pub purpose_doc_supplement: bool,

    /// Ambiguity steering to a sole definition candidate; default off
    /// until calibrated.
    #[serde(default = "default_recall_policy_gate")]
    pub ambiguity_steering: bool,

    /// Conceptual-target test/fixture/field demotion feature; default off
    /// until calibrated.
    #[serde(default = "default_recall_policy_gate")]
    pub conceptual_demotion: bool,

    /// Deprecated no-op: the unanswerable serving cap was retired
    /// after its calibration bracket regressed. Key remains parseable.
    #[serde(default = "default_recall_policy_gate")]
    pub unanswerable_cap: bool,

    /// Unresolved explicit references with no witness cap served leads;
    /// calibrated on by default. Roll back with explicit `false`.
    #[serde(default = "default_recall_absent_subject_admission")]
    pub absent_subject_admission: bool,

    /// False-premise/absent-technology asks emit a premise gap and cap
    /// leads. Calibrated on by default (192-cell zero-regression);
    /// roll back with explicit `false`.
    #[serde(default = "default_recall_premise_admission")]
    pub premise_admission: bool,

    /// Deprecated no-op: seed-only hybrid composition retired with
    /// `hybrid_search`. Key remains parseable.
    #[serde(default = "default_recall_policy_gate")]
    pub hybrid_seed_only: bool,

    /// Dominant-file late rank stage for conceptual pools; default off
    /// until calibrated.
    #[serde(default = "default_recall_policy_gate")]
    pub dominant_file_boost: bool,

    /// Deprecated no-op: the per-file serving cap was retired
    /// unproven at battery scale. Key remains parseable.
    #[serde(default = "default_recall_policy_gate")]
    pub per_file_cap: bool,

    /// Plain cluster-concentration late stage, appended after the
    /// subject-max stage when both are on (two-stage ordering).
    /// Calibrated net-positive at 192 cells (Top1 gain, one sub-score
    /// regression question); disable to roll back to subject-only.
    #[serde(default = "default_recall_cluster_boost")]
    pub cluster_boost: bool,

    /// Deprecated no-op: the cluster prefix stage was retired (fits
    /// compose in explicit mid/late slots only). Key remains parseable
    /// for existing settings files.
    #[serde(default = "default_recall_policy_gate")]
    pub cluster_prefix: bool,

    /// Deprecated no-op: grounded-mate cluster variant retired after
    /// calibration rejection. Key remains parseable.
    #[serde(default = "default_recall_policy_gate")]
    pub cluster_grounded: bool,

    /// Deprecated no-op: guarded cluster modifier retired with the
    /// variant cluster stages. Key remains parseable.
    #[serde(default = "default_recall_policy_gate")]
    pub cluster_guarded: bool,

    /// Deprecated no-op: graph-walk cluster stage retired after
    /// calibration rejection. Key remains parseable.
    #[serde(default = "default_recall_policy_gate")]
    pub cluster_rwr: bool,

    /// Cluster fit inserted mid-key (after grounded-atoms stage).
    /// Calibrated net-positive on top of the subject/plain late
    /// stages (192-cell A/B: Top1 gain, one sub-score regression
    /// question); disable to roll back to late-only ordering.
    #[serde(default = "default_recall_cluster_mid")]
    pub cluster_mid: bool,

    /// Subject-cluster late stage: credit only rows tied at the
    /// pool-maximum structured subject-match count, with mates counted
    /// at the same bar. Calibrated zero-regression (192-cell A/B);
    /// disable with `cluster_subject = false` to roll back.
    #[serde(default = "default_recall_cluster_subject")]
    pub cluster_subject: bool,

    /// Wire the bounded targeted-acquisition probe for eligible thin
    /// conceptual/unknown pools; default off until calibrated.
    #[serde(default = "default_recall_policy_gate")]
    pub targeted_acquisition: bool,

    /// Leg-agreement concentration late stage (files where multiple
    /// recall legs landed rows); default off until calibrated.
    #[serde(default = "default_recall_policy_gate")]
    pub leg_agreement: bool,

    /// Deprecated no-op: retired with the graph-walk cluster stage.
    /// Key remains parseable.
    #[serde(default = "default_recall_policy_gate")]
    pub cluster_rwr2: bool,

    /// Deprecated no-op: hybrid seed rescue was retired (never fired
    /// in calibration and overlapped the hybrid supplement path).
    /// Key remains parseable.
    #[serde(default = "default_recall_policy_gate")]
    pub hybrid_rescue: bool,

    /// Generated domain-taxonomy funnel witness (sidecar built at
    /// index time). Calibrated zero-regression (192-cell A/B);
    /// absent sidecar falls back to flat domain matching.
    #[serde(default = "default_recall_domain_funnel")]
    pub domain_funnel: bool,

    /// Widen refiner edge enrichment to the whole pool (off: top-3
    /// rows only); calibrated on by default. Roll back with explicit
    /// `false`.
    #[serde(default = "default_recall_enrich_all_edges")]
    pub enrich_all_edges: bool,

    /// Deprecated no-op: operation fan-out was retired after tying
    /// inert at 192 cells. Key remains parseable; the shared
    /// relation-lane acquisition owner stays for graph expansion.
    #[serde(default = "default_recall_policy_gate")]
    pub operation_fanout: bool,

    /// Deprecated no-op: the bounded drill-down loop was retired
    /// after both the wide-first and baseline-preserving designs
    /// measured inert at 192 cells (zero scored fixes). Key remains
    /// parseable; `--rounds` is accepted and ignored.
    #[serde(default = "default_recall_explain_loop")]
    pub explain_loop: bool,

    /// Deprecated no-op: the wide-first-only calibration selector was
    /// retired with wide-first acquisition. Key remains parseable for
    /// existing settings files and no longer enables anything.
    #[serde(default = "default_recall_explain_loop_wide_only")]
    pub explain_loop_wide_only: bool,

    /// Deprecated no-op: the capability/comment tree lane, sidecar,
    /// and sync path were retired after measuring negative (0
    /// acceptable lane candidates; 0 fixes / 6 rank regressions at
    /// 192 cells). Key remains parseable for existing settings files
    /// and no longer enables anything; capability discovery stays on
    /// the docs tree, taxonomy, purpose metadata, and code recall.
    #[serde(default = "default_recall_capability_tree")]
    pub capability_tree: bool,

    /// Concise Markdown presentation policy for `explain` (primary
    /// emphasis, clean compact rows, bounded code/docs/relationships);
    /// JSON is unaffected. On by default after presentation
    /// calibration; set false for the legacy Markdown shapes.
    #[serde(default = "default_recall_concise_markdown")]
    pub concise_markdown: bool,

    /// Deprecated no-op (retired with the drill-down loop); key
    /// remains parseable.
    #[serde(default = "default_recall_explain_max_rounds")]
    pub explain_max_rounds: usize,

    /// Deprecated no-op (retired with the drill-down loop); key
    /// remains parseable.
    #[serde(default = "default_recall_explain_round_chars")]
    pub explain_round_chars: usize,

    /// Steering confidence bar; pre-registered, earned in calibration
    #[serde(default = "default_recall_steer_threshold")]
    pub steer_threshold: f32,

    /// Relative vector margin below the best vector hit; tuned in calibration
    #[serde(default = "default_recall_vector_margin")]
    pub vector_margin: f32,

    /// Max candidates judged or gated per call; rest pass unjudged
    #[serde(default = "default_recall_max_candidates")]
    pub max_candidates: usize,

    /// Emit JSONL recall-flow diagnostics to stderr (CLI --debug only)
    #[serde(skip)]
    pub debug_flow: bool,
}

impl Default for Settings {
    fn default() -> Self {
        Self {
            version: default_version(),
            index_path: default_index_path(),
            workspace_root: None,
            indexing: IndexingConfig::default(),
            indexed_paths_cache: Vec::new(),
            languages: generate_language_defaults(), // Now uses registry
            mcp: McpConfig::default(),
            semantic_search: SemanticSearchConfig::default(),
            file_watch: FileWatchConfig::default(),
            server: ServerConfig::default(),
            logging: LoggingConfig::default(),
            guidance: GuidanceConfig::default(),
            documents: crate::documents::DocumentsConfig::default(),
            models: ModelsConfig::default(),
            recall: RecallConfig::default(),
            capability_tree: CapabilityTreeConfig::default(),
            maintain: MaintainConfig::default(),
            dead_code: DeadCodeConfig::default(),
            presentation: PresentationConfig::default(),
        }
    }
}

impl Default for IndexingConfig {
    fn default() -> Self {
        Self {
            parallelism: default_parallelism(),
            tantivy_heap_mb: default_tantivy_heap_mb(),
            max_retry_attempts: default_max_retry_attempts(),
            indexed_paths: Vec::new(),
            batch_size: default_batch_size(),
            batches_per_commit: default_batches_per_commit(),
            pipeline_tracing: false,
            show_progress: true,
            index_activity_wait_ms: default_index_activity_wait_ms(),
        }
    }
}

impl IndexingConfig {
    /// Fail-closed validation: a heap below tantivy's documented arena
    /// floor fails writer construction at index time, so refuse at load.
    pub fn validate(&self) -> Result<(), String> {
        // Tantivy refuses a per-thread memory arena below 15MB
        // (MEMORY_BUDGET_NUM_BYTES_MIN); our single-threaded writer passes
        // `tantivy_heap_mb` megabytes straight through.
        if self.tantivy_heap_mb < 15 {
            return Err(format!(
                "indexing.tantivy_heap_mb out of range (got {}); need at least 15 (tantivy's 15MB minimum arena)",
                self.tantivy_heap_mb
            ));
        }
        Ok(())
    }
}

impl Default for McpConfig {
    fn default() -> Self {
        Self {
            max_context_size: default_max_context_size(),
            allowed_hosts: None,
            allowed_origins: None,
        }
    }
}

impl McpConfig {
    /// Fail-closed validation: a zero context budget silently empties
    /// every served payload.
    pub fn validate(&self) -> Result<(), String> {
        if self.max_context_size == 0 {
            return Err(format!(
                "mcp.max_context_size must be greater than zero (got {})",
                self.max_context_size
            ));
        }
        Ok(())
    }
}

impl Default for SemanticSearchConfig {
    fn default() -> Self {
        Self {
            enabled: true, // Enabled by default for better code intelligence
            model: default_embedding_model(),
            threshold: default_similarity_threshold(),
            embedding_threads: default_embedding_threads(),
            remote_url: None,
            remote_model: None,
            remote_dim: None,
        }
    }
}

impl SemanticSearchConfig {
    /// Fail-closed validation; inert when disabled.
    pub fn validate(&self) -> Result<(), String> {
        if !self.enabled {
            return Ok(());
        }
        if !(0.0..=1.0).contains(&self.threshold) {
            return Err(format!(
                "semantic_search.threshold out of range (got {}); need a value in [0, 1]",
                self.threshold
            ));
        }
        Ok(())
    }
}

impl Default for FileWatchConfig {
    fn default() -> Self {
        Self {
            enabled: true, // Default to enabled for better user experience
            debounce_ms: default_debounce_ms(),
        }
    }
}

/// Retired capability-tree configuration, kept parseable as a
/// deprecated no-op (see `RecallConfig::capability_tree`).
#[derive(Debug, Deserialize, Serialize, Clone)]
pub struct CapabilityTreeConfig {
    /// Deprecated no-op: keyed capability-tree lookup was retired
    /// with the lane itself.
    #[serde(default = "default_capability_tree_gate")]
    pub keyed_lookup: bool,
}

impl Default for CapabilityTreeConfig {
    fn default() -> Self {
        Self {
            keyed_lookup: default_capability_tree_gate(),
        }
    }
}

/// Presentation gates for the shared Markdown/JSON renderer. Calibrated
/// defaults are on only where a recorded same-index calibration passed
/// every bar; the legacy bytes remain available by disabling the gate.
#[derive(Debug, Deserialize, Serialize, Clone, Copy, PartialEq, Eq)]
pub struct PresentationConfig {
    /// Inline bounded caveats for unresolved references, missing
    /// definitions without a qualifying answer, and absent/premise gaps.
    /// Calibrated on by default; roll back with explicit `false`.
    #[serde(default = "default_presentation_inline_absence_gap")]
    pub inline_absence_gap: bool,
    /// Show actionable `symbol_id` and kind/signature distinguishers on
    /// ambiguity candidate lines. Calibrated on by default; roll back
    /// with explicit `false`.
    #[serde(default = "default_presentation_ambiguous_identity")]
    pub ambiguous_identity: bool,
    /// Close or drop incomplete code fences after card budget truncation.
    #[serde(default = "default_presentation_flag")]
    pub card_closed_fences: bool,
    /// Compact default JSON audit projection; full audit under `--trace`.
    #[serde(default = "default_presentation_compact_audit_json")]
    pub compact_audit_json: bool,
    /// Add docs admission diagnostics (`heading_hit`, `heading_focus`) to
    /// JSON documentation sections.
    #[serde(default = "default_presentation_docs_admission_diagnostics")]
    pub docs_admission_diagnostics: bool,
    /// Concise Markdown suppresses judge-irrelevant Related code rows when
    /// documentation leads and maximally qualifies.
    #[serde(default = "default_presentation_flag")]
    pub docs_lead_suppresses_related: bool,
}

impl Default for PresentationConfig {
    fn default() -> Self {
        Self {
            inline_absence_gap: default_presentation_inline_absence_gap(),
            ambiguous_identity: default_presentation_ambiguous_identity(),
            card_closed_fences: default_presentation_flag(),
            compact_audit_json: default_presentation_compact_audit_json(),
            docs_admission_diagnostics: default_presentation_docs_admission_diagnostics(),
            docs_lead_suppresses_related: default_presentation_flag(),
        }
    }
}

impl Default for RecallConfig {
    fn default() -> Self {
        Self {
            enabled: default_recall_enabled(),
            mode: default_recall_mode(),
            intent: default_recall_flag(),
            ladder: default_recall_flag(),
            gate: default_recall_flag(),
            hybrid_search: default_recall_hybrid_search(),
            syntax_navigation: default_recall_syntax_navigation(),
            prose_gate: default_recall_prose_gate(),
            orientation_fallback: default_recall_policy_gate(),
            overview_card: default_recall_overview_card(),
            orientation_artifact_guard: default_recall_policy_gate(),
            focus_clause_interrogative: default_recall_policy_gate(),
            overview_card_structural: default_recall_policy_gate(),
            orientation_card_single_body: default_recall_policy_gate(),
            is_test_attribution: default_recall_policy_gate(),
            name_supplement_whole_token: default_recall_policy_gate(),
            name_segment_lookup: default_recall_policy_gate(),
            explain_probe_depth: default_recall_policy_gate(),
            analyst_probes_shadow: default_recall_policy_gate(),
            doc_synthesis: default_recall_policy_gate(),
            purpose_lookup_bounded: default_recall_policy_gate(),
            purpose_doc_supplement: default_recall_policy_gate(),
            ambiguity_steering: default_recall_policy_gate(),
            conceptual_demotion: default_recall_policy_gate(),
            unanswerable_cap: default_recall_policy_gate(),
            absent_subject_admission: default_recall_absent_subject_admission(),
            premise_admission: default_recall_premise_admission(),
            hybrid_seed_only: default_recall_policy_gate(),
            dominant_file_boost: default_recall_policy_gate(),
            per_file_cap: default_recall_policy_gate(),
            cluster_boost: default_recall_cluster_boost(),
            cluster_prefix: default_recall_policy_gate(),
            cluster_grounded: default_recall_policy_gate(),
            cluster_guarded: default_recall_policy_gate(),
            cluster_rwr: default_recall_policy_gate(),
            cluster_mid: default_recall_cluster_mid(),
            cluster_subject: default_recall_cluster_subject(),
            targeted_acquisition: default_recall_policy_gate(),
            leg_agreement: default_recall_policy_gate(),
            cluster_rwr2: default_recall_policy_gate(),
            hybrid_rescue: default_recall_policy_gate(),
            domain_funnel: default_recall_domain_funnel(),
            enrich_all_edges: default_recall_enrich_all_edges(),
            operation_fanout: default_recall_policy_gate(),
            explain_loop: default_recall_explain_loop(),
            explain_loop_wide_only: default_recall_explain_loop_wide_only(),
            capability_tree: default_recall_capability_tree(),
            concise_markdown: default_recall_concise_markdown(),
            explain_max_rounds: default_recall_explain_max_rounds(),
            explain_round_chars: default_recall_explain_round_chars(),
            steer_threshold: default_recall_steer_threshold(),
            vector_margin: default_recall_vector_margin(),
            max_candidates: default_recall_max_candidates(),
            debug_flow: false,
        }
    }
}

impl Default for MaintainConfig {
    fn default() -> Self {
        Self {
            enabled: default_maintain_enabled(),
            max_waves: default_maintain_max_waves(),
            max_attempts: default_maintain_max_attempts(),
            mechanical_classes: default_maintain_mechanical_classes(),
            requires_approval: Vec::new(),
            protected_globs: Vec::new(),
            max_bytes: default_maintain_max_bytes(),
            max_changed_lines: default_maintain_max_changed_lines(),
        }
    }
}

impl MaintainConfig {
    /// Fail-closed validation; inert when disabled.
    pub fn validate(&self) -> Result<(), String> {
        if !self.enabled {
            return Ok(());
        }
        if self.max_waves == 0 {
            return Err("maintain: max_waves must be greater than zero".to_string());
        }
        if self.max_attempts == 0 {
            return Err("maintain: max_attempts must be greater than zero".to_string());
        }
        if self.max_bytes == 0 {
            return Err("maintain: max_bytes must be greater than zero".to_string());
        }
        if self.max_changed_lines == 0 {
            return Err("maintain: max_changed_lines must be greater than zero".to_string());
        }
        Ok(())
    }

    /// True when the fix loop may run (enabled and valid).
    pub fn is_active(&self) -> bool {
        self.enabled && self.validate().is_ok()
    }
}

impl RecallConfig {
    /// Fail-closed validation; inert when disabled.
    pub fn validate(&self) -> Result<(), String> {
        if !self.enabled {
            return Ok(());
        }
        if self.mode != "shadow" && self.mode != "enforce" {
            return Err(format!(
                "recall: mode must be 'shadow' or 'enforce', got {:?}",
                self.mode
            ));
        }
        if !(0.0..=1.0).contains(&self.steer_threshold) {
            return Err(format!(
                "recall: steer_threshold {} out of range [0,1]",
                self.steer_threshold
            ));
        }
        if !self.vector_margin.is_finite() || self.vector_margin < 0.0 {
            return Err(format!(
                "recall: vector_margin must be a finite non-negative number, got {}",
                self.vector_margin
            ));
        }
        if self.max_candidates == 0 {
            return Err("recall: max_candidates must be greater than zero".to_string());
        }
        Ok(())
    }

    /// True when recall stages may run (enabled and valid).
    pub fn is_active(&self) -> bool {
        self.enabled && self.validate().is_ok()
    }

    /// True when measuring only (shadow never filters or reranks).
    pub fn is_shadow(&self) -> bool {
        self.enabled && self.mode == "shadow" && self.validate().is_ok()
    }

    /// True when recall composes enforced output (routing, ladder, gate).
    pub fn is_enforce(&self) -> bool {
        self.enabled && self.mode == "enforce" && self.validate().is_ok()
    }
}

#[derive(Debug, Deserialize, Serialize, Clone)]
pub struct MaintainConfig {
    /// Master kill switch; the loop never writes when false.
    #[serde(default = "default_maintain_enabled")]
    pub enabled: bool,

    /// Wave budget per run; the loop stops to escalations past this.
    #[serde(default = "default_maintain_max_waves")]
    pub max_waves: usize,

    /// Attempts per file before forced escalation.
    #[serde(default = "default_maintain_max_attempts")]
    pub max_attempts: u32,

    /// Fix classes the loop may auto-execute (`rustfmt`, `clippy-fix`).
    #[serde(default = "default_maintain_mechanical_classes")]
    pub mechanical_classes: Vec<String>,

    /// Classes or codes held for approval even when mechanical.
    #[serde(default)]
    pub requires_approval: Vec<String>,

    /// Path globs patches must never touch.
    #[serde(default)]
    pub protected_globs: Vec<String>,

    /// Patch byte cap per file.
    #[serde(default = "default_maintain_max_bytes")]
    pub max_bytes: usize,

    /// Changed-line cap per file.
    #[serde(default = "default_maintain_max_changed_lines")]
    pub max_changed_lines: usize,
}

/// Dead-code report dependents (`prune --deadcode`).
#[derive(Debug, Deserialize, Serialize, Clone, Default)]
#[serde(rename_all = "kebab-case")]
pub struct DeadCodeConfig {
    /// Dependent workspace roots or index dirs (unioned with `--dep`).
    #[serde(default)]
    pub dependents: Vec<PathBuf>,

    /// Override for the local crate name (else `Cargo.toml` name, else dir).
    #[serde(default)]
    pub crate_name: Option<String>,
}

impl DeadCodeConfig {
    /// Fail-closed validation; missing dependents are gaps, never errors.
    pub fn validate(&self) -> Result<(), String> {
        if let Some(name) = &self.crate_name {
            if name.trim().is_empty() {
                return Err("dead-code: crate-name must not be blank".to_string());
            }
        }
        Ok(())
    }
}

impl Default for ServerConfig {
    fn default() -> Self {
        Self {
            mode: default_server_mode(),
            bind: default_bind_address(),
            watch_interval: default_watch_interval(),
            token: None,
        }
    }
}

impl ServerConfig {
    /// Fail-closed validation: anything outside the modes `serve`
    /// branches on would silently fall through to stdio.
    pub fn validate(&self) -> Result<(), String> {
        if !["stdio", "http", "https"].contains(&self.mode.as_str()) {
            return Err(format!(
                "server.mode must be one of 'stdio', 'http', 'https' (got {:?})",
                self.mode
            ));
        }
        if let Some(token) = &self.token {
            if token.trim().is_empty() {
                return Err(
                    "server.token is set but empty: omit the key to use an ephemeral token"
                        .to_string(),
                );
            }
            if token.len() < MIN_TOKEN_LEN {
                return Err(format!(
                    "server.token is too short (got {} chars; need at least {MIN_TOKEN_LEN}): use a longer secret or omit the key to use an ephemeral token",
                    token.len()
                ));
            }
        }
        Ok(())
    }
}

/// Minimum bearer length: 32 printable chars (~190 bits at 5.95 bits/char
/// for alphanumerics, ~128 bits even at 4 bits/char for degraded entropy).
/// A local endpoint is reachable by any loopback process, so offline brute
/// force is cheap: at 1e6 guesses/s, 47 bits (8 chars) falls in ~4 years of
/// single-core trying and far less with parallel hardware, while 128 bits
/// needs ~1e25 years. Below this floor a short secret is hygiene theatre.
/// Absent stays ephemeral; length is input validity, never answer quality.
/// See `tests/TOKEN_FLOOR_CALIBRATION_20261213.md` for the control group.
pub const MIN_TOKEN_LEN: usize = 32;

impl Default for GuidanceConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            templates: default_guidance_templates(),
            variables: default_guidance_variables(),
        }
    }
}

impl Settings {
    /// Create settings specifically for init_config_file
    /// This populates all dynamic fields based on the current environment
    pub fn for_init() -> Result<Self, Box<dyn std::error::Error>> {
        // getcwd resolves symlinks on unix but not necessarily elsewhere;
        // the recorded root must be canonical (see normalize_loaded).
        let cwd = std::env::current_dir()?;
        let settings = Self {
            workspace_root: Some(cwd.canonicalize().unwrap_or(cwd)),
            // All other fields use defaults (including registry languages)
            ..Self::default()
        };

        Ok(settings)
    }

    /// Load the effective configuration from the full stack:
    /// built-in defaults < user layer < project layer < `CI_*` environment.
    /// See [`layered`] for the merge rule, the locality strip, and provenance.
    pub fn load() -> Result<Self, Box<dyn std::error::Error>> {
        Ok(layered::load_stack(None, true)?.settings)
    }

    /// Load the stack with provenance: effective settings plus the winning
    /// layer of every leaf. `explicit` occupies the project slot (the
    /// ancestor walk is skipped); `include_user` gates the user layer and is
    /// `false` exactly when `--no-user-config` is passed.
    pub fn load_stack_with_provenance(
        explicit: Option<&std::path::Path>,
        include_user: bool,
    ) -> Result<LoadedSettings, Box<dyn std::error::Error>> {
        layered::load_stack(explicit, include_user)
    }

    /// Deserialize settings from an already-merged sparse TOML value.
    /// Absent tables fall back to shipped defaults via serde; unknown keys
    /// are ignored here (warned about per-layer by the stack loader).
    pub fn from_toml_value(value: toml::Value) -> Result<Self, Box<dyn std::error::Error>> {
        let settings: Settings = value
            .try_into()
            .map_err(|e| format!("invalid configuration value: {e}"))?;
        Ok(settings.normalize_loaded())
    }

    /// Recorded paths are compared (`starts_with` / `strip_prefix`) against
    /// canonicalized file paths downstream; a symlink component in a recorded
    /// path silently kills those comparisons. Canonicalize at the load
    /// boundary; nonexistent paths stay verbatim.
    fn normalize_loaded(mut self) -> Self {
        if let Some(root) = self.workspace_root.take() {
            self.workspace_root = Some(root.canonicalize().unwrap_or(root));
        }
        self.sync_indexed_path_cache();
        self
    }

    /// Fail-closed gate for the decision and recall tables.
    pub fn validate(&self) -> Result<(), String> {
        self.models.validate()?;
        self.recall.validate()?;
        self.maintain.validate()?;
        self.dead_code.validate()?;
        self.documents.validate()?;
        self.indexing.validate()?;
        self.server.validate()?;
        self.logging.validate()?;
        self.semantic_search.validate()?;
        self.mcp.validate()?;
        Ok(())
    }

    /// Display-shaped copy: the bearer is blanked for human-readable output.
    /// Display redaction; persistence keeps the true value.
    pub fn for_display(&self) -> Self {
        let mut shown = self.clone();
        shown.server.token = None;
        shown
    }

    /// Find the workspace root by looking for .codanna directory
    /// Searches from current directory up to root
    pub fn find_workspace_config() -> Option<PathBuf> {
        let current = std::env::current_dir().ok()?;
        let local_dir = crate::init::local_dir_name();

        for ancestor in current.ancestors() {
            let config_dir = ancestor.join(local_dir);
            if config_dir.exists() && config_dir.is_dir() {
                return Some(config_dir.join("settings.toml"));
            }
        }

        None
    }

    /// Check if configuration is properly initialized
    pub fn check_init() -> Result<(), String> {
        // Try to find workspace config
        let config_path = if let Some(path) = Self::find_workspace_config() {
            path
        } else {
            // No workspace found, check current directory
            PathBuf::from(".codanna/settings.toml")
        };

        // Check if settings.toml exists
        if !config_path.exists() {
            return Err("No configuration file found".to_string());
        }

        // Try to parse the config file to check if it's valid
        match std::fs::read_to_string(&config_path) {
            Ok(content) => {
                if let Err(e) = toml::from_str::<Settings>(&content) {
                    return Err(format!(
                        "Configuration file is corrupted: {e}\nRun 'codanna init --force' to regenerate."
                    ));
                }
            }
            Err(e) => {
                return Err(format!("Cannot read configuration file: {e}"));
            }
        }

        Ok(())
    }

    /// Get the workspace root directory (where config directory is located)
    pub fn workspace_root() -> Option<PathBuf> {
        let current = std::env::current_dir().ok()?;
        let local_dir = crate::init::local_dir_name();

        for ancestor in current.ancestors() {
            let config_dir = ancestor.join(local_dir);
            if config_dir.exists() && config_dir.is_dir() {
                return Some(ancestor.to_path_buf());
            }
        }

        None
    }

    /// Load configuration from a specific file layered over defaults plus
    /// `CI_*` environment. Hermetic by construction: the user layer is never
    /// consulted, so unit tests and single-file tooling stay reproducible.
    /// Production startup prefers [`Settings::load`] (the full stack) or
    /// [`Settings::load_stack_with_provenance`] (stack plus provenance).
    pub fn load_from(path: impl AsRef<std::path::Path>) -> Result<Self, Box<figment::Error>> {
        Figment::new()
            .merge(Serialized::defaults(Settings::default()))
            .merge(Toml::file(path))
            .merge(Env::prefixed("CI_").map(|key| {
                key.as_str()
                    .to_lowercase()
                    .replace("__", ".") // Double underscore becomes dot
                    .into()
            }))
            .extract()
            .map(Settings::normalize_loaded)
            .map_err(Box::new)
    }

    /// Save current configuration to file
    pub fn save(
        &self,
        path: impl AsRef<std::path::Path>,
    ) -> Result<(), Box<dyn std::error::Error>> {
        let parent = path.as_ref().parent().ok_or("Invalid path")?;
        std::fs::create_dir_all(parent)?;

        let toml_string = toml::to_string_pretty(self)?;
        let toml_with_comments = Self::add_config_comments(toml_string);
        std::fs::write(path, toml_with_comments)?;

        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;
    use tempfile::TempDir;

    #[test]
    fn test_guidance_templates_serialize_in_insertion_order() {
        let settings = Settings::default();
        let toml_string = toml::to_string_pretty(&settings).unwrap();

        let expected_order = [
            "semantic_search_docs",
            "find_symbol",
            "get_calls",
            "find_callers",
            "analyze_impact",
            "search_symbols",
            "semantic_search_with_context",
            "get_index_info",
        ];

        let positions: Vec<usize> = expected_order
            .iter()
            .map(|name| {
                let header = format!("[guidance.templates.{name}]");
                toml_string
                    .find(&header)
                    .unwrap_or_else(|| panic!("missing table header {header}"))
            })
            .collect();

        assert!(
            positions.windows(2).all(|w| w[0] < w[1]),
            "guidance templates serialized out of insertion order: {positions:?}"
        );
    }

    #[test]
    fn test_default_settings() {
        let settings = Settings::default();
        assert_eq!(settings.version, 1);
        // Use the correct local dir name for test mode
        let expected_index_path = PathBuf::from(format!("{}/index", crate::init::local_dir_name()));
        assert_eq!(settings.index_path, expected_index_path);
        assert!(settings.indexing.parallelism > 0);
        assert!(settings.languages.contains_key("rust"));
    }

    #[test]
    fn test_load_from_toml() {
        let temp_dir = TempDir::new().unwrap();
        let config_path = temp_dir.path().join("settings.toml");

        // ignore_patterns and include_tests are stale keys (the former
        // was removed as a dead knob); loading must tolerate them.
        let toml_content = r#"
version = 2

[indexing]
parallelism = 4
ignore_patterns = ["custom/**"]
include_tests = false

[mcp]
max_context_size = 200000

[languages.rust]
enabled = false
"#;

        fs::write(&config_path, toml_content).unwrap();

        let settings = Settings::load_from(&config_path).unwrap();
        assert_eq!(settings.version, 2);
        assert_eq!(settings.indexing.parallelism, 4);
        assert_eq!(settings.mcp.max_context_size, 200000);
        assert!(!settings.languages["rust"].enabled);
    }

    #[cfg(unix)]
    #[test]
    fn load_from_canonicalizes_symlinked_workspace_root() {
        let temp_dir = TempDir::new().unwrap();
        let real = temp_dir.path().join("real");
        fs::create_dir_all(&real).unwrap();
        let link = temp_dir.path().join("link");
        std::os::unix::fs::symlink(&real, &link).unwrap();

        let config_path = temp_dir.path().join("settings.toml");
        fs::write(
            &config_path,
            format!("workspace_root = \"{}\"\n", link.display()),
        )
        .unwrap();

        let settings = Settings::load_from(&config_path).unwrap();
        assert_eq!(
            settings.workspace_root,
            Some(real.canonicalize().unwrap()),
            "recorded root carrying a symlink component must load canonicalized"
        );
    }

    #[test]
    fn load_from_keeps_nonexistent_workspace_root_verbatim() {
        let temp_dir = TempDir::new().unwrap();
        let gone = temp_dir.path().join("no-such-dir");

        let config_path = temp_dir.path().join("settings.toml");
        // Serialize instead of hand-formatting: a raw Windows path in a TOML
        // basic string parses `\U` as a unicode escape and errors the load.
        let mut table = toml::value::Table::new();
        table.insert(
            "workspace_root".into(),
            toml::Value::String(gone.display().to_string()),
        );
        fs::write(
            &config_path,
            toml::to_string(&toml::Value::Table(table)).unwrap(),
        )
        .unwrap();

        let settings = Settings::load_from(&config_path)
            .expect("nonexistent recorded root must not error the load");
        assert_eq!(settings.workspace_root, Some(gone));
    }

    #[cfg(unix)]
    #[test]
    fn load_from_canonicalizes_indexed_paths_cache_only() {
        let temp_dir = TempDir::new().unwrap();
        let real = temp_dir.path().join("real");
        fs::create_dir_all(&real).unwrap();
        let link = temp_dir.path().join("link");
        std::os::unix::fs::symlink(&real, &link).unwrap();

        let config_path = temp_dir.path().join("settings.toml");
        fs::write(
            &config_path,
            format!("[indexing]\nindexed_paths = [\"{}\"]\n", link.display()),
        )
        .unwrap();

        let settings = Settings::load_from(&config_path).unwrap();
        assert_eq!(
            settings.indexed_paths_cache,
            vec![real.canonicalize().unwrap()],
            "comparison cache must hold canonical paths"
        );
        assert_eq!(
            settings.indexing.indexed_paths,
            vec![link],
            "serialized list must round-trip the user's file verbatim"
        );
    }

    #[test]
    fn test_save_settings() {
        let temp_dir = TempDir::new().unwrap();
        let config_path = temp_dir.path().join("settings.toml");

        let mut settings = Settings::default();
        settings.indexing.parallelism = 2;
        settings.mcp.max_context_size = 50000;

        settings.save(&config_path).unwrap();

        let loaded = Settings::load_from(&config_path).unwrap();
        assert_eq!(loaded.indexing.parallelism, 2);
        assert_eq!(loaded.mcp.max_context_size, 50000);
    }

    #[test]
    fn test_partial_config() {
        let temp_dir = TempDir::new().unwrap();
        let config_path = temp_dir.path().join("settings.toml");

        // Only specify a few settings
        let toml_content = r#"
[indexing]
parallelism = 16

[languages.python]
enabled = true
"#;

        fs::write(&config_path, toml_content).unwrap();

        let settings = Settings::load_from(&config_path).unwrap();

        // Modified values
        assert_eq!(settings.indexing.parallelism, 16);
        assert!(settings.languages["python"].enabled);

        // Default values should still be present
        assert_eq!(settings.version, 1);
        assert_eq!(settings.mcp.max_context_size, 100_000);
    }

    #[test]
    #[ignore = "mutates process CWD via set_current_dir; races with subprocess tests under parallel execution; run via cargo test -- --ignored --test-threads=1"]
    fn test_layered_config() {
        let temp_dir = TempDir::new().unwrap();
        let original_dir = std::env::current_dir().unwrap();
        std::env::set_current_dir(&temp_dir).unwrap();

        // Create config directory using the correct test directory name
        let config_dir = temp_dir.path().join(crate::init::local_dir_name());
        fs::create_dir_all(&config_dir).unwrap();

        // Create a config file
        let toml_content = r#"
[indexing]
parallelism = 8
include_tests = true

[mcp]
max_context_size = 50000

[logging]
default = "info"
"#;
        fs::write(config_dir.join("settings.toml"), toml_content).unwrap();

        // Set environment variables that should override config file
        unsafe {
            std::env::set_var("CI_INDEXING__PARALLELISM", "16");
            std::env::set_var("CI_LOGGING__DEFAULT", "debug");
        }

        let settings = Settings::load().unwrap();

        // Environment variable should override config file
        assert_eq!(settings.indexing.parallelism, 16);
        // Config file value should be used when no env var
        assert_eq!(settings.mcp.max_context_size, 50000);
        // Env var overrides logging default
        assert_eq!(settings.logging.default, "debug");

        // Clean up
        unsafe {
            std::env::remove_var("CI_INDEXING__PARALLELISM");
            std::env::remove_var("CI_LOGGING__DEFAULT");
        }
        std::env::set_current_dir(original_dir).unwrap();
    }

    #[test]
    fn test_file_watch_config_defaults() {
        println!("\n=== TEST: FileWatchConfig Defaults ===");

        let config = FileWatchConfig::default();
        assert!(config.enabled); // Now defaults to true
        assert_eq!(config.debounce_ms, 500);

        println!(
            "  ✓ Default config: enabled={}, debounce_ms={}",
            config.enabled, config.debounce_ms
        );
        println!("=== TEST PASSED ===");
    }

    #[test]
    fn test_file_watch_config_from_toml() {
        println!("\n=== TEST: FileWatchConfig from TOML ===");

        let temp_dir = TempDir::new().unwrap();
        let config_path = temp_dir.path().join("settings.toml");

        // Write test config
        let config_content = r#"
[file_watch]
enabled = true
debounce_ms = 1000
"#;
        fs::write(&config_path, config_content).unwrap();
        println!("  Created test config: {}", config_path.display());

        // Load config using Figment directly
        let settings: Settings = Figment::new()
            .merge(Serialized::defaults(Settings::default()))
            .merge(Toml::file(config_path))
            .extract()
            .unwrap();

        assert!(settings.file_watch.enabled);
        assert_eq!(settings.file_watch.debounce_ms, 1000);

        println!(
            "  ✓ Loaded config: enabled={}, debounce_ms={}",
            settings.file_watch.enabled, settings.file_watch.debounce_ms
        );
        println!("=== TEST PASSED ===");
    }

    #[test]
    fn test_file_watch_partial_config() {
        println!("\n=== TEST: FileWatchConfig Partial Configuration ===");

        let temp_dir = TempDir::new().unwrap();
        let config_path = temp_dir.path().join("settings.toml");

        // Only specify enabled, debounce_ms should use default
        let config_content = r#"
[file_watch]
enabled = true
"#;
        fs::write(&config_path, config_content).unwrap();

        // Load config using Figment directly
        let settings: Settings = Figment::new()
            .merge(Serialized::defaults(Settings::default()))
            .merge(Toml::file(config_path))
            .extract()
            .unwrap();

        assert!(settings.file_watch.enabled);
        assert_eq!(settings.file_watch.debounce_ms, 500); // default value

        println!(
            "  ✓ Partial config works: enabled={}, debounce_ms={} (default)",
            settings.file_watch.enabled, settings.file_watch.debounce_ms
        );
        println!("=== TEST PASSED ===");
    }

    #[test]
    fn test_add_indexed_path() {
        let temp_dir = TempDir::new().unwrap();
        let test_folder = temp_dir.path().join("test_folder");
        fs::create_dir(&test_folder).unwrap();

        let mut settings = Settings::default();

        // Add a path
        assert!(settings.add_indexed_path(test_folder.clone()).is_ok());
        assert_eq!(settings.indexing.indexed_paths.len(), 1);

        // Try to add the same path again - should fail
        let result = settings.add_indexed_path(test_folder.clone());
        assert!(result.is_err());
        assert_eq!(settings.indexing.indexed_paths.len(), 1);
    }

    #[test]
    fn test_remove_indexed_path() {
        let temp_dir = TempDir::new().unwrap();
        let test_folder = temp_dir.path().join("test_folder");
        fs::create_dir(&test_folder).unwrap();

        let mut settings = Settings::default();

        // Add a path
        settings.add_indexed_path(test_folder.clone()).unwrap();
        assert_eq!(settings.indexing.indexed_paths.len(), 1);

        // Remove the path
        assert!(settings.remove_indexed_path(&test_folder).is_ok());
        assert_eq!(settings.indexing.indexed_paths.len(), 0);

        // Try to remove it again - should fail
        let result = settings.remove_indexed_path(&test_folder);
        assert!(result.is_err());
    }

    #[test]
    fn test_multiple_indexed_paths() {
        let temp_dir = TempDir::new().unwrap();
        let folder1 = temp_dir.path().join("folder1");
        let folder2 = temp_dir.path().join("folder2");
        let folder3 = temp_dir.path().join("folder3");

        fs::create_dir(&folder1).unwrap();
        fs::create_dir(&folder2).unwrap();
        fs::create_dir(&folder3).unwrap();

        let mut settings = Settings::default();

        // Add multiple paths
        settings.add_indexed_path(folder1.clone()).unwrap();
        settings.add_indexed_path(folder2.clone()).unwrap();
        settings.add_indexed_path(folder3.clone()).unwrap();

        assert_eq!(settings.indexing.indexed_paths.len(), 3);

        // Remove one path
        settings.remove_indexed_path(&folder2).unwrap();
        assert_eq!(settings.indexing.indexed_paths.len(), 2);

        // Verify the right paths remain
        let canonical_folder1 = folder1.canonicalize().unwrap();
        let canonical_folder3 = folder3.canonicalize().unwrap();

        let remaining_paths: Vec<_> = settings
            .indexing
            .indexed_paths
            .iter()
            .filter_map(|p| p.canonicalize().ok())
            .collect();

        assert!(remaining_paths.contains(&canonical_folder1));
        assert!(remaining_paths.contains(&canonical_folder3));
    }

    #[test]
    fn test_add_indexed_path_skips_child_when_parent_exists() {
        let temp_dir = TempDir::new().unwrap();
        let parent = temp_dir.path().join("parent");
        let child = parent.join("child");

        fs::create_dir_all(&child).unwrap();

        let mut settings = Settings::default();
        settings.add_indexed_path(parent.clone()).unwrap();
        assert_eq!(settings.indexing.indexed_paths.len(), 1);

        let result = settings.add_indexed_path(child.clone());
        assert!(result.is_err());
        assert_eq!(settings.indexing.indexed_paths.len(), 1);

        let error_message = result.unwrap_err();
        assert!(
            error_message.contains("already indexed"),
            "expected duplicate error, got: {error_message}"
        );
    }

    #[test]
    fn test_add_indexed_path_replaces_children_when_adding_parent() {
        let temp_dir = TempDir::new().unwrap();
        let parent = temp_dir.path().join("parent");
        let child = parent.join("child");

        fs::create_dir_all(&child).unwrap();

        let mut settings = Settings::default();
        settings.add_indexed_path(child.clone()).unwrap();
        assert_eq!(settings.indexing.indexed_paths.len(), 1);

        settings.add_indexed_path(parent.clone()).unwrap();
        assert_eq!(settings.indexing.indexed_paths.len(), 1);

        let stored = settings
            .indexing
            .indexed_paths
            .first()
            .expect("expected parent path");
        assert_eq!(stored, &parent.canonicalize().unwrap());
    }

    #[test]
    fn test_get_indexed_paths_with_default() {
        let settings = Settings::default();

        // Should return empty vector when no paths configured (backward compatible)
        let paths = settings.get_indexed_paths();
        assert_eq!(paths.len(), 0);
    }

    #[test]
    fn test_get_indexed_paths_with_configured_paths() {
        let temp_dir = TempDir::new().unwrap();
        let test_folder = temp_dir.path().join("test_folder");
        fs::create_dir(&test_folder).unwrap();

        let mut settings = Settings::default();
        settings.add_indexed_path(test_folder.clone()).unwrap();

        // Should return the configured paths
        let paths = settings.get_indexed_paths();
        assert_eq!(paths.len(), 1);

        let canonical_test = test_folder.canonicalize().unwrap();
        let canonical_returned = paths[0].canonicalize().unwrap();
        assert_eq!(canonical_returned, canonical_test);
    }

    #[test]
    fn test_indexed_paths_from_toml() {
        let temp_dir = TempDir::new().unwrap();
        let config_path = temp_dir.path().join("settings.toml");
        let test_folder1 = temp_dir.path().join("src");
        let test_folder2 = temp_dir.path().join("lib");

        fs::create_dir(&test_folder1).unwrap();
        fs::create_dir(&test_folder2).unwrap();

        // Convert paths to strings with forward slashes for TOML compatibility
        let path1_str = test_folder1.display().to_string().replace('\\', "/");
        let path2_str = test_folder2.display().to_string().replace('\\', "/");

        let toml_content = format!(
            r#"
version = 1

[indexing]
indexed_paths = ["{path1_str}", "{path2_str}"]
"#
        );

        fs::write(&config_path, toml_content).unwrap();

        let settings = Settings::load_from(&config_path).unwrap();
        assert_eq!(settings.indexing.indexed_paths.len(), 2);
        assert_eq!(settings.indexing.indexed_paths[0], test_folder1);
        assert_eq!(settings.indexing.indexed_paths[1], test_folder2);
    }

    #[test]
    fn test_save_indexed_paths_to_toml() {
        let temp_dir = TempDir::new().unwrap();
        let config_path = temp_dir.path().join("settings.toml");
        let test_folder = temp_dir.path().join("test_folder");

        fs::create_dir(&test_folder).unwrap();

        let mut settings = Settings::default();
        settings.add_indexed_path(test_folder.clone()).unwrap();

        // Save to file
        settings.save(&config_path).unwrap();

        // Load from file and verify
        let loaded_settings = Settings::load_from(&config_path).unwrap();
        assert_eq!(loaded_settings.indexing.indexed_paths.len(), 1);

        let canonical_test = test_folder.canonicalize().unwrap();
        let canonical_loaded = loaded_settings.indexing.indexed_paths[0]
            .canonicalize()
            .unwrap();
        assert_eq!(canonical_loaded, canonical_test);
    }

    #[test]
    fn test_documents_config_loading() {
        let temp_dir = TempDir::new().unwrap();
        let config_path = temp_dir.path().join("settings.toml");

        let toml_content = r#"
[documents]
enabled = true

[documents.defaults]
min_chunk_chars = 300
max_chunk_chars = 2000
overlap_chars = 150

[documents.collections.project-docs]
paths = ["docs/", "README.md"]
patterns = ["**/*.md"]

[documents.collections.external-books]
paths = ["/path/to/books"]
max_chunk_chars = 2500
"#;

        fs::write(&config_path, toml_content).unwrap();

        let settings = Settings::load_from(&config_path).unwrap();

        // Check enabled
        assert!(settings.documents.enabled);

        // Check defaults
        assert_eq!(settings.documents.defaults.min_chunk_chars, 300);
        assert_eq!(settings.documents.defaults.max_chunk_chars, 2000);
        assert_eq!(settings.documents.defaults.overlap_chars, 150);

        // Check collections
        assert_eq!(settings.documents.collections.len(), 2);

        let project_docs = settings.documents.collections.get("project-docs").unwrap();
        assert_eq!(project_docs.paths.len(), 2);
        assert_eq!(project_docs.patterns, vec!["**/*.md"]);

        let external = settings
            .documents
            .collections
            .get("external-books")
            .unwrap();
        assert_eq!(external.max_chunk_chars, Some(2500));
    }

    #[test]
    fn test_documents_config_defaults() {
        // When no [documents] section exists, defaults should apply
        let settings = Settings::default();

        assert!(settings.documents.enabled);
        assert!(settings.documents.sync_on_read);
        assert!(settings.documents.store_fallback);
        assert!(!settings.documents.tree_primary);
        assert_eq!(settings.documents.defaults.min_chunk_chars, 200);
        assert_eq!(settings.documents.defaults.max_chunk_chars, 1500);
        assert_eq!(settings.documents.defaults.overlap_chars, 100);
        assert!(settings.documents.collections.is_empty());
    }

    #[test]
    fn server_token_omitted_stays_valid() {
        let config = ServerConfig::default();
        assert!(config.validate().is_ok());
    }

    #[test]
    fn server_token_empty_and_short_fail_closed() {
        for bad in ["", "   ", "short-8c"] {
            let config = ServerConfig {
                token: Some(bad.to_string()),
                ..Default::default()
            };
            let err = config
                .validate()
                .expect_err("explicit invalid token must fail");
            assert!(
                err.contains("server.token"),
                "error names the setting: {err}"
            );
        }
    }

    #[test]
    fn server_token_long_passes() {
        for good in [
            "a-64-char-token-value-00000000000000000000000000000000000001",
            "a-32-char-token-value-0000000001",
        ] {
            assert!(
                good.len() >= super::MIN_TOKEN_LEN,
                "fixture meets the floor"
            );
            let config = ServerConfig {
                token: Some(good.to_string()),
                ..Default::default()
            };
            assert!(config.validate().is_ok(), "long token passes");
        }
    }

    #[test]
    fn server_token_boundary_31_fails_32_passes() {
        let short_31 = "a".repeat(super::MIN_TOKEN_LEN - 1);
        assert_eq!(short_31.len(), 31);
        let config = ServerConfig {
            token: Some(short_31),
            ..Default::default()
        };
        assert!(config.validate().is_err(), "31 chars fails the 32 floor");
        let exact_32 = "b".repeat(super::MIN_TOKEN_LEN);
        assert_eq!(exact_32.len(), 32);
        let config = ServerConfig {
            token: Some(exact_32),
            ..Default::default()
        };
        assert!(config.validate().is_ok(), "32 chars meets the floor");
    }
}
