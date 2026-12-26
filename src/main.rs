//! CLI entry point for the codebase intelligence system.
//!
//! Provides commands for indexing, querying, and serving code intelligence data.
//! Uses the cli module for argument parsing and command definitions.

use clap::Parser;
use codanna::cli::{Cli, Commands, RetrieveQuery};
use codanna::indexing::facade::{IndexFacade, format_semantic_status};
use codanna::project_resolver::{
    providers::{
        csharp::CSharpProvider, go::GoProvider, java::JavaProvider, javascript::JavaScriptProvider,
        kotlin::KotlinProvider, php::PhpProvider, python::PythonProvider, swift::SwiftProvider,
        typescript::TypeScriptProvider,
    },
    registry::SimpleProviderRegistry,
};
use codanna::storage::{EMISSION_SEMANTICS_VERSION, IndexMetadata};
use codanna::{IndexPersistence, Settings};
use std::path::PathBuf;
use std::sync::Arc;

/// Create and populate the provider registry with all language providers.
///
/// This registry manages project-specific resolution providers that handle
/// configuration files (like tsconfig.json) for enhanced import resolution.
fn create_provider_registry() -> SimpleProviderRegistry {
    let mut registry = SimpleProviderRegistry::new();

    // Add TypeScript provider for tsconfig.json resolution
    registry.add(Arc::new(TypeScriptProvider::new()));

    // Add JavaScript provider for jsconfig.json resolution
    registry.add(Arc::new(JavaScriptProvider::new()));

    // Add Java provider for pom.xml/build.gradle resolution
    registry.add(Arc::new(JavaProvider::new()));

    // Add Swift provider for Package.swift resolution
    registry.add(Arc::new(SwiftProvider::new()));

    // Add Go provider for go.mod resolution
    registry.add(Arc::new(GoProvider::new()));

    // Add Python provider for pyproject.toml resolution
    registry.add(Arc::new(PythonProvider::new()));

    // Add Kotlin provider for build.gradle.kts resolution
    registry.add(Arc::new(KotlinProvider::new()));

    // Add PHP provider for composer.json resolution
    registry.add(Arc::new(PhpProvider::new()));

    // Add C# provider for .csproj resolution
    registry.add(Arc::new(CSharpProvider::new()));

    registry
}

/// Initialize project resolution providers before indexing.
///
/// This validates configuration files and builds resolution caches for
/// languages that have config_files specified in settings.toml.
fn initialize_providers(
    registry: &SimpleProviderRegistry,
    settings: &Settings,
) -> Result<(), codanna::IndexError> {
    use codanna::IndexError;

    let mut validation_errors = Vec::new();

    for provider in registry.active_providers(settings) {
        let lang_id = provider.language_id();
        let config_paths = provider.config_paths(settings);

        if config_paths.is_empty() {
            continue; // Skip if no config files specified
        }

        tracing::debug!(target: "cli", "initializing {lang_id} project resolver...");

        // Validate config paths
        let mut invalid_paths = Vec::new();
        for path in &config_paths {
            if !path.exists() {
                invalid_paths.push(path.clone());
            }
        }

        if !invalid_paths.is_empty() {
            // Collect all invalid paths for error reporting
            for path in &invalid_paths {
                eprintln!(
                    "  - {} config file not found: {}",
                    lang_id,
                    codanna::parsing::paths::render_absolute_path(path).display()
                );
            }
            validation_errors.push((lang_id.to_string(), invalid_paths));
            continue;
        }

        // Build cache
        tracing::debug!(
            target: "cli",
            "building resolution cache from {} config file(s)...",
            config_paths.len()
        );
        if let Err(e) = provider.rebuild_cache(settings) {
            // Warning only - continue without failing
            tracing::warn!(target: "cli", "failed to build {lang_id} resolution cache: {e}");
            tracing::warn!(target: "cli", "continuing without alias resolution for {lang_id}");
        } else {
            tracing::debug!(target: "cli", "{lang_id} resolution cache built successfully");
        }
    }

    if !validation_errors.is_empty() {
        // Build detailed error message
        let mut error_details = String::from("Invalid project configuration files:\n");
        for (lang, paths) in &validation_errors {
            error_details.push_str(&format!("\n{lang} configuration:\n"));
            for path in paths {
                error_details.push_str(&format!(
                    "  - {} not found\n",
                    codanna::parsing::paths::render_absolute_path(path).display()
                ));
            }
        }
        error_details.push_str("\nSuggestion: Check paths in .codanna/settings.toml");
        error_details.push_str("\nExample for TypeScript:\n");
        error_details.push_str("  [languages.typescript]\n");
        error_details
            .push_str("  config_files = [\"tsconfig.json\", \"packages/web/tsconfig.json\"]");

        Err(IndexError::ConfigError {
            reason: error_details,
        })
    } else {
        Ok(())
    }
}

#[derive(Default)]
struct SeedReport {
    newly_seeded: Vec<PathBuf>,
    missing_paths: Vec<PathBuf>,
}

fn seed_indexer_with_config_paths(
    indexer: &mut IndexFacade,
    config_paths: &[PathBuf],
) -> SeedReport {
    let mut report = SeedReport::default();

    if config_paths.is_empty() {
        return report;
    }

    // Collect existing tracked paths once to avoid repeated borrow issues
    let mut existing: std::collections::HashSet<PathBuf> =
        indexer.get_indexed_paths().iter().cloned().collect();

    for path in config_paths {
        if !path.exists() {
            report.missing_paths.push(path.clone());
            continue;
        }

        if !path.is_dir() {
            tracing::debug!(
                target: "cli",
                "skipping configured path (not a directory): {}",
                path.display()
            );
            continue;
        }

        if existing.contains(path) {
            continue;
        }

        let len_before = existing.len();
        indexer.add_indexed_path(path);
        // Refresh our view of tracked paths to honor internal dedup logic
        existing = indexer.get_indexed_paths().iter().cloned().collect();
        if existing.len() > len_before {
            report.newly_seeded.push(path.clone());
        }
        tracing::debug!(
            target: "cli",
            "seeded configured directory into tracked paths: {}",
            path.display()
        );
    }

    report
}

fn create_facade_or_exit(settings: Arc<Settings>) -> IndexFacade {
    IndexFacade::new(settings).unwrap_or_else(|e| {
        eprintln!("Error: Failed to create index: {e}");
        let suggestions = e.recovery_suggestions();
        if !suggestions.is_empty() {
            eprintln!("\nSuggestions:");
            for suggestion in suggestions {
                eprintln!("  - {suggestion}");
            }
        }
        std::process::exit(codanna::io::ExitCode::from_error(&e) as i32);
    })
}

/// Entry point with tokio async runtime.
///
/// Handles config initialization, index loading/creation, and command dispatch.
/// Auto-initializes config for index command. Persists index after modifications.
#[tokio::main]
async fn main() {
    let cli = Cli::parse();

    // For index command, auto-initialize if needed (but not when using --config)
    if matches!(cli.command, Commands::Index { .. })
        && cli.config.is_none()
        && Settings::check_init().is_err()
    {
        // Auto-initialize for index command
        eprintln!("Initializing project configuration...");
        match Settings::init_config_file(false) {
            Ok(path) => {
                eprintln!("Created configuration file at: {}", path.display());
            }
            Err(e) => {
                eprintln!("Warning: Could not create config file: {e}");
                eprintln!("Using default configuration.");
            }
        }
    }

    // Load configuration from the stack: defaults < user < project < env.
    // --config occupies the project slot; --no-user-config drops the user
    // shelf for reproducible single-file runs.
    let include_user = !cli.no_user_config;
    let mut loaded = if let Some(config_path) = &cli.config {
        Settings::load_stack_with_provenance(Some(config_path), include_user).unwrap_or_else(|e| {
            eprintln!(
                "Configuration error loading from {}: {}",
                config_path.display(),
                e
            );
            std::process::exit(codanna::io::ExitCode::ConfigError as i32);
        })
    } else {
        Settings::load_stack_with_provenance(None, include_user).unwrap_or_else(|e| {
            eprintln!("Configuration error: {e}");
            eprintln!("codanna init --force rewrites .codanna/settings.toml");
            // A missing file loads as defaults, so Err means an existing file
            // failed to parse. `init --force` is the recovery and runs after
            // this load; it alone continues on defaults.
            if !matches!(cli.command, Commands::Init { .. }) {
                std::process::exit(codanna::io::ExitCode::ConfigError as i32);
            }
            codanna::config::LoadedSettings {
                settings: Settings::default(),
                layers: Vec::new(),
                stripped_user_keys: Vec::new(),
                unknown_keys: Vec::new(),
                provenance: std::collections::HashMap::new(),
                user_value: None,
                project_value: None,
                env_hits: Vec::new(),
            }
        })
    };
    let mut config = loaded.settings.clone();

    // Fail-closed gate over the merged result: enabled-but-invalid refuses
    // startup; invalid fields name themselves. Inert layers stay silent.
    if let Err(reason) = config.validate() {
        eprintln!("Configuration error: {reason}");
        std::process::exit(codanna::io::ExitCode::ConfigError as i32);
    }

    // After a successful load, a check_init error can only be a missing file.
    if cli.config.is_none()
        && !matches!(cli.command, Commands::Init { .. } | Commands::Index { .. })
        && let Err(warning) = Settings::check_init()
    {
        eprintln!("Warning: {warning}");
        eprintln!("Using defaults plus user configuration for now.");
    }

    // Recall off-switches for controls; defaults utilize the new path.
    if cli.no_intent {
        config.recall.intent = false;
    }
    if cli.no_ladder {
        config.recall.ladder = false;
    }
    if cli.no_gate {
        config.recall.gate = false;
    }
    if cli.debug {
        config.recall.debug_flow = true;
    }

    // `explain` (CLI or MCP one-shot) is a pure read tool: it never syncs,
    // reindexes, or creates an index on the serving path.
    let is_explain_command = matches!(&cli.command, Commands::Explain { .. })
        || matches!(&cli.command, Commands::Mcp { tool, .. } if tool == "explain");

    // Plan previews classify only: dispatch after settings validation but
    // before facade creation, sync, or model probing so `--plan` never
    // touches the index or dials.
    if let Commands::Explain {
        query, json, plan, ..
    } = &cli.command
    {
        if *plan {
            use codanna::explain::{plan_with_recall_config, render_json, render_text};
            match plan_with_recall_config(query, &config.recall) {
                Err(detail) => {
                    eprintln!("Error: {detail}");
                    std::process::exit(codanna::io::ExitCode::GeneralError as i32);
                }
                Ok(current) => {
                    if *json {
                        println!("{}", render_json(&current));
                    } else {
                        println!("{}", render_text(&current));
                    }
                    std::process::exit(codanna::io::ExitCode::Success as i32);
                }
            }
        }
    }

    // Bare `codanna explain` introduces the project from live workspace
    // docs without needing an index, vectors, or model legs.
    if let Commands::Explain {
        query,
        json,
        plan,
        trace,
        ..
    } = &cli.command
        && !*plan
        && query.join(" ").trim().is_empty()
    {
        let body = codanna::explain::project_intro::render_project_intro(
            &config,
            *json,
            *trace || cli.debug,
        );
        if *json {
            println!("{body}");
        } else {
            print!("{body}");
        }
        std::process::exit(codanna::io::ExitCode::Success as i32);
    }

    // Initialize logging with config (supports RUST_LOG env var override)
    // All logging goes to stderr to avoid polluting stdout (JSON output, piping)
    codanna::logging::init_with_config(&config.logging);

    if let Commands::Purpose { source, text } = &cli.command {
        let index_path = codanna::init::resolve_index_path(&config, cli.config.as_deref());
        let Some(root) = config.workspace_root.as_ref() else {
            eprintln!("Error: no workspace root configured");
            std::process::exit(codanna::io::ExitCode::ConfigError as i32);
        };
        let store = codanna::indexing::sidecar::SidecarStore::new(root, index_path);
        match store.annotate(source, text) {
            Ok(path) => println!(
                "Wrote {}; run 'codanna index' to publish the note.",
                path.display()
            ),
            Err(error) => {
                eprintln!("Error: {error}");
                std::process::exit(codanna::io::ExitCode::GeneralError as i32);
            }
        }
        return;
    }

    // Determine resource requirements based on command type
    // Commands are categorized by what infrastructure they need:
    // - Thin: No index, no providers (Parse, McpTest, Benchmark)
    // - Config-only: Settings but no index (Init, Config, AddDir, RemoveDir, ListDirs, Plugin, Profile, Documents)
    // - Full: Index + providers (Retrieve, Mcp, Serve, Index)
    let needs_providers = !matches!(
        &cli.command,
        Commands::Parse { .. } | Commands::McpTest { .. } | Commands::Benchmark { .. }
    );

    let needs_indexer = !matches!(
        &cli.command,
        Commands::Init { .. }
            | Commands::Config { .. }
            | Commands::Parse { .. }
            | Commands::McpTest { .. }
            | Commands::Benchmark { .. }
            | Commands::AddDir { .. }
            | Commands::RemoveDir { .. }
            | Commands::ListDirs
            | Commands::Plugin { .. }
            | Commands::Documents { .. }
            | Commands::Profile { .. }
            | Commands::GrantRemoteEmbedding
    );

    // Initialize project resolution providers (only if needed)
    // This ensures caches are built before indexing starts
    if needs_providers {
        let provider_registry = create_provider_registry();
        if let Err(e) = initialize_providers(&provider_registry, &config) {
            // Only fatal for commands that need providers (like index and fix,
            // whose reindex tails resolve imports across roots)
            if matches!(cli.command, Commands::Index { .. } | Commands::Fix { .. }) {
                eprintln!("\n{e}");
                let suggestions = e.recovery_suggestions();
                if !suggestions.is_empty() {
                    eprintln!("\nSuggestions:");
                    for suggestion in suggestions {
                        eprintln!("  - {suggestion}");
                    }
                }
                std::process::exit(1);
            } else {
                // For other commands, just warn
                eprintln!("Warning: Provider initialization failed: {e}");
            }
        }
    }

    // Apply config overrides from CLI args
    if let Commands::Index {
        threads: Some(t), ..
    } = &cli.command
    {
        config.indexing.parallelism = *t;
    }
    // Set up persistence based on config
    // Use global path resolution that handles --config properly
    let index_path = codanna::init::resolve_index_path(&config, cli.config.as_deref());

    // Update the config with the resolved index_path so SimpleIndexer uses the correct path
    config.index_path = index_path.clone();

    // The serve lock is taken here — immediately after the index path
    // resolves and before facade load, model load, and the startup sync —
    // so a refused duplicate has mutated nothing and paid for nothing.
    // Every transport holds it for the whole serve; the kernel releases it
    // on process death including SIGKILL, so there is no stale cleanup.
    let _serve_lock: Option<codanna::cli::commands::serve::ServeLock> = if matches!(
        cli.command,
        Commands::Serve { .. }
    ) {
        match codanna::cli::commands::serve::ServeLock::acquire(&index_path) {
            Ok(guard) => Some(guard),
            Err(codanna::cli::commands::serve::ServeLockError::AlreadyRunning {
                pid,
                lock_path,
            }) => {
                match pid {
                    Some(pid) => eprintln!(
                        "Another codanna serve is already running for this index (PID {pid}, lock at {}).",
                        codanna::parsing::paths::render_absolute_path(&lock_path).display()
                    ),
                    None => eprintln!(
                        "Another codanna serve is already running for this index (lock at {}).",
                        codanna::parsing::paths::render_absolute_path(&lock_path).display()
                    ),
                }
                eprintln!();
                eprintln!(
                    "Subagents and other AI tools may have spawned a duplicate. To run multiple"
                );
                eprintln!("clients against one index, use HTTP mode:");
                eprintln!("  codanna serve --http --watch");
                eprintln!("HTTP mode supports concurrent clients without lock conflicts.");
                std::process::exit(1);
            }
            Err(codanna::cli::commands::serve::ServeLockError::Io(e)) => {
                eprintln!(
                    "Failed to acquire serve lock under {}: {e}",
                    codanna::parsing::paths::render_absolute_path(&index_path).display()
                );
                std::process::exit(1);
            }
        }
    } else {
        None
    };

    let persistence = IndexPersistence::new(index_path.clone());

    // Determine if we need full trait resolver initialization
    // Only needed for trait-related commands: implementations, trait analysis, etc.
    let needs_trait_resolver = matches!(
        cli.command,
        Commands::Retrieve {
            query: RetrieveQuery::Implementations { .. },
            ..
        } | Commands::Index { .. }
            | Commands::Serve { .. }
    );

    // Determine if we need semantic search (ML model loading)
    // Retrieve commands use Tantivy text search only - no ML model needed
    let needs_semantic_search = match &cli.command {
        Commands::Mcp { tool, .. } => {
            // Only these MCP tools need semantic search
            [
                "semantic_search_docs",
                "semantic_search_with_context",
                "explain",
            ]
            .contains(&tool.as_str())
        }
        Commands::Index { .. } | Commands::Serve { .. } | Commands::Explain { .. } => true,
        _ => false,
    };

    // `explain` answers from fused lexical+vector recall. A missing or
    // incompatible embedding backend would silently reduce it to a
    // lexical-only pool, so the dispatch below fails closed for it.
    // Plan-only is exempt: it classifies and reports searches without
    // collecting evidence.

    // Emission-semantics gate: an index stamped with a different (or no)
    // emission version must not be read or incrementally extended -- a
    // partial rewrite leaves a silent hybrid mixing row semantics.
    // `codanna index` heals by full rebuild; everything else (including
    // dry-run, whose pre-dispatch path sync can write) refuses with the
    // heal command. `--force` clears unconditionally and needs no gate.
    // Gate only real indexes: serve's own startup manufactures a bare
    // tantivy skeleton with no index.meta, and a skeleton is empty,
    // not stale. Every index written since stamping began has
    // index.meta (pre-stamping ones carry it without the version
    // field and keep gating).
    let mut emission_heal = false;
    if needs_indexer
        && persistence.exists()
        && IndexMetadata::exists(&config.index_path)
        && !matches!(cli.command, Commands::Index { force: true, .. })
    {
        let stored = IndexMetadata::load(&config.index_path)
            .ok()
            .and_then(|m| m.emission_version);
        if stored != Some(EMISSION_SEMANTICS_VERSION) {
            let stored_txt = stored.map_or_else(|| "none".to_string(), |v| format!("v{v}"));
            let current = EMISSION_SEMANTICS_VERSION;
            if matches!(cli.command, Commands::Index { dry_run: false, .. }) {
                eprintln!(
                    "Index emission semantics changed (index: {stored_txt}, binary: v{current}). Rebuilding from scratch."
                );
                emission_heal = true;
            } else {
                eprintln!(
                    "Error: index emission semantics changed (index: {stored_txt}, binary: v{current})."
                );
                eprintln!(
                    "Reading it would mix stale and current rows. Run 'codanna index' to rebuild."
                );
                // Client-spawned stdio servers lose stderr: a pre-handshake
                // exit surfaces as an opaque connection failure. Serve a
                // degraded handshake (zero tools, heal command in the
                // instructions field), then exit with the gate code when the
                // session ends. HTTP/HTTPS serve is terminal-launched, where
                // stderr is already visible.
                if matches!(
                    cli.command,
                    Commands::Serve {
                        http: false,
                        https: false,
                        ..
                    }
                ) && config.server.mode != "http"
                    && config.server.mode != "https"
                {
                    codanna::cli::commands::serve::run_stale_stdio(stored, current).await;
                }
                std::process::exit(codanna::io::ExitCode::IndexCorrupted as i32);
            }
        }
    }

    // Load existing index or create new one (only if command needs it)
    let settings = Arc::new(config.clone());
    // Captured before facade creation: creating a facade manufactures the
    // index directory, so persistence.exists() afterwards cannot tell a
    // real index from one this process just created.
    let index_preexisted = persistence.exists();

    // Full `explain` never creates an index: without persisted state it
    // reports the configured roots awaiting explicit indexing instead
    // of manufacturing an empty facade (plan already exited above).
    if is_explain_command && !index_preexisted {
        if config.indexing.indexed_paths.is_empty() {
            eprintln!("Error: no index found. Run 'codanna index <path>' to build one.");
        } else {
            let roots: Vec<String> = config
                .indexing
                .indexed_paths
                .iter()
                .map(|p| p.display().to_string())
                .collect();
            eprintln!(
                "Error: no index found for configured root(s) {}; run 'codanna index' to build vectors before asking.",
                roots.join(", ")
            );
        }
        std::process::exit(codanna::io::ExitCode::BlockingError as i32);
    }

    // The force and emission-heal lanes clear the persisted index during
    // facade creation, before the rebuild sources are validated; a
    // mistyped CLI path — or a configured root set with no surviving
    // entry on the bare lane — would destroy the index and rebuild
    // nothing. Existence is checked here, ahead of any destructive clear.
    if let Commands::Index { paths, force, .. } = &cli.command {
        if *force || emission_heal {
            if !paths.is_empty() {
                let mut missing = false;
                for path in paths.iter().filter(|p| !p.exists()) {
                    missing = true;
                    eprintln!("Error: Path does not exist: {}", path.display());
                }
                if missing {
                    std::process::exit(1);
                }
            } else if index_preexisted && !config.indexing.indexed_paths.iter().any(|p| p.exists())
            {
                for path in &config.indexing.indexed_paths {
                    eprintln!(
                        "Error: Configured path does not exist: {}",
                        codanna::parsing::paths::render_absolute_path(path).display()
                    );
                }
                eprintln!("Error: --force would clear the index with nothing to rebuild");
                std::process::exit(1);
            }
        }
    }
    let mut indexer: Option<IndexFacade> = if !needs_indexer {
        None
    } else {
        Some({
            // Force flag always means fresh index, regardless of path source (CLI or settings.toml)
            let force_recreate_index =
                matches!(cli.command, Commands::Index { force: true, .. }) || emission_heal;
            if persistence.exists() && !force_recreate_index {
                tracing::debug!(target: "cli", "found existing index at {}", codanna::parsing::paths::render_absolute_path(&config.index_path).display());
                // Use lazy loading for simple commands to improve startup time
                let skip_trait_resolver = !needs_trait_resolver;
                if skip_trait_resolver {
                    tracing::debug!(target: "cli", "using lazy initialization (skipping trait resolver)");
                }

                // Use lite loading for commands that don't need semantic search
                let load_result = if needs_semantic_search {
                    persistence.load_facade(settings.clone())
                } else {
                    tracing::debug!(target: "cli", "using lite loading (skipping semantic search)");
                    persistence.load_facade_lite(settings.clone())
                };

                match load_result {
                    Ok(loaded) => {
                        tracing::debug!(target: "cli", "successfully loaded index from disk");
                        if cli.debug {
                            eprintln!(
                                "Loaded existing index (total: {} symbols)",
                                loaded.symbol_count()
                            );
                        }
                        loaded
                    }
                    Err(e) => {
                        eprintln!("Warning: Could not load index: {e}. Creating new index.");
                        create_facade_or_exit(settings.clone())
                    }
                }
            } else {
                if force_recreate_index && persistence.exists() && !emission_heal {
                    eprintln!("Force re-indexing requested, creating new index");
                } else if !persistence.exists() {
                    tracing::debug!(
                        target: "cli",
                        "no existing index found at {}",
                        codanna::parsing::paths::render_absolute_path(&config.index_path).display()
                    );
                }
                tracing::debug!(target: "cli", "creating new index");
                // Clear Tantivy index if force re-indexing directory
                if force_recreate_index {
                    // Clear the persisted Tantivy files on disk BEFORE creating indexer
                    if let Err(e) = persistence.clear() {
                        eprintln!("Warning: Failed to clear persisted Tantivy index: {e}");
                    }
                }

                // Create a new indexer with the given settings (after clearing)
                create_facade_or_exit(settings.clone())
            }
        })
    };

    // Enable semantic search if configured
    let seed_report = if let Some(ref mut idx) = indexer {
        Some(seed_indexer_with_config_paths(
            idx,
            &config.indexing.indexed_paths,
        ))
    } else {
        None
    };

    if let Some(ref mut idx) = indexer {
        // Only enable semantic search for commands that need it.
        // `explain` never auto-enables: a facade without usable vectors
        // refuses through the gate with the reindex remedy instead of
        // paying model cost on the serving path.
        let is_explain = matches!(cli.command, Commands::Explain { .. });
        if needs_semantic_search
            && !is_explain
            && config.semantic_search.enabled
            && !idx.has_semantic_search()
            && !idx.is_semantic_incompatible()
        {
            if let Err(e) = idx.enable_semantic_search() {
                eprintln!("Warning: Failed to enable semantic search: {e}");
            } else {
                let status = format_semantic_status(&config, idx.get_semantic_metadata().as_ref());
                eprintln!("{status}");
            }
        }
        // Fail closed: without a usable embedding backend `explain` would
        // silently answer from a lexical-only pool, so refuse instead.
        if let Commands::Explain {
            query, plan: false, ..
        } = &cli.command
            && !codanna::explain::source_policy::documentation_bypass_eligible(
                idx.settings(),
                &query.join(" "),
            )
            && let Err(detail) = codanna::explain::vectors_gate(idx)
        {
            eprintln!("Error: {detail}");
            std::process::exit(codanna::io::ExitCode::BlockingError as i32);
        }
    }
    // `explain` answers at full capability by default: the capability probe
    // lives in `answer()` so both transports narrate degraded legs in the
    // notes channel. Nothing to print here.

    // Sync indexed paths with config - auto-index new directories
    // This handles changes made while the index was not in use (e.g., add-dir command)
    // Skip sync if force flag is present (force means fresh start, not incremental)
    let is_force_index =
        matches!(cli.command, Commands::Index { force: true, .. }) || emission_heal;

    // Progress is enabled by default from settings, can be disabled with --no-progress
    let no_progress_flag = matches!(
        cli.command,
        Commands::Index {
            no_progress: true,
            ..
        }
    );
    let show_progress = config.indexing.show_progress && !no_progress_flag;
    // Extract CLI-provided paths for accurate --force messaging
    let cli_index_paths: Vec<PathBuf> = if let Commands::Index { ref paths, .. } = cli.command {
        paths.clone()
    } else {
        Vec::new()
    };

    if let Some(report) = &seed_report {
        if is_force_index {
            if !cli_index_paths.is_empty() {
                // CLI paths provided -- only those will be rebuilt
                let cli_roots: Vec<String> = cli_index_paths
                    .iter()
                    .map(|p| p.display().to_string())
                    .collect();
                println!("Rebuilding index for: {}", cli_roots.join(", "));

                // Warn about configured paths that won't be rebuilt
                let cli_canonical: Vec<PathBuf> = cli_index_paths
                    .iter()
                    .filter_map(|p| p.canonicalize().ok())
                    .collect();
                let not_rebuilt: Vec<String> = config
                    .indexing
                    .indexed_paths
                    .iter()
                    .filter(|p| {
                        let canon = p.canonicalize().unwrap_or_else(|_| p.to_path_buf());
                        !cli_canonical
                            .iter()
                            .any(|c| canon.starts_with(c) || c.starts_with(&canon))
                    })
                    .map(|p| {
                        codanna::parsing::paths::render_absolute_path(p)
                            .display()
                            .to_string()
                    })
                    .collect();
                if !not_rebuilt.is_empty() {
                    eprintln!(
                        "Warning: --force clears the entire index. These configured paths will not be rebuilt: {}",
                        not_rebuilt.join(", ")
                    );
                    eprintln!("Run 'codanna index --force' without paths to rebuild everything.");
                }
            } else if !report.newly_seeded.is_empty() {
                let roots: Vec<String> = report
                    .newly_seeded
                    .iter()
                    .map(|p| {
                        codanna::parsing::paths::render_absolute_path(p)
                            .display()
                            .to_string()
                    })
                    .collect();
                println!(
                    "Rebuilding index for configured roots: {}",
                    roots.join(", ")
                );
            } else if !config.indexing.indexed_paths.is_empty() {
                let roots: Vec<String> = config
                    .indexing
                    .indexed_paths
                    .iter()
                    .map(|p| {
                        codanna::parsing::paths::render_absolute_path(p)
                            .display()
                            .to_string()
                    })
                    .collect();
                println!(
                    "Rebuilding index for configured roots: {}",
                    roots.join(", ")
                );
            } else {
                println!("Rebuilding index with provided paths only (no configured roots).");
            }
        }

        if !report.missing_paths.is_empty() {
            if report.missing_paths.len() == 1 {
                eprintln!(
                    "Warning: Skipping configured path (not found): {}",
                    codanna::parsing::paths::render_absolute_path(&report.missing_paths[0])
                        .display()
                );
            } else {
                let listed: Vec<String> = report
                    .missing_paths
                    .iter()
                    .map(|p| {
                        codanna::parsing::paths::render_absolute_path(p)
                            .display()
                            .to_string()
                    })
                    .collect();
                eprintln!(
                    "Warning: Skipping {} configured paths (not found): {}",
                    report.missing_paths.len(),
                    listed.join(", ")
                );
            }
        }
    }
    // Track whether sync made changes (for later check); None means sync did not run
    let mut sync_made_changes: Option<bool> = None;

    // The index command owns indexing work. On a freshly created index
    // (e.g. after `rm -rf .codanna/index`), stored_paths defaults empty
    // and sync would read every configured root as a config change,
    // running the full pass pre-dispatch and leaving the command phase
    // to no-op ("Index up to date"). Removal sync after `remove-dir`
    // needs a pre-existing index by definition, so this gate never
    // skips it.
    let index_command_fresh_index =
        matches!(cli.command, Commands::Index { .. }) && !index_preexisted;

    if let Some(ref mut idx) = indexer {
        // Serving reads never sync, persist, or reindex: full `explain`
        // re-checks a read snapshot after the activity gate instead of
        // mutating startup state. Indexing stays an explicit
        // `codanna index` (or watcher) operation.
        let is_read_only_serve =
            is_explain_command || matches!(&cli.command, Commands::Mcp { watch: false, .. });
        if !is_read_only_serve
            && persistence.exists()
            && !is_force_index
            && !index_command_fresh_index
        {
            // Load stored indexed_paths from metadata
            match IndexMetadata::load(&config.index_path) {
                Ok(metadata) => {
                    let stored_paths = metadata.indexed_paths.clone();

                    // A root indexed while no embedder is loaded gets its
                    // hashes stored and no embeddings, and every later
                    // sync reads it as cached. Leave such roots to
                    // `codanna index`, which loads the embedder.
                    let stored_set: std::collections::HashSet<&PathBuf> =
                        stored_paths.iter().flatten().collect();
                    let config_set: std::collections::HashSet<&PathBuf> =
                        config.indexing.indexed_paths.iter().collect();
                    let awaiting_index = config_set.difference(&stored_set).count();
                    if awaiting_index > 0
                        && config.semantic_search.enabled
                        && !needs_semantic_search
                    {
                        eprintln!(
                            "{awaiting_index} configured root(s) not yet indexed; run 'codanna index' to index them"
                        );
                    } else {
                        // Sync with current config (settings.toml is source of truth)
                        match idx.sync_with_config(
                            stored_paths,
                            &config.indexing.indexed_paths,
                            show_progress,
                        ) {
                            Ok(stats) => {
                                if stats.has_changes() {
                                    sync_made_changes = Some(true);
                                    if stats.added_dirs > 0 {
                                        tracing::info!(
                                            target: "sync",
                                            "indexed {} directories ({} files, {} symbols)",
                                            stats.added_dirs, stats.files_indexed, stats.symbols_found
                                        );
                                    }
                                    if stats.removed_dirs > 0 {
                                        tracing::info!(
                                            target: "sync",
                                            "removed {} directories from index",
                                            stats.removed_dirs
                                        );
                                    }
                                    if stats.files_modified > 0 || stats.files_added > 0 {
                                        tracing::info!(
                                            target: "sync",
                                            "synced {} modified, {} new files",
                                            stats.files_modified, stats.files_added
                                        );
                                    }

                                    // Save updated index
                                    if let Err(e) = persistence.save_facade(idx) {
                                        tracing::warn!(target: "sync", "failed to save updated index: {e}");
                                    }
                                } else {
                                    sync_made_changes = Some(false);
                                }
                            }
                            Err(e) => {
                                eprintln!("\nFailed to sync indexed paths: {e}");
                                let suggestions = e.recovery_suggestions();
                                if !suggestions.is_empty() {
                                    eprintln!("\nRecovery steps:");
                                    for suggestion in suggestions {
                                        eprintln!("  - {suggestion}");
                                    }
                                }
                                use codanna::io::ExitCode;
                                let exit_code = ExitCode::from_error(&e);
                                std::process::exit(exit_code as i32);
                            }
                        }
                    }
                }
                Err(e) => {
                    eprintln!("\nWarning: Could not load index metadata; skipping sync: {e}");
                    tracing::debug!(
                        target: "cli",
                        "expected path: {}",
                        codanna::parsing::paths::render_absolute_path(
                            &config.index_path.join("metadata.json")
                        )
                        .display()
                    );

                    eprintln!("\nRecovery steps:");
                    let suggestions = e.recovery_suggestions();
                    if suggestions.is_empty() {
                        eprintln!("  - Run 'codanna index' to rebuild metadata");
                    } else {
                        for suggestion in suggestions {
                            eprintln!("  - {suggestion}");
                        }
                    }
                    eprintln!("  - Or use 'codanna index --force' for a full rebuild");

                    sync_made_changes = None;
                }
            }
        }
    }

    match cli.command {
        Commands::Init { force } => {
            codanna::cli::commands::init::run_init(force);
        }

        Commands::Config { sources } => {
            // Refresh the provenance snapshot with CLI-flag mutations so the
            // display reflects the process's actual settings: recompute from
            // the final (resolved) settings plus the stored layer inputs,
            // then mark the CLI-flag leaves.
            loaded.settings = config.clone();
            loaded.reattribute();
            let mut cli_keys = Vec::new();
            if cli.no_intent {
                cli_keys.push("recall.intent");
            }
            if cli.no_ladder {
                cli_keys.push("recall.ladder");
            }
            if cli.no_gate {
                cli_keys.push("recall.gate");
            }
            if cli.debug {
                cli_keys.push("recall.debug_flow");
            }
            loaded.mark_cli(&cli_keys);
            codanna::cli::commands::init::run_config(&config, sources, &loaded);
        }

        Commands::Parse {
            file,
            output,
            max_depth,
            all_nodes,
        } => {
            codanna::cli::commands::parse::run(&file, output, max_depth, all_nodes);
        }

        Commands::McpTest {
            server_binary,
            tool,
            args,
            delay,
        } => {
            use codanna::mcp::client::CodeIntelligenceClient;

            let server_path = server_binary.unwrap_or_else(|| {
                std::env::current_exe().expect("Failed to get current executable path")
            });

            if let Err(e) = CodeIntelligenceClient::test_server(
                server_path,
                cli.config.clone(),
                tool,
                args,
                delay,
            )
            .await
            {
                eprintln!("MCP test failed: {e}");
                std::process::exit(1);
            }
        }

        Commands::Serve {
            watch,
            watch_interval,
            http,
            https,
            bind,
        } => {
            use codanna::cli::commands::serve::{ServeArgs, run as run_serve};
            run_serve(
                ServeArgs {
                    watch,
                    watch_interval,
                    http,
                    https,
                    bind,
                    config_file: cli.config.clone(),
                    include_user,
                },
                config,
                settings,
                indexer.expect("serve requires indexer"),
                index_path,
            )
            .await;
        }

        Commands::Index {
            paths,
            force,
            no_progress,
            dry_run,
            max_files,
            ..
        } => {
            use codanna::cli::commands::index::{IndexArgs, run as run_index};
            // Progress enabled by default from settings, --no-progress overrides
            let progress = config.indexing.show_progress && !no_progress;
            run_index(
                IndexArgs {
                    paths,
                    force,
                    progress,
                    dry_run,
                    max_files,
                    cli_config: cli.config.clone(),
                    include_user,
                },
                &mut config,
                indexer.as_mut().expect("index requires indexer"),
                &persistence,
                sync_made_changes,
            );
        }

        Commands::Purpose { .. } => unreachable!("purpose dispatches before facade setup"),
        Commands::AddDir { path } => {
            codanna::cli::commands::directories::run_add_dir(
                path,
                cli.config.as_deref(),
                include_user,
            );
        }

        Commands::RemoveDir { path } => {
            codanna::cli::commands::directories::run_remove_dir(
                path,
                cli.config.as_deref(),
                include_user,
            );
        }

        Commands::ListDirs => {
            codanna::cli::commands::directories::run_list_dirs(&config);
        }

        Commands::Check { paths, json } => {
            let code = codanna::cli::commands::check::run(
                codanna::cli::commands::check::CheckArgs { paths, json },
                indexer.as_ref().expect("check requires indexer"),
                &config,
            );
            std::process::exit(code as i32);
        }

        Commands::Fix {
            paths,
            check,
            json,
            waves,
            revert,
        } => {
            let code = codanna::cli::commands::fix::run(
                codanna::cli::commands::fix::FixArgs {
                    paths,
                    check,
                    json,
                    waves,
                    revert,
                },
                indexer.as_mut().expect("fix requires indexer"),
                &config,
                &persistence,
            );
            std::process::exit(code as i32);
        }

        Commands::Explain {
            query,
            json,
            plan,
            limit,
            chat,
            trace,
            rounds,
            round_chars,
        } => {
            let chat =
                codanna::explain::ChatExecutionPlan::resolve(&config, chat).serving_requested;
            let code = codanna::cli::commands::explain::run(
                codanna::explain::ExplainArgs {
                    query,
                    json,
                    plan_only: plan,
                    limit,
                    chat,
                    trace: trace || cli.debug,
                    rounds,
                    round_chars,
                },
                indexer.as_ref().expect("explain requires indexer"),
            );
            std::process::exit(code as i32);
        }

        Commands::Retrieve { query } => {
            let exit_code = codanna::cli::commands::retrieve::run(
                query,
                indexer.as_ref().expect("retrieve requires indexer"),
            );
            std::process::exit(exit_code as i32);
        }

        Commands::Prune {
            deadcode,
            dep,
            json,
            paths,
        } => {
            // Union CLI `--dep` (repeatable, alias `--dependent`) with
            // `[dead-code] dependents` from settings; canonicalize before
            // dedupe so `<ws>/../dep` and `<ws>/dep` count once, and never
            // fail on missing sidecars (gaps, not errors, per report contract).
            let mut dependents = dep;
            dependents.extend(config.dead_code.dependents.clone());
            dependents = dependents
                .into_iter()
                .map(|p| p.canonicalize().unwrap_or(p))
                .collect();
            dependents.sort();
            dependents.dedup();
            let code = codanna::cli::commands::prune::run(
                codanna::cli::commands::prune::PruneArgs {
                    deadcode,
                    dependents,
                    json,
                    paths,
                    crate_name: config.dead_code.crate_name.clone(),
                },
                indexer.as_ref().expect("prune requires indexer"),
            );
            std::process::exit(code as i32);
        }

        Commands::Dump {
            symbols,
            edges,
            relation,
            kind,
        } => {
            let filter = codanna::dump::DumpFilter {
                rows: match (symbols, edges) {
                    (true, _) => codanna::dump::Rows::Symbols,
                    (_, true) => codanna::dump::Rows::Relationships,
                    _ => codanna::dump::Rows::All,
                },
                relation,
                kind,
            };
            let exit_code = codanna::cli::commands::dump::run(
                indexer.as_ref().expect("dump requires indexer"),
                &config,
                &filter,
            );
            std::process::exit(exit_code as i32);
        }

        Commands::Mcp {
            tool,
            positional,
            args,
            json,
            fields,
            watch,
        } => {
            let mut indexer = indexer.expect("mcp requires indexer");

            // If --watch is enabled, check for file changes and reindex.
            // `explain` stays read-only even if --watch is passed.
            if watch && tool != "explain" {
                let paths = config.get_indexed_paths();
                if !paths.is_empty() {
                    let mut total_indexed = 0usize;
                    for path in &paths {
                        if path.is_dir() {
                            // Run incremental indexing (force=false)
                            match indexer.index_directory_with_options(
                                path, false, // no progress bars for watch mode
                                false, // not dry run
                                false, // not force (incremental)
                                None,  // no max_files limit
                            ) {
                                Ok(stats) => total_indexed += stats.files_indexed,
                                Err(e) => {
                                    tracing::warn!(target: "mcp", "watch reindex failed for {}: {e}", codanna::parsing::paths::render_absolute_path(path).display());
                                }
                            }
                        }
                    }
                    // Only save if changes were made
                    if total_indexed > 0 {
                        if let Err(e) = persistence.save_facade(&indexer) {
                            tracing::warn!(target: "mcp", "failed to save index after watch reindex: {e}");
                        }
                    }
                }
            }

            codanna::cli::commands::mcp::run(
                tool, positional, args, json, fields, indexer, &config,
            )
            .await;
        }

        Commands::Benchmark {
            language,
            file,
            decision_report,
            choice_report,
            backend,
            by_spec,
            promote,
            chat_probe,
            recall_report,
        } => {
            if choice_report {
                codanna::cli::commands::benchmark::run_choice_calibration_report(
                    &config,
                    backend.as_deref(),
                    by_spec,
                    promote,
                );
            } else if decision_report {
                codanna::cli::commands::benchmark::run_decision_report(
                    &config,
                    backend.as_deref(),
                    by_spec,
                    promote,
                );
            } else if recall_report {
                codanna::cli::commands::benchmark::run_recall_report();
            } else if chat_probe {
                codanna::cli::commands::benchmark::run_chat_probe(&config);
            } else {
                codanna::cli::commands::benchmark::run(&language, file);
            }
        }

        Commands::Plugin { action } => {
            codanna::cli::commands::plugin::run(action, &config);
        }

        Commands::Documents { action } => {
            codanna::cli::commands::documents::run(
                action,
                &config,
                cli.config.as_ref(),
                include_user,
            );
        }

        Commands::Profile { action } => {
            codanna::cli::commands::profile::run(action);
        }

        Commands::GrantRemoteEmbedding => {
            match codanna::semantic::provision_remote_embedding_grant(&config) {
                Ok(path) => {
                    println!(
                        "Granted remote embeddings; grant written to {}",
                        path.display()
                    );
                }
                Err(e) => {
                    eprintln!("Error: {e}");
                    std::process::exit(1);
                }
            }
        }
    }
}

#[cfg(test)]
mod seed_indexer_tests {
    use super::*;
    use std::fs;
    use std::sync::Arc;
    use tempfile::TempDir;

    #[test]
    fn test_seed_indexer_with_config_paths_tracks_configured_roots() {
        let temp_dir = TempDir::new().unwrap();
        let parent = temp_dir.path().join("parent");
        let child = parent.join("child");
        fs::create_dir_all(&child).unwrap();

        let settings = Settings {
            index_path: temp_dir.path().join("index"),
            ..Settings::default()
        };
        let mut indexer =
            IndexFacade::new(Arc::new(settings)).expect("Failed to create IndexFacade");
        assert!(indexer.get_indexed_paths().is_empty());

        let canonical_parent = parent.canonicalize().unwrap();
        let report =
            seed_indexer_with_config_paths(&mut indexer, std::slice::from_ref(&canonical_parent));
        assert_eq!(report.newly_seeded.len(), 1);
        assert_eq!(report.newly_seeded[0], canonical_parent);
        assert!(report.missing_paths.is_empty());

        let tracked: Vec<_> = indexer.get_indexed_paths().iter().cloned().collect();
        assert_eq!(tracked.len(), 1);
        assert_eq!(tracked[0], canonical_parent);

        // Adding a child after the parent should be a no-op
        let canonical_child = child.canonicalize().unwrap();
        let child_report =
            seed_indexer_with_config_paths(&mut indexer, std::slice::from_ref(&canonical_child));
        assert!(
            child_report.newly_seeded.is_empty(),
            "child seeding should not add new directories"
        );
        let tracked_after_child: Vec<_> = indexer.get_indexed_paths().iter().cloned().collect();
        assert_eq!(tracked_after_child.len(), 1, "child should not be tracked");
        assert_eq!(tracked_after_child[0], canonical_parent);
    }

    #[test]
    fn test_seed_indexer_with_config_paths_reports_missing() {
        let temp_dir = TempDir::new().unwrap();
        let missing = temp_dir.path().join("missing_dir");

        let settings = Arc::new(Settings {
            index_path: temp_dir.path().join("index"),
            ..Settings::default()
        });
        let mut indexer = IndexFacade::new(settings).expect("Failed to create IndexFacade");

        let report = seed_indexer_with_config_paths(&mut indexer, std::slice::from_ref(&missing));
        assert!(
            report.newly_seeded.is_empty(),
            "missing directory should not be seeded"
        );
        assert_eq!(report.missing_paths.len(), 1);
        assert_eq!(report.missing_paths[0], missing);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use clap::CommandFactory;

    /// Verifies CLI structure is valid at compile time.
    ///
    /// Uses clap's debug_assert to catch configuration errors.
    #[test]
    fn verify_cli() {
        // This test ensures the CLI structure is valid
        Cli::command().debug_assert();
    }
}
