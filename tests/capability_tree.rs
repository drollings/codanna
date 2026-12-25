//! Capability tree: markdown branches, code/comment nodes, stable keys,
//! hash sensitivity and propagation, incremental equivalence, and
//! README mapping through the shared reference parser.

use std::collections::{HashMap, HashSet};

use codanna::capability_tree::{
    CapabilityNodeKind, TreeOwnerInput, apply_owner_changes, build_capability_tree, hash_parts,
    normalize_text, text_hash,
};
use codanna::parsing::Language;
use codanna::parsing::comments::extract_comment_spans;
use codanna::{FileId, Range, Symbol, SymbolId, SymbolKind};

fn symbol(id: u32, name: &str, kind: SymbolKind, line: u32, doc: &str) -> Symbol {
    let mut sym = Symbol::new(
        SymbolId::new(id).expect("id"),
        name.to_string(),
        kind,
        FileId::new(1).expect("file id"),
        Range::new(line, 0, line, 20),
    );
    sym.file_path = "src/engine.rs".into();
    sym.doc_comment = Some(doc.into());
    sym.signature = Some(format!("fn {name}()").into());
    sym.module_path = Some("crate::engine".into());
    sym
}

fn code_input(symbols: Vec<Symbol>) -> TreeOwnerInput {
    TreeOwnerInput::Code(codanna::capability_tree::CodeFileInput {
        file_path: "src/engine.rs".to_string(),
        language: Language::Rust,
        source_text: "//! Crate inner docs.\n\n/// Alpha engine runs the alpha step.\npub fn alpha_engine() { alpha_step(); }\n\n/// Alpha step does the work.\npub fn alpha_step() {}\n".to_string(),
        symbols,
    })
}

fn markdown_input() -> TreeOwnerInput {
    TreeOwnerInput::Markdown {
        file_path: "README.md".to_string(),
        body: "Welcome to the project.\n\n# Guide\n\n## Install\n\nInstall steps live here.\n\n# API\n\n## Reference\n\nReference body text.\n\n```\n# Not a heading\n```\n".to_string(),
    }
}

#[test]
fn markdown_tree_rebuilds_bodyless_branches_and_skips_fenced_headings() {
    let build = build_capability_tree(&[markdown_input()]);
    let by_title_kind: Vec<(&str, CapabilityNodeKind)> = build
        .nodes
        .iter()
        .map(|node| (node.title.as_str(), node.kind))
        .collect();
    assert!(
        by_title_kind.contains(&("API", CapabilityNodeKind::Section)),
        "bodyless API branch rebuilt from its child path: {by_title_kind:?}"
    );
    assert!(
        by_title_kind.contains(&("Guide", CapabilityNodeKind::Section)),
        "bodyless Guide branch (only an Install child) rebuilt: {by_title_kind:?}"
    );
    assert!(
        !build.nodes.iter().any(|node| node.title == "Not a heading"),
        "fenced code headings never become nodes"
    );
    let install = build
        .nodes
        .iter()
        .find(|node| node.title == "Install")
        .expect("install section");
    assert_eq!(
        install.heading_path,
        vec!["Guide".to_string(), "Install".to_string()]
    );
    // Parent is the Guide branch node.
    let parent = build
        .node(install.parent_key.as_deref().expect("parent"))
        .expect("parent exists");
    assert_eq!(parent.title, "Guide");
    // Preamble section exists under the document title.
    assert!(
        build
            .nodes
            .iter()
            .any(|node| node.text_excerpt.contains("Welcome to the project.")),
        "preamble text retained"
    );
}

#[test]
fn duplicate_headings_under_different_parents_keep_distinct_keys() {
    let input = TreeOwnerInput::Markdown {
        file_path: "guide.md".to_string(),
        body: "# Guide\n\n## Install\nguide install body\n\n# Other\n\n## Install\nother install body\n".to_string(),
    };
    let build = build_capability_tree(&[input]);
    let installs: Vec<_> = build
        .nodes
        .iter()
        .filter(|node| node.title == "Install")
        .collect();
    assert_eq!(installs.len(), 2);
    assert_ne!(installs[0].key, installs[1].key);
    assert_ne!(installs[0].parent_key, installs[1].parent_key);
}

#[test]
fn tree_invariants_hold_single_parent_acyclic_and_edges_resolve() {
    let build = build_capability_tree(&[
        markdown_input(),
        code_input(vec![
            symbol(
                7,
                "alpha_engine",
                SymbolKind::Function,
                3,
                "Alpha engine docs.",
            ),
            symbol(9, "alpha_step", SymbolKind::Function, 6, "Alpha step docs."),
        ]),
    ]);
    let keys: HashSet<&str> = build.nodes.iter().map(|node| node.key.as_str()).collect();
    assert_eq!(keys.len(), build.nodes.len(), "node keys are unique");
    for node in &build.nodes {
        if let Some(parent) = &node.parent_key {
            assert!(
                keys.contains(parent.as_str()),
                "parent exists for {}",
                node.title
            );
        }
        for edge in &node.cross_refs {
            assert!(
                keys.contains(edge.target_key.as_str()),
                "edge target exists: {edge:?}"
            );
        }
        // Parent chain terminates (no cycles).
        let mut seen = HashSet::new();
        let mut current: Option<&str> = Some(node.key.as_str());
        while let Some(key) = current {
            assert!(seen.insert(key.to_string()), "cycle through {key}");
            current = build.node(key).and_then(|n| n.parent_key.as_deref());
        }
    }
    // Comment blocks exist and attach into the containment tree.
    let comments: Vec<_> = build
        .nodes
        .iter()
        .filter(|node| node.kind == CapabilityNodeKind::CommentBlock)
        .collect();
    assert!(
        !comments.is_empty(),
        "comment spans become comment-block nodes"
    );
}

#[test]
fn node_keys_are_stable_across_symbol_id_shuffles_and_input_order() {
    let first = build_capability_tree(&[code_input(vec![
        symbol(
            3,
            "alpha_engine",
            SymbolKind::Function,
            3,
            "Alpha engine docs.",
        ),
        symbol(
            11,
            "alpha_step",
            SymbolKind::Function,
            6,
            "Alpha step docs.",
        ),
    ])]);
    let second = build_capability_tree(&[code_input(vec![
        symbol(
            42,
            "alpha_step",
            SymbolKind::Function,
            6,
            "Alpha step docs.",
        ),
        symbol(
            77,
            "alpha_engine",
            SymbolKind::Function,
            3,
            "Alpha engine docs.",
        ),
    ])]);
    let keys = |build: &codanna::capability_tree::CapabilityTreeBuild| -> HashSet<String> {
        build
            .nodes
            .iter()
            .filter(|node| node.kind == CapabilityNodeKind::Symbol)
            .map(|node| node.key.clone())
            .collect()
    };
    assert_eq!(
        keys(&first),
        keys(&second),
        "durable keys ignore symbol ids and input order"
    );
    assert_eq!(first.state_hash(), second.state_hash());
}

#[test]
fn hashes_are_sensitive_and_subtree_changes_propagate_to_ancestors_only() {
    assert_ne!(text_hash("alpha beta"), text_hash("alpha betb"));
    assert_ne!(text_hash("alpha beta"), text_hash("alpha  beta"));
    assert_eq!(
        normalize_text("alpha \nbeta\n"),
        normalize_text("alpha\nbeta")
    );
    assert_ne!(
        hash_parts("capability-text", &["ab", "c"]),
        hash_parts("capability-text", &["a", "bc"])
    );

    let base = build_capability_tree(&[markdown_input()]);
    let changed_input = TreeOwnerInput::Markdown {
        file_path: "README.md".to_string(),
        body: "Welcome to the project.\n\n# Guide\n\n## Install\n\nInstall steps CHANGED here.\n\n# API\n\n## Reference\n\nReference body text.\n\n```\n# Not a heading\n```\n".to_string(),
    };
    let changed = build_capability_tree(&[changed_input]);
    let by_key: HashMap<&str, &codanna::capability_tree::CapabilityNode> = changed
        .nodes
        .iter()
        .map(|node| (node.key.as_str(), node))
        .collect();
    let mut changed_subtrees = 0;
    let mut unchanged_subtrees = 0;
    for node in &base.nodes {
        let other = by_key
            .get(node.key.as_str())
            .expect("same keys across builds");
        if node.subtree_hash != other.subtree_hash {
            changed_subtrees += 1;
        } else {
            unchanged_subtrees += 1;
        }
    }
    assert!(
        changed_subtrees >= 3,
        "section, branch/title, and workspace subtrees change: {changed_subtrees}"
    );
    assert!(
        unchanged_subtrees >= 1,
        "unrelated subtrees stay stable: {unchanged_subtrees}"
    );
    assert_ne!(base.state_hash(), changed.state_hash());
}

#[test]
fn incremental_owner_updates_equal_full_rebuilds() {
    let owner_a = TreeOwnerInput::Markdown {
        file_path: "a.md".to_string(),
        body: "# A\n\nalpha body\n\n## A1\n\na1 body\n".to_string(),
    };
    let owner_b = code_input(vec![symbol(
        1,
        "alpha_engine",
        SymbolKind::Function,
        3,
        "Engine docs.",
    )]);
    let owner_c = TreeOwnerInput::Markdown {
        file_path: "c.md".to_string(),
        body: "# C\n\ncharlie body\n".to_string(),
    };
    let full_before = build_capability_tree(&[owner_a.clone(), owner_b.clone(), owner_c.clone()]);

    let updated_b = TreeOwnerInput::Code(codanna::capability_tree::CodeFileInput {
        file_path: "src/engine.rs".to_string(),
        language: Language::Rust,
        source_text: "//! Updated crate docs.\n\n/// Alpha engine runs the alpha step.\npub fn alpha_engine() { alpha_step(); }\n\n/// Alpha step does the work.\npub fn alpha_step() {}\n\n/// Extra helper.\npub fn extra_helper() {}\n".to_string(),
        symbols: vec![
            symbol(1, "alpha_engine", SymbolKind::Function, 3, "Engine docs."),
            symbol(2, "alpha_step", SymbolKind::Function, 6, "Step docs."),
            symbol(3, "extra_helper", SymbolKind::Function, 9, "Extra docs."),
        ],
    });
    let incremental = apply_owner_changes(&full_before, vec![updated_b.clone()], &[]);
    let full_after = build_capability_tree(&[owner_a, updated_b, owner_c]);
    assert_eq!(
        incremental.nodes, full_after.nodes,
        "incremental nodes equal full rebuild"
    );
    assert_eq!(incremental.state.state_hash, full_after.state.state_hash);

    // Deletion matches a full rebuild without the owner.
    let after_delete = apply_owner_changes(&full_before, vec![], &["a.md".to_string()]);
    let full_without_a = build_capability_tree(&[
        code_input(vec![symbol(
            1,
            "alpha_engine",
            SymbolKind::Function,
            3,
            "Engine docs.",
        )]),
        TreeOwnerInput::Markdown {
            file_path: "c.md".to_string(),
            body: "# C\n\ncharlie body\n".to_string(),
        },
    ]);
    assert_eq!(after_delete.nodes, full_without_a.nodes);
    assert_eq!(
        after_delete.state.state_hash,
        full_without_a.state.state_hash
    );
}

#[test]
fn readme_mapping_resolves_doc_references_and_rejects_escapes() {
    let readme = TreeOwnerInput::Markdown {
        file_path: "README.md".to_string(),
        body: "# Project\n\nStart with `src/engine.rs :: alpha_engine` and the `docs/guide.md` file.\nAlso see `../outside.rs :: escape_attempt` and `/etc/passwd`.\n".to_string(),
    };
    let guide = TreeOwnerInput::Markdown {
        file_path: "docs/guide.md".to_string(),
        body: "# Guide\n\nguide body\n".to_string(),
    };
    let build = build_capability_tree(&[
        readme,
        guide,
        code_input(vec![symbol(
            5,
            "alpha_engine",
            SymbolKind::Function,
            3,
            "Engine docs.",
        )]),
    ]);
    let readme_title = build
        .nodes
        .iter()
        .find(|node| {
            node.kind == CapabilityNodeKind::DocumentTitle && node.file_path == "README.md"
        })
        .expect("readme title node");
    let section = build
        .nodes
        .iter()
        .find(|node| node.file_path == "README.md" && node.kind == CapabilityNodeKind::Section)
        .expect("readme section");
    let _ = readme_title;
    let targets: Vec<&str> = section
        .cross_refs
        .iter()
        .map(|e| e.target_key.as_str())
        .collect();
    let symbol_node = build
        .nodes
        .iter()
        .find(|node| node.kind == CapabilityNodeKind::Symbol && node.title == "alpha_engine")
        .expect("symbol node");
    let file_node = build
        .nodes
        .iter()
        .find(|node| node.kind == CapabilityNodeKind::File && node.file_path == "src/engine.rs")
        .expect("file node");
    assert!(
        targets.contains(&symbol_node.key.as_str()),
        "symbol ref resolved: {targets:?}"
    );
    assert!(
        targets.contains(&file_node.key.as_str()),
        "file ref resolved: {targets:?}"
    );
    assert!(
        !section
            .cross_refs
            .iter()
            .any(|e| e.detail.contains("outside") || e.detail.contains("passwd")),
        "escape references never resolve: {:?}",
        section.cross_refs
    );
    // Workspace links to the README branch.
    let root = build
        .nodes
        .iter()
        .find(|node| node.kind == CapabilityNodeKind::Workspace)
        .expect("root");
    assert!(
        root.cross_refs
            .iter()
            .any(|e| e.target_key == readme_title.key),
        "workspace related edge to README: {:?}",
        root.cross_refs
    );
}

#[test]
fn comment_extraction_leaves_production_doc_comments_untouched() {
    use codanna::parsing::ParserFactory;
    let code = "//! Crate inner docs only here.\n\n/// Alpha engine runs the alpha step.\npub fn alpha_engine() {}\n";
    let spans = extract_comment_spans(Language::Rust, code);
    assert!(
        spans
            .iter()
            .any(|span| span.normalized_text == "Crate inner docs only here."),
        "inner doc span extracted: {spans:?}"
    );

    let factory = ParserFactory::new(std::sync::Arc::new(codanna::config::Settings::default()));
    let mut parser = factory.create_parser(Language::Rust).expect("rust parser");
    let mut counter = codanna::types::SymbolCounter::new();
    let symbols = parser.parse(code, FileId::new(1).expect("file id"), &mut counter);
    let engine = symbols
        .iter()
        .find(|s| &*s.name == "alpha_engine")
        .expect("engine symbol");
    assert_eq!(
        engine.doc_comment.as_deref(),
        Some("Alpha engine runs the alpha step."),
        "production doc comment extraction is unchanged (outer docs only)"
    );
    assert!(
        !symbols.iter().any(|s| s
            .doc_comment
            .as_deref()
            .is_some_and(|doc| doc.contains("Crate inner"))),
        "inner crate docs stay out of production doc comments"
    );
}

fn sample_build() -> codanna::capability_tree::CapabilityTreeBuild {
    build_capability_tree(&[
        markdown_input(),
        code_input(vec![
            symbol(
                7,
                "alpha_engine",
                SymbolKind::Function,
                3,
                "Alpha engine docs.",
            ),
            symbol(9, "alpha_step", SymbolKind::Function, 6, "Alpha step docs."),
        ]),
    ])
}

#[test]
fn capability_nodes_round_trip_and_stay_isolated_from_symbols() {
    let dir = tempfile::tempdir().expect("tempdir");
    let settings = codanna::config::Settings::default();
    let index = codanna::storage::DocumentIndex::new(dir.path(), &settings).expect("index");
    let build = sample_build();
    index.start_batch().expect("batch");
    for node in &build.nodes {
        index.index_capability_node(node).expect("node indexes");
    }
    index
        .index_capability_tree_state(&build.state)
        .expect("state indexes");
    index.commit_batch().expect("commit");

    let (state, nodes) = index
        .load_capability_tree_snapshot()
        .expect("snapshot loads");
    assert_eq!(
        state.as_ref().map(|s| s.state_hash.as_str()),
        Some(build.state_hash())
    );
    assert_eq!(nodes.len(), build.nodes.len());
    let mut loaded_keys: Vec<&str> = nodes.iter().map(|n| n.key.as_str()).collect();
    loaded_keys.sort();
    let mut built_keys: Vec<&str> = build.nodes.iter().map(|n| n.key.as_str()).collect();
    built_keys.sort();
    assert_eq!(loaded_keys, built_keys);

    let hits = index
        .search_capability_nodes(&["alpha_engine".to_string()], 10)
        .expect("search");
    assert!(
        hits.iter().any(|node| node.title == "alpha_engine"),
        "text search finds the node"
    );
    let owned = index
        .capability_nodes_for_owner("src/engine.rs")
        .expect("owner nodes");
    assert!(owned.iter().all(|node| node.file_path == "src/engine.rs"));
    assert!(owned.iter().any(|node| node.title == "alpha_engine"));

    // Symbol populations never see capability documents.
    let symbols = index
        .find_symbols_by_name("alpha_engine", None)
        .expect("symbol search");
    assert!(
        symbols.is_empty(),
        "capability docs never satisfy symbol lookup"
    );
    let searched = index
        .search("alpha_engine", 10, None, None, None)
        .expect("full-text search");
    assert!(
        searched.iter().all(|hit| hit.name != "alpha_engine"),
        "capability docs never appear in symbol search: {searched:?}"
    );
}

#[test]
fn capability_batch_rollback_preserves_the_committed_tree() {
    let dir = tempfile::tempdir().expect("tempdir");
    let settings = codanna::config::Settings::default();
    let index = codanna::storage::DocumentIndex::new(dir.path(), &settings).expect("index");
    let build = sample_build();
    index.start_batch().expect("batch");
    for node in &build.nodes {
        index.index_capability_node(node).expect("node indexes");
    }
    index
        .index_capability_tree_state(&build.state)
        .expect("state");
    index.commit_batch().expect("commit");

    index.start_batch().expect("batch");
    index.delete_all_capability_nodes().expect("stage delete");
    index.rollback_batch().expect("rollback");

    let (state, nodes) = index
        .load_capability_tree_snapshot()
        .expect("snapshot after rollback");
    assert_eq!(
        state.as_ref().map(|s| s.state_hash.as_str()),
        Some(build.state_hash())
    );
    assert_eq!(
        nodes.len(),
        build.nodes.len(),
        "rollback discards staged deletes"
    );
}

#[test]
fn capability_snapshot_reads_write_no_files() {
    let dir = tempfile::tempdir().expect("tempdir");
    let settings = codanna::config::Settings::default();
    let index = codanna::storage::DocumentIndex::new(dir.path(), &settings).expect("index");
    let build = sample_build();
    index.start_batch().expect("batch");
    for node in &build.nodes {
        index.index_capability_node(node).expect("node indexes");
    }
    index
        .index_capability_tree_state(&build.state)
        .expect("state");
    index.commit_batch().expect("commit");

    let snapshot_files = |root: &std::path::Path| -> Vec<(std::path::PathBuf, Vec<u8>)> {
        let mut out = Vec::new();
        let mut stack = vec![root.to_path_buf()];
        while let Some(current) = stack.pop() {
            for entry in std::fs::read_dir(&current).expect("read dir").flatten() {
                let path = entry.path();
                if path.is_dir() {
                    stack.push(path);
                } else {
                    out.push((path.clone(), std::fs::read(&path).unwrap_or_default()));
                }
            }
        }
        out.sort();
        out
    };
    let before = snapshot_files(dir.path());
    let _ = index.load_capability_tree_snapshot().expect("snapshot");
    let _ = index
        .search_capability_nodes(&["alpha".to_string()], 5)
        .expect("search");
    let _ = index
        .capability_nodes_for_owner("README.md")
        .expect("owner");
    assert_eq!(
        before,
        snapshot_files(dir.path()),
        "read paths write no files"
    );
}

fn write_workspace() -> (
    tempfile::TempDir,
    codanna::capability_tree::CapabilitySyncScope,
) {
    let dir = tempfile::tempdir().expect("tempdir");
    std::fs::create_dir_all(dir.path().join("src")).expect("src dir");
    std::fs::write(
        dir.path().join("README.md"),
        "# Project\n\nStart with `src/engine.rs :: alpha_engine`.\n\n## Install\n\nInstall the engine.\n",
    )
    .expect("write readme");
    std::fs::write(
        dir.path().join("src/engine.rs"),
        "/// Alpha engine runs the alpha step.\npub fn alpha_engine() { alpha_step(); }\n/// Alpha step does the work.\npub fn alpha_step() {}\n",
    )
    .expect("write engine");
    let scope = codanna::capability_tree::CapabilitySyncScope {
        workspace_root: dir.path().to_path_buf(),
        markdown_files: vec!["README.md".to_string()],
        code_files: vec![("src/engine.rs".to_string(), Language::Rust)],
    };
    (dir, scope)
}

#[test]
fn sync_incremental_equals_full_rebuild_and_replaces_state() {
    let (workspace, scope) = write_workspace();
    let settings = codanna::config::Settings::default();
    let dir_a = tempfile::tempdir().expect("index a");
    let index_a = codanna::storage::DocumentIndex::new(dir_a.path(), &settings).expect("index a");
    let state1 = codanna::capability_tree::sync_capability_tree(&index_a, &settings, &scope)
        .expect("first sync");
    let (_s1, nodes1) = index_a.load_capability_tree_snapshot().expect("snapshot 1");
    assert!(nodes1.iter().any(|n| n.title == "alpha_engine"));

    // Change one owner, sync again incrementally.
    std::fs::write(
        workspace.path().join("src/engine.rs"),
        "/// Alpha engine runs the alpha step.\npub fn alpha_engine() { alpha_step(); }\n/// Alpha step does the work.\npub fn alpha_step() {}\n/// Extra helper runs last.\npub fn extra_helper() {}\n",
    )
    .expect("rewrite engine");
    let state2 = codanna::capability_tree::sync_capability_tree(&index_a, &settings, &scope)
        .expect("incremental sync");
    assert_ne!(state1.state_hash, state2.state_hash);

    // A fresh index synced from scratch must land on identical nodes/state.
    let dir_b = tempfile::tempdir().expect("index b");
    let index_b = codanna::storage::DocumentIndex::new(dir_b.path(), &settings).expect("index b");
    let state_full = codanna::capability_tree::sync_capability_tree(&index_b, &settings, &scope)
        .expect("full sync");
    let (_sa, nodes_a) = index_a.load_capability_tree_snapshot().expect("snapshot a");
    let (_sb, nodes_b) = index_b.load_capability_tree_snapshot().expect("snapshot b");
    assert_eq!(state2.state_hash, state_full.state_hash);
    assert_eq!(
        nodes_a, nodes_b,
        "incremental persistence equals full rebuild"
    );
    assert!(nodes_a.iter().any(|n| n.title == "extra_helper"));
}

#[test]
fn sync_skips_symlink_escapes_and_repairs_version_mismatch() {
    let (workspace, mut scope) = write_workspace();
    let outside = tempfile::tempdir().expect("outside");
    std::fs::write(outside.path().join("secret.rs"), "pub fn secret() {}\n").expect("outside file");
    std::os::unix::fs::symlink(
        outside.path().join("secret.rs"),
        workspace.path().join("src/linked.rs"),
    )
    .expect("symlink");
    scope
        .code_files
        .push(("src/linked.rs".to_string(), Language::Rust));

    let settings = codanna::config::Settings::default();
    let dir = tempfile::tempdir().expect("index");
    let index = codanna::storage::DocumentIndex::new(dir.path(), &settings).expect("index");
    // Poison the stored state with a foreign schema version.
    let mut bogus = codanna::capability_tree::CapabilityTreeState {
        schema_version: 999,
        generation: 7,
        owner_hashes: Default::default(),
        state_hash: "bogus".to_string(),
    };
    index.start_batch().expect("batch");
    index.index_capability_tree_state(&bogus).expect("state");
    index.commit_batch().expect("commit");
    let loaded = index.load_capability_tree_state().expect("load");
    assert_eq!(loaded.expect("state present").schema_version, 999);
    bogus.generation = 8;
    let _ = bogus;

    let state = codanna::capability_tree::sync_capability_tree(&index, &settings, &scope)
        .expect("sync repairs mismatch with a fresh build");
    assert_eq!(
        state.schema_version,
        codanna::capability_tree::CAPABILITY_TREE_SCHEMA_VERSION
    );
    let (_loaded_state, nodes) = index.load_capability_tree_snapshot().expect("snapshot");
    assert!(
        !nodes.iter().any(|n| n.file_path == "src/linked.rs"),
        "symlink escaping the workspace root is skipped"
    );
    assert!(nodes.iter().any(|n| n.title == "alpha_engine"));
}

fn lane_fixture() -> (
    tempfile::TempDir,
    std::sync::Arc<codanna::config::Settings>,
    codanna::indexing::IndexFacade,
    codanna::capability_tree::CapabilitySyncScope,
) {
    let (workspace, scope) = write_workspace();
    let mut settings = codanna::config::Settings {
        index_path: workspace.path().join("index"),
        workspace_root: Some(workspace.path().to_path_buf()),
        ..Default::default()
    };
    settings.recall.capability_tree = true;
    let settings = std::sync::Arc::new(settings);
    let mut facade =
        codanna::indexing::IndexFacade::new(std::sync::Arc::clone(&settings)).expect("facade");
    let relative = "src/engine.rs";
    facade
        .index_file(workspace.path().join(relative).to_str().expect("utf8"))
        .expect("index fixture");
    (workspace, settings, facade, scope)
}

fn snapshot_files(root: &std::path::Path) -> Vec<(std::path::PathBuf, Vec<u8>)> {
    let mut out = Vec::new();
    let mut stack = vec![root.to_path_buf()];
    while let Some(current) = stack.pop() {
        for entry in std::fs::read_dir(&current).expect("read dir").flatten() {
            let path = entry.path();
            if path.is_dir() {
                stack.push(path);
            } else {
                out.push((path.clone(), std::fs::read(&path).unwrap_or_default()));
            }
        }
    }
    out.sort();
    out
}

#[test]
fn capability_lane_is_inert_when_the_gate_is_off() {
    let (_workspace, settings, facade, scope) = lane_fixture();
    codanna::capability_tree::sync_capability_tree(facade.document_index(), &settings, &scope)
        .expect("sync");
    let mut off_settings = (*settings).clone();
    off_settings.recall.capability_tree = false;
    let off = codanna::explain::retrieval::retrieve_candidates(
        &facade,
        &off_settings,
        codanna::query::Intent::Conceptual,
        "install alpha engine",
        8,
    );
    let on = codanna::explain::retrieval::retrieve_candidates(
        &facade,
        &settings,
        codanna::query::Intent::Conceptual,
        "install alpha engine",
        8,
    );
    // Gate-off output carries no lane gaps and no lane round.
    assert!(
        !off.gaps
            .iter()
            .any(|gap| gap.kind.starts_with("capability-tree")),
        "gate off emits no tree gaps: {:?}",
        off.gaps
    );
    assert!(
        !off.investigation.rounds.contains(&"capability-tree"),
        "gate off runs no lane round"
    );
    // Lane additions are bounded by the registered candidate cap.
    let added_rows = on.rows.len().saturating_sub(off.rows.len());
    let added_docs = on.docs.len().saturating_sub(off.docs.len());
    assert!(
        added_rows + added_docs <= codanna::capability_tree::CAPABILITY_TREE_MAX_CANDIDATES,
        "lane additions bounded: rows +{added_rows} docs +{added_docs}"
    );
    // The expected verified rows/sections are present with the gate on.
    assert!(
        on.rows
            .iter()
            .any(|(item, _)| item.symbol == "alpha_engine"),
        "engine row present: {:?}",
        on.rows
            .iter()
            .map(|(i, _)| i.symbol.clone())
            .collect::<Vec<_>>()
    );
    assert!(
        on.docs.iter().any(|doc| doc.heading == "Install"),
        "install section present: {:?}",
        on.docs.iter().map(|d| d.citation()).collect::<Vec<_>>()
    );
    // Branch context stays inside the shared bounded summary.
    if let Some(summary) = codanna::explain::docs::branch_context_summary(&on.doc_branches) {
        assert!(
            summary.chars().count() <= 320,
            "branch summary bounded: {summary}"
        );
    }
}

#[test]
fn capability_lane_names_missing_and_stale_trees() {
    let (_workspace, settings, facade, scope) = lane_fixture();

    // No sync yet: named unavailable gap, normal retrieval intact.
    let missing = codanna::explain::retrieval::retrieve_candidates(
        &facade,
        &settings,
        codanna::query::Intent::Conceptual,
        "install alpha engine",
        8,
    );
    assert!(
        missing
            .gaps
            .iter()
            .any(|gap| gap.kind == "capability-tree-unavailable"),
        "missing tree named: {:?}",
        missing.gaps
    );
    assert!(!missing.rows.is_empty(), "normal retrieval still serves");

    // Sync, then tamper one section hash: the lane must decline it as stale.
    codanna::capability_tree::sync_capability_tree(facade.document_index(), &settings, &scope)
        .expect("sync");
    let index = facade.document_index();
    let (state, mut nodes) = index.load_capability_tree_snapshot().expect("snapshot");
    for node in nodes.iter_mut() {
        if node.title == "Install" {
            node.text_hash = "tampered-hash".to_string();
        }
    }
    index.start_batch().expect("batch");
    index.delete_all_capability_nodes().expect("delete");
    for node in &nodes {
        index.index_capability_node(node).expect("reindex");
    }
    if let Some(state) = &state {
        index.index_capability_tree_state(state).expect("state");
    }
    index.commit_batch().expect("commit");

    let stale = codanna::explain::retrieval::retrieve_candidates(
        &facade,
        &settings,
        codanna::query::Intent::Conceptual,
        "install alpha engine",
        8,
    );
    assert!(
        stale
            .gaps
            .iter()
            .any(|gap| gap.kind == "capability-tree-stale"),
        "tampered hash declines as stale: {:?}",
        stale.gaps
    );
}

#[test]
fn capability_lane_serving_is_read_only() {
    let (workspace, settings, facade, scope) = lane_fixture();
    codanna::capability_tree::sync_capability_tree(facade.document_index(), &settings, &scope)
        .expect("sync");
    let before_workspace = snapshot_files(workspace.path());
    let index_dir = workspace.path().join("index");
    let before_index = snapshot_files(&index_dir);
    let _bundle = codanna::explain::retrieval::retrieve_candidates(
        &facade,
        &settings,
        codanna::query::Intent::Conceptual,
        "install alpha engine",
        8,
    );
    assert_eq!(
        before_workspace,
        snapshot_files(workspace.path()),
        "workspace untouched"
    );
    assert_eq!(
        before_index,
        snapshot_files(&index_dir),
        "index untouched by lane reads"
    );
}

#[test]
fn comments_never_become_standalone_citations_from_the_lane() {
    let (_workspace, settings, facade, scope) = lane_fixture();
    codanna::capability_tree::sync_capability_tree(facade.document_index(), &settings, &scope)
        .expect("sync");
    let bundle = codanna::explain::retrieval::retrieve_candidates(
        &facade,
        &settings,
        codanna::query::Intent::Conceptual,
        "alpha engine runs step",
        8,
    );
    let real_symbols: HashSet<&str> = ["alpha_engine", "alpha_step"].into_iter().collect();
    for (item, citation) in &bundle.rows {
        assert!(
            real_symbols.contains(item.symbol.as_str()),
            "served row is a real symbol, never comment text: {}",
            item.symbol
        );
        assert_eq!(citation.symbol, item.symbol);
    }
}

fn deep_comment_workspace() -> (
    tempfile::TempDir,
    std::sync::Arc<codanna::config::Settings>,
    codanna::indexing::IndexFacade,
    codanna::capability_tree::CapabilitySyncScope,
) {
    let dir = tempfile::tempdir().expect("tempdir");
    std::fs::create_dir_all(dir.path().join("src")).expect("src dir");
    std::fs::write(
        dir.path().join("src/feature.rs"),
        "//! Alpha telemetry notes covering indexing flow, watcher behavior, query shaping, and steady-state reporting for operators.\n//!\n//! Deep mention of quantumfluxgate controls request budgets.\npub fn alpha_engine() { alpha_step(); }\n/// Alpha step does the work.\npub fn alpha_step() {}\n",
    )
    .expect("write feature");
    let scope = codanna::capability_tree::CapabilitySyncScope {
        workspace_root: dir.path().to_path_buf(),
        markdown_files: Vec::new(),
        code_files: vec![("src/feature.rs".to_string(), Language::Rust)],
    };
    let mut settings = codanna::config::Settings {
        index_path: dir.path().join("index"),
        workspace_root: Some(dir.path().to_path_buf()),
        ..Default::default()
    };
    settings.recall.capability_tree = true;
    let settings = std::sync::Arc::new(settings);
    let mut facade =
        codanna::indexing::IndexFacade::new(std::sync::Arc::clone(&settings)).expect("facade");
    facade
        .index_file(dir.path().join("src/feature.rs").to_str().expect("utf8"))
        .expect("index fixture");
    (dir, settings, facade, scope)
}

#[test]
fn deep_comment_body_terms_reach_the_owning_symbol_only_with_the_lane() {
    let (workspace, settings, facade, scope) = deep_comment_workspace();
    codanna::capability_tree::sync_capability_tree(facade.document_index(), &settings, &scope)
        .expect("sync");
    let mut off_settings = (*settings).clone();
    off_settings.recall.capability_tree = false;
    let off = codanna::explain::retrieval::retrieve_candidates(
        &facade,
        &off_settings,
        codanna::query::Intent::Conceptual,
        "what uses quantumfluxgate",
        8,
    );
    assert!(
        !off.rows
            .iter()
            .any(|(item, _)| item.symbol == "alpha_engine"),
        "normal retrieval misses a deep inner-comment-only term: {:?}",
        off.rows
            .iter()
            .map(|(item, _)| item.symbol.clone())
            .collect::<Vec<_>>()
    );
    let on = codanna::explain::retrieval::retrieve_candidates(
        &facade,
        &settings,
        codanna::query::Intent::Conceptual,
        "what uses quantumfluxgate",
        8,
    );
    assert!(
        on.rows.iter().any(|(item, citation)| {
            item.symbol == "alpha_engine"
                && item.file == "src/feature.rs"
                && citation.file == "src/feature.rs"
                && citation.symbol == "alpha_engine"
        }),
        "verified comment owner surfaces as a cited symbol row: {:?}",
        on.rows
            .iter()
            .map(|(item, _)| format!("{} :: {}", item.file, item.symbol))
            .collect::<Vec<_>>()
    );
    assert!(
        !on.rows
            .iter()
            .any(|(item, _)| item.symbol.contains("quantumfluxgate")),
        "the comment text itself is never cited"
    );
    // The live file still exists and contains the cited symbol.
    let live = std::fs::read_to_string(workspace.path().join("src/feature.rs")).expect("live");
    assert!(live.contains("alpha_engine"));

    // Tampering the comment node hash must decline the owner edge as stale.
    let index = facade.document_index();
    let (state, mut nodes) = index.load_capability_tree_snapshot().expect("snapshot");
    let mut tampered = false;
    for node in nodes.iter_mut() {
        if node.kind == CapabilityNodeKind::CommentBlock {
            node.text_hash = "tampered-comment-hash".to_string();
            tampered = true;
        }
    }
    assert!(tampered, "comment block node exists");
    index.start_batch().expect("batch");
    index.delete_all_capability_nodes().expect("delete");
    for node in &nodes {
        index.index_capability_node(node).expect("reindex");
    }
    if let Some(state) = &state {
        index.index_capability_tree_state(state).expect("state");
    }
    index.commit_batch().expect("commit");
    let stale = codanna::explain::retrieval::retrieve_candidates(
        &facade,
        &settings,
        codanna::query::Intent::Conceptual,
        "what uses quantumfluxgate",
        8,
    );
    assert!(
        !stale
            .rows
            .iter()
            .any(|(item, _)| item.symbol == "alpha_engine"),
        "tampered comment hash must never project the owner: {:?}",
        stale
            .rows
            .iter()
            .map(|(item, _)| item.symbol.clone())
            .collect::<Vec<_>>()
    );
    assert!(
        stale
            .gaps
            .iter()
            .any(|gap| gap.kind == "capability-tree-stale"),
        "tampered comment node names the stale tree: {:?}",
        stale.gaps
    );
}

#[test]
fn deep_section_body_terms_seed_capability_search_and_stale_symbol_hash_declines() {
    let dir = tempfile::tempdir().expect("tempdir");
    std::fs::write(
        dir.path().join("README.md"),
        "# Guide\n\n## Overview\n\nThis guide explains the basic layout of the project for new contributors and operators.\n\nUse quantumfluxgate when coordinating external readers.\n",
    )
    .expect("write readme");
    let scope = codanna::capability_tree::CapabilitySyncScope {
        workspace_root: dir.path().to_path_buf(),
        markdown_files: vec!["README.md".to_string()],
        code_files: Vec::new(),
    };
    let mut settings = codanna::config::Settings {
        index_path: dir.path().join("index"),
        workspace_root: Some(dir.path().to_path_buf()),
        ..Default::default()
    };
    settings.recall.capability_tree = true;
    let index = codanna::storage::DocumentIndex::new(&settings.index_path, &settings)
        .expect("document index");
    codanna::capability_tree::sync_capability_tree(&index, &settings, &scope).expect("sync");
    let hits = index
        .search_capability_nodes(&["quantumfluxgate".to_string()], 8)
        .expect("search");
    assert!(
        hits.iter()
            .any(|node| node.kind == CapabilityNodeKind::Section
                && node.title == "Overview"
                && node.text_excerpt.contains("quantumfluxgate")),
        "deep section body terms seed node search: {:?}",
        hits.iter()
            .map(|node| node.title.clone())
            .collect::<Vec<_>>()
    );

    // Symbol hash tamper declines even when the index still resolves the
    // symbol fresh and its title matches.
    let (_workspace, lane_settings, facade, lane_scope) = lane_fixture();
    codanna::capability_tree::sync_capability_tree(
        facade.document_index(),
        &lane_settings,
        &lane_scope,
    )
    .expect("sync lane");
    let lane_index = facade.document_index();
    let (state, mut nodes) = lane_index
        .load_capability_tree_snapshot()
        .expect("snapshot");
    let mut tampered = false;
    for node in nodes.iter_mut() {
        if node.kind == CapabilityNodeKind::Symbol && node.title == "alpha_engine" {
            node.text_hash = "tampered-symbol-hash".to_string();
            tampered = true;
        }
    }
    assert!(tampered);
    lane_index.start_batch().expect("batch");
    lane_index.delete_all_capability_nodes().expect("delete");
    for node in &nodes {
        lane_index.index_capability_node(node).expect("reindex");
    }
    if let Some(state) = &state {
        lane_index
            .index_capability_tree_state(state)
            .expect("state");
    }
    lane_index.commit_batch().expect("commit");
    let bundle = codanna::explain::retrieval::retrieve_candidates(
        &facade,
        &lane_settings,
        codanna::query::Intent::Conceptual,
        "how does alpha engine work",
        8,
    );
    assert!(
        bundle
            .gaps
            .iter()
            .any(|gap| gap.kind == "capability-tree-stale"),
        "tampered symbol node hash declines as stale: {:?}",
        bundle.gaps
    );
}

#[test]
fn changed_owner_selector_reuses_unchanged_owners_and_lists_deletions() {
    use std::collections::BTreeMap;
    let previous: BTreeMap<String, String> = [
        ("README.md".to_string(), "hash-a".to_string()),
        ("src/engine.rs".to_string(), "hash-b".to_string()),
        ("src/removed.rs".to_string(), "hash-c".to_string()),
    ]
    .into_iter()
    .collect();
    let live: BTreeMap<String, String> = [
        ("README.md".to_string(), "hash-a".to_string()),
        ("src/engine.rs".to_string(), "hash-new".to_string()),
        ("src/added.rs".to_string(), "hash-d".to_string()),
    ]
    .into_iter()
    .collect();
    let (changed, deletions) = codanna::capability_tree::changed_owner_paths(&previous, &live);
    assert_eq!(
        changed,
        vec!["src/added.rs".to_string(), "src/engine.rs".to_string()]
    );
    assert_eq!(deletions, vec!["src/removed.rs".to_string()]);
    let (all_changed, no_deletions) =
        codanna::capability_tree::changed_owner_paths(&BTreeMap::new(), &live);
    assert_eq!(all_changed.len(), live.len());
    assert!(no_deletions.is_empty());
}

#[test]
fn keyed_capability_lane_matches_snapshot_and_stays_read_only() {
    let (workspace, settings, facade, scope) = lane_fixture();
    codanna::capability_tree::sync_capability_tree(facade.document_index(), &settings, &scope)
        .expect("sync");
    let mut keyed_settings = (*settings).clone();
    keyed_settings.capability_tree.keyed_lookup = true;
    let query = "install alpha engine";
    let snapshot = codanna::explain::retrieval::retrieve_candidates(
        &facade,
        &settings,
        codanna::query::Intent::Conceptual,
        query,
        8,
    );
    let before_workspace = snapshot_files(workspace.path());
    let index_dir = workspace.path().join("index");
    let before_index = snapshot_files(&index_dir);
    let keyed = codanna::explain::retrieval::retrieve_candidates(
        &facade,
        &keyed_settings,
        codanna::query::Intent::Conceptual,
        query,
        8,
    );
    let row_keys = |bundle: &codanna::explain::retrieval::RetrievalBundle| -> Vec<String> {
        let mut keys: Vec<String> = bundle
            .rows
            .iter()
            .map(|(item, _)| format!("{} :: {}", item.file, item.symbol))
            .collect();
        keys.sort();
        keys
    };
    let doc_keys = |bundle: &codanna::explain::retrieval::RetrievalBundle| -> Vec<String> {
        let mut keys: Vec<String> = bundle.docs.iter().map(|doc| doc.identity_key()).collect();
        keys.sort();
        keys
    };
    assert_eq!(
        row_keys(&snapshot),
        row_keys(&keyed),
        "keyed rows equal snapshot"
    );
    assert_eq!(
        doc_keys(&snapshot),
        doc_keys(&keyed),
        "keyed docs equal snapshot"
    );
    assert!(
        keyed
            .rows
            .iter()
            .any(|(item, _)| item.symbol == "alpha_engine"),
        "keyed lane serves verified symbol"
    );
    assert!(
        keyed.docs.iter().any(|doc| doc.heading == "Install"),
        "keyed lane serves verified section"
    );
    assert_eq!(
        before_workspace,
        snapshot_files(workspace.path()),
        "keyed lane leaves workspace untouched"
    );
    assert_eq!(
        before_index,
        snapshot_files(&index_dir),
        "keyed lane leaves index untouched"
    );
}

#[test]
fn keyed_capability_lane_fails_open_on_missing_stale_and_mismatched_state() {
    let (_workspace, settings, facade, scope) = lane_fixture();
    let mut keyed = (*settings).clone();
    keyed.capability_tree.keyed_lookup = true;
    let query = "install alpha engine";
    let missing = codanna::explain::retrieval::retrieve_candidates(
        &facade,
        &keyed,
        codanna::query::Intent::Conceptual,
        query,
        8,
    );
    assert!(
        missing
            .gaps
            .iter()
            .any(|gap| gap.kind == "capability-tree-unavailable"),
        "missing keyed tree named: {:?}",
        missing.gaps
    );

    codanna::capability_tree::sync_capability_tree(facade.document_index(), &settings, &scope)
        .expect("sync");
    let index = facade.document_index();
    let state = index
        .load_capability_tree_state()
        .expect("state")
        .expect("state present");
    let mut tampered_state = state.clone();
    tampered_state.state_hash = "tampered-state-hash".to_string();
    index.start_batch().expect("batch");
    index.delete_capability_tree_state().expect("delete state");
    index
        .index_capability_tree_state(&tampered_state)
        .expect("index tampered state");
    index.commit_batch().expect("commit");
    let stale = codanna::explain::retrieval::retrieve_candidates(
        &facade,
        &keyed,
        codanna::query::Intent::Conceptual,
        query,
        8,
    );
    assert!(
        stale
            .gaps
            .iter()
            .any(|gap| gap.kind == "capability-tree-stale"),
        "tampered state hash fails open stale: {:?}",
        stale.gaps
    );
    assert!(
        stale
            .docs
            .iter()
            .all(|doc| !doc.branch.as_ref().is_some_and(|b| b.file == "README.md"))
            || stale.docs.is_empty(),
        "tampered state serves no keyed lane candidate"
    );

    // Version mismatch state.
    index.start_batch().expect("batch");
    index.delete_capability_tree_state().expect("delete state");
    index
        .index_capability_tree_state(&codanna::capability_tree::CapabilityTreeState {
            schema_version: 999,
            generation: 1,
            owner_hashes: Default::default(),
            state_hash: "bogus".to_string(),
        })
        .expect("index mismatch state");
    index.commit_batch().expect("commit");
    let mismatch = codanna::explain::retrieval::retrieve_candidates(
        &facade,
        &keyed,
        codanna::query::Intent::Conceptual,
        query,
        8,
    );
    assert!(
        mismatch
            .gaps
            .iter()
            .any(|gap| gap.kind == "capability-tree-stale"),
        "version mismatch fails open stale: {:?}",
        mismatch.gaps
    );

    // Live owner bytes changed after sync decline as stale.
    let (workspace2, settings2, facade2, scope2) = lane_fixture();
    codanna::capability_tree::sync_capability_tree(facade2.document_index(), &settings2, &scope2)
        .expect("sync2");
    let mut keyed2 = (*settings2).clone();
    keyed2.capability_tree.keyed_lookup = true;
    let mut live =
        std::fs::read_to_string(workspace2.path().join("src/engine.rs")).expect("read engine");
    live.push('\n');
    std::fs::write(workspace2.path().join("src/engine.rs"), live).expect("rewrite engine");
    let stale_owner = codanna::explain::retrieval::retrieve_candidates(
        &facade2,
        &keyed2,
        codanna::query::Intent::Conceptual,
        query,
        8,
    );
    assert!(
        stale_owner
            .gaps
            .iter()
            .any(|gap| gap.kind == "capability-tree-stale"),
        "live owner drift fails open stale: {:?}",
        stale_owner.gaps
    );
}

#[test]
fn keyed_capability_lane_never_cites_comments_and_declines_tampered_comment_hash() {
    let (workspace, settings, facade, scope) = deep_comment_workspace();
    let mut keyed = (*settings).clone();
    keyed.capability_tree.keyed_lookup = true;
    codanna::capability_tree::sync_capability_tree(facade.document_index(), &settings, &scope)
        .expect("sync");
    let on = codanna::explain::retrieval::retrieve_candidates(
        &facade,
        &keyed,
        codanna::query::Intent::Conceptual,
        "what uses quantumfluxgate",
        8,
    );
    assert!(
        on.rows
            .iter()
            .any(|(item, _)| item.symbol == "alpha_engine"),
        "keyed chain reaches verified owner symbol: {:?}",
        on.rows
            .iter()
            .map(|(item, _)| item.symbol.clone())
            .collect::<Vec<_>>()
    );
    assert!(
        !on.rows
            .iter()
            .any(|(item, _)| item.symbol.contains("quantumfluxgate")),
        "comment text never becomes a cited row"
    );
    let live = std::fs::read_to_string(workspace.path().join("src/feature.rs")).expect("live");
    assert!(live.contains("alpha_engine"));

    let index = facade.document_index();
    let (state, mut nodes) = index.load_capability_tree_snapshot().expect("snapshot");
    for node in nodes.iter_mut() {
        if node.kind == CapabilityNodeKind::CommentBlock {
            node.text_hash = "tampered-keyed-comment".to_string();
        }
    }
    index.start_batch().expect("batch");
    index.delete_all_capability_nodes().expect("delete");
    for node in &nodes {
        index.index_capability_node(node).expect("reindex");
    }
    if let Some(state) = &state {
        index.index_capability_tree_state(state).expect("state");
    }
    index.commit_batch().expect("commit");
    let stale = codanna::explain::retrieval::retrieve_candidates(
        &facade,
        &keyed,
        codanna::query::Intent::Conceptual,
        "what uses quantumfluxgate",
        8,
    );
    assert!(
        !stale
            .rows
            .iter()
            .any(|(item, _)| item.symbol == "alpha_engine"),
        "tampered comment hash declines keyed owner projection: {:?}",
        stale
            .rows
            .iter()
            .map(|(item, _)| item.symbol.clone())
            .collect::<Vec<_>>()
    );
    assert!(
        stale
            .gaps
            .iter()
            .any(|gap| gap.kind == "capability-tree-stale"),
        "tampered comment names stale gap: {:?}",
        stale.gaps
    );
}
