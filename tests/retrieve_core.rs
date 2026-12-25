//! Typed retrieve core: shared resolution, metadata-preserving bounded
//! neighbors, implementation pages, lexical search, and layering.

use std::sync::Arc;

use codanna::config::Settings;
use codanna::indexing::IndexFacade;
use codanna::query::resolve::{LenientId, SymbolTarget};
use codanna::retrieve::{
    RETRIEVE_CORE_MAX_LIMIT, RetrieveCoreError, SymbolLookupStatus, SymbolSearchRequest,
    describe_symbol, lexical_symbol_search, lookup_symbols_core, name_target,
    sort_symbols_for_page, symbol_neighbors, trait_implementations,
};
use codanna::{FileId, Range, RelationKind, Symbol, SymbolId, SymbolKind};

struct Fixture {
    _dir: tempfile::TempDir,
    facade: IndexFacade,
}

fn fixture() -> Fixture {
    let dir = tempfile::tempdir().expect("tempdir");
    std::fs::write(
        dir.path().join("alpha.rs"),
        "pub trait Worker { fn work(&self); }\npub struct Alpha;\nimpl Worker for Alpha { fn work(&self) { alpha_step(); } }\npub fn alpha_step() {}\npub fn shared_name() {}\n",
    )
    .expect("write alpha");
    std::fs::write(
        dir.path().join("beta.rs"),
        "pub fn shared_name() {}\npub fn beta_caller() { alpha_step(); }\n",
    )
    .expect("write beta");
    let settings = Arc::new(Settings {
        index_path: dir.path().join("index"),
        workspace_root: Some(dir.path().to_path_buf()),
        ..Default::default()
    });
    let mut facade = IndexFacade::new(settings).expect("facade");
    for name in ["alpha.rs", "beta.rs"] {
        facade
            .index_file(dir.path().join(name).to_str().expect("utf8"))
            .expect("index fixture");
    }
    Fixture { _dir: dir, facade }
}

fn resolved(facade: &IndexFacade, name: &str) -> Symbol {
    let set = lookup_symbols_core(facade, &name_target(name), None).expect("lookup");
    assert_eq!(
        set.status,
        SymbolLookupStatus::Resolved,
        "one match for {name}"
    );
    set.symbols.into_iter().next().expect("symbol")
}

#[test]
fn core_lookup_resolves_ambiguous_notfound_and_id_spellings() {
    let fixture = fixture();

    let step = resolved(&fixture.facade, "alpha_step");
    assert_eq!(&*step.name, "alpha_step");

    let ambiguous =
        lookup_symbols_core(&fixture.facade, &name_target("shared_name"), None).expect("lookup");
    assert_eq!(ambiguous.status, SymbolLookupStatus::Ambiguous);
    assert_eq!(
        ambiguous.symbols.len(),
        2,
        "both same-named symbols stay whole"
    );

    let missing = lookup_symbols_core(&fixture.facade, &name_target("no_such_symbol_xyz"), None)
        .expect("lookup");
    assert_eq!(missing.status, SymbolLookupStatus::NotFound);
    assert!(missing.symbols.is_empty());

    // Bare numeric name and the prefixed spelling both resolve by id.
    for spelling in [
        step.id.value().to_string(),
        format!("symbol_id:{}", step.id.value()),
    ] {
        let by_id =
            lookup_symbols_core(&fixture.facade, &name_target(&spelling), None).expect("lookup");
        assert_eq!(by_id.status, SymbolLookupStatus::Resolved, "{spelling}");
        assert_eq!(by_id.symbols[0].id, step.id);
        assert_eq!(by_id.identifier, format!("symbol_id:{}", step.id.value()));
    }

    // Language filter that cannot match yields a valid empty result.
    let filtered = lookup_symbols_core(&fixture.facade, &name_target("alpha_step"), Some("python"))
        .expect("lookup");
    assert_eq!(filtered.status, SymbolLookupStatus::NotFound);
}

#[test]
fn core_lookup_fails_closed_on_conflict_and_malformed_ids() {
    let fixture = fixture();
    let step = resolved(&fixture.facade, "alpha_step");
    let conflicting = SymbolTarget {
        name: Some("alpha_step".to_string()),
        symbol_id: Some(LenientId(step.id.value() + 1000)),
    };
    let err = lookup_symbols_core(&fixture.facade, &conflicting, None)
        .expect_err("disagreeing name+id fails closed");
    assert!(
        matches!(err, RetrieveCoreError::InvalidTarget(_)),
        "{err:?}"
    );

    let err = lookup_symbols_core(&fixture.facade, &name_target("symbol_id:abc"), None)
        .expect_err("malformed id fails closed");
    assert!(
        matches!(err, RetrieveCoreError::InvalidTarget(_)),
        "{err:?}"
    );

    let err = lookup_symbols_core(
        &fixture.facade,
        &SymbolTarget {
            name: None,
            symbol_id: None,
        },
        None,
    )
    .expect_err("empty target fails closed");
    assert!(
        matches!(err, RetrieveCoreError::InvalidTarget(_)),
        "{err:?}"
    );
}

#[test]
fn core_neighbors_preserve_metadata_and_page_exactly() {
    let fixture = fixture();
    let caller = resolved(&fixture.facade, "beta_caller");

    let page =
        symbol_neighbors(&fixture.facade, caller.id, RelationKind::Calls, 16).expect("neighbors");
    assert_eq!(page.relation, RelationKind::Calls);
    assert!(page.total >= 1, "beta_caller calls alpha_step: {page:?}");
    assert_eq!(page.entries.len(), page.total.min(16));
    assert!(!page.truncated);
    let (callee, metadata) = &page.entries[0];
    assert_eq!(&*callee.name, "alpha_step");
    // Call-site metadata rides along instead of being discarded.
    assert!(
        metadata
            .as_ref()
            .is_some_and(|meta| meta.line.is_some() || meta.context.is_some()),
        "call-site metadata preserved: {metadata:?}"
    );

    let zero =
        symbol_neighbors(&fixture.facade, caller.id, RelationKind::Calls, 0).expect("neighbors");
    assert!(zero.entries.is_empty());
    assert!(
        zero.truncated,
        "zero limit truncates a non-empty neighbor set"
    );
    assert_eq!(zero.total, page.total);

    let callers = symbol_neighbors(
        &fixture.facade,
        resolved(&fixture.facade, "alpha_step").id,
        RelationKind::CalledBy,
        16,
    )
    .expect("callers");
    assert!(callers.total >= 1);
    assert!(
        callers
            .entries
            .iter()
            .any(|(symbol, _)| &*symbol.name == "beta_caller")
    );

    let err = symbol_neighbors(&fixture.facade, caller.id, RelationKind::Defines, 4)
        .expect_err("non-call relations are invalid targets here");
    assert!(
        matches!(err, RetrieveCoreError::InvalidTarget(_)),
        "{err:?}"
    );
}

#[test]
fn core_implementations_report_kind_and_bound_the_page() {
    let fixture = fixture();
    let worker = resolved(&fixture.facade, "Worker");
    let page = trait_implementations(&fixture.facade, worker.id, 16).expect("implementations");
    assert!(page.target_is_trait_like, "Worker is a trait");
    assert_eq!(page.target.as_ref().map(|s| s.id), Some(worker.id));
    assert!(
        page.implementors.iter().any(|s| &*s.name == "Alpha"),
        "Alpha implements Worker"
    );
    assert_eq!(page.implementors.len(), page.total.min(16));

    let plain = trait_implementations(
        &fixture.facade,
        resolved(&fixture.facade, "alpha_step").id,
        16,
    )
    .expect("implementations");
    assert!(!plain.target_is_trait_like, "a function is not trait-like");
}

#[test]
fn core_lexical_search_and_describe_use_typed_data() {
    let fixture = fixture();
    let hits = lexical_symbol_search(
        &fixture.facade,
        &SymbolSearchRequest {
            query: "alpha".to_string(),
            limit: RETRIEVE_CORE_MAX_LIMIT + 100,
            kind: None,
            module: None,
            language: None,
        },
    )
    .expect("search");
    assert!(!hits.is_empty(), "alpha search hits");
    assert!(
        hits.iter()
            .any(|hit| hit.symbol_id == resolved(&fixture.facade, "alpha_step").id)
    );

    let kind_hits = lexical_symbol_search(
        &fixture.facade,
        &SymbolSearchRequest {
            query: "alpha".to_string(),
            limit: 8,
            kind: Some(SymbolKind::Function),
            module: None,
            language: None,
        },
    )
    .expect("search");
    assert!(kind_hits.len() <= 8);

    let context = describe_symbol(&fixture.facade, &resolved(&fixture.facade, "beta_caller"));
    assert_eq!(&*context.symbol.name, "beta_caller");
    assert!(
        context
            .relationships
            .calls
            .as_ref()
            .is_some_and(|calls| !calls.is_empty()),
        "describe keeps the bounded call list through the shared builder"
    );
}

#[test]
fn typed_search_carries_stored_test_visibility_and_language() {
    let dir = tempfile::tempdir().expect("tempdir");
    std::fs::write(
        dir.path().join("attrs.rs"),
        "pub fn production_helper() -> u32 { 1 }\n#[test]\nfn parses_config_attr() {}\n",
    )
    .expect("write source");
    let settings = Arc::new(Settings {
        index_path: dir.path().join("index"),
        workspace_root: Some(dir.path().to_path_buf()),
        ..Default::default()
    });
    let mut facade = IndexFacade::new(settings).expect("facade");
    facade
        .index_file(dir.path().join("attrs.rs").to_str().expect("utf8"))
        .expect("index fixture");
    let hits = lexical_symbol_search(
        &facade,
        &SymbolSearchRequest {
            query: "parses_config_attr".to_string(),
            limit: 8,
            kind: None,
            module: None,
            language: None,
        },
    )
    .expect("search");
    let test_hit = hits
        .iter()
        .find(|hit| hit.name == "parses_config_attr")
        .expect("test symbol indexed");
    assert_eq!(test_hit.is_test, Some(true));
    assert_eq!(test_hit.language_id.as_deref(), Some("rust"));
    assert!(test_hit.visibility.is_some());
    let production = lexical_symbol_search(
        &facade,
        &SymbolSearchRequest {
            query: "production_helper".to_string(),
            limit: 8,
            kind: None,
            module: None,
            language: None,
        },
    )
    .expect("search");
    let production_hit = production
        .iter()
        .find(|hit| hit.name == "production_helper")
        .expect("production symbol indexed");
    assert_eq!(production_hit.is_test, Some(false));
    assert_eq!(production_hit.visibility, Some(0), "pub visibility");
    assert_eq!(production_hit.language_id.as_deref(), Some("rust"));
}

#[test]
fn core_page_sorting_is_deterministic_for_shuffled_symbols() {
    let make = |id: u32, file: &str, line: u32, is_test: Option<bool>| {
        let mut symbol = Symbol::new(
            SymbolId::new(id).expect("id"),
            format!("sym_{id}"),
            SymbolKind::Function,
            FileId::new(1).expect("file id"),
            Range::new(line, 0, line, 10),
        );
        symbol.file_path = file.into();
        symbol.is_test = is_test;
        symbol
    };
    let mut symbols = vec![
        make(9, "src/b.rs", 5, None),
        make(3, "src/a.rs", 9, None),
        make(7, "src/a.rs", 9, Some(true)),
        make(5, "src/a.rs", 1, None),
        make(5, "src/a.rs", 1, None),
    ];
    // Fixed rotation stands in for shuffled index order.
    symbols.rotate_left(2);
    sort_symbols_for_page(&mut symbols);
    let keys: Vec<(bool, String, u32, u32)> = symbols
        .iter()
        .map(|s| {
            (
                s.is_test == Some(true),
                s.file_path.to_string(),
                s.range.start_line,
                s.id.value(),
            )
        })
        .collect();
    let mut sorted = keys.clone();
    sorted.sort();
    assert_eq!(keys, sorted, "page order is the deterministic key order");
    assert_eq!(symbols.len(), 5);
}

#[test]
fn explain_and_retrieve_resolution_paths_avoid_transport_layer_imports() {
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
    for relative in [
        "src/retrieve.rs",
        "src/explain/retrieval.rs",
        "src/explain/investigation.rs",
        "src/explain/evidence/collect.rs",
    ] {
        let source = std::fs::read_to_string(root.join(relative)).expect("source readable");
        assert!(
            !source.contains("mcp::service"),
            "{relative} resolves through the shared query owner, not the transport layer"
        );
        assert!(
            source.contains("query::resolve") || relative == "src/retrieve.rs",
            "{relative} uses the shared resolution owner"
        );
    }
}
