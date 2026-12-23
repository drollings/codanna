//! Optional compiler-index overlay tests over synthetic artifacts.
//!
//! Default-off parity, covered-file edge addition with provenance,
//! duplicate suppression against heuristic edges, stale/missing/
//! malformed loud gaps, and five-language synthetic mapping.

use std::collections::HashSet;
use std::path::PathBuf;

// --- Minimal synthetic SCIP protobuf builder (test support only) ---

fn varint(mut value: u64) -> Vec<u8> {
    let mut out = Vec::new();
    loop {
        let mut byte = (value & 0x7f) as u8;
        value >>= 7;
        if value != 0 {
            byte |= 0x80;
        }
        out.push(byte);
        if value == 0 {
            return out;
        }
    }
}

fn field_varint(field: u32, value: u64) -> Vec<u8> {
    let mut out = varint(u64::from(field) << 3);
    out.extend(varint(value));
    out
}

fn field_bytes(field: u32, payload: &[u8]) -> Vec<u8> {
    let mut out = varint((u64::from(field) << 3) | 2);
    out.extend(varint(payload.len() as u64));
    out.extend(payload);
    out
}

/// Real SCIP deprecated range field 1: packed `[startLine, startCol, endLine, endCol]`.
fn range_bytes(start_line: u64, start_col: u64, end_line: u64, end_col: u64) -> Vec<u8> {
    let mut packed = Vec::new();
    for value in [start_line, start_col, end_line, end_col] {
        packed.extend(varint(value));
    }
    field_bytes(1, &packed)
}

fn occurrence(symbol: &str, span_field: Vec<u8>, roles: u64) -> Vec<u8> {
    let mut out = span_field;
    out.extend(field_bytes(2, symbol.as_bytes()));
    out.extend(field_varint(3, roles));
    out
}

fn document(path: &str, occurrences: &[Vec<u8>]) -> Vec<u8> {
    document_with_symbols(path, occurrences, &[])
}

fn document_with_symbols(path: &str, occurrences: &[Vec<u8>], symbols: &[Vec<u8>]) -> Vec<u8> {
    let mut out = field_bytes(1, path.as_bytes());
    for occurrence in occurrences {
        out.extend(field_bytes(2, occurrence));
    }
    for symbol in symbols {
        out.extend(field_bytes(3, symbol));
    }
    out
}

fn relationship(symbol: &str, is_implementation: bool) -> Vec<u8> {
    let mut out = field_bytes(1, symbol.as_bytes());
    out.extend(field_varint(3, u64::from(is_implementation)));
    out
}

fn symbol_info(symbol: &str, relationships: &[Vec<u8>]) -> Vec<u8> {
    let mut out = field_bytes(1, symbol.as_bytes());
    for relationship in relationships {
        out.extend(field_bytes(4, relationship));
    }
    out
}

fn index_artifact(documents: &[Vec<u8>]) -> Vec<u8> {
    let mut out = Vec::new();
    for document in documents {
        // Index.documents = field 2 (field 1 is metadata).
        out.extend(field_bytes(2, document));
    }
    out
}

// --- Workspace harness ---

struct Workspace {
    _dir: tempfile::TempDir,
    root: PathBuf,
    facade: codanna::indexing::IndexFacade,
}

fn workspace(files: &[(&str, &str)], scip_paths: Vec<PathBuf>) -> Workspace {
    let dir = tempfile::tempdir().expect("tempdir");
    let root = dir.path().to_path_buf();
    for (rel, body) in files {
        let path = root.join(rel);
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent).expect("fixture dirs");
        }
        std::fs::write(&path, body).expect("fixture write");
    }
    let mut settings = codanna::config::Settings {
        index_path: root.join("index"),
        workspace_root: Some(root.clone()),
        ..Default::default()
    };
    settings.indexing.scip_paths = scip_paths;
    let facade =
        codanna::indexing::IndexFacade::new(std::sync::Arc::new(settings)).expect("facade");
    Workspace {
        _dir: dir,
        root,
        facade,
    }
}

fn index_all(ws: &mut Workspace, files: &[&str]) {
    for rel in files {
        ws.facade
            .index_file(ws.root.join(rel).to_str().expect("utf8 path"))
            .expect("index file");
    }
}

fn called_names(ws: &Workspace, symbol: &str) -> HashSet<String> {
    let Some(found) = ws.facade.find_symbol(symbol) else {
        return HashSet::new();
    };
    ws.facade
        .get_called_functions(found)
        .into_iter()
        .map(|s| s.name.to_string())
        .collect()
}

const A_RS: &str = "pub fn foo() {}\n";
const B_COMMENT: &str = "pub fn bar() {\n    // foo is mentioned here\n}\n";
const B_CALL: &str = "pub fn bar() {\n    foo();\n}\n";
const FOO_SYMBOL: &str = "scip-rust crate demo 0.1.0 src/a.rs#foo().";

fn overlay_workspace() -> (Workspace, PathBuf) {
    let mut ws = workspace(&[("src/a.rs", A_RS), ("src/b.rs", B_COMMENT)], Vec::new());
    index_all(&mut ws, &["src/a.rs", "src/b.rs"]);
    let artifact = ws.root.join("index.scip");
    std::fs::write(&artifact, two_doc_artifact()).expect("artifact write");
    let mut settings = codanna::config::Settings {
        index_path: ws.root.join("index"),
        workspace_root: Some(ws.root.clone()),
        ..Default::default()
    };
    settings.indexing.scip_paths = vec![artifact.clone()];
    ws.facade = codanna::indexing::IndexFacade::new(std::sync::Arc::new(settings))
        .expect("facade with scip");
    (ws, artifact)
}

fn set_modified(path: &std::path::Path, modified: std::time::SystemTime) {
    std::fs::File::options()
        .write(true)
        .open(path)
        .expect("open file")
        .set_times(std::fs::FileTimes::new().set_modified(modified))
        .expect("set mtime");
}

#[test]
fn old_artifact_does_not_regain_authority_after_reindex() {
    let (mut ws, artifact) = overlay_workspace();
    assert_eq!(
        ws.facade
            .apply_scip_overlay()
            .expect("initial overlay")
            .edges_added,
        1
    );
    let edited = ws.root.join("src/b.rs");
    std::fs::write(
        &edited,
        B_COMMENT.replace("foo is mentioned here", "no call here"),
    )
    .expect("edit source");
    let old = artifact.metadata().unwrap().modified().unwrap();
    set_modified(&edited, old + std::time::Duration::from_secs(1));
    index(&mut ws, "src/b.rs");

    let stats = ws.facade.apply_scip_overlay().expect("old overlay checked");
    assert!(
        !called_names(&ws, "bar").contains("foo"),
        "old artifact restored a stale edge: {stats:?}"
    );
    assert!(
        stats
            .gaps
            .iter()
            .any(|gap| gap.kind == "scip-stale" && gap.detail.contains("src/b.rs")),
        "missing stale gap: {stats:?}"
    );
}

#[test]
fn single_file_sync_applies_regenerated_overlay() {
    let (mut ws, artifact) = overlay_workspace();
    assert_eq!(
        ws.facade
            .apply_scip_overlay()
            .expect("initial overlay")
            .edges_added,
        1
    );
    let edited = ws.root.join("src/b.rs");
    std::fs::write(&edited, format!("{B_COMMENT}// updated\n")).expect("edit source");
    let source_mtime = edited.metadata().unwrap().modified().unwrap();
    std::fs::write(&artifact, two_doc_artifact()).expect("regenerate artifact");
    set_modified(&artifact, source_mtime + std::time::Duration::from_secs(1));

    index(&mut ws, "src/b.rs");
    assert!(
        called_names(&ws, "bar").contains("foo"),
        "fresh overlay edge lost on single-file sync"
    );
}

fn two_doc_artifact() -> Vec<u8> {
    index_artifact(&[
        document(
            "src/a.rs",
            &[occurrence(FOO_SYMBOL, range_bytes(0, 7, 0, 10), 1)],
        ),
        document(
            "src/b.rs",
            &[occurrence(FOO_SYMBOL, range_bytes(1, 7, 1, 10), 0)],
        ),
    ])
}

#[test]
fn overlay_adds_covered_edges_with_provenance() {
    let mut ws = workspace(&[("src/a.rs", A_RS), ("src/b.rs", B_COMMENT)], Vec::new());
    let artifact = ws.root.join("artifacts/index.scip");
    std::fs::create_dir_all(artifact.parent().expect("parent")).expect("artifact dir");
    std::fs::write(&artifact, two_doc_artifact()).expect("artifact write");
    index_all(&mut ws, &["src/a.rs", "src/b.rs"]);
    // Rebuild facade settings with the artifact configured.
    let mut settings = codanna::config::Settings {
        index_path: ws.root.join("index"),
        workspace_root: Some(ws.root.clone()),
        ..Default::default()
    };
    settings.indexing.scip_paths = vec![artifact];
    ws.facade = codanna::indexing::IndexFacade::new(std::sync::Arc::new(settings))
        .expect("facade with scip");
    assert!(
        !called_names(&ws, "bar").contains("foo"),
        "comment mention has no heuristic edge before overlay"
    );
    let stats = ws.facade.apply_scip_overlay().expect("overlay applies");
    assert!(stats.files_covered >= 2, "both docs covered: {stats:?}");
    assert_eq!(stats.edges_added, 1, "one SCIP edge added: {stats:?}");
    assert!(
        stats.gaps.is_empty(),
        "no gaps on clean overlay: {:?}",
        stats.gaps
    );
    assert!(
        called_names(&ws, "bar").contains("foo"),
        "overlay edge serves"
    );

    let bar_id = ws.facade.find_symbol("bar").expect("bar indexed");
    let metas = ws
        .facade
        .get_called_functions_with_metadata(bar_id)
        .into_iter()
        .map(|(_, meta)| meta)
        .collect::<Vec<_>>();
    assert!(
        metas.iter().any(|meta| {
            meta.as_ref().and_then(|meta| meta.provenance)
                == Some(codanna::RelationProvenance::Scip)
        }),
        "added edge carries scip provenance: {metas:?}"
    );
}

#[test]
fn overlay_disabled_by_default_reads_and_writes_nothing() {
    let mut ws = workspace(&[("src/a.rs", A_RS), ("src/b.rs", B_COMMENT)], Vec::new());
    index_all(&mut ws, &["src/a.rs", "src/b.rs"]);
    let stats = ws.facade.apply_scip_overlay().expect("applies");
    assert_eq!(stats, codanna::indexing::ScipApplyStats::default());
    assert!(!called_names(&ws, "bar").contains("foo"));
}

#[test]
fn overlay_suppresses_duplicate_heuristic_edges() {
    let mut ws = workspace(&[("src/a.rs", A_RS), ("src/b.rs", B_CALL)], Vec::new());
    let artifact = ws.root.join("artifacts/index.scip");
    std::fs::create_dir_all(artifact.parent().expect("parent")).expect("artifact dir");
    std::fs::write(&artifact, two_doc_artifact()).expect("artifact write");
    let mut settings = codanna::config::Settings {
        index_path: ws.root.join("index"),
        workspace_root: Some(ws.root.clone()),
        ..Default::default()
    };
    settings.indexing.scip_paths = vec![artifact];
    ws.facade = codanna::indexing::IndexFacade::new(std::sync::Arc::new(settings))
        .expect("facade with scip");
    index_all(&mut ws, &["src/a.rs", "src/b.rs"]);
    assert!(
        called_names(&ws, "bar").contains("foo"),
        "heuristic edge exists"
    );

    let stats = ws.facade.apply_scip_overlay().expect("applies");
    assert_eq!(stats.edges_added, 0, "no duplicate edge written: {stats:?}");
    assert_eq!(stats.edges_existing, 1);
    let bar_id = ws.facade.find_symbol("bar").expect("bar indexed");
    let foo_edges = ws
        .facade
        .get_called_functions(bar_id)
        .iter()
        .filter(|s| s.name.as_ref() == "foo")
        .count();
    assert_eq!(foo_edges, 1, "exactly one bar->foo edge serves");
}

#[test]
fn missing_and_malformed_artifacts_gap_loudly_without_edges() {
    let mut ws = workspace(&[("src/a.rs", A_RS), ("src/b.rs", B_COMMENT)], Vec::new());
    let malformed = ws.root.join("artifacts/bad.scip");
    std::fs::create_dir_all(malformed.parent().expect("parent")).expect("artifact dir");
    std::fs::write(&malformed, [0xff, 0xff, 0xff]).expect("bad artifact");
    let mut settings = codanna::config::Settings {
        index_path: ws.root.join("index"),
        workspace_root: Some(ws.root.clone()),
        ..Default::default()
    };
    settings.indexing.scip_paths = vec![ws.root.join("artifacts/absent.scip"), malformed];
    ws.facade = codanna::indexing::IndexFacade::new(std::sync::Arc::new(settings))
        .expect("facade with scip");
    index_all(&mut ws, &["src/a.rs", "src/b.rs"]);

    let stats = ws.facade.apply_scip_overlay().expect("applies with gaps");
    assert_eq!(stats.edges_added, 0);
    let kinds: HashSet<&str> = stats.gaps.iter().map(|gap| gap.kind.as_str()).collect();
    assert!(
        kinds.contains("scip-missing"),
        "missing artifact named: {kinds:?}"
    );
    assert!(
        kinds.contains("scip-malformed"),
        "malformed artifact named: {kinds:?}"
    );
    assert!(
        !called_names(&ws, "bar").contains("foo"),
        "fallback stays heuristic"
    );
}

#[test]
fn five_language_synthetic_mapping_covers_each_definition() {
    let files: Vec<(&str, &str)> = vec![
        (
            "src/main.rs",
            "pub fn alpha() {}\npub fn wrapper() {\n    // refs\n}\n",
        ),
        ("src/main.py", "def beta():\n    pass\n"),
        ("src/main.go", "package main\n\nfunc Gamma() {}\n"),
        ("src/main.cpp", "int delta() { return 0; }\n"),
        (
            "src/main.ts",
            "export function epsilon(): number { return 0; }\n",
        ),
        ("src/other.rs", "pub fn untouched() {}\n"),
    ];
    let mut ws = workspace(&files, Vec::new());
    let artifact = ws.root.join("artifacts/index.scip");
    std::fs::create_dir_all(artifact.parent().expect("parent")).expect("artifact dir");
    let definitions: Vec<(&str, &str, &str)> = vec![
        (
            "src/main.rs",
            "scip-rust crate demo 0.1.0 src/main.rs#alpha().",
            "alpha",
        ),
        ("src/main.py", "scip-python demo 0.1.0 beta().", "beta"),
        ("src/main.go", "scip-go gopkg demo main.Gamma().", "Gamma"),
        ("src/main.cpp", "scip-cpp demo delta().", "delta"),
        (
            "src/main.ts",
            "scip-typescript npm demo 0.1.0 epsilon().",
            "epsilon",
        ),
    ];
    let definition_positions = [(0, 7), (0, 4), (2, 5), (0, 4), (0, 16)];
    let mut docs: Vec<Vec<u8>> = definitions
        .iter()
        .zip(definition_positions)
        .map(|((path, symbol, name), (line, column))| {
            let span = range_bytes(line, column, line, column + name.len() as u64);
            document(path, &[occurrence(symbol, span, 1)])
        })
        .collect();
    let wrapper_refs: Vec<Vec<u8>> = definitions
        .iter()
        .map(|(_, symbol, _)| occurrence(symbol, range_bytes(2, 5, 2, 10), 0))
        .collect();
    docs.push(document("src/main.rs", &wrapper_refs));
    std::fs::write(&artifact, index_artifact(&docs)).expect("artifact write");
    for (rel, _) in &files {
        index(&mut ws, rel);
    }

    let mut settings = codanna::config::Settings {
        index_path: ws.root.join("index"),
        workspace_root: Some(ws.root.clone()),
        ..Default::default()
    };
    settings.indexing.scip_paths = vec![artifact];
    ws.facade = codanna::indexing::IndexFacade::new(std::sync::Arc::new(settings))
        .expect("facade with scip");
    let stats = ws.facade.apply_scip_overlay().expect("applies");
    assert_eq!(
        stats.edges_added, 5,
        "one edge per language definition: {stats:?}"
    );
    let called = called_names(&ws, "wrapper");
    for (_, _, name) in &definitions {
        assert!(called.contains(*name), "wrapper reaches {name}: {called:?}");
    }
    assert!(
        !called_names(&ws, "untouched").contains("alpha"),
        "uncovered file gains no overlay edges"
    );
}

#[test]
fn provenance_field_is_appended_after_existing_fields() {
    let (schema, fields) = codanna::storage::tantivy::IndexSchema::build();
    let provenance = schema
        .get_field("relation_provenance")
        .expect("provenance field exists");
    let is_test = schema.get_field("is_test").expect("is_test exists");
    assert_eq!(provenance, fields.relation_provenance);
    assert_ne!(provenance, is_test);
    // Appended last: its field id follows every pre-existing field.
    assert!(provenance > is_test, "provenance appended after is_test");
}

#[test]
fn calibration_precision_recall_and_stale_control() {
    // Labeled positives: wrapper reaches each language definition once.
    // Controls: stale bytes must-not-fire; uncovered file must-not-fire.
    let mut ws = workspace(
        &[
            ("src/a.rs", A_RS),
            ("src/b.rs", B_COMMENT),
            ("src/other.rs", "pub fn untouched() {}\n"),
        ],
        Vec::new(),
    );
    let artifact = ws.root.join("artifacts/index.scip");
    std::fs::create_dir_all(artifact.parent().expect("parent")).expect("artifact dir");
    std::fs::write(&artifact, two_doc_artifact()).expect("artifact write");
    index_all(&mut ws, &["src/a.rs", "src/b.rs", "src/other.rs"]);
    let mut settings = codanna::config::Settings {
        index_path: ws.root.join("index"),
        workspace_root: Some(ws.root.clone()),
        ..Default::default()
    };
    settings.indexing.scip_paths = vec![artifact];
    ws.facade = codanna::indexing::IndexFacade::new(std::sync::Arc::new(settings))
        .expect("facade with scip");
    // Stale control first: change b.rs bytes after indexing so the
    // receipt hash no longer matches live bytes.
    let source = ws.root.join("src/b.rs");
    let original_modified = source.metadata().unwrap().modified().unwrap();
    let mut body = std::fs::read_to_string(&source).expect("read b");
    body.push_str("// drifted after indexing\n");
    std::fs::write(ws.root.join("src/b.rs"), body).expect("drift b");
    let stale_stats = ws.facade.apply_scip_overlay().expect("applies");
    assert_eq!(
        stale_stats.edges_added, 0,
        "stale coverage must-not-fire: {stale_stats:?}"
    );
    assert!(
        stale_stats
            .gaps
            .iter()
            .any(|gap| gap.kind == "scip-stale" && gap.detail.contains("src/b.rs")),
        "stale gap names the file: {:?}",
        stale_stats.gaps
    );

    // Restore indexed bytes; the same artifact now passes cleanly.
    std::fs::write(&source, B_COMMENT).expect("restore b");
    set_modified(&source, original_modified);
    let stats = ws.facade.apply_scip_overlay().expect("applies");
    let expected: HashSet<&str> = HashSet::from(["foo"]);
    let bar_calls = called_names(&ws, "bar");
    let produced: HashSet<&str> = bar_calls
        .iter()
        .map(String::as_str)
        .filter(|name| *name == "foo")
        .collect();
    let true_positives = expected.intersection(&produced).count();
    let precision = true_positives as f64 / produced.len().max(1) as f64;
    let recall = true_positives as f64 / expected.len() as f64;
    eprintln!(
        "CALIBRATION precision={precision:.3} recall={recall:.3} edges_added={} edges_existing={} uncovered_clean={}",
        stats.edges_added,
        stats.edges_existing,
        !called_names(&ws, "untouched").contains("foo")
    );
    assert_eq!(
        precision, 1.0,
        "every produced overlay edge is labeled-true"
    );
    assert_eq!(recall, 1.0, "every labeled edge produced");
    assert!(
        !called_names(&ws, "untouched").contains("foo"),
        "uncovered file must-not-fire"
    );
}

fn index(ws: &mut Workspace, rel: &str) {
    ws.facade
        .index_file(ws.root.join(rel).to_str().expect("utf8 path"))
        .expect("index file");
}

#[test]
fn scip_symbol_relationships_add_implementation_edges_with_provenance() {
    let mut ws = workspace(
        &[("src/lib.rs", "pub trait Widget {}\npub struct Button {}\n")],
        Vec::new(),
    );
    index(&mut ws, "src/lib.rs");
    let widget_symbol = "scip-rust crate demo 0.1.0 src/lib.rs#Widget#";
    let button_symbol = "scip-rust crate demo 0.1.0 src/lib.rs#Button#";
    let artifact = ws.root.join("artifacts/index.scip");
    std::fs::create_dir_all(artifact.parent().expect("parent")).expect("artifact dir");
    let doc = document_with_symbols(
        "src/lib.rs",
        &[
            occurrence(widget_symbol, range_bytes(0, 0, 0, 18), 1),
            occurrence(button_symbol, range_bytes(1, 0, 1, 19), 1),
        ],
        &[symbol_info(
            button_symbol,
            &[relationship(widget_symbol, true)],
        )],
    );
    std::fs::write(&artifact, index_artifact(&[doc])).expect("artifact write");
    let mut settings = codanna::config::Settings {
        index_path: ws.root.join("index"),
        workspace_root: Some(ws.root.clone()),
        ..Default::default()
    };
    settings.indexing.scip_paths = vec![artifact];
    ws.facade = codanna::indexing::IndexFacade::new(std::sync::Arc::new(settings))
        .expect("facade with scip");
    let stats = ws.facade.apply_scip_overlay().expect("overlay applies");
    assert!(
        stats.edges_added >= 1,
        "implementation relationship becomes an edge: {stats:?}"
    );
    let button = ws.facade.find_symbol("Button").expect("Button indexed");
    let implemented = ws.facade.get_implemented_traits(button);
    assert!(
        implemented
            .iter()
            .any(|symbol| symbol.name.as_ref() == "Widget"),
        "Button implements Widget: {implemented:?}"
    );
    let widget = ws.facade.find_symbol("Widget").expect("Widget indexed");
    let implementers = ws.facade.get_implementations(widget);
    assert!(
        implementers
            .iter()
            .any(|symbol| symbol.name.as_ref() == "Button"),
        "Widget implementations include Button: {implementers:?}"
    );
    let metas = ws
        .facade
        .get_relationships_for_symbol(widget)
        .expect("relationships")
        .into_iter()
        .filter_map(|(_, _, rel)| rel.metadata)
        .collect::<Vec<_>>();
    assert!(
        metas
            .iter()
            .any(|meta| meta.provenance == Some(codanna::RelationProvenance::Scip)),
        "implementation edge carries scip provenance: {metas:?}"
    );
}

#[test]
fn scip_records_persist_definitions_references_and_external_identity() {
    let mut ws = workspace(&[("src/a.rs", A_RS), ("src/b.rs", B_COMMENT)], Vec::new());
    let artifact = ws.root.join("artifacts/index.scip");
    std::fs::create_dir_all(artifact.parent().expect("parent")).expect("artifact dir");
    let external = "scip-rust crate demo 0.1.0 src/ext.rs#missing().";
    let doc_a = document(
        "src/a.rs",
        &[occurrence(FOO_SYMBOL, range_bytes(0, 7, 0, 10), 1)],
    );
    let doc_b = document(
        "src/b.rs",
        &[
            occurrence(FOO_SYMBOL, range_bytes(1, 7, 1, 10), 0),
            occurrence(external, range_bytes(1, 12, 1, 19), 0),
        ],
    );
    std::fs::write(&artifact, index_artifact(&[doc_a, doc_b])).expect("artifact write");
    index_all(&mut ws, &["src/a.rs", "src/b.rs"]);
    let mut settings = codanna::config::Settings {
        index_path: ws.root.join("index"),
        workspace_root: Some(ws.root.clone()),
        ..Default::default()
    };
    settings.indexing.scip_paths = vec![artifact];
    ws.facade = codanna::indexing::IndexFacade::new(std::sync::Arc::new(settings))
        .expect("facade with scip");
    let stats = ws.facade.apply_scip_overlay().expect("applies");
    assert!(
        stats.records_written >= 3,
        "definition/reference/external records written: {stats:?}"
    );
    let foo = ws.facade.find_symbol("foo").expect("foo indexed").value();
    let bar = ws.facade.find_symbol("bar").expect("bar indexed").value();
    let records = ws.facade.scip_records().expect("records readable");
    let definition = records
        .iter()
        .find(|record| {
            record.relation_kind == codanna::indexing::scip::ScipRecordKind::Definition
                && record.file_path == "src/a.rs"
        })
        .expect("definition record");
    assert_eq!(definition.symbol_id, Some(foo));
    assert!(!definition.external);
    assert!(
        definition
            .symbol_norm
            .contains("scip-rust crate demo . src/a.rs#foo().")
    );
    assert_eq!(definition.file_hash.len(), 64);
    assert!(definition.span.is_some());
    assert_eq!(definition.provenance, "scip");

    let reference = records
        .iter()
        .find(|record| {
            record.relation_kind == codanna::indexing::scip::ScipRecordKind::Reference
                && record.file_path == "src/b.rs"
                && record.symbol == FOO_SYMBOL
        })
        .expect("reference record");
    assert_eq!(reference.symbol_id, Some(foo));
    assert_eq!(reference.enclosing_symbol_id, Some(bar));
    assert_eq!(reference.to_symbol_id, Some(foo));
    assert_eq!(reference.occurrence_line, 1);

    let external_record = records
        .iter()
        .find(|record| record.symbol == external)
        .expect("external reference identity persists");
    assert_eq!(external_record.symbol_id, None);
    assert!(external_record.external);
    assert_eq!(external_record.file_path, "src/b.rs");
    assert_eq!(external_record.enclosing_symbol_id, Some(bar));

    // Reading records is deterministic and read-only.
    let again = ws.facade.scip_records().expect("records readable again");
    assert_eq!(records, again);
}

#[test]
fn scip_type_definition_relationship_maps_to_extends_edge_and_record() {
    let mut ws = workspace(
        &[("src/lib.rs", "pub trait Base {}\npub struct Child {}\n")],
        Vec::new(),
    );
    index(&mut ws, "src/lib.rs");
    let base = "scip-rust crate demo 0.1.0 src/lib.rs#Base#";
    let child = "scip-rust crate demo 0.1.0 src/lib.rs#Child#";
    let artifact = ws.root.join("artifacts/index.scip");
    std::fs::create_dir_all(artifact.parent().expect("parent")).expect("artifact dir");
    let mut relationship_payload = field_bytes(1, base.as_bytes());
    relationship_payload.extend(field_varint(4, 1));
    let info = symbol_info(child, &[relationship_payload]);
    let doc = document_with_symbols(
        "src/lib.rs",
        &[
            occurrence(base, range_bytes(0, 10, 0, 14), 1),
            occurrence(child, range_bytes(1, 11, 1, 16), 1),
        ],
        &[info],
    );
    std::fs::write(&artifact, index_artifact(&[doc])).expect("artifact write");
    let mut settings = codanna::config::Settings {
        index_path: ws.root.join("index"),
        workspace_root: Some(ws.root.clone()),
        ..Default::default()
    };
    settings.indexing.scip_paths = vec![artifact];
    ws.facade = codanna::indexing::IndexFacade::new(std::sync::Arc::new(settings))
        .expect("facade with scip");
    let stats = ws.facade.apply_scip_overlay().expect("applies");
    assert!(stats.edges_added >= 1, "extends edge added: {stats:?}");
    let child_id = ws.facade.find_symbol("Child").expect("Child");
    let extended = ws.facade.get_extends(child_id);
    assert!(
        extended.iter().any(|symbol| symbol.name.as_ref() == "Base"),
        "Child extends Base: {extended:?}"
    );
    let relationships = ws
        .facade
        .get_relationships_for_symbol(child_id)
        .expect("relationships");
    assert!(relationships.iter().any(|(from, to, rel)| {
        *from == child_id
            && ws
                .facade
                .find_symbol("Base")
                .is_some_and(|base_id| *to == base_id)
            && rel.kind == codanna::RelationKind::Extends
            && rel
                .metadata
                .as_ref()
                .is_some_and(|meta| meta.provenance == Some(codanna::RelationProvenance::Scip))
    }));
    let records = ws.facade.scip_records().expect("records");
    assert!(records.iter().any(|record| {
        record.relation_kind == codanna::indexing::scip::ScipRecordKind::Extends
            && record.symbol_id == Some(child_id.value())
            && record.target_symbol.as_deref() == Some(base)
    }));
}

#[test]
fn scip_metadata_call_sites_serve_compiler_recorded_line() {
    let (ws, _artifact) = overlay_workspace();
    let stats = ws.facade.apply_scip_overlay().expect("overlay applies");
    assert_eq!(stats.edges_added, 1);
    let foo = ws.facade.find_symbol("foo").expect("foo indexed");
    let sites =
        codanna::explain::snippet::call_sites(&ws.facade, Some(&ws.root), foo, "foo", 4, 180);
    assert!(
        sites
            .iter()
            .any(|site| site.line == 2 && site.text.contains("foo")),
        "SCIP recorded line is served as call-site metadata: {sites:?}"
    );
}

#[test]
fn scip_records_cleanup_on_stale_reindex_delete_and_rename() {
    let (mut ws, artifact) = overlay_workspace();
    ws.facade.apply_scip_overlay().expect("initial overlay");
    assert!(
        !ws.facade.scip_records().expect("records").is_empty(),
        "initial records persist"
    );

    // Stale reindex of a covered file clears old definitions/references.
    let edited = ws.root.join("src/b.rs");
    std::fs::write(&edited, "pub fn bar() {\n    // changed\n}\n").expect("edit b");
    let old = artifact.metadata().unwrap().modified().unwrap();
    set_modified(&edited, old + std::time::Duration::from_secs(1));
    index(&mut ws, "src/b.rs");
    let stats = ws.facade.apply_scip_overlay().expect("overlay checked");
    assert!(
        stats.gaps.iter().any(|gap| gap.kind == "scip-stale"),
        "stale artifact named: {stats:?}"
    );
    assert!(
        ws.facade.scip_records().expect("records").is_empty(),
        "stale overlay leaves no SCIP identity records"
    );

    // Fresh artifact restores records, then deleting one source file drops
    // that file's records while the untouched definition remains.
    let source_mtime = edited.metadata().unwrap().modified().unwrap();
    std::fs::write(&artifact, two_doc_artifact()).expect("rewrite artifact");
    set_modified(&artifact, source_mtime + std::time::Duration::from_secs(1));
    index(&mut ws, "src/b.rs");
    ws.facade.apply_scip_overlay().expect("fresh overlay");
    assert!(
        !ws.facade.scip_records().expect("records").is_empty(),
        "fresh records present"
    );
    ws.facade
        .remove_file(ws.root.join("src/b.rs"))
        .expect("remove b");
    assert!(
        ws.facade
            .scip_records_for_file("src/b.rs")
            .expect("b records")
            .is_empty(),
        "delete removes the removed file's records"
    );

    // Rename a.rs -> c.rs: old path records disappear and the new path owns
    // fresh definition identity.
    let c_path = ws.root.join("src/c.rs");
    std::fs::rename(ws.root.join("src/a.rs"), &c_path).expect("rename a to c");
    let c_mtime = c_path.metadata().unwrap().modified().unwrap();
    let doc_c = document(
        "src/c.rs",
        &[occurrence(FOO_SYMBOL, range_bytes(0, 7, 0, 10), 1)],
    );
    std::fs::write(&artifact, index_artifact(&[doc_c])).expect("rewrite artifact for rename");
    set_modified(&artifact, c_mtime + std::time::Duration::from_secs(1));
    ws.facade
        .remove_file(ws.root.join("src/a.rs"))
        .expect("remove old a path");
    ws.facade
        .index_file(c_path.to_str().expect("utf8 path"))
        .expect("index renamed c");
    ws.facade.apply_scip_overlay().expect("rename overlay");
    assert!(
        ws.facade
            .scip_records_for_file("src/a.rs")
            .expect("old records")
            .is_empty(),
        "old rename path records removed"
    );
    assert!(
        ws.facade
            .scip_records_for_file("src/c.rs")
            .expect("c records")
            .iter()
            .any(|record| record.relation_kind
                == codanna::indexing::scip::ScipRecordKind::Definition),
        "new renamed path owns fresh definition record"
    );
}

#[test]
fn scip_identity_calibration_measures_records_precision_recall_and_controls() {
    let mut ws = workspace(
        &[
            ("src/a.rs", A_RS),
            ("src/b.rs", B_COMMENT),
            ("src/other.rs", "pub fn untouched() {}\n"),
        ],
        Vec::new(),
    );
    let artifact = ws.root.join("artifacts/index.scip");
    std::fs::create_dir_all(artifact.parent().expect("parent")).expect("artifact dir");
    let external = "scip-rust crate demo 0.1.0 src/ext.rs#missing().";
    let doc_a = document(
        "src/a.rs",
        &[occurrence(FOO_SYMBOL, range_bytes(0, 7, 0, 10), 1)],
    );
    let doc_b = document(
        "src/b.rs",
        &[
            occurrence(FOO_SYMBOL, range_bytes(1, 7, 1, 10), 0),
            occurrence(external, range_bytes(1, 12, 1, 19), 0),
        ],
    );
    std::fs::write(&artifact, index_artifact(&[doc_a, doc_b])).expect("artifact write");
    index_all(&mut ws, &["src/a.rs", "src/b.rs", "src/other.rs"]);
    let mut settings = codanna::config::Settings {
        index_path: ws.root.join("index"),
        workspace_root: Some(ws.root.clone()),
        ..Default::default()
    };
    settings.indexing.scip_paths = vec![artifact.clone()];
    ws.facade = codanna::indexing::IndexFacade::new(std::sync::Arc::new(settings))
        .expect("facade with scip");
    let stats = ws.facade.apply_scip_overlay().expect("applies");
    let records = ws.facade.scip_records().expect("records");
    let expected = [
        ("src/a.rs", FOO_SYMBOL, "Definition"),
        ("src/b.rs", FOO_SYMBOL, "Reference"),
        ("src/b.rs", external, "Reference"),
    ];
    let mut matched = 0usize;
    for (file, symbol, kind) in expected {
        if records.iter().any(|record| {
            record.file_path == file
                && record.symbol == symbol
                && record.relation_kind.as_str() == kind
        }) {
            matched += 1;
        }
    }
    let precision = matched as f32 / records.len().max(1) as f32;
    let recall = matched as f32 / expected.len() as f32;
    let uncovered_clean = ws
        .facade
        .scip_records_for_file("src/other.rs")
        .expect("other records")
        .is_empty();
    let provenance_ok = records.iter().all(|record| record.provenance == "scip");
    let external_marked = records
        .iter()
        .find(|record| record.symbol == external)
        .is_some_and(|record| record.external && record.symbol_id.is_none());
    eprintln!(
        "SCIP CALIBRATION records={} precision={precision:.3} recall={recall:.3} uncovered_clean={uncovered_clean} provenance_ok={provenance_ok} external_marked={external_marked}",
        records.len()
    );
    assert_eq!(precision, 1.0, "every persisted record is labeled-true");
    assert_eq!(
        recall, 1.0,
        "every labeled definition/reference record produced"
    );
    assert_eq!(stats.records_written, records.len());
    assert!(uncovered_clean, "uncovered file gains no records");
    assert!(provenance_ok, "records carry scip provenance");
    assert!(external_marked, "external reference identity is explicit");

    // Stale artifact control: edit b.rs after indexing so the overlay is stale.
    let b = ws.root.join("src/b.rs");
    let old = artifact.metadata().unwrap().modified().unwrap();
    std::fs::write(&b, format!("{B_COMMENT}// drift\n")).expect("edit b");
    set_modified(&b, old + std::time::Duration::from_secs(1));
    let stale = ws.facade.apply_scip_overlay().expect("applies");
    assert_eq!(stale.records_written, 0, "stale artifact writes no records");
    assert!(
        ws.facade.scip_records().expect("records").is_empty(),
        "stale control clears old records"
    );
}
