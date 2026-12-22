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

fn range_bytes(start_line: u64, start_col: u64, end_line: u64, end_col: u64) -> Vec<u8> {
    let mut out = field_varint(1, start_line);
    out.extend(field_varint(2, start_col));
    out.extend(field_varint(3, end_line));
    out.extend(field_varint(4, end_col));
    out
}

fn occurrence(symbol: &str, span: Vec<u8>, roles: u64) -> Vec<u8> {
    let mut out = field_bytes(1, symbol.as_bytes());
    out.extend(field_bytes(2, &span));
    out.extend(field_varint(3, roles));
    out
}

fn document(path: &str, occurrences: &[Vec<u8>]) -> Vec<u8> {
    let mut out = field_bytes(1, path.as_bytes());
    for occurrence in occurrences {
        out.extend(field_bytes(2, occurrence));
    }
    out
}

fn index_artifact(documents: &[Vec<u8>]) -> Vec<u8> {
    let mut out = Vec::new();
    for document in documents {
        out.extend(field_bytes(1, document));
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
    // Rebuild facade settings with the artifact configured.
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
    let mut docs: Vec<Vec<u8>> = definitions
        .iter()
        .map(|(path, symbol, _)| document(path, &[occurrence(symbol, range_bytes(0, 0, 0, 5), 1)]))
        .collect();
    let wrapper_refs: Vec<Vec<u8>> = definitions
        .iter()
        .map(|(_, symbol, _)| occurrence(symbol, range_bytes(2, 5, 2, 10), 0))
        .collect();
    docs.push(document("src/main.rs", &wrapper_refs));
    std::fs::write(&artifact, index_artifact(&docs)).expect("artifact write");

    let mut settings = codanna::config::Settings {
        index_path: ws.root.join("index"),
        workspace_root: Some(ws.root.clone()),
        ..Default::default()
    };
    settings.indexing.scip_paths = vec![artifact];
    ws.facade = codanna::indexing::IndexFacade::new(std::sync::Arc::new(settings))
        .expect("facade with scip");
    for (rel, _) in &files {
        let _ = index(&mut ws, rel);
    }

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
    let mut settings = codanna::config::Settings {
        index_path: ws.root.join("index"),
        workspace_root: Some(ws.root.clone()),
        ..Default::default()
    };
    settings.indexing.scip_paths = vec![artifact];
    ws.facade = codanna::indexing::IndexFacade::new(std::sync::Arc::new(settings))
        .expect("facade with scip");
    index_all(&mut ws, &["src/a.rs", "src/b.rs", "src/other.rs"]);

    // Stale control first: change b.rs bytes after indexing so the
    // receipt hash no longer matches live bytes.
    let mut body = std::fs::read_to_string(ws.root.join("src/b.rs")).expect("read b");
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
    std::fs::write(ws.root.join("src/b.rs"), B_COMMENT).expect("restore b");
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
