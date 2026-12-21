//! Second composition over shared federation outcomes: a codanna-backed
//! source plus a separately implemented consumer, one wave, no second
//! retrieval for provenance. Hermetic only — no CLI/MCP change, no new
//! orchestrator, no product code in shared crates.

use fluent_mcp::fanout::{FanoutBudgets, fan_out};
use fluent_mcp::merge::merge_rich_owned;
use fluent_mcp::registry::SourceRegistry;
use fluent_mcp::source::{InMemorySource, KnowledgeSource, RankedHit, SourceError};
use fluent_mcp::taxonomy::{Scope, SourceDescriptor, SourceNodeId};
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Duration;

fn descriptor(node: &str) -> SourceDescriptor {
    SourceDescriptor::new(SourceNodeId::new(node), "src", vec!["code".to_string()])
        .expect("descriptor")
}

/// Codanna-backed knowledge source: lexical search over the local index
/// behind one node. Payload resolution rides a request snapshot (the
/// facade handle); resolving a hit never re-runs retrieval.
struct CodannaSource {
    node: SourceNodeId,
    descriptor: SourceDescriptor,
    facade: Arc<codanna::indexing::facade::IndexFacade>,
    searches: AtomicUsize,
}

impl std::fmt::Debug for CodannaSource {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CodannaSource")
            .field("node", &self.node)
            .finish()
    }
}

impl CodannaSource {
    fn new(facade: Arc<codanna::indexing::facade::IndexFacade>, node: &str) -> Self {
        let node = SourceNodeId::new(node);
        let descriptor = SourceDescriptor::new(node.clone(), "src", vec!["code".to_string()])
            .expect("descriptor");
        Self {
            node,
            descriptor,
            facade,
            searches: AtomicUsize::new(0),
        }
    }

    /// Verified payload beside the source: symbol bytes for a served hit
    /// through the snapshot handle. No second retrieval round — the
    /// lookup is by identity, never a re-search.
    fn resolve(&self, hit: &RankedHit) -> Option<codanna::Symbol> {
        let id: u32 = hit.id.parse().ok()?;
        let symbol_id = codanna::SymbolId::new(id)?;
        self.facade.get_symbol(symbol_id)
    }
}

impl KnowledgeSource for CodannaSource {
    fn node_id(&self) -> &SourceNodeId {
        &self.node
    }

    fn describe(&self) -> &SourceDescriptor {
        &self.descriptor
    }

    fn search(&self, query: &str, limit: usize) -> Result<Vec<RankedHit>, SourceError> {
        self.searches.fetch_add(1, Ordering::SeqCst);
        let found = self
            .facade
            .search(query, limit, None, None, None)
            .map_err(|e| SourceError::Unavailable(e.to_string()))?;
        Ok(found
            .into_iter()
            .enumerate()
            .map(|(position, hit)| {
                RankedHit::new(
                    &self.node,
                    &hit.symbol_id.value().to_string(),
                    &hit.file_path,
                    position + 1,
                    f64::from(hit.score),
                )
            })
            .collect())
    }
}

fn indexed_facade(dir: &std::path::Path) -> Arc<codanna::indexing::facade::IndexFacade> {
    use codanna::config::Settings;
    std::fs::write(
        dir.join("mechanism.rs"),
        "fn orchestrator() {\n    worker_step();\n}\nfn worker_step() {}\n",
    )
    .expect("write fixture");
    let settings = Settings {
        index_path: dir.join("index"),
        workspace_root: Some(dir.to_path_buf()),
        ..Default::default()
    };
    let mut indexer = codanna::indexing::facade::IndexFacade::new(std::sync::Arc::new(settings))
        .expect("facade builds");
    indexer
        .index_file(dir.join("mechanism.rs").to_str().expect("utf8"))
        .expect("index fixture");
    Arc::new(indexer)
}

fn budgets() -> FanoutBudgets {
    FanoutBudgets::new(10, Duration::from_secs(5))
}

#[tokio::test]
async fn two_sources_share_one_wave_with_per_source_outcomes() {
    let dir = tempfile::tempdir().expect("tempdir");
    let facade = indexed_facade(dir.path());
    let registry = SourceRegistry::new();
    registry
        .register(Arc::new(CodannaSource::new(Arc::clone(&facade), "code")))
        .expect("register code");
    registry
        .register(Arc::new(InMemorySource::new(
            descriptor("docs"),
            vec![RankedHit::new(
                &SourceNodeId::new("docs"),
                "readme",
                "README.md",
                1,
                0.5,
            )],
        )))
        .expect("register docs");

    let outcomes = fan_out(&registry, &Scope::all(), "orchestrator", &budgets())
        .await
        .expect("fan-out");
    assert_eq!(outcomes.len(), 2);
    let nodes: Vec<&str> = outcomes.iter().map(|o| o.node.0.as_str()).collect();
    assert_eq!(nodes, vec!["code", "docs"], "node-id order, not read order");
    let code = &outcomes[0];
    assert!(!code.abstained && code.error.is_none());
    assert!(
        code.hits.iter().any(|h| h.path.ends_with("mechanism.rs")),
        "codanna leg answers from its own index: {:?}",
        code.hits
    );
    assert_eq!(code.counts.returned, code.hits.len());
    // Lexical tantivy reads cannot see past the served page.
    assert_eq!(
        code.counts.total,
        fluent_mcp::source::CountTotal::Unknown,
        "unseen rows stay unknown, never zero"
    );
    let current = SourceNodeId::new("code");
    let rich = merge_rich_owned(outcomes, &current, &[]);
    assert_eq!(rich.outcomes.len(), 2, "same wave travels with the merge");
    assert!(!rich.hits.is_empty());
}

#[tokio::test]
async fn overlapping_ids_keep_node_provenance_without_masquerade() {
    let dir = tempfile::tempdir().expect("tempdir");
    let facade = indexed_facade(dir.path());
    let registry = SourceRegistry::new();
    registry
        .register(Arc::new(CodannaSource::new(Arc::clone(&facade), "code")))
        .expect("register code");
    // Same local id as a codanna row would carry, under another node.
    registry
        .register(Arc::new(InMemorySource::new(
            descriptor("docs"),
            vec![RankedHit::new(
                &SourceNodeId::new("docs"),
                "7",
                "README.md",
                1,
                1e9,
            )],
        )))
        .expect("register docs");

    let outcomes = fan_out(&registry, &Scope::all(), "orchestrator", &budgets())
        .await
        .expect("fan-out");
    let current = SourceNodeId::new("code");
    let rich = merge_rich_owned(outcomes, &current, &[]);
    // Rank position decides, never raw magnitude: the docs row's 1e9
    // must not swallow the code row's ordinary score.
    assert!(rich.hits.len() >= 2);
    let nodes: Vec<&str> = rich
        .hits
        .iter()
        .map(|h| h.provenance.node.0.as_str())
        .collect();
    assert!(nodes.contains(&"code") && nodes.contains(&"docs"));
}

#[tokio::test]
async fn payload_resolves_from_snapshot_without_research() {
    let dir = tempfile::tempdir().expect("tempdir");
    let facade = indexed_facade(dir.path());
    let source = CodannaSource::new(Arc::clone(&facade), "code");
    let registry = SourceRegistry::new();
    // Share the adapter handle so the snapshot is the same object the
    // wave read through.
    struct Shared(Arc<CodannaSource>);
    impl std::fmt::Debug for Shared {
        fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            f.debug_struct("Shared").finish()
        }
    }
    impl KnowledgeSource for Shared {
        fn node_id(&self) -> &SourceNodeId {
            self.0.node_id()
        }
        fn describe(&self) -> &SourceDescriptor {
            self.0.describe()
        }
        fn search(&self, query: &str, limit: usize) -> Result<Vec<RankedHit>, SourceError> {
            self.0.search(query, limit)
        }
    }
    let shared = Arc::new(Shared(Arc::new(source)));
    let adapter = Arc::clone(&shared.0);
    registry.register(shared).expect("register code");

    let outcomes = fan_out(&registry, &Scope::all(), "orchestrator", &budgets())
        .await
        .expect("fan-out");
    assert_eq!(
        adapter.searches.load(Ordering::SeqCst),
        1,
        "one read per wave"
    );
    for hit in outcomes[0].hits.iter() {
        let symbol = adapter.resolve(hit).expect("identity resolves");
        assert_eq!(
            symbol.file_path.as_ref(),
            hit.path,
            "payload matches the served hit"
        );
    }
    assert_eq!(
        adapter.searches.load(Ordering::SeqCst),
        1,
        "resolution never re-runs retrieval"
    );
}

#[tokio::test]
async fn ordered_fallback_prefers_primary_without_a_second_orchestrator() {
    use fluent_wvr::ladder::first_accept_in_order;
    let dir = tempfile::tempdir().expect("tempdir");
    let facade = indexed_facade(dir.path());
    let primary = CodannaSource::new(facade, "code");
    let secondary = InMemorySource::new(
        descriptor("docs"),
        vec![RankedHit::new(
            &SourceNodeId::new("docs"),
            "fallback",
            "README.md",
            1,
            0.5,
        )],
    );

    // Junk names nothing in the index: the primary abstains, the ordered
    // walk falls through to the secondary — no DAG, no planner.
    let used_secondary = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
    let flag = Arc::clone(&used_secondary);
    let primary_ref = &primary;
    let secondary_ref = &secondary;
    let picked: Option<Vec<RankedHit>> = first_accept_in_order(
        ["primary", "secondary"],
        |rung: &str| {
            let flag = Arc::clone(&flag);
            async move {
                let hits: Result<Option<Vec<RankedHit>>, SourceError> = match rung {
                    "primary" => Ok({
                        let found = primary_ref.search("zxqkjwq", 10)?;
                        if found.is_empty() { None } else { Some(found) }
                    }),
                    _ => {
                        flag.store(true, Ordering::SeqCst);
                        Ok(Some(secondary_ref.search("zxqkjwq", 10)?))
                    }
                };
                hits
            }
        },
        |_: &SourceError| false,
    )
    .await
    .expect("walk runs");
    assert!(used_secondary.load(Ordering::SeqCst), "fallback rung ran");
    assert!(picked.is_some_and(|hits| hits.iter().any(|h| h.id == "fallback")));

    // A hit on the first rung short-circuits: later rungs never execute.
    let ran = Arc::new(AtomicUsize::new(0));
    let ran_probe = Arc::clone(&ran);
    let first: Option<Vec<RankedHit>> = first_accept_in_order(
        ["primary", "secondary"],
        |rung: &str| {
            let ran_probe = Arc::clone(&ran_probe);
            async move {
                if rung == "primary" {
                    Ok(Some(vec![RankedHit::new(
                        &SourceNodeId::new("docs"),
                        "only",
                        "README.md",
                        1,
                        0.5,
                    )]))
                } else {
                    ran_probe.fetch_add(1, Ordering::SeqCst);
                    Ok(None)
                }
            }
        },
        |_: &SourceError| false,
    )
    .await
    .expect("walk runs");
    assert!(first.is_some());
    assert_eq!(
        ran.load(Ordering::SeqCst),
        0,
        "accepting rung stops the walk"
    );
}
