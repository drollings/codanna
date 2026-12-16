use codanna::query::{
    capability_of_query, classify_symbol, load_capabilities, load_capability_goldens,
    significant_terms,
};

fn top1(ranked: &[(String, f32)]) -> Option<&str> {
    ranked.first().map(|(id, _)| id.as_str())
}

#[test]
fn decision_capability_table_valid() {
    let table = load_capabilities().expect("capabilities parse");
    assert!(table.domains.len() >= 12, "frozen domain coverage");
    let mut ids: Vec<&str> = table.domains.iter().map(|d| d.id.as_str()).collect();
    ids.sort_unstable();
    ids.dedup();
    assert_eq!(ids.len(), table.domains.len(), "domain ids unique");
    assert!(table.domains.iter().all(|d| !d.terms.is_empty()));
}

#[test]
fn decision_capability_symbols_top1_bar() {
    let table = load_capabilities().expect("capabilities parse");
    let (symbols, _) = load_capability_goldens().expect("capability goldens parse");
    assert!(!symbols.is_empty());
    let mut hits = 0usize;
    let mut total = 0usize;
    let mut misses = Vec::new();
    for gold in &symbols {
        if gold.expected.is_empty() {
            let ranked = classify_symbol(&table, &gold.name, &gold.module, &gold.doc);
            assert!(
                ranked.is_empty(),
                "nothing should match {}: {ranked:?}",
                gold.id
            );
            continue;
        }
        total += 1;
        let ranked = classify_symbol(&table, &gold.name, &gold.module, &gold.doc);
        if top1(&ranked) == gold.expected.first().map(String::as_str) {
            hits += 1;
        } else {
            misses.push(format!("{}: got {ranked:?}", gold.id));
        }
    }
    let accuracy = hits as f32 / total.max(1) as f32;
    assert!(
        accuracy >= 0.7,
        "symbol top-1 accuracy {accuracy:.2} below bar, misses: {misses:?}"
    );
}

#[test]
fn decision_capability_queries_top1_bar() {
    let table = load_capabilities().expect("capabilities parse");
    let (_, queries) = load_capability_goldens().expect("capability goldens parse");
    assert!(!queries.is_empty());
    let mut hits = 0usize;
    let mut total = 0usize;
    let mut misses = Vec::new();
    for gold in &queries {
        let terms = significant_terms(&gold.query);
        let ranked = capability_of_query(&table, &terms);
        if gold.expected.is_empty() {
            assert!(
                ranked.is_empty(),
                "nothing should match {}: {ranked:?}",
                gold.id
            );
            continue;
        }
        total += 1;
        if top1(&ranked) == gold.expected.first().map(String::as_str) {
            hits += 1;
        } else {
            misses.push(format!("{}: got {ranked:?}", gold.id));
        }
    }
    let accuracy = hits as f32 / total.max(1) as f32;
    assert!(
        accuracy >= 0.7,
        "query top-1 accuracy {accuracy:.2} below bar, misses: {misses:?}"
    );
}

#[test]
fn decision_capability_boost_stable_and_scoped() {
    // Boost reorders by shared-domain overlap; ties keep input order.
    let order = vec![0usize, 1, 2, 3];
    let row_caps = vec![
        vec![],
        vec!["search".to_string()],
        vec!["indexing".to_string()],
        vec!["search".to_string(), "indexing".to_string()],
    ];
    let boosted = codanna::query::boost_by_capability(&order, &row_caps, &["search".to_string()]);
    assert_eq!(boosted, vec![1, 3, 0, 2]);
    // No query domains: order unchanged, never dropped.
    let same = codanna::query::boost_by_capability(&order, &row_caps, &[]);
    assert_eq!(same, order);
}
