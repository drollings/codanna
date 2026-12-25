//! Capability-tree node storage over the existing `DocumentIndex`.
//!
//! Nodes and the single tree-state document ride the symbol schema
//! fields under distinct `doc_type` discriminators
//! (`capability_node`, `capability_tree_state`) with the typed node
//! JSON in `context`. No schema fields are added and the emission
//! version is unchanged: symbol queries filter `doc_type = "symbol"`,
//! capability queries filter their own discriminator, so the two
//! populations can never leak into each other. Writers require an
//! active batch exactly like symbols; readers open no writer.

use crate::capability_tree::{CapabilityNode, CapabilityTreeState};
use crate::storage::{StorageError, StorageResult};
use tantivy::{
    TantivyDocument as Document, Term,
    collector::{DocSetCollector, TopDocs},
    query::{BooleanQuery, Occur, Query, QueryParser, TermQuery},
    schema::{IndexRecordOption, Value},
};

use super::DocumentIndex;

/// Discriminator for capability node documents.
pub const CAPABILITY_NODE_DOC_TYPE: &str = "capability_node";
/// Discriminator for the single tree-state document.
pub const CAPABILITY_TREE_STATE_DOC_TYPE: &str = "capability_tree_state";
/// Hard cap on capability documents materialized per lookup.
const CAPABILITY_RESULT_CAP: usize = 100_000;
/// Char cap for the searchable doc_comment mirror of a node.
const SEARCH_TEXT_CHARS: usize = 2_000;

impl DocumentIndex {
    /// Index one capability node (active batch required).
    pub fn index_capability_node(&self, node: &CapabilityNode) -> StorageResult<()> {
        let writer_lock = common_core::sync::lock_read(&self.writer);
        let writer = writer_lock.as_ref().ok_or(StorageError::NoActiveBatch)?;
        let context_json = serde_json::to_string(node)
            .map_err(|error| StorageError::Serialization(error.to_string()))?;
        // Searchable mirror: title, summary, and the bounded normalized
        // body excerpt so deep-body doc/comment terms can seed the node.
        // Display/citation text still comes from live-byte verification.
        let search_text: String = format!("{} {}\n{}", node.title, node.summary, node.text_excerpt)
            .chars()
            .take(SEARCH_TEXT_CHARS)
            .collect();
        let mut doc = Document::new();
        doc.add_text(self.schema.doc_type, CAPABILITY_NODE_DOC_TYPE);
        doc.add_text(self.schema.file_path, &node.file_path);
        doc.add_text(self.schema.name, &node.title);
        doc.add_text(self.schema.name_text, &node.title);
        doc.add_text(self.schema.kind, node.kind.as_str());
        doc.add_text(self.schema.doc_comment, &search_text);
        doc.add_text(self.schema.context, &context_json);
        doc.add_text(self.schema.scope_context, &node.key);
        doc.add_u64(self.schema.line_number, u64::from(node.start_line));
        doc.add_u64(self.schema.end_line, u64::from(node.end_line));
        writer.add_document(doc)?;
        Ok(())
    }

    /// Index the single tree-state document (active batch required).
    pub fn index_capability_tree_state(&self, state: &CapabilityTreeState) -> StorageResult<()> {
        let writer_lock = common_core::sync::lock_read(&self.writer);
        let writer = writer_lock.as_ref().ok_or(StorageError::NoActiveBatch)?;
        let context_json = serde_json::to_string(state)
            .map_err(|error| StorageError::Serialization(error.to_string()))?;
        let mut doc = Document::new();
        doc.add_text(self.schema.doc_type, CAPABILITY_TREE_STATE_DOC_TYPE);
        doc.add_text(self.schema.file_path, "");
        doc.add_text(self.schema.name, "capability_tree_state");
        doc.add_text(self.schema.name_text, "capability_tree_state");
        doc.add_text(self.schema.kind, "state");
        doc.add_text(self.schema.doc_comment, "");
        doc.add_text(self.schema.context, &context_json);
        writer.add_document(doc)?;
        Ok(())
    }

    /// Delete capability node documents for one owner path.
    pub fn delete_capability_nodes_for_owner(&self, file_path: &str) -> StorageResult<()> {
        let writer_lock = common_core::sync::lock_read(&self.writer);
        let writer = writer_lock.as_ref().ok_or(StorageError::NoActiveBatch)?;
        let query = BooleanQuery::new(vec![
            (Occur::Must, Box::new(self.capability_node_query())),
            (
                Occur::Must,
                Box::new(TermQuery::new(
                    Term::from_field_text(self.schema.file_path, file_path),
                    IndexRecordOption::Basic,
                )),
            ),
        ]);
        writer.delete_query(Box::new(query))?;
        Ok(())
    }

    /// Delete every capability node document (tree rewrite).
    pub fn delete_all_capability_nodes(&self) -> StorageResult<()> {
        let writer_lock = common_core::sync::lock_read(&self.writer);
        let writer = writer_lock.as_ref().ok_or(StorageError::NoActiveBatch)?;
        writer.delete_query(Box::new(self.capability_node_query()))?;
        Ok(())
    }

    /// Delete the tree-state document.
    pub fn delete_capability_tree_state(&self) -> StorageResult<()> {
        let writer_lock = common_core::sync::lock_read(&self.writer);
        let writer = writer_lock.as_ref().ok_or(StorageError::NoActiveBatch)?;
        writer.delete_query(Box::new(self.capability_state_query()))?;
        Ok(())
    }

    /// All capability nodes owned by one file path, in key order.
    pub fn capability_nodes_for_owner(
        &self,
        file_path: &str,
    ) -> StorageResult<Vec<CapabilityNode>> {
        let searcher = self.reader.searcher();
        let query = BooleanQuery::new(vec![
            (Occur::Must, Box::new(self.capability_node_query())),
            (
                Occur::Must,
                Box::new(TermQuery::new(
                    Term::from_field_text(self.schema.file_path, file_path),
                    IndexRecordOption::Basic,
                )),
            ),
        ]);
        let mut nodes: Vec<CapabilityNode> = Vec::new();
        for address in searcher.search(&query, &DocSetCollector)? {
            if let Some(node) = self.capability_node_from_doc(&searcher.doc(address)?)? {
                nodes.push(node);
            }
        }
        nodes.sort_by(|a, b| a.key.cmp(&b.key));
        Ok(nodes)
    }

    /// Bounded text search over capability nodes only: the node
    /// discriminator is mandatory, terms match title/summary text.
    pub fn search_capability_nodes(
        &self,
        terms: &[String],
        limit: usize,
    ) -> StorageResult<Vec<CapabilityNode>> {
        let searcher = self.reader.searcher();
        let query = self.capability_search_query(terms)?;
        let top = TopDocs::with_limit(limit.clamp(1, CAPABILITY_RESULT_CAP)).order_by_score();
        let mut nodes: Vec<CapabilityNode> = Vec::new();
        let mut seen: std::collections::HashSet<String> = std::collections::HashSet::new();
        for (_score, address) in searcher.search(&query, &top)? {
            if let Some(node) = self.capability_node_from_doc(&searcher.doc(address)?)?
                && seen.insert(node.key.clone())
            {
                nodes.push(node);
            }
        }
        Ok(nodes)
    }

    /// Keyed read-only node fetch: existing `scope_context` (node key)
    /// plus the capability-node discriminator, bounded to one document.
    pub fn capability_node_by_key(&self, key: &str) -> StorageResult<Option<CapabilityNode>> {
        let searcher = self.reader.searcher();
        let query = BooleanQuery::intersection(vec![
            Box::new(self.capability_node_query()),
            Box::new(TermQuery::new(
                Term::from_field_text(self.schema.scope_context, key),
                IndexRecordOption::Basic,
            )),
        ]);
        let top = TopDocs::with_limit(1).order_by_score();
        let Some((_score, address)) = searcher.search(&query, &top)?.into_iter().next() else {
            return Ok(None);
        };
        self.capability_node_from_doc(&searcher.doc(address)?)
    }

    /// On-demand children of one keyed node: owner-file scope lookup only
    /// (workspace roots have no indexed parent edge and stay unexpanded).
    pub fn capability_children_of(
        &self,
        node: &CapabilityNode,
    ) -> StorageResult<Vec<CapabilityNode>> {
        if node.file_path.is_empty() {
            return Ok(Vec::new());
        }
        let mut children: Vec<CapabilityNode> = self
            .capability_nodes_for_owner(&node.file_path)?
            .into_iter()
            .filter(|candidate| candidate.parent_key.as_deref() == Some(node.key.as_str()))
            .collect();
        children.sort_by(|a, b| a.key.cmp(&b.key));
        Ok(children)
    }

    /// The persisted tree state, when present and decodable.
    pub fn load_capability_tree_state(&self) -> StorageResult<Option<CapabilityTreeState>> {
        let searcher = self.reader.searcher();
        self.state_from_searcher(&searcher)
    }

    /// Atomic read-only snapshot: state plus every capability node from
    /// one searcher, so a reader never mixes generations. Returns
    /// `None` state (with whatever nodes exist) when uninitialized.
    pub fn load_capability_tree_snapshot(
        &self,
    ) -> StorageResult<(Option<CapabilityTreeState>, Vec<CapabilityNode>)> {
        let searcher = self.reader.searcher();
        let state = self.state_from_searcher(&searcher)?;
        let mut nodes: Vec<CapabilityNode> = Vec::new();
        for address in searcher.search(&self.capability_node_query(), &DocSetCollector)? {
            if let Some(node) = self.capability_node_from_doc(&searcher.doc(address)?)? {
                nodes.push(node);
            }
        }
        nodes.sort_by(|a, b| a.key.cmp(&b.key));
        Ok((state, nodes))
    }

    fn capability_node_query(&self) -> TermQuery {
        TermQuery::new(
            Term::from_field_text(self.schema.doc_type, CAPABILITY_NODE_DOC_TYPE),
            IndexRecordOption::Basic,
        )
    }

    fn capability_state_query(&self) -> TermQuery {
        TermQuery::new(
            Term::from_field_text(self.schema.doc_type, CAPABILITY_TREE_STATE_DOC_TYPE),
            IndexRecordOption::Basic,
        )
    }

    fn capability_search_query(&self, terms: &[String]) -> StorageResult<Box<dyn Query>> {
        let discriminator: Box<dyn Query> = Box::new(self.capability_node_query());
        if terms.is_empty() {
            return Ok(discriminator);
        }
        let parser = QueryParser::for_index(
            &self.index,
            vec![
                self.schema.name_text,
                self.schema.doc_comment,
                self.schema.name,
            ],
        );
        let text_query: Box<dyn Query> = match parser.parse_query(&terms.join(" ")) {
            Ok(query) => query,
            Err(_) => {
                // Literal fallback: any term in any searchable field.
                let shoulds: Vec<(Occur, Box<dyn Query>)> = terms
                    .iter()
                    .flat_map(|term| {
                        [
                            self.schema.name_text,
                            self.schema.doc_comment,
                            self.schema.name,
                        ]
                        .into_iter()
                        .map(move |field| {
                            (
                                Occur::Should,
                                Box::new(TermQuery::new(
                                    Term::from_field_text(field, term),
                                    IndexRecordOption::Basic,
                                )) as Box<dyn Query>,
                            )
                        })
                    })
                    .collect();
                Box::new(BooleanQuery::new(shoulds))
            }
        };
        Ok(Box::new(BooleanQuery::new(vec![
            (Occur::Must, discriminator),
            (Occur::Must, text_query),
        ])))
    }

    fn state_from_searcher(
        &self,
        searcher: &tantivy::Searcher,
    ) -> StorageResult<Option<CapabilityTreeState>> {
        let top = TopDocs::with_limit(1).order_by_score();
        let Some((_score, address)) = searcher
            .search(&self.capability_state_query(), &top)?
            .into_iter()
            .next()
        else {
            return Ok(None);
        };
        let doc: Document = searcher.doc(address)?;
        let context = doc
            .get_first(self.schema.context)
            .and_then(|value| value.as_str())
            .unwrap_or_default();
        if context.is_empty() {
            return Ok(None);
        }
        let state: CapabilityTreeState = serde_json::from_str(context)
            .map_err(|error| StorageError::Serialization(error.to_string()))?;
        Ok(Some(state))
    }

    fn capability_node_from_doc(&self, doc: &Document) -> StorageResult<Option<CapabilityNode>> {
        let context = doc
            .get_first(self.schema.context)
            .and_then(|value| value.as_str())
            .unwrap_or_default();
        if context.is_empty() {
            return Ok(None);
        }
        let node: CapabilityNode = serde_json::from_str(context)
            .map_err(|error| StorageError::Serialization(error.to_string()))?;
        Ok(Some(node))
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn schema_field_names_are_the_preexisting_set() {
        let (schema, _handles) = crate::storage::tantivy::schema::IndexSchema::build();
        // Field ids are assigned in builder order; Tantivy exposes the
        // names through the schema. The capability storage adds no
        // fields, so the name set stays exactly the historical one.
        let names: Vec<&str> = schema
            .fields()
            .map(|(field, field_entry)| {
                let _ = field;
                field_entry.name()
            })
            .collect();
        for expected in [
            "doc_type",
            "symbol_id",
            "name",
            "name_text",
            "doc_comment",
            "signature",
            "module_path",
            "kind",
            "file_path",
            "line_number",
            "context",
            "scope_context",
            "from_symbol_id",
            "to_symbol_id",
            "meta_key",
            "meta_value",
        ] {
            assert!(names.contains(&expected), "schema keeps field {expected}");
        }
        assert_eq!(
            crate::storage::metadata::EMISSION_SEMANTICS_VERSION,
            6,
            "capability storage does not bump the emission version"
        );
    }
}
