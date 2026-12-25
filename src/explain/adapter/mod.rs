//! Codanna adapter: explain vocabulary over the generic grounding spine.
//!
//! Adapters map Codanna explain vocabulary onto the generic
//! `fluent-grounding` spine: one retrieval provider per query, typed
//! payloads, policy adapters (projection, rank, grounding, docs
//! arbitration, substantiation, fallback wording), and an answer/gap
//! projection back onto the native twins. Production serving runs the
//! generic engine through this adapter; the native pipeline remains as
//! the rollback path. No second packer/digest/audit/transport/registry
//! lives here; shared kernels only.

pub(crate) mod analysis;
pub mod answer;
pub mod chat;
pub mod context;
pub mod decision;
pub mod docs;
pub mod docs_arbitration;
pub mod document_source;
pub mod gaps;
pub mod grounding;
pub mod live;
pub mod payload;
pub mod planner;
pub mod projection;
pub mod prompts;
pub mod purpose_source;
pub mod rank;
pub mod refine;
pub mod render;
pub mod rerank;
pub mod rescue;
pub mod source;
pub mod substantiation;
