//! Live Codanna adapter: retrieval-backed sources + generic engine.
//!
//! Serving path for `explain`: one shared retrieval per query, generic
//! engine orchestration with Codanna adapter policies, and answer twins
//! through the adapter projection. Enabling never changes the generic
//! crates (no `codanna` nouns in `fluent-*`).
//!
//! Phases are split by seam: `sources` owns retrieval/source providers and
//! the request rank context, `adapter` owns the domain policy wiring,
//! `engine` owns orchestration and answer projection handoff, and `chat`
//! owns governed chat-stage construction. The root re-exports the public
//! live surface unchanged.

mod adapter;
mod chat;
mod engine;
mod sources;

pub use chat::{live_chat_stage, live_chat_stage_with_card};
pub use engine::answer_live_generic;
pub(crate) use engine::answer_live_generic_with_service;
pub use sources::{CodannaRetrievalSource, MAX_RESCUE_NEW, RescueRecallSource, RetrievalSource};
