//! Governed chat transport: capped, redacted, audited — and callerless.
//!
//! Serving allowlist: `explain` synthesis only. No other serving path
//! (retrieval, ranking, gating, fixing, or rendering) may depend on this
//! module; the import-graph test pins that. Besides the `benchmark
//! --chat-probe` command, `explain` synthesis is the sole generative
//! caller, with its own corpus and bars — any further generative use is
//! a new roadmap, never a quiet new call site.
//!
//! Every send redacts through the single `anonymize` hook before the
//! per-message char cap applies, aborts at the configured timeout, and
//! audits metadata only (never prompt or reply bytes).

use std::time::Duration;

use fluent_llm::client::{ChatOptions, LlmClient};
use fluent_llm::decision::anonymize_hook;
use fluent_llm::{ChatMessage, LlmConfig, LlmError};

use super::client::{endpoint_host, model_fingerprint, next_call_id};
use crate::config::Settings;

/// Per-message char cap: the single choke point for chat payload size.
pub const CHAT_MAX_CHARS: usize = 4_000;

/// Transport faults: cost/transience, never confidence or task value.
#[derive(Debug, Clone, PartialEq)]
pub enum ChatFault {
    /// Timeout or transport; retried never (probes fail loud).
    Unavailable(String),
    /// Caller or server rejection; never retried.
    Rejected(String),
    /// The configured timeout fired before the reply arrived.
    Timeout(String),
}

impl std::fmt::Display for ChatFault {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Unavailable(m) => write!(f, "chat unavailable: {m}"),
            Self::Rejected(m) => write!(f, "chat rejected: {m}"),
            Self::Timeout(m) => write!(f, "chat timeout: {m}"),
        }
    }
}

impl std::error::Error for ChatFault {}

/// Metadata-only audit; prompts and replies never enter this record.
#[derive(Debug, Clone, PartialEq)]
pub struct ChatAudit {
    /// Monotonic id for correlating logs.
    pub call_id: u64,
    /// Model sent to the endpoint.
    pub model: String,
    /// Endpoint host.
    pub host: String,
    /// Redacted, capped chars sent.
    pub sent_chars: usize,
    /// The anonymize hook always applies.
    pub redacted: bool,
    /// Fingerprint of the model string.
    pub model_fingerprint: String,
}

/// Capped, redacted chat client over an explicitly configured endpoint.
pub struct ChatClient {
    client: LlmClient,
    base_url: String,
    model: String,
    host: String,
    timeout: Duration,
    max_chars: usize,
}

impl ChatClient {
    /// Build against a base URL, validating loopback-or-https fail-closed.
    pub fn new(base_url: &str, model: &str, timeout_ms: u64) -> Result<Self, String> {
        // `ring::default_provider()` deprecated since rustls 0.23.48 (no PQ);
        // kept to match the workspace `ring` feature (no OpenSSL).
        if rustls::crypto::CryptoProvider::get_default().is_none() {
            #[allow(deprecated)]
            let _ = rustls::crypto::ring::default_provider().install_default();
        }
        if let Err(reason) = crate::config::models::check_endpoint_base_url(base_url) {
            return Err(format!("chat: base_url {reason}"));
        }
        let host = endpoint_host(base_url);
        let timeout = Duration::from_millis(timeout_ms.max(1));
        // The inner client's per-attempt budget defaults to 2s; without
        // this it fires before the configured transport timeout ever can.
        let inner = LlmConfig::new()
            .api_url(base_url.to_string())
            .model(model.to_string())
            .timeout(timeout)
            .build();
        Ok(Self {
            client: LlmClient::with_config(inner),
            base_url: base_url.to_string(),
            model: model.to_string(),
            host,
            timeout,
            max_chars: CHAT_MAX_CHARS,
        })
    }

    /// Build from `[models.chat]`; `None` when chat is not configured.
    #[must_use]
    pub fn for_settings(settings: &Settings) -> Option<Self> {
        let record = &settings.models.chat;
        if !record.enabled || record.base_url.trim().is_empty() {
            return None;
        }
        Self::new(&record.base_url, &record.model, record.timeout_ms).ok()
    }

    /// Send one capped, redacted turn; the reply returns with its audit.
    /// Timeouts retry once: cold model loads are the dominant transient
    /// here, and a second attempt usually lands warm. Rejections and
    /// transport faults never retry; policy lives upstream.
    pub fn send(&self, messages: &[ChatMessage]) -> Result<(String, ChatAudit), ChatFault> {
        if messages.is_empty() {
            return Err(ChatFault::Rejected("no messages".to_string()));
        }
        let hook = anonymize_hook();
        // Redact first (full text), then cap: a secret is scrubbed whole
        // or not at all, never truncated into a leaking fragment.
        let redacted: Vec<ChatMessage> = messages
            .iter()
            .map(|message| ChatMessage {
                role: message.role.clone(),
                content: super::client::truncate_excerpt(&hook(&message.content), self.max_chars),
            })
            .collect();
        let sent_chars: usize = redacted.iter().map(|m| m.content.chars().count()).sum();
        let audit = ChatAudit {
            call_id: next_call_id(),
            model: self.model.clone(),
            host: self.host.clone(),
            sent_chars,
            redacted: true,
            model_fingerprint: model_fingerprint(&self.model),
        };
        for attempt in 1..=2 {
            let client = self.client.clone();
            let timeout = self.timeout;
            let redacted = redacted.clone();
            let outcome = crate::semantic::remote::run_async(async move {
                tokio::time::timeout(timeout, client.chat_async(ChatOptions::messages(redacted))).await
            });
            match outcome {
                Err(_) => {
                    if attempt == 1 {
                        tracing::debug!(target: "chat", "retrying after outer timeout");
                        continue;
                    }
                    return Err(ChatFault::Timeout(format!(
                        "chat exceeded {}ms twice; the model may still be loading",
                        self.timeout.as_millis()
                    )));
                }
                Ok(Err(error)) => {
                    let fault = map_error(&error);
                    if matches!(fault, ChatFault::Timeout(_)) && attempt == 1 {
                        tracing::debug!(target: "chat", "retrying after inner timeout");
                        continue;
                    }
                    return Err(fault);
                }
                Ok(Ok(reply)) => return Ok((reply, audit)),
            }
        }
        unreachable!("retry loop always returns");
    }

    /// Endpoint this client dials (probe output, never a secret).
    #[must_use]
    pub fn base_url(&self) -> &str {
        &self.base_url
    }
}

/// Llm errors cross unchanged in taxonomy: transport-like faults stay
/// unavailable, everything else is a rejection — except timeouts, which
/// stay timeouts no matter which layer (inner per-attempt budget or the
/// outer call cap) fires first.
///
/// The inner client and the outer cap carry the same configured budget,
/// so either can fire first. A timeout that arrived as an opaque HTTP
/// fault would skip the retry and read as a dead endpoint; the typed
/// variant is what makes the configured budget govern.
fn map_error(error: &LlmError) -> ChatFault {
    if error.is_timeout() {
        return ChatFault::Timeout(format!("chat timed out: {error}"));
    }
    if let LlmError::Http(detail) = error {
        if detail.contains("timed out") {
            return ChatFault::Timeout(format!("chat timed out: {detail}"));
        }
    }
    if error.is_retryable() {
        ChatFault::Unavailable(error.to_string())
    } else {
        ChatFault::Rejected(error.to_string())
    }
}
