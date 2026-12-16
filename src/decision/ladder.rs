//! Rule → cache → judge → fallback composition, shadow-measured.
//!
//! The ladder never serves: it judges the capped head through one backend,
//! names every row's rung, and logs per-rung tallies. Enforcement still
//! flows through the filter; the swap lands when calibration earns it.
//! The breaker guards sends only — cache hits serve without dialing even
//! while open, and any fallback degrades the whole call exactly like a
//! backend fault does today.

use std::sync::Mutex;

use fluent_concurrency::cache::{Election, Singleflight};
use fluent_llm::decision::DecisionBreaker;

use super::cache::{VerdictCache, cache_key, from_decision, to_decision};
use super::client::{
    AuditRecord, DecideBackend, DecisionFault, JudgeOutput, ScoreVerdict, endpoint_host,
    model_fingerprint, next_call_id,
};
use super::points::DecisionPoint;
use crate::config::Settings;

/// Strict defaults: small trip count, short cooldown, bounded memory.
pub const LADDER_CACHE_CAPACITY: usize = 256;
/// Consecutive transport faults before the breaker opens.
pub const LADDER_BREAKER_THRESHOLD: u32 = 3;
/// Breaker open window before the single half-open trial.
pub const LADDER_BREAKER_COOLDOWN_MS: u64 = 30_000;
/// Environment override for the breaker cooldown, in milliseconds.
pub const LADDER_BREAKER_COOLDOWN_ENV: &str = "CODANNA_DECISION_BREAKER_COOLDOWN_MS";

/// The cooldown this process runs with: the environment override when it
/// names a positive budget, else [`LADDER_BREAKER_COOLDOWN_MS`]. A slow
/// endpoint that trips the breaker must not stay open for a fixed window
/// an operator cannot shorten.
#[must_use]
pub fn ladder_breaker_cooldown_ms() -> u64 {
    std::env::var(LADDER_BREAKER_COOLDOWN_ENV)
        .ok()
        .and_then(|raw| raw.trim().parse::<u64>().ok())
        .filter(|ms| *ms > 0)
        .unwrap_or(LADDER_BREAKER_COOLDOWN_MS)
}

/// How one row was served by the ladder.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Rung {
    /// Bypassed structurally (exact path, empty input): never judged.
    Rule,
    /// Served from a stored measured verdict: never dialed.
    Cache,
    /// Freshly judged and stored.
    Judged,
    /// Judge faulted: no verdict claimed for this row.
    Fallback,
}

/// Per-row context for one ladder call.
pub struct LadderCtx<'a> {
    /// Point under judgment (key + audit attribution).
    pub point: DecisionPoint,
    /// Judge model name (key + audit).
    pub model: &'a str,
    /// Endpoint base URL (key scope).
    pub endpoint: &'a str,
    /// Structural bypass: exact paths skip judging entirely.
    pub bypass: bool,
    /// Pinned spec version judged under (cache/audit identity).
    pub spec_version: u64,
}

/// One ladder call outcome; verdicts align with the input rows that have
/// one (rule rows carry none, fallback rows carry none).
pub struct LadderOutcome {
    /// Verdicts for judged/cached rows, `None` for rule/fallback rows.
    pub verdicts: Vec<Option<ScoreVerdict>>,
    /// One rung per input row.
    pub rungs: Vec<Rung>,
    /// True when any row fell back (whole-call degrade downstream).
    pub degraded: bool,
}

/// Composition over one backend with a bounded cache, a breaker, and a
/// batch election: identical ordered miss batches coalesce to one bulk
/// call, and one breaker trial covers each dispatched logical batch.
pub struct Ladder {
    cache: VerdictCache,
    breaker: DecisionBreaker,
    flights: Singleflight<String>,
    /// Namespace prefixing every framed key: the configured backend
    /// identity plus the index generation that produced the vectors.
    /// A fresh scope (or a fresh ladder) can never reuse a previous
    /// result; callers set it when the generation changes.
    scope: parking_lot::Mutex<String>,
}

impl Ladder {
    /// Build with the strict defaults; the cooldown resolves from the
    /// environment when one is set.
    pub fn new() -> Result<Self, String> {
        Self::with_bounds(
            LADDER_CACHE_CAPACITY,
            LADDER_BREAKER_THRESHOLD,
            ladder_breaker_cooldown_ms(),
        )
    }

    /// Build with explicit bounds (tests tune the trip and the memory).
    pub fn with_bounds(
        cache_capacity: usize,
        breaker_threshold: u32,
        breaker_cooldown_ms: u64,
    ) -> Result<Self, String> {
        Self::with_scope(
            cache_capacity,
            breaker_threshold,
            breaker_cooldown_ms,
            "default",
        )
    }

    /// Build with explicit bounds and an identity/generation scope.
    /// Callers sharing one ladder across index generations reset the
    /// scope when the generation changes; verdicts framed under one
    /// scope are never served under another.
    pub fn with_scope(
        cache_capacity: usize,
        breaker_threshold: u32,
        breaker_cooldown_ms: u64,
        scope: &str,
    ) -> Result<Self, String> {
        Ok(Self {
            cache: VerdictCache::new(cache_capacity)?,
            breaker: DecisionBreaker::new(breaker_threshold, breaker_cooldown_ms)?,
            flights: Singleflight::new(),
            scope: parking_lot::Mutex::new(scope.to_string()),
        })
    }

    /// Reset the identity/generation scope: verdicts framed before the
    /// reset are never served after it.
    pub fn set_scope(&self, scope: &str) {
        *self.scope.lock() = scope.to_string();
    }

    /// Stored verdicts currently held.
    #[must_use]
    pub fn cache_len(&self) -> usize {
        self.cache.len()
    }

    /// True while the breaker holds sends open.
    #[must_use]
    pub fn breaker_open(&self) -> bool {
        self.breaker.is_open()
    }

    /// Judge rows in input order: rule, then cache hits, then one judged
    /// batch for the misses (coalesced across concurrent identical
    /// batches), then fallback for whatever faulted.
    ///
    /// Cache hits serve without dialing even while the breaker is open;
    /// one breaker trial covers each dispatched logical batch, recorded
    /// exactly once at the terminal outcome; degraded verdicts and
    /// unvalidated slots never store and never serve as judged.
    #[must_use]
    pub fn judge_rows(
        &self,
        backend: &dyn DecideBackend,
        ctx: &LadderCtx<'_>,
        state: &str,
        excerpts: &[String],
    ) -> LadderOutcome {
        if ctx.bypass || excerpts.is_empty() {
            return LadderOutcome {
                verdicts: vec![None; excerpts.len()],
                rungs: vec![Rung::Rule; excerpts.len()],
                degraded: false,
            };
        }
        let fingerprint = model_fingerprint(ctx.model);
        let scope = self.scope.lock().clone();
        let mut verdicts: Vec<Option<ScoreVerdict>> = vec![None; excerpts.len()];
        let mut rungs = vec![Rung::Fallback; excerpts.len()];
        // Per-row framed keys, scope-prefixed: changing any identity
        // axis (point, version, model, endpoint, state, excerpt, scope)
        // misses by construction.
        let keys: Vec<String> = excerpts
            .iter()
            .map(|excerpt| {
                format!(
                    "{}:{}",
                    scope,
                    cache_key(
                        ctx.point.id(),
                        ctx.spec_version,
                        ctx.model,
                        ctx.endpoint,
                        &fingerprint,
                        state,
                        excerpt,
                    )
                )
            })
            .collect();
        let mut misses: Vec<usize> = Vec::new();
        for (index, key) in keys.iter().enumerate() {
            match self.cache.get(key) {
                Some(hit) if !hit.degraded => {
                    verdicts[index] = Some(from_decision(&hit));
                    rungs[index] = Rung::Cache;
                }
                _ => misses.push(index),
            }
        }
        if misses.is_empty() {
            let degraded = rungs.contains(&Rung::Fallback);
            self.emit(ctx, &fingerprint, &rungs, degraded);
            return LadderOutcome {
                verdicts,
                rungs,
                degraded,
            };
        }
        // The breaker guards sends; cache hits above already served and
        // stay independent of breaker state. Admission happens once per
        // dispatched batch through `acquire_trial` in the leader path:
        // no `check` + manual `record_*` pair that could double-admit
        // (a `check` while half-open takes the single trial itself).
        // One election per ordered miss batch: identical ordered batches
        // share one bulk call; distinct orders elect separately so rows
        // can never borrow each other's verdicts.
        let batch_key = format!(
            "batch:{scope}:{}",
            misses
                .iter()
                .map(|&i| keys[i].as_str())
                .collect::<Vec<_>>()
                .join("\0")
        );
        match fluent_llm::client::block_on(self.flights.elect(batch_key)) {
            Election::Leader(guard) => {
                self.judge_miss_batch_as_leader(
                    backend,
                    ctx,
                    &fingerprint,
                    state,
                    excerpts,
                    &keys,
                    &misses,
                    &mut verdicts,
                    &mut rungs,
                    guard,
                )
            }
            Election::Waited => {
                // The flight retired: recheck once. Hits are the leader's
                // measured verdicts (shared as cache); rows still missing
                // mean the leader failed, and the waiter degrades without
                // redialing — one bulk call per logical batch.
                for &index in &misses {
                    match self.cache.get(&keys[index]) {
                        Some(hit) if !hit.degraded => {
                            verdicts[index] = Some(from_decision(&hit));
                            rungs[index] = Rung::Cache;
                        }
                        _ => {
                            rungs[index] = Rung::Fallback;
                        }
                    }
                }
                let degraded = rungs.contains(&Rung::Fallback);
                self.emit(ctx, &fingerprint, &rungs, degraded);
                LadderOutcome {
                    verdicts,
                    rungs,
                    degraded,
                }
            }
        }
    }

    /// Leader path for one ordered miss batch: recheck after winning the
    /// election, dispatch one bulk call under one RAII breaker trial,
    /// validate every slot before serving it, and record the terminal
    /// outcome exactly once. Retains individually verified slots only
    /// when the reply aligns positionally; short tails keep the fallback
    /// rung and extra reply rows are dropped, never served.
    #[allow(clippy::too_many_arguments)]
    fn judge_miss_batch_as_leader(
        &self,
        backend: &dyn DecideBackend,
        ctx: &LadderCtx<'_>,
        fingerprint: &str,
        state: &str,
        excerpts: &[String],
        keys: &[String],
        misses: &[usize],
        verdicts: &mut [Option<ScoreVerdict>],
        rungs: &mut [Rung],
        guard: fluent_concurrency::cache::FlightGuard,
    ) -> LadderOutcome {
        // A former leader may have filled rows while this election was
        // arming: recheck before dispatching.
        let mut remaining: Vec<usize> = Vec::new();
        for &index in misses {
            match self.cache.get(&keys[index]) {
                Some(hit) if !hit.degraded => {
                    verdicts[index] = Some(from_decision(&hit));
                    rungs[index] = Rung::Cache;
                }
                _ => remaining.push(index),
            }
        }
        if remaining.is_empty() {
            drop(guard);
            let degraded = rungs.contains(&Rung::Fallback);
            self.emit(ctx, fingerprint, rungs, degraded);
            return LadderOutcome {
                verdicts: verdicts.to_vec(),
                rungs: rungs.to_vec(),
                degraded,
            };
        }
        // One RAII trial for the dispatched logical batch: a dropped
        // (canceled) trial releases without counting, so the next caller
        // gets a fresh trial instead of wedging.
        let trial = match self.breaker.acquire_trial() {
            Ok(trial) => trial,
            Err(_) => {
                drop(guard);
                let degraded = true;
                self.emit(ctx, fingerprint, rungs, degraded);
                return LadderOutcome {
                    verdicts: verdicts.to_vec(),
                    rungs: rungs.to_vec(),
                    degraded,
                };
            }
        };
        let miss_texts: Vec<String> =
            remaining.iter().map(|&i| excerpts[i].clone()).collect();
        match backend.judge(state, &miss_texts) {
            Ok(out) => {
                let mut saw_invalid = false;
                for (position, &index) in remaining.iter().enumerate() {
                    match out.verdicts.get(position) {
                        Some(raw) => match to_decision(raw, ctx.model, ctx.spec_version) {
                            Ok(decided) => {
                                self.cache.insert(keys[index].clone(), decided);
                                // Serve the validated raw verdict: the
                                // round-tripped form is the cache shape,
                                // and served bytes stay identical to a
                                // direct call.
                                verdicts[index] = Some(raw.clone());
                                rungs[index] = Rung::Judged;
                            }
                            Err(_) => {
                                // Unvalidated slots never serve as
                                // judged and never store.
                                saw_invalid = true;
                                rungs[index] = Rung::Fallback;
                            }
                        },
                        None => {
                            // A short reply leaves the tail unfounded:
                            // named fallback, degraded.
                            saw_invalid = true;
                            rungs[index] = Rung::Fallback;
                        }
                    }
                }
                // Extra reply rows past the batch are dropped, never
                // served; only validated slots count as judged.
                let degraded = rungs.contains(&Rung::Fallback);
                if degraded {
                    trial.record_permanent();
                } else {
                    trial.record_success();
                }
                let _ = saw_invalid;
                drop(guard);
                self.emit(ctx, fingerprint, rungs, degraded);
                LadderOutcome {
                    verdicts: verdicts.to_vec(),
                    rungs: rungs.to_vec(),
                    degraded,
                }
            }
            Err(fault) => {
                match &fault {
                    DecisionFault::Unavailable(_) => {
                        trial.record_transport_failure();
                    }
                    DecisionFault::Rejected(_) | DecisionFault::Decode(_) => {
                        trial.record_permanent();
                    }
                }
                drop(guard);
                let degraded = true;
                self.emit(ctx, fingerprint, rungs, degraded);
                LadderOutcome {
                    verdicts: verdicts.to_vec(),
                    rungs: rungs.to_vec(),
                    degraded,
                }
            }
        }
    }

    /// Per-rung tallies on the shared debug stage.
    fn emit(&self, ctx: &LadderCtx<'_>, fingerprint: &str, rungs: &[Rung], degraded: bool) {
        let mut rule = 0;
        let mut cache = 0;
        let mut judged = 0;
        let mut fallback = 0;
        for rung in rungs {
            match rung {
                Rung::Rule => rule += 1,
                Rung::Cache => cache += 1,
                Rung::Judged => judged += 1,
                Rung::Fallback => fallback += 1,
            }
        }
        tracing::debug!(
            target: "decision",
            "{}",
            rung_line(
                ctx.point.id(),
                ctx.spec_version,
                fingerprint,
                rule,
                cache,
                judged,
                fallback,
                degraded,
            ),
        );
    }
}

/// One rung-tally line; the per-version partition key rides every ladder
/// call so shadow tallies separate without a second channel.
#[must_use]
pub fn rung_line(
    point: &str,
    spec_version: u64,
    fingerprint: &str,
    rule: usize,
    cache: usize,
    judged: usize,
    fallback: usize,
    degraded: bool,
) -> String {
    format!(
        "ladder point={point} spec_version={spec_version} fingerprint={fingerprint} rule={rule} cache={cache} judged={judged} fallback={fallback} degraded={degraded}"
    )
}

/// Serving seam over one ladder: the filter judges through this, so rung
/// tallies accrue on the live path while served bytes stay the filter's.
/// Any fallback degrades the whole call, exactly like a backend fault.
pub struct LadderBackend<'a> {
    ladder: &'a Ladder,
    inner: &'a dyn DecideBackend,
    ctx: LadderCtx<'a>,
    last_rungs: Mutex<Vec<Rung>>,
}

impl<'a> LadderBackend<'a> {
    /// Compose over a ladder and a backend for one call context.
    pub fn new(ladder: &'a Ladder, inner: &'a dyn DecideBackend, ctx: LadderCtx<'a>) -> Self {
        Self {
            ladder,
            inner,
            ctx,
            last_rungs: Mutex::new(Vec::new()),
        }
    }

    /// Rungs from the most recent `judge` call, in input order.
    pub fn last_rungs(&self) -> Vec<Rung> {
        self.last_rungs
            .lock()
            .map(|r| r.clone())
            .unwrap_or_default()
    }
}

impl DecideBackend for LadderBackend<'_> {
    fn judge(&self, state: &str, excerpts: &[String]) -> Result<JudgeOutput, DecisionFault> {
        let outcome = self.ladder.judge_rows(self.inner, &self.ctx, state, excerpts);
        if let Ok(mut rungs) = self.last_rungs.lock() {
            *rungs = outcome.rungs.clone();
        }
        if outcome.degraded {
            return Err(DecisionFault::Unavailable(
                "ladder fallback; serving deterministic order".to_string(),
            ));
        }
        let verdicts: Vec<ScoreVerdict> =
            outcome.verdicts.into_iter().flatten().collect();
        Ok(JudgeOutput {
            verdicts,
            audit: AuditRecord {
                call_id: next_call_id(),
                model: self.ctx.model.to_string(),
                host: endpoint_host(&super::client::decision_url(self.ctx.endpoint)),
                request_bytes: 0,
                response_bytes: 0,
                point: self.ctx.point.id().to_string(),
                spec_version: self.ctx.spec_version,
                model_fingerprint: model_fingerprint(self.ctx.model),
            },
        })
    }

    fn backend_name(&self) -> &'static str {
        self.inner.backend_name()
    }
}

/// Resolve the recall leg's owned pair (model, endpoint) so a
/// [`LadderCtx`] can borrow it for one call.
#[must_use]
pub fn recall_pair(settings: &Settings) -> (String, String) {
    let decision = &settings.models.decision;
    (decision.model.clone(), decision.base_url.clone())
}

/// Recall ladder context over borrowed model/endpoint legs.
pub fn recall_ctx<'a>(model: &'a str, endpoint: &'a str, bypass: bool) -> LadderCtx<'a> {
    recall_ctx_spec(
        model,
        endpoint,
        bypass,
        DecisionPoint::RecallRelevance.version(),
    )
}

/// Recall ladder context with an explicit pinned spec version.
pub fn recall_ctx_spec<'a>(
    model: &'a str,
    endpoint: &'a str,
    bypass: bool,
    spec_version: u64,
) -> LadderCtx<'a> {
    LadderCtx {
        point: DecisionPoint::RecallRelevance,
        model,
        endpoint,
        bypass,
        spec_version,
    }
}
