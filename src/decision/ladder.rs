//! Rule → cache → judge → fallback composition, shadow-measured.
//!
//! The ladder never serves: it judges the capped head through one backend,
//! names every row's rung, and logs per-rung tallies. Enforcement still
//! flows through the filter; the swap lands when calibration earns it.
//! The breaker guards sends only — cache hits serve without dialing even
//! while open, and any fallback degrades the whole call exactly like a
//! backend fault does today.

use std::sync::Mutex;

use fluent_llm::decision::{Decision, DecisionBreaker, DecisionError};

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

/// Composition over one backend with a bounded cache and a breaker.
pub struct Ladder {
    cache: VerdictCache,
    breaker: DecisionBreaker,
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
        Ok(Self {
            cache: VerdictCache::new(cache_capacity)?,
            breaker: DecisionBreaker::new(breaker_threshold, breaker_cooldown_ms)?,
        })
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
    /// batch for the misses, then fallback for whatever faulted.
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
        let mut verdicts: Vec<Option<ScoreVerdict>> = vec![None; excerpts.len()];
        let mut rungs = vec![Rung::Fallback; excerpts.len()];
        let mut misses: Vec<(usize, String)> = Vec::new();
        for (index, excerpt) in excerpts.iter().enumerate() {
            let key = cache_key(
                ctx.point.id(),
                ctx.point.version(),
                ctx.model,
                ctx.endpoint,
                &fingerprint,
                state,
                excerpt,
            );
            match self.cache.get(&key) {
                Some(hit) if !hit.degraded => {
                    verdicts[index] = Some(from_decision(&hit));
                    rungs[index] = Rung::Cache;
                }
                _ => misses.push((index, key)),
            }
        }
        if !misses.is_empty() {
            // The breaker guards sends; cache hits above already served.
            if self.breaker.check().is_err() {
                self.emit(ctx, &fingerprint, &rungs, true);
                return LadderOutcome {
                    verdicts,
                    rungs,
                    degraded: true,
                };
            }
            if misses.len() == 1 {
                let (index, key) = misses.pop().expect("single miss");
                let excerpt = excerpts[index].clone();
                let decide = async move {
                    match backend.judge(state, &[excerpt]) {
                        Ok(out) => {
                            let verdict = out.verdicts.into_iter().next().ok_or_else(|| {
                                DecisionError::Decode("empty judge reply".to_string())
                            })?;
                            to_decision(&verdict, ctx.model, ctx.point.version())
                                .map_err(DecisionError::Decode)
                        }
                        Err(fault) => Err(match fault {
                            DecisionFault::Unavailable(m) => {
                                DecisionError::Unavailable(m)
                            }
                            DecisionFault::Rejected(m) => DecisionError::Rejected(m),
                            DecisionFault::Decode(m) => DecisionError::Decode(m),
                        }),
                    }
                };
                let result: Result<Decision, DecisionError> =
                    fluent_llm::client::block_on(
                        self.cache.get_or_decide(key, decide),
                    );
                match result {
                    Ok(decided) => {
                        let cached = decided.cached;
                        verdicts[index] = Some(from_decision(&decided));
                        rungs[index] = if cached {
                            Rung::Cache
                        } else {
                            Rung::Judged
                        };
                        if !cached {
                            self.breaker.record_success();
                        }
                        let degraded = rungs.contains(&Rung::Fallback);
                        self.emit(ctx, &fingerprint, &rungs, degraded);
                        return LadderOutcome {
                            verdicts,
                            rungs,
                            degraded,
                        };
                    }
                    Err(e) => {
                        let fault = match e {
                            DecisionError::Unavailable(m) => {
                                DecisionFault::Unavailable(m)
                            }
                            DecisionError::Rejected(m) => DecisionFault::Rejected(m),
                            DecisionError::Decode(m) => DecisionFault::Decode(m),
                        };
                        match &fault {
                            DecisionFault::Unavailable(_) => {
                                self.breaker.record_transport_failure();
                            }
                            DecisionFault::Rejected(_)
                            | DecisionFault::Decode(_) => {
                                self.breaker.record_permanent();
                            }
                        }
                        let degraded = true;
                        self.emit(ctx, &fingerprint, &rungs, degraded);
                        return LadderOutcome {
                            verdicts,
                            rungs,
                            degraded,
                        };
                    }
                }
            }
            let miss_texts: Vec<String> =
                misses.iter().map(|(i, _)| excerpts[*i].clone()).collect();
            match backend.judge(state, &miss_texts) {
                Ok(out) => {
                    self.breaker.record_success();
                    for ((index, key), verdict) in
                        misses.into_iter().zip(out.verdicts)
                    {
                        if let Ok(decided) = to_decision(&verdict, ctx.model, ctx.point.version())
                        {
                            self.cache.insert(key, decided);
                        }
                        verdicts[index] = Some(verdict);
                        rungs[index] = Rung::Judged;
                    }
                    // A short backend reply leaves the tail unfounded:
                    // rows without a verdict keep the fallback rung.
                    let degraded = rungs.contains(&Rung::Fallback);
                    self.emit(ctx, &fingerprint, &rungs, degraded);
                    return LadderOutcome {
                        verdicts,
                        rungs,
                        degraded,
                    };
                }
                Err(fault) => {
                    match &fault {
                        DecisionFault::Unavailable(_) => {
                            self.breaker.record_transport_failure();
                        }
                        DecisionFault::Rejected(_) | DecisionFault::Decode(_) => {
                            self.breaker.record_permanent();
                        }
                    }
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
                ctx.point.version(),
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
                spec_version: self.ctx.point.version(),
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
    LadderCtx {
        point: DecisionPoint::RecallRelevance,
        model,
        endpoint,
        bypass,
    }
}
