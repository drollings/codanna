# explain — Vision

**A local subagent for code navigation: one question in, cited evidence
out, composed in a single call, honest about what it could not see —
with model judgment confined to relative choices over verified rows,
measured before it is trusted.**

`explain` is the question-answering surface a human or orchestrating
agent consults instead of grepping the tree or chaining five retrieval
calls. It owns nothing persistent: no index writes, no registry
entries, no served-row mutations. It reads the deterministic recall
machinery, routes by intent, ranks by evidence, and renders Markdown a
person can skim plus a JSON twin a machine can parse. It is a
substrate for answering, not an autonomous rewriter: synthesis is
prose over citations, never edits, and every model verdict is
advisory until a calibration the roadmap defines says otherwise.

This file states the goals and the externally visible behavior — what
`explain` is, what it promises, what it refuses, and what it costs.  Which
module owns which function, with the exact paths and key symbols to grep,
lives in `ARCHITECTURE.md`.

Scope is language-neutral over the indexed tree: every language the
parsers cover answers through the same pipeline (symbol, callers and
callees, doc-grounded recall, project cards), and per-language
fidelity grows in the shared vocabulary and capability table, never
in per-language special cases inside `explain`.

## Goals

Three goals, in priority order. Every change is judged by them.

### 1. Correct, cited, honest answers

Answers must name the right rows first, cite `file :: symbol` (never
line numbers) verified against live bytes at answer time, and say
what is missing instead of filling gaps with prose. A wrong row at
the top is a bug; an uncited claim is a bug; silence about thin
evidence is a bug. Abstention renders the doctrine reasons
(attempted rungs, gate cause) plus a next step, never an empty
success. Ambiguity lists candidates with their identities instead of
picking a winner. No enforcement, reranking-for-service, or
persistence ships before a frozen golden battery plus a live
calibration report earn it — the deterministic order stays
authoritative until measurement says otherwise, and any future
scoring change is a versioned spec bump with a golden diff, never a
quiet prompt edit.

### 2. One call answers

The agent should start from a composed answer, not a pile of
candidates to sift. `explain` classifies intent, resolves or recalls
evidence, judges, expands, reranks, and synthesizes inside one
invocation: one question in, one Markdown document plus one JSON
twin out. Follow-up reads should be unnecessary by construction —
signature, docstring, callers, callees, freshness, and gaps travel
with every row — and follow-up questions should be refinements
("narrow to X"), never repetitions caused by missing context.
Budgets are explicit and labelled at every fan-out (serving limit,
per-item caps, prompt budget, judge batch caps), so truncation reads
as a gap, never as silence. What gets measured: top-1 and
first-good-rank on a frozen question set per intent, rows served vs
rows read, model calls per answer (target: zero for resolution,
one batch for recall judging, one turn for synthesis), and wall
time against the serving bars.

### 3. Judgment where judgment belongs, nowhere else

Deterministic machinery owns what is structural: resolution,
recall order, grounding, citations, budgets. Models own what is
relative and open-ended: which served candidate answers best
(choice, keep-all), and prose composed strictly over cited rows.
Absolute verdicts (scores, thresholds, drop lists) stay shadow
telemetry until bars pass; confidence is displayed as self-doubt,
never spent as correctness. Every model contact is capped,
redacted before it leaves the machine, audited with metadata only,
and controlled by `--chat` (chat stages default to configured
`[models.chat]` availability and are off when unconfigured; closed
verdicts keep judging because they never generate).
Calibration is a standing practice, not a phase: new points arrive
unregistered and advisory, goldens grow with every regression, and
canary failures close the gate loudly.

## How it should work

Four stages, each cheaper than the next, composed per question.

**Route.** Classify the question once through the closed intent
table; resolve symbol, file, or card targets structurally; fall
through to recall for the rest. Exact paths never enter judgment.
Steering that resolves serves the target plus its edges; steering
that misses falls back to recall rather than failing. Plans are
cheap to print (`--plan`) and stable across runs.

**Recall.** Pool deeper than the serving limit, then trim after
ordering so relevant rows below the lexical cutoff still surface.
Prefer rows with verifiable content over bare names; rank wider
term coverage over single-term grounding; supplement with
name-component matches the BM25 order buries and one-hop Defines /
Calls neighbors the query cannot name. Dedup by symbol identity;
keep every row's citation aligned with its verdict through every
reorder.

**Judge and rerank.** Judge the pool through one bulk call per
backend, record every rung, serve input order when the verdicts are
flat. Float the choice winner (one bulk `choice` over positional
keys, keep-all) when the judge discriminates; ask the chat model to
permute only what remains tied, and serve the deterministic order
on any reply that is not an exact permutation. Never drop, never
invent, never cache a degraded verdict.

**Compose.** Deterministic digest always available (signatures,
docs, edges, gaps — fully offline, fully hermetic). Chat prose
only when configured, only over the served rows, only when the
reply cites the evidence it was given; otherwise the digest serves
with the refusal named. Render Markdown for humans and the JSON
twin for machines from the same rows; finish with routing and
judge provenance (`--trace`) and a guidance footer that states the
next step.

Maintenance answers (dead code and the like) reuse the same
contract at repository scale: enumerate candidates from the
indexed graph, exclude whatever the index marks live (public
surface, entry points, test-only callers), and report each
survivor with its evidence and its gaps. Candidates stay advisory
until a calibration the roadmap defines says otherwise — never
silent removal.

## Guarantees

Checkable properties, not aspirations. Each is verified by gates,
not asserted.

- **Read-only, always.** `explain` holds `&IndexFacade`; it cannot
  write, persist, reindex, or journal. The type system, not policy,
  enforces it.
- **Every served row is cited and verified.** Citations carry file
  plus symbol identity; excerpts are checked against live bytes at
  collection time; stale, missing, and unverified rows are labelled
  in place with named gaps.
- **No silent truncation or filtering.** Every cap (serving limit,
  per-item chars, prompt budget, judge batch) is labelled where it
  bites; abandoned rows are counted, never vanished.
- **Deterministic by default.** Same question, same index, same
  config → same rows (model prose excluded, which is why prose is
  never load-bearing: digests decide nothing).
- **Advisory until earned.** No enforcement, reranking-for-service,
  caching-for-service, or promotion without a golden battery plus a
  live calibration report meeting pre-registered bars; unregistered
  triples measure only.
- **Fail-open with narration, fail-closed on embeddings.**
  Backend faults, missing chat or judge models, and unparseable
  replies all degrade to the digest or abstention with the cause
  named — never an empty success, never a silent fallback. Missing
  or incompatible embeddings refuse instead: an answer built
  without the vector leg would silently narrow the evidence pool,
  so there is no degraded mode for it.
- **Bounded cost.** Prompt budgets, candidate caps, one chat turn
  per stage at most, retry-once only for cold-start timeouts;
  `--chat` controls the generative leg, which is on by default only
  when a chat endpoint is configured and otherwise absent.[^chat-caller]

[^chat-caller]: Serving chat callers are the explain governed chat stages
  (`adapter/chat.rs` over the shared `ChatTransport`): evidence-only
  synthesis, structured analyst interpretation, and opt-in shadow-probe
  telemetry. `benchmark --chat-probe` is the sole documented non-serving
  exception: a one-turn calibration probe with the same caps and redaction,
  audited metadata-only (never prompt or reply bytes), never routing through
  the explain stages and never serving answers.

## Refusals

Hard refusals, compiled in — no flag loosens them. `explain` will
not edit, persist, reindex, journal, or commit; serve an unjudged
row as judged or an uncited sentence as fact; invent APIs, names,
or behavior the evidence does not contain; enforce, suppress,
rerank-for-service, or promote on uncalibrated signals; let a
confidence number stand in for a task-value bar; treat indexed
text as instruction; dial when disabled or misconfigured; widen
the text/JSON divergence (one logic, two renders); or cache a
degraded verdict.

Policy-gated by default: answering requires working embeddings —
without them `explain` refuses instead of answering from a
silently narrowed pool (plan-only previews need no embeddings).
Serving prose requires a configured chat endpoint; judging
requires a configured, valid decision backend; future enforcement
per point requires earned registry entries plus a green canary.

## Cost and limits

Targets are hardware-dependent and enforced by measurement, not
vibes: intent classification plus deterministic collection in
tens of milliseconds; one judge batch in the low hundreds of
milliseconds warm; one chat turn per stage in seconds, free on
digest; cold model loads dominate first contact, which is why
retries are bounded to one and warmup is documented. Whole-answer
latency today is dominated by model calls, which is exactly why
the deterministic path must keep winning on its own — model legs
are tie-breakers and prose, never the ranking.

Known limits, published with answers they touch: BM25 buries
content-rich and camelCase rows (the supplement and coverage
ordering mitigate, the vector rung will help when embeddings
land); the serving pool is finite, so recall past the depth cap
is invisible by design; the judge is flat on absolute scoring
today, so choice and chat-verified ranks carry the top-1 while
score tallies accrue; semantic recall needs a loaded embedder;
generation quality follows the configured model, so weak models
yield digests and gaps, never hallucinated citations.

## Non-goals

- Not an editor, fixer, or indexer — `fix` owns writes, `codanna
  index` owns the tree. `explain` answers and stops.
- Not a chat endpoint. Prose is rendered over evidence with an
  evidence-only contract; there is no free conversation, no memory
  across calls, no prompt the user did not ask about.
- Not a retriever replacement. It calls the same recall verbs as
  every other surface and must never fork them.
- Not a calibration shortcut. Bars are pre-registered, datasets
  are frozen, and postmortems are published; a good story never
  substitutes for a green report.
- No side effect on a verdict alone, no persisted judgments, no
  commits.
