# ARCHITECTURE — codanna + fluent-llm branch

Index and inventory for new agents. Companion to `1_OVERVIEW.md`
(codebase map) and `2_SEARCH.md` (search architecture + measured
findings). Paths are `file :: item` searchable; line numbers drift,
names do not. Rule of the tree: one of everything — one taxonomy,
one prompt renderer, one sync/async bridge (`semantic::remote ::
run_async`), one threshold validator, one redaction hook. A second
implementation of any of these is a defect, not a shortcut.

## 1. Branch map: what `main` has and what this branch adds

`main` (verified via `git show main:`): commands Init/Index/AddDir/
RemoveDir/ListDirs/Retrieve/Dump/Config/Serve/McpTest/Mcp/Benchmark/
Parse/Plugin/Documents/Profile; `src/` has no `decision/`, no
`query/`, no `maintain/`, no `config/models.rs`, no `fluent-llm`
dependency. Search on main is one query shape per call (tantivy
*or* vectors), no intent routing, no ladder, no gate, no judge.

This branch (`fluent-llm`, on top of decision + lodestar-parity
work) adds:

| Area | New surface | Purpose |
|---|---|---|
| `src/decision/` (17 files) | Judge, ladder, cache, breaker, registry, prompts, chat, calibration, twin harness | Relevance verdicts + governed generation, shadow-first |
| `src/query/` (18 files) | Intent, vocabulary, recall ladder, gate, capability, cards, citations, eval/scorecard | Intent-routed deterministic recall with grounding |
| `src/cli/commands/check.rs`, `fix.rs` | `check` (read-only), `fix` (gated wave loop) | Findings without writes; journaled mechanical fixes |
| `src/explain/` + `src/cli/commands/explain.rs` | Shared explain feature + thin CLI adapter | Locally orchestrated Q&A over the recall machinery, shared by CLI and MCP |
| `src/maintain/` (8 files) | Wave loop, triage, journal, gates | Fix execution; triage is the only enforcing judge caller |
| `src/config/models.rs` | `[models]` table | One endpoint record per role (`chat`, `decision`, `embedding`) + per-point thresholds |
| `Cargo.toml` + `scripts/check-decision-deps.sh` | `fluent-llm = { path = "../monorepo/src/llm" }` | Shared decision/chat/cache/breaker/registry/anonymize; hermetic dep audit |
| `tests/decision_*.rs` (30+ suites) + frozen goldens | `prompt_goldens.json`, `src/decision/goldens.json`, `src/query/{goldens,capabilities,scorecard_baseline}.json`, `tests/fixtures/explain_corpus.json` | Byte-pinned prompts, routing, calibration, citations, explain plans |
| `ROADMAP_2026*.md` + checklists | Decision, parity, fluent-llm roadmaps with build logs | What was tried, measured, carried, or reverted — and why |

## 2. Serving paths (follow a query end to end)

**CLI dispatch.** `src/main.rs` parses `src/cli/args.rs ::Commands`
and dispatches to `src/cli/commands/*::run`. `explain` borrows
`&IndexFacade` (read-only by type); `fix` takes `&mut` (the only
writer besides `index`). `--no-intent/--no-ladder/--no-gate`
off-switches flip recall controls; `--debug` emits JSONL
`intent.route` / `recall.*` stages to stderr.

**Retrieve (unchanged surfaces).** `src/cli/commands/retrieve.rs`
and `src/mcp/tools/{search,symbols,explain}.rs` call
`src/mcp/service.rs ::resolve_symbol_or_id` (id-first,
refuse-and-list on ambiguity) and `src/indexing/facade.rs` search
companions (`search`, `search_gated`, `semantic_search_docs*`,
`get_calling_functions`, `get_called_functions`, `get_symbol`,
`find_symbols_by_name`, `get_dependencies`, `get_file_id_for_path`,
`get_symbols_by_file`). Symbol-targeting tools use one canonical `name`
key (plus `symbol_id`); dropped alias spellings (`symbol_name`,
`function_name`) reject fail-closed as unknown fields, and `explain`
keeps the documented `query` alias for `question` with both-spellings
conflicts rejected.

### Explain evidence and grounding

The grounding engine decides which evidence to serve through Codanna's
adapters. `CodannaDomainAdapter::grounding_policy` passes retrieval's grounding
verdict to the engine. `VerifiedSubstantiation` requires live-source evidence
for narration; closed decision votes remain advisory. The engine implementation
lives in the sibling `fluent-grounding` crate, outside a Codanna-only index.

`retrieve_candidates` resolves symbol IDs, names embedded in prose, and indexed
paths before broad recall. Resolved definitions anchor the answer and carry
indexed neighborhoods. For unresolved questions, `collect_recall` fuses lexical
and vector results; live document sections can supply code references. A thin
conceptual pool can
trigger one bounded round of schema-validated chat analysis and evidence-backed
lookups. `render_markdown` and `render_answer_json` share the resulting evidence.

The CLI and MCP use `answer_generic_with_service`. `--plan` previews routing
without retrieval; chat stages follow configured `[models.chat]` availability
by default (off when unconfigured), and `--chat` can request them explicitly;
otherwise the deterministic digest serves. `--limit` sets the serving budget
(default 8, maximum 32), and `--trace` shows the investigation, judgments, and gaps.
Answering requires a usable embedding backend: `vectors_gate`
refuses otherwise (plan-only exempt) on both the CLI and the MCP
`explain` tool (`src/mcp/tools/explain.rs`, read-only over
`&IndexFacade`); `Index` / `Serve` / `Explain` full-load vectors
while other commands lite-load (`codanna mcp explain` joins the
full-load set).

**Calibrated presentation defaults and citation owner.** Both twins render
through `src/explain/render.rs`. Default JSON uses the compact audit projection
(`presentation.compact_audit_json`, calibrated on): `investigation.judgments`
aggregates by `(point, model, fingerprint, rung, version, degraded)` with an
explicit `count`, `omitted_candidates` is capped at `EXPLAIN_JSON_OMITTED_CAP`
with `omitted_summary` total/shown/cap/reason counts, and selection id lists
dedupe (`trimmed_record_ids` drops ids already represented by omitted
candidates); `--trace` restores the full audit. JSON docs carry additive
`heading_hit`/`heading_focus` diagnostics (`presentation.docs_admission_diagnostics`,
calibrated on). Rollback for either gate is setting it false in config or
`CODANNA_PRESENTATION__COMPACT_AUDIT_JSON=false` /
`CODANNA_PRESENTATION__DOCS_ADMISSION_DIAGNOSTICS=false`; disabled bytes remain
legacy-identical. `presentation.docs_lead_suppresses_related` stays default
off. Likewise calibrated on by default: `recall.absent_subject_admission`
(unresolved-reference lead cap with a named gap), `recall.enrich_all_edges`
(whole-pool caller/callee hydration), and the additive presentation gates
`presentation.inline_absence_gap` / `presentation.ambiguous_identity`;
rollback for each is setting it `false` in config or the matching layered env
key. Citation display uses only `src/query/cite.rs :: citation_label`/
`citation_key`/`symbol_citation` (`file :: label`, never line numbers);
`src/explain/docs.rs :: decode_doc_identity_key` lets `adapter/gaps.rs` decode
withheld-document gap identities into bounded `file :: heading` citations,
never raw internal keys.

**Shadow supervision and optional doc synthesis.** Both stay default off
until a warm-model same-index calibration earns them.
`recall.analyst_probes_shadow` runs one bounded, redacted governed chat turn
through the shared `ChatTransport` and the structured analyst runner in
`adapter/analysis.rs` (with its own shadow budgets and isolated report),
validates proposed probes against the exact-sent `WitnessLedger` via
`validate_probes_against_ledger` (ledger retention plus vocabulary/path/case
grounding), executes only validated probes through
`retrieve::lookup_symbols_core` / `retrieval::retrieve_candidates_with_budgets`
with `CandidateBudgets::bounded_probe`, charges the acquisition counter, and
emits metadata-only `analyst.probes.shadow` debug telemetry. It never changes
served rows, order, citations, gaps, budgets, or bytes; unavailable/fault/
malformed/empty/ungrounded/cancelled/deadline cases fail open with named
report/trace-only diagnostics. `recall.doc_synthesis` extends the existing
evidence-only composer to live-verified documentation answers (including
document-path scope) only when chat stages are enabled (configured
`[models.chat]` availability or explicit `--chat`); uncited/invented prose
falls back to the deterministic digest with the existing named gaps. No model
confidence, margin, or label may authorize serving decisions. Chat requests
resolve through one shared `ChatExecutionPlan` (`src/explain/mod.rs`, used by
CLI, MCP, and the adapter): the shadow lane runs only when its gate is on, a
governed transport is usable, and no serving chat stage was constructed for
the request — a built serving stage suppresses it with a trace-only
diagnostic, so at most one governed chat turn runs per answer.

**Retired experiments.** The bounded drill-down loop, hybrid serving
composition (`recall.hybrid_search`/`hybrid_seed_only`), unanswerable and
per-file serving caps, hybrid seed rescue, deterministic docs precedence,
grounded/guarded/graph-walk cluster variants, operation fan-out, and
probe-depth decoupling were all measured inert or negative and pruned;
their config keys remain parseable as deprecated no-ops, and `--rounds` /
`--round-chars` are accepted and ignored (single-pass always serves). The
former capability-tree lane, sidecar store, and keyed lookup are likewise
retired (`recall.capability_tree`, `capability_tree.keyed_lookup` parse as
no-ops). Calibrated-on gates that remain: `recall.prose_gate` and
`recall.premise_admission` (192-cell zero-regression plus a judge-enabled
arm; rollback is explicit `false`).

`docs.rs ::grep_scoped` reads configured Markdown and text paths through
the shared walker. It cites heading-anchored excerpts as `file :: heading`.
Indexed document hits are leads and must still match live bytes within the
configured paths. `snippet.rs ::source_snippet` serves the
declaration plus the window grounding the most query terms when a
body is longer than twice the cap, marking the elided span in place.
Model prose passes `prose.rs ::tidy_prose` (reasoning tags, filler,
repeats, citation-only lines) and the presentation dialect
`CodannaCitationDialect`: `normalize_citation_references` expands unique
short paths, collapses a heading invented on a card file, and preserves
served documentation headings, while the shared witness-ledger audit
refuses the reply when a citation names nothing that was served.

## 3. Module inventory: decision plane

| File | Owns | Key items |
|---|---|---|
| `src/decision/mod.rs` | Public contract | Re-exports; the file to read first |
| `src/decision/endpoints.rs` | One backend factory | `ModelRole::{Chat,Decision,Embedding}`, `JudgeBackend::{Local,Remote}`, `backend_for`, `decision_selection` (explicit wins, else local-first `auto` over `[models.decision]`; no legacy table), `judge_choice_best` (remote-only choice, `None` otherwise), `twin_agreement` |
| `src/decision/client.rs` | Remote judge over HTTP | `DecideBackend` trait (`judge`, `backend_name`), `DecideClient::{new,with_template,with_point,judge_batch,judge_choice,probe}`, `ScoreVerdict{label,confidence,distribution}`, `ScoreDecodeError`, `batch_body` (frozen legacy), `batch_body_with_instructions` (spec-driven), `choice_wire_body`, `score_from_answer`, `choice_from_answer`, `truncate_excerpt` (the single cap), `model_fingerprint`, `ProbeOutcome` |
| `src/decision/points.rs` | Pinned QuestionSpecs | `DecisionPoint::{RecallRelevance,TriageClass,SteerDisambiguate,RecallRerank}` with frozen `id/version/kind/template/options/rotation`; `spec()` borrows thresholds + timeout from live settings |
| `src/decision/prompts.rs` | Single renderer + compat shim | `render_question` (delegates to shared `Question::render`), `recall_batch_body` + `choice_batch_body` (spec → wire, golden-pinned) |
| `src/decision/filter.rs` | Serving verdict partition | `RowKind::{Keep,Demote,Drop,Unjudged}`, `FilterDecision`, `classify_verdict`, `decision_filter`, `build_excerpt` (shared excerpt choke), `should_gate_query` (exact bypass), `tally_line` debug choke |
| `src/decision/ladder.rs` | Rule → cache → judge → fallback | `Ladder::new/judge_rows`, `LadderCtx{point,model,endpoint,bypass}`, `LadderOutcome{verdicts,rungs,degraded}`, `LadderBackend` serving seam, `recall_pair/recall_ctx` helpers, strict bounds (cache 256, 3-trip breaker, 30s cooldown) |
| `src/decision/cache.rs` | Never-cache-degraded wrapper | `VerdictCache`, `cache_key`, `should_store`, `to_decision/from_decision` over shared `DecisionCache`/`DecisionBreaker` |
| `src/decision/registry.rs` | Promotion mechanics | `registry_path` (beside the index), `promote_entry`/`promote_choice_entry` (fail-closed), `load_registry`, `authorize_point`/`authorize_gate` (dataset-pinned triple-key → `Authorized`/`Shadow`/`PointAuthority`), `point_dataset_hash`, `effective_config`, `probe_canary` with frozen per-model `canary_profile.json`, `goldens_hash`/`choice_battery_hash` |
| `src/decision/fluent.rs` | Adapter over shared backend | `FluentBackend` over `SystemOneBackend` + `DecisionTransport` (redact-on-every-send); the twin's second leg |
| `src/decision/chat.rs` | Governed chat transport | `ChatClient::{new,for_settings,send}` (capped, redacted, audited, timeout-propagated, retry-once on timeout), `ChatAudit` (metadata only), `ChatFault::{Unavailable,Rejected,Timeout}`; used only by `benchmark --chat-probe` (explain chat stages use the shared `ChatTransport` via `adapter/chat.rs`) |
| `src/decision/local.rs` | ONNX stub backend | `LocalDecideBackend` (degrades open until the tokenizer pin lands), `pack_rows` (≤16 questions/row) |
| `src/decision/calibration.rs` | Sweep + bars + postmortem | `run_report`, `bars_hold`, `ThresholdPair`, golden battery with must-not-fire controls; `run_choice_report`, `sweep_choice_report`, `ChoiceCalibrationReport` over frozen choice pools with controls; reports drive `--decision-report`/`--choice-report` (`[--by-spec] [--promote]`) |
| `src/decision/*.json` | Frozen corpora | `goldens.json` (17 judge pairs), `choice_battery.json` (10 choice pools with must-not-fire controls), `canary_profile.json` (pinned per-model canary baselines), `prompt_goldens.json` (rendered prompts + compat wire), `point_baseline.json` (scorecard ratchet), `calibration_report_golden.json` |

## 4. Module inventory: query plane + explain + config

| File(s) | Owns | Key items |
|---|---|---|
| `src/query/intent.rs` | Closed routing table | `Intent::{Exact,Definition,CallerSeeking,Conceptual,Orientation,Unknown}`, `classify`, `steering_target`, `is_path_query`, `STEER_THRESHOLD` |
| `src/query/vocabulary.rs` | One term rule | `significant_terms`, `tokens_with_camel_subtokens`, `is_filler`, `is_exact_id_query`, `TERM_CAP` |
| `src/query/recall.rs` | Ordered ladder | `Rung::{Precise,Phrase,Vector}`, `recall_with` (first-non-empty-wins), `rrf_fuse` (`RRF_K=60`, precise rung only), `apply_rank_floor` |
| `src/query/gate.rs` | Deterministic grounding | `apply_gate`, `term_floor`, `grounded_atoms`, `subject_coverage`, `GateDecision`, `GatePolicy{fail_open,strict}` |
| `src/query/capability.rs` + `capabilities.json` | Domain routing | 18-domain table, `capability_of_query`, `classify_symbol`, `boost_by_capability` |
| `src/query/cards.rs` | Project cards | `ProjectCard`, `build_card`, `render_card`, `budget_for/apply_budget`, `finalize_output`, `should_serve_card` |
| `src/query/cite.rs` | Verified citations | `citation_label`/`citation_key`/`symbol_citation` (single `file :: label` display owner), `verify_excerpt`, `cite_row/cite_symbol/cite_live`, `rollup`, `ambiguity_gap`, `collision_entries`, `citation_line/gap_line`, gap-kind constants |
| `src/query/{eval,recall_report,scorecard_baseline}.json` + `eval.rs` | Frozen NL goldens + scorecard | Per-class precision/recall/FPR/control-silence with MDE rule; ratchet test replays them |
| `src/query/{enforce,debug}.rs` | Enforce composition + trace | `enforce_ranking` (firm/demoted/unjudged, suppression off), `debug_emit/debug_format` |
| `src/explain/` | Shared domain and orchestration | `plan.rs` (routing table, `--plan` renders), `evidence/` (`mod.rs` types/predicates/term-ordering, `collect.rs` (`collect_file`/`collect_resolved`/`collect_single`/`collect_ambiguous`, `supplement_names`, probe targets), `recall.rs` (`collect_recall` / `fuse_pools`, `collect_card`), `docs_store.rs` (shared read-only `DocStoreReader` for tree-first/store fallback/shadow probe, `collect_docs`, `docs_should_clear`, deterministic precedence), `collapse.rs` (`RowIdentity`, `collapse_rows`); `Evidence{items,citations,gaps,scope,domain,rungs,auth,docs,card_files}`), `docs.rs` (`DocSection`, `doc_identity_key`/`decode_doc_identity_key`, `sections`, `grep`, heading-focus admission, bounded sibling expansion), `snippet.rs` (`source_snippet` with focus window + `spans`, `call_sites`, `fence_language`), `prose.rs` (claim units, tidy/refusal/tool-call guards, citation scanning/normalization, witness resolution), `shadow_probe.rs` (bounded shadow analyst lane execution, capped core reads, metadata telemetry), `synthesize.rs` (deterministic digest/file listing, dedup, `ModelIdentity`/`ModelAudit`, `chat_usable`, prompt budgets 2500/1200), `render.rs` (`Answer`, `Provenance`, `PresentationPolicy`, trace-aware Markdown + compact-audit JSON twins, docs diagnostics, docs-lead Related suppression), `retrieval.rs` (shared read-only candidate assembly, `CandidateBudgets::bounded_probe`), `project.rs` (live manifest and workspace facts; crate-private), `admission.rs` (`ExplainService`, bounded shared admission), `vectors_gate.rs` (fail-closed embeddings gate; distinct from `query::gate`), `adapter/` (Codanna vocabulary over the generic `fluent-grounding` spine: `live.rs` root re-exporting `live/{sources,adapter,engine,chat}.rs` phase seams, single `substantiation.rs :: CodannaSubstantiationPolicy`, `payload.rs` typed codec, `planner`/`projection`/`grounding`/`rank`/`decision`/`chat.rs` governed chat stage + `CodannaCitationDialect`, `prompts.rs` prompt facts/presentations/unit builders, `analysis.rs` structured analyst schema/parse/runner/validator, `rerank.rs` dormant rerank seam + gate, `answer`/`gaps` projection back to native twins), `mod.rs` (shared request/answer contract and generic-engine composition) |
| `src/cli/commands/explain.rs` | CLI adapter | `run` prints the shared response; the CLI shell does not own explain retrieval or policy |
| `src/cli/commands/check.rs`, `fix.rs` | Siblings | `CheckArgs/resolve_scope` (dirty set from freshness receipts), `FixArgs` (waves/journal/revert); `fix` builds its judge via `backend_for_selection` + `FluentBackend` twin |
| `src/dead_code/` + `src/cli/commands/prune.rs` | `prune --deadcode` (read-only dead-code report) | `Severity/Candidate/Report` over `&IndexFacade` (facade verbs only); canonical-identity join over sidecar rows + live-scan fallback, A-side alias map; text + JSON twins from one list, `check`-mirrored exit; config `[dead-code]` (`dependents`, `crate-name` override) |
| `src/maintain/` | Fix execution | `waves.rs ::run_fix_waves`, `triage.rs ::triage_residual/triage_hold` (authorize-gated; unregistered triples hold without dialing), `journal.rs` reverts, `gates.rs`, `suggest.rs`, `breaker.rs`, `toolchain.rs` |
| `src/config/models.rs` | `[models]` table | `DecisionModelConfig{enabled,backend,base_url,local_model,model,timeout_ms,mode,threshold_act,threshold_review,max_candidates,max_excerpt_chars}` (the single decision home — no `[decision]` table), default-off `DecisionGates{demote,suppress,choice}` under `[models.decision_gates]`, `ModelEndpoint{...}` for chat/embedding, `ModelsConfig{chat,decision,embedding,points,decision_gates}`, `PointThresholds`, shared loopback-or-https validator, warn-once legacy aliases (embedding remote keys only), `CI_MODELS__*` env nesting |
| `src/indexing/freshness.rs` | Receipts + dirty set | Five-bucket diff, triple-hash receipts, generation guard, 2s settle quantum; backs `check`/`fix` scope and `explain --plan`-adjacent flows |
| `tests/decision_*.rs` (32 suites) | Per-area gates | Twin agreement, ladder/cache/breaker, registry authorize/promote/canary, points/prompts goldens, wire bodies + decode faults, endpoints/selection, chat redaction/timeout/cap/no-serving-caller pin (allowlist: `decision::ChatClient` is used only by `benchmark --chat-probe`; explain stages use the shared `ChatTransport`), budgets, calibration + recall batteries, parity + ratchet, cite/cards/freshness/debug, doctrine single-home pin, `explain_pipeline` (routing corpus, evidence, synthesis, rerank, file-scope) |
| `tests/fixtures/explain_corpus.json` | Explain routing corpus | `{id,question,intent,searches}` goldens; extend per new intent route |
| `tests/fixtures/agent_corpus.json` + `tests/decision_battery.rs` | Agent-natural battery (ignored live) | 60 questions (30 newcomer + 30 Rust-verifiable, 23 blind) with paraphrases; runs each through `collect` vs deterministic arms (`search`/`symbol`/`callers`/`implementations`/`semantic`), reports hit-rate comparison + per-leg/oracle/adaptive columns + blind-slice bootstrap widths + paraphrase stability; green guardrail bars |

## 5. Shared monorepo seam (`../monorepo/src/llm`, path dep)

| Reused (do not reimplement) | Codanna touchpoint |
|---|---|
| `decision::{DecisionCache, DecisionBreaker, CacheKeyInput}` | `decision/cache.rs`, `decision/ladder.rs` |
| `decision::{CalibrationRegistry, authorize*, canary_suite, verify_canary}` | `decision/registry.rs`, benchmark `--decision-report/--promote` |
| `decision::{SystemOneBackend, DecisionTransport, anonymize_hook}` | `decision/fluent.rs`, `decision/chat.rs` (redact hook), `decision/endpoints.rs` |
| `decision::{QuestionSpec, Question::render}` | `decision/points.rs`, `decision/prompts.rs::render_question` |
| `decision::{DecideBackend, DecideRequest, DecisionKind, DecisionOption}` | `decision/registry.rs` canary probe (own prompt shape per JEV) |
| `client::{LlmClient, ChatMessage, LlmConfig}`, `ChatClient::chat_complete_async` | `decision/chat.rs` (timeout-propagated config, retry-once transport) |
| `tokens::estimate_tokens` (script-density heuristic) | `decision/client.rs` re-export for local row packing |
| `run_async` bridge, `truncate_excerpt` choke, threshold-validate shape | Stays codanna-side by doctrine (single home each) |

Deliberately *not* reused (documented with reasons): `flow::{rerank_items, sort_positions, match_arm, switch}` and raw `LlmClient` judging — they bypass the audit triple and registry authorization; `decode_*` logprob decoders — codanna decodes server-assembled systemone answers, opposite layer; `sort` before verify — codanna orders evidence itself with citations permuted in lockstep.

## 6. How to find anything (search recipes)

- Serving path for a subcommand: `grep -n "Commands::Explain" src/main.rs`, then the command's `run(` in `src/cli/commands/<name>.rs`.
- Dead-code report: `grep -n "Commands::Prune" src/main.rs`, then the command's `run(` in `src/cli/commands/prune.rs`; core verbs in `src/dead_code/ ::collect_report/collect_report_with_crate` (facade verbs only, canonical-identity join, alias map); sidecar beside the index (`external-uses.jsonl`); config in `[dead-code]` (`dependents`, `crate-name` override).
- Who judges what: `grep -rn "judge_choice_best\|judge_batch\|backend_for(" src/ | grep -v tests`.
- Where a threshold lives: `grep -rn "steer_threshold\|vector_margin\|max_candidates" src/config/ src/query/ | head`; per-point values under `[models.points.*]` in settings.
- Why an answer ranked so: rerun with `--trace` (routing + judge provenance) or `--debug` (JSONL `intent.route` / `recall.*` / `decision` stages on stderr); evidence rungs in `--json` output (`deterministic|cache|judged|fallback|graph|name|choice`).
- Why a documentation section served (or not): `--json` carries `docs[].coverage`, `heading_hit`, and `heading_focus`; admission is `coverage ≥ min(2, terms)` with `heading_focus ≥ 0.5`, and docs serve only when no code row is judged relevant/partial or a section grounds every term.
- Why `explain --json` is terse or full: compact audit projection is the calibrated default; `--trace` restores full judgments, omitted candidates, selection lists, and provenance. Shadow analyst telemetry is debug-only (`analyst.probes.shadow` event).
- Why prose was refused: `--debug` prints `chat.synthesize.reply`; gaps name `synthesis-uncited`, `synthesis-invented-citation`, `synthesis-toolcall`, `synthesis-withheld`.
- Why `explain` refused or served without vectors: stderr names the cause (incompatible stamp → re-index; nothing loaded → enable a backend plus index); the embedding gate beside `needs_semantic_search` in `src/main.rs` is the single home of the refusal.
- Prompt bytes served: `prompt_goldens.json` + `render_question` callers; wire bytes: `recall_batch_body` / `choice_wire_body` + `tests/decision_prompts.rs` + `tests/decision_wire.rs`.
- Calibration state: `benchmark --decision-report --by-spec` / `--choice-report --by-spec`; registry file beside the index (`.codanna/decision-registry.json`), entries pinned to point/version/model fingerprint and frozen battery dataset hash; per-model canary profile; promotion fails closed on unmet bars or drift.
- Adding a decision point: `points.rs` (id/version/kind/template/options/rotation) → `models.rs` defaults → golden case in `prompt_goldens.json` → point export in `tests/decision_prompts.rs ::point_for` → authorize call site → new tests in `tests/decision_<area>.rs` (never inline `mod tests`).
