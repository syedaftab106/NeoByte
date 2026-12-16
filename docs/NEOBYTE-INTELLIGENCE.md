# NeoByte Intelligence — Phase 01

> Historical Phase 01 findings. See the [December project review](PROJECT-REVIEW.md) for subsequent changes. The old end-to-end timings include manual approval waits. The revised harness now measures those waits separately and uses the production prompt path. Do not send personal student data in live checks.

**Status:** In progress. The contextual-retrieval implementation and offline regression checks are complete, but the live acceptance suite is not closed. The creator and guide identity sequence is not counted as verified complete, and the remaining live scenarios need explicit results before Phase 01 can be marked complete. A transient provider network failure recovered on retry. The observed end-to-end latency is high and remains an unresolved performance concern.

## Verified architecture

- The backend is FastAPI (`api/main.py`). Text and voice chat call the same `_answer` helper and the same `JNNCERAGPipeline`; voice supplies a transcript plus the current conversation history.
- Groq Chat Completions is the answer provider (`rag/llm_client.py`). The code default is `openai/gpt-oss-20b`; an environment override is supported. No provider or model was changed.
- The frontend keeps conversations in browser storage and sends the selected conversation's bounded history with a request. The backend does not store chat transcripts or provide cross-chat memory. API history is limited to 20 messages by default, and the RAG layer further bounds it to 8,000 characters.
- Retrieval uses `all-MiniLM-L6-v2`, 384-dimensional normalized embeddings, FAISS `IndexFlatIP`, lightweight lexical/BM25-style ranking, reciprocal-rank fusion, metadata-aware filtering, and a small selected evidence context.
- Current EEE, admissions, and NeoByte project facts are stored in curated JSON records and added to the runtime retrieval corpus. The NeoByte project record is the canonical source for the project overview, team, guide, department, and batch.
- Sources shown with an answer are derived from the selected evidence records. The application does not yet verify every generated sentence against citations at claim level.

## Root cause addressed

The contextualizer already created a standalone query for a likely follow-up, and retrieval used that query. Final answer generation did not receive it: it saw only the user's fragment (for example, “The guide.”) and the latest exchange, which may not contain the earlier subject. That left the answer model without the resolved entity even when retrieval had found the right record. The final grounded and general prompts now receive both the original latest message and the resolved interpretation. The interpretation is explicitly marked as context only, never as evidence.

The follow-up gate also treated any short message after an assistant question as a possible continuation. That caused complete new questions after ordinary prompts or clarification questions to incur a rewrite call and risk inheriting old context. The gate now checks for an explicit unresolved clarification and exempts self-contained question forms. Pronouns, continuations, and fragments after a specific clarification still use contextualization.

Repeated project facts were also embedded in both prompts even though they already exist in the canonical project record. Those individual names and placement details were removed from the system prompts. The prompt now gives general entity-separation rules and requires retrieved project evidence.

## Current request flow

```text
Text or voice transcript
  -> selected conversation history from the client
  -> bounded history and follow-up gate
  -> contextual query rewrite only for likely follow-ups
  -> hybrid retrieval and evidence filtering for JNNCE questions
  -> prompt with original message + resolved interpretation + selected evidence
  -> Groq response and selected-evidence source links
```

The rewrite call is skipped for standalone questions. For follow-ups, it receives role-structured, bounded history. Malformed or ambiguous rewrite output fails closed to a clarification rather than silently selecting a person or topic.

## Research applied

- Groq's Chat Completions API accepts role-structured messages, so NeoByte keeps history in explicit user/assistant roles and uses separate system rules for grounded and general answers. See [Groq text chat](https://console.groq.com/docs/text-chat) and [Groq prompt engineering](https://console.groq.com/docs/prompting).
- FAISS inner-product similarity represents cosine similarity when embeddings are normalized. NeoByte already normalizes document and query embeddings and uses `IndexFlatIP`; no index-metric change was needed. See the [FAISS metric guide](https://github.com/facebookresearch/faiss/wiki/MetricType-and-distances).
- Microsoft's RAG retrieval guidance covers hybrid lexical/vector retrieval and reranking tradeoffs. NeoByte already uses BM25-style lexical search with reciprocal-rank fusion. Since selected-context coverage is already 100% on the existing answerable set and there was no live latency budget available, this phase does not add a reranker or increase Top-K. See [Microsoft RAG information retrieval](https://learn.microsoft.com/en-us/azure/architecture/ai-ml/guide/rag/rag-information-retrieval).
- The evaluation plan keeps retrieval and generated-answer checks separate and uses verified facts for deterministic assertions, following the structure of the [OpenAI evaluation guide](https://developers.openai.com/api/docs/guides/evals). No evaluation framework was added.

## Retrieval and knowledge checks

The committed archived corpus currently has 521 knowledge chunks, matching its FAISS index and metadata; the index dimension is 384 and uses inner product with normalized embeddings. The corpus has no duplicate IDs or missing titles/sources. An audit found 11 duplicated chunks across 10 exact-content groups, mostly identical homepage chunks from URL aliases and generic template material shared by department pages. They are retained because their source relationships differ and removing them would require rebuilding the checked-in index and revalidating source mappings. The existing hybrid retrieval benchmark already returns the expected record into selected context for every answerable case.

The curated EEE board carries its own `data_as_of` value; admissions records carry the academic-year scope in the record. Retrieved source dates and stale status are preserved in citation details where provided. Scraped archived pages are not automatically treated as current; volatile facts should use the curated dated records when available.

## Evaluation

The existing reviewed conversation dataset contains 72 cases: 65 retrieval-scored cases and 7 behavior-only cases. It covers admissions, student support, EEE, faculty, placements, project facts, follow-ups, clarification, unsupported queries, and general-topic changes. Retrieval and answer-generation evaluation must be reported separately.

Before this change, offline retrieval measured:

| Metric | Before | After |
| --- | ---: | ---: |
| Hit@1 | 60/65 (92.3%) | 60/65 (92.3%) |
| Hit@5 | 64/65 (98.5%) | 64/65 (98.5%) |
| Hit@10 | 65/65 (100%) | 65/65 (100%) |
| Selected-context coverage | 65/65 (100%) | 65/65 (100%) |
| Mean reciprocal rank | 0.964 | 0.964 |

The retrieval algorithm and corpus were not changed in this fix, so the post-change run matched the baseline. This confirms the answer-prompt correction did not regress retrieval; retrieval metrics do not measure the prompt change itself.

Generation was checked with prompt-construction, query-routing, isolation, evidence-selection, and API-path regression tests; those mocked checks are not evidence of live-model accuracy. The live scenarios below provide sample-based accuracy checks. A broad real-provider answer score and claim-level citation-precision audit were not run.

## Live Groq verification status

The live harness is [`scripts/evaluate_groq_phase01_live.py`](../scripts/evaluate_groq_phase01_live.py). It prints the full outbound request, including model, system instructions, context, history, and generation settings, before transmission. It blocks student USNs, email addresses, and phone numbers and does not save request or response transcripts. Creator and guide names were used only after the user authorized them. No USNs, contact details, private student records, or confidential documents were sent. The project identity checks use question-specific projections of the user-provided About record.

### Live results recorded so far

| Check | Result |
| --- | --- |
| Synthetic Groq connectivity and multi-turn memory | Pass. The model answered “Lab Orion has 9 blue lamps” and recalled the same fact on follow-up. |
| Creator and guide identity follow-ups | Partial. Some turns and source references appear in the supplied terminal output, but the live acceptance sequence is not counted as complete. |
| Original fragmented follow-up (“The guide.”) | Started; no completed result was captured in the available run record. |
| EEE programme and intake citation | Not verified in the available run record. |
| Topic switch | Not verified in the available run record. |
| Unsupported 2028 cutoff question | Not verified in the available run record. |
| Conversation isolation | Not verified in the available run record. |

The first synthetic attempts ended with a network error and then an empty response. A later complete synthetic run passed. No completed live result is recorded for the remaining project and institutional scenarios, so they remain open.

### Live latency and usage

The supplied identity-turn logs show end-to-end times of **367,305 ms**, **491,266 ms**, **388,510 ms**, and **259,797 ms**. These are observations from the available output, not evidence that the live acceptance suite passed. No aggregate token total is reported because the run was not closed as a complete suite. Individual provider calls shown in the logs were roughly 0.36–1.04 seconds; the much longer end-to-end times were measured around the full pipeline turn. The current instrumentation does not isolate the slow local stage, so its cause remains unconfirmed.

The successful synthetic connectivity run used **287 prompt tokens** and **78 completion tokens** across two calls; latency was not captured in that run.

The earlier focused offline regression run passed **32 tests** (`tests.test_conversation_context` and `tests.test_conversation_routing`); Python compilation and `git diff --check` also passed. Existing retrieval evaluation remains unchanged: Hit@1 92.3%, Hit@5 98.5%, Hit@10 100%, and selected-context coverage 100% on its 65 retrieval-scored cases. These offline and retrieval results are not substitutes for the remaining live checks.

For a later repeat, run from the repository root in PowerShell:

```powershell
.\.venv\Scripts\python.exe scripts\evaluate_groq_phase01_live.py --suite synthetic
.\.venv\Scripts\python.exe scripts\evaluate_groq_phase01_live.py --suite project
```

The harness reads `GROQ_*` values from `.env` without displaying them. Review each printed request before transmission. It sets Hugging Face and Transformers offline flags before loading the RAG stack and stops if a cached embedding model is unavailable.

Run the offline checks:

```powershell
$env:HF_HUB_OFFLINE = "1"
.\.venv\Scripts\python.exe -m pytest
.\.venv\Scripts\python.exe scripts\evaluate_retrieval.py --cases evaluation\conversation_cases.json --output .codex-build\conversation-results.json
```

For opt-in local query traces, set `NEOBYTE_RAG_TRACE=1` and `APP_ENV=local` (or `development`/`test`). Normal diagnostics log request IDs, hashed conversation-ID tags, bounded history counts, selected record IDs/scores, latencies, and provider token counts without logging message text. Query text is only emitted under the explicit local trace settings. Never enable that trace in production.

## Limitations

- End-to-end response time was unexpectedly high on identity and synthetic follow-up turns even though measured Groq calls were fast. The exact slow stage has not been isolated; optimize and measure it before relying on the current local performance.
- The cutoff check intentionally used no retrieved excerpts to avoid sending irrelevant knowledge-base material. It verifies abstention when evidence is absent, while production source-panel relevance for that query remains unverified.
- Retrieval metrics measure ranking and selected-context coverage, not the factual quality of generated text. Citation links identify selected evidence; claim-level entailment checking is not implemented.
- These live cases cover the requested acceptance scenarios, not every possible wording or future conversation. Continue expanding the reviewed regression set as new failures are reported.
- Conversation history is request-scoped browser data, not server-side durable memory or semantic summaries. `conversation_id` is diagnostic metadata, not an authorization boundary.
- The public chat and voice endpoints do not have application-level rate limiting. Configure suitable limits at the hosting edge before public deployment; no in-process per-IP limiter was added because it would be unreliable behind shared campus networks and multiple instances.
- No provider, model, corpus, retrieval algorithm, or deployment configuration was changed for this phase.
