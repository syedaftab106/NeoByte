# Retrieval and conversation evaluation

Run the existing direct-question retrieval benchmark:

```powershell
python scripts/evaluate_retrieval.py --cases evaluation/retrieval_cases.json --output evaluation/latest_results.json
```

Run the broader labeled conversation set:

```powershell
python scripts/evaluate_retrieval.py --cases evaluation/conversation_cases.json --output evaluation/conversation_results.json
```

`conversation_cases.json` contains 72 reviewed fixtures: 65 answerable retrieval cases (the 37 existing JNNCE questions plus project records and multi-turn follow-ups) and 7 cases labeled for clarification or general-topic handling. For conversational retrieval cases, `history` and `question` capture the conversation fixture; `retrieval_query` is the expected standalone query after correct reference resolution. It is an oracle input used to measure the existing hybrid retriever, not a test of Groq's rewrite output.

The latest offline run scored Hit@1 60/65 (92.3%), Hit@5 64/65 (98.5%), Hit@10 65/65 (100%), and selected-context coverage 65/65 (100%); mean reciprocal rank was 0.964. One admissions question ranked below the top five, but the curated current-programmes record still reached the selected context. Detailed results are in `conversation_results.json`.

The script checks that expected records reach the selected RAG context and reports Hit@1/5/10, mean reciprocal rank, and selected-context coverage. Clarification and general-chat cases are counted but excluded from retrieval scores. These benchmarks do not call Groq and do not measure generated-answer correctness, citation quality, voice transcription, latency, or user satisfaction. Use the unit tests for deterministic routing, isolation, contextual-query handoff, and grounded-prompt regressions. Live generation behavior still needs a separate evaluation with the configured Groq model and verified outputs; do not interpret mock tests as live model results.

The script loads the archived FAISS index, adds reviewed curated records in memory, and uses the existing Sentence Transformers model. That model must be cached locally or reachable for its first download.

At runtime, only likely follow-up messages receive a short, low-temperature query-rewrite call. Standalone questions skip it. Rewriting is limited to 20 recent messages and 8,000 history characters. For a follow-up, final answer generation now receives both the original latest message and the standalone interpretation used for retrieval; this lets the answer model understand fragments without treating the rewrite as evidence. See [NEOBYTE-INTELLIGENCE.md](../docs/NEOBYTE-INTELLIGENCE.md) for Phase 01 findings and known evaluation limits.
