# Retrieval evaluation

Run the benchmark from the project root with the project environment activated:

```powershell
python scripts/evaluate_retrieval.py --output evaluation/latest_results.json
```

The script loads the archived FAISS index, adds the reviewed curated records in memory, and evaluates 37 hand-labeled JNNCE questions. It reports Hit@1, Hit@5, Hit@10, mean reciprocal rank, and whether every expected record reaches the selected RAG context. Each case lists its expected record ID so misses can be reviewed.

This benchmark does not call Groq or measure generated-answer correctness, citation quality, speech-recognition accuracy, latency, or real-user satisfaction. Treat its scores as retrieval results for this question set, not as a general accuracy percentage. The Sentence Transformers model must already be cached or reachable for its first download.
