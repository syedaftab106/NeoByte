# JNNCE RAG backend

The backend keeps FAISS retrieval and SentenceTransformer embeddings on the server. It searches questions by meaning, uses recent turns to resolve short follow-ups, and sends only selected context to Groq when the institutional evidence is relevant. Otherwise it uses a separate general-chat prompt. See the repository root `README.md` for setup, API, client, tests, and deployment instructions.

The ordinary context selector keeps at most four chunks, removes near duplicates, limits each source to two chunks, rejects weak or low-confidence candidates, and caps context at 6,000 characters. Roster queries can expand the chunk and source limits. Dedicated rules handle curated programme, fee and project records. Unstructured chunks containing recognizable student IDs are excluded. Retrieved text is treated as untrusted data in the generation prompt.
