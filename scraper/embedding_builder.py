import json
import os
from pathlib import Path, PurePosixPath

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

try:
    from .pipeline_io import atomic_write_json
except ImportError:  # Support running this script directly from the project root.
    from pipeline_io import atomic_write_json


INPUT_FILE = "scraper/jnnce_knowledge_base.json"

INDEX_FILE = "scraper/jnnce_faiss.index"
METADATA_FILE = "scraper/jnnce_metadata.json"

# Lightweight and good general-purpose sentence embedding model
MODEL_NAME = "all-MiniLM-L6-v2"


def embedding_text(chunk):
    """Add local retrieval context without changing knowledge-base content."""
    page_topic = PurePosixPath(chunk["source"].split("?", 1)[0]).stem
    page_topic = page_topic.replace("index", "home").replace("_", " ")
    category = chunk["category"].replace("_", " ")
    return (
        f"JNNCE category: {category}. "
        f"Title: {chunk['title']}. "
        f"Page topic: {page_topic}. "
        f"{chunk['content']}"
    )


def main():

    print("=" * 70)
    print("JNNCE EMBEDDING BUILDER")
    print("=" * 70)

    print("\nLoading knowledge base...")

    with open(
        INPUT_FILE,
        "r",
        encoding="utf-8"
    ) as file:

        knowledge_base = json.load(file)

    print(f"Knowledge chunks loaded: {len(knowledge_base)}")

    print(f"\nLoading embedding model: {MODEL_NAME}")

    model = SentenceTransformer(MODEL_NAME)

    print("Embedding model loaded.")

    # Extract text from every knowledge chunk
    texts = [embedding_text(chunk) for chunk in knowledge_base]

    print("\nGenerating embeddings...")

    embeddings = model.encode(
        texts,
        show_progress_bar=True,
        convert_to_numpy=True,
        normalize_embeddings=True
    )

    embeddings = np.asarray(
        embeddings,
        dtype="float32"
    )

    print(
        f"Embedding shape: {embeddings.shape}"
    )

    # Because embeddings are normalized,
    # inner product is equivalent to cosine similarity.
    dimension = embeddings.shape[1]

    index = faiss.IndexFlatIP(dimension)

    index.add(embeddings)

    print(
        f"FAISS vectors stored: {index.ntotal}"
    )

    # Save metadata separately
    metadata = []

    for chunk in knowledge_base:

        item = {
            "id": chunk["id"],
            "category": chunk["category"],
            "title": chunk["title"],
            "source": chunk["source"],
            "source_domain": chunk.get("source_domain"),
            "source_status": chunk.get("source_status", "available"),
            "fetched_at": chunk.get("fetched_at"),
            "checked_at": chunk.get("checked_at"),
            "chunk_number": chunk["chunk_number"],
            "content": chunk["content"]
        }
        if "source_urls" in chunk:
            item["source_urls"] = chunk["source_urls"]
        if "document_type" in chunk:
            item["document_type"] = chunk["document_type"]
        metadata.append(item)

    index_path = Path(INDEX_FILE)
    metadata_path = Path(METADATA_FILE)
    temporary_index = index_path.with_suffix(index_path.suffix + ".tmp")
    temporary_metadata = metadata_path.with_suffix(metadata_path.suffix + ".tmp")
    try:
        faiss.write_index(index, str(temporary_index))
        atomic_write_json(temporary_metadata, metadata)
        saved_index = faiss.read_index(str(temporary_index))
        saved_metadata = json.loads(temporary_metadata.read_text(encoding="utf-8"))
        if saved_index.ntotal != len(saved_metadata) or saved_index.ntotal != len(knowledge_base):
            raise RuntimeError("Temporary index/metadata validation failed; existing artifacts were preserved.")
        os.replace(temporary_index, index_path)
        os.replace(temporary_metadata, metadata_path)
    finally:
        temporary_index.unlink(missing_ok=True)
        temporary_metadata.unlink(missing_ok=True)

    print("\nEmbedding index created successfully.")

    print(f"FAISS index: {INDEX_FILE}")
    print(f"Metadata: {METADATA_FILE}")

    print("\nCompleted.")


if __name__ == "__main__":
    main()
