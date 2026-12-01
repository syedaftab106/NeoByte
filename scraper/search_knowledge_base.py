import json
import re


INPUT_FILE = "scraper/jnnce_knowledge_base.json"


def load_knowledge_base():

    with open(
        INPUT_FILE,
        "r",
        encoding="utf-8"
    ) as file:

        return json.load(file)


def tokenize(text):

    return set(
        re.findall(
            r"\b[a-zA-Z0-9]{2,}\b",
            text.lower()
        )
    )


def search(query, knowledge_base, top_k=5):

    query_words = tokenize(query)

    results = []

    for chunk in knowledge_base:

        content_words = tokenize(
            chunk["content"]
        )

        # Count matching words
        matches = query_words.intersection(
            content_words
        )

        score = len(matches)

        if score > 0:

            results.append({
                "score": score,
                "chunk": chunk
            })

    # Highest score first
    results.sort(
        key=lambda x: x["score"],
        reverse=True
    )

    return results[:top_k]


def main():

    knowledge_base = load_knowledge_base()

    print("=" * 70)
    print("JNNCE KNOWLEDGE BASE SEARCH")
    print("=" * 70)

    print(f"Knowledge chunks: {len(knowledge_base)}")

    while True:

        query = input(
            "\nEnter your question "
            "(or type 'exit'): "
        ).strip()

        if query.lower() == "exit":
            break

        if not query:
            continue

        results = search(
            query,
            knowledge_base
        )

        print("\n" + "=" * 70)
        print("SEARCH RESULTS")
        print("=" * 70)

        if not results:

            print("No relevant information found.")
            continue

        for i, result in enumerate(
            results,
            start=1
        ):

            chunk = result["chunk"]

            print(
                f"\n[{i}] Score: {result['score']}"
            )

            print(
                f"Category: {chunk['category']}"
            )

            print(
                f"Title: {chunk['title']}"
            )

            print(
                f"Source: {chunk['source']}"
            )

            print("\nContent:")
            print(
                chunk["content"][:1000]
            )

            print("-" * 70)


if __name__ == "__main__":
    main()