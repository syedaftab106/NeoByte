import json


INPUT_FILE = "scraper/jnnce_knowledge_base.json"


def main():

    print("Loading knowledge base...")

    with open(
        INPUT_FILE,
        "r",
        encoding="utf-8"
    ) as file:

        knowledge_base = json.load(file)

    print(f"Total chunks: {len(knowledge_base)}")

    print("\n" + "=" * 70)
    print("FIRST 5 CHUNKS")
    print("=" * 70)

    for chunk in knowledge_base[:5]:

        print("\nID:", chunk["id"])
        print("Category:", chunk["category"])
        print("Title:", chunk["title"])
        print("Source:", chunk["source"])
        print("Chunk:", chunk["chunk_number"])
        print("\nContent:")
        print(chunk["content"][:1000])
        print("-" * 70)


if __name__ == "__main__":
    main()