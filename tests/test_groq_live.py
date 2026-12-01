"""Optional manual smoke test: python tests/test_groq_live.py"""

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from rag.rag_pipeline import JNNCERAGPipeline  # noqa: E402


def main():
    if not os.getenv("GROQ_API_KEY"):
        raise SystemExit("Set GROQ_API_KEY before running this live integration test.")
    pipeline = JNNCERAGPipeline()
    for question in ("What is the sanctioned intake for EEE?",):
        result = pipeline.answer(question)
        print(f"Question: {question}")
        print(f"Answer: {result.answer}")
        print(f"Sources: {', '.join(result.sources) or 'none'}")


if __name__ == "__main__":
    main()
