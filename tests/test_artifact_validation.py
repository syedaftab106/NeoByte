import json
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from unittest.mock import patch

import faiss
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scraper"))
import semantic_search  # noqa: E402


class FakeModel:
    def __init__(self, dimension):
        self.dimension = dimension

    def get_embedding_dimension(self):
        return self.dimension

    def encode(self, texts, **kwargs):
        return np.ones((len(texts), self.dimension), dtype="float32")


class ArtifactValidationTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.directory = Path(self.temp.name)
        self.index_path = self.directory / "test.index"
        self.metadata_path = self.directory / "metadata.json"
        self.kb_path = self.directory / "knowledge_base.json"

    def create_files(self, *, index_count=1, index_dim=3, metadata_count=1, kb_count=1):
        index = faiss.IndexFlatIP(index_dim)
        if index_count:
            index.add(np.ones((index_count, index_dim), dtype="float32"))
        faiss.write_index(index, str(self.index_path))
        metadata = [{"id": f"chunk-{i}"} for i in range(metadata_count)]
        knowledge = [{"id": f"chunk-{i}"} for i in range(kb_count)]
        self.metadata_path.write_text(json.dumps(metadata), encoding="utf-8")
        self.kb_path.write_text(json.dumps(knowledge), encoding="utf-8")

    def load_with_patched_paths(self, model_dimension=3):
        stack = [
            patch.object(semantic_search, "INDEX_FILE", self.index_path),
            patch.object(semantic_search, "METADATA_FILE", self.metadata_path),
            patch.object(semantic_search, "KNOWLEDGE_BASE_FILE", self.kb_path),
            patch.object(semantic_search, "SentenceTransformer", return_value=FakeModel(model_dimension)),
        ]
        for item in stack:
            item.start()
            self.addCleanup(item.stop)
        with redirect_stdout(StringIO()):
            return semantic_search.load_data()

    def test_matching_index_metadata_kb_and_dimension_load(self):
        self.create_files()
        index, metadata, _ = self.load_with_patched_paths()
        self.assertEqual(index.ntotal, len(metadata))
        self.assertEqual(index.d, 3)

    def test_curated_project_records_are_added_to_the_in_memory_retrieval_index(self):
        self.create_files()
        index, metadata, _ = self.load_with_patched_paths()
        ids = {item.get("id") for item in metadata}
        self.assertIn("neobyte_project_about", ids)
        self.assertIn("neobyte_creator_syed_aftab", ids)
        self.assertIn("neobyte_eee_ti_placement_syed_sahil_n", ids)
        self.assertIn("jnnce_ise_faculty_sayed_aftab_ahamed", ids)
        self.assertEqual(index.ntotal, len(metadata))

    def test_missing_index_fails_clearly(self):
        self.metadata_path.write_text("[]", encoding="utf-8")
        with patch.object(semantic_search, "INDEX_FILE", self.index_path):
            with patch.object(semantic_search, "METADATA_FILE", self.metadata_path):
                with self.assertRaisesRegex(FileNotFoundError, "FAISS index"):
                    semantic_search.load_data()

    def test_missing_metadata_fails_clearly(self):
        self.create_files()
        self.metadata_path.unlink()
        with patch.object(semantic_search, "INDEX_FILE", self.index_path):
            with patch.object(semantic_search, "METADATA_FILE", self.metadata_path):
                with self.assertRaisesRegex(FileNotFoundError, "Metadata file"):
                    semantic_search.load_data()

    def test_faiss_metadata_count_mismatch_fails(self):
        self.create_files(index_count=2, metadata_count=1, kb_count=1)
        with self.assertRaisesRegex(RuntimeError, "FAISS/metadata mismatch"):
            self.load_with_patched_paths()

    def test_knowledge_base_count_mismatch_fails(self):
        self.create_files(index_count=1, metadata_count=1, kb_count=2)
        with self.assertRaisesRegex(RuntimeError, "Knowledge-base/metadata mismatch"):
            self.load_with_patched_paths()

    def test_embedding_dimension_mismatch_fails(self):
        self.create_files(index_dim=3)
        with self.assertRaisesRegex(RuntimeError, "FAISS/embedding dimension mismatch"):
            self.load_with_patched_paths(model_dimension=4)

    def test_chunk_source_metadata_drift_fails(self):
        self.create_files()
        metadata = [{"id": "chunk-0", "source": "https://jnnce.ac.in/jnndemo/ug.html"}]
        knowledge = [{"id": "chunk-0", "source": "https://jnnce.ac.in/jnndemo/pg.html"}]
        self.metadata_path.write_text(json.dumps(metadata), encoding="utf-8")
        self.kb_path.write_text(json.dumps(knowledge), encoding="utf-8")
        with self.assertRaisesRegex(RuntimeError, "source mismatch"):
            self.load_with_patched_paths()


if __name__ == "__main__":
    unittest.main()
