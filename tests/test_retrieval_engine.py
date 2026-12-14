import unittest

from retrieval_engine import HybridRetriever, tokenize_technical


class FakeCollection:
    _embedding_function = None

    def __init__(self):
        self.ids = ["oversized", "small-1", "small-2"]
        self.documents = ["x" * 150, "small relevant chunk", "another relevant chunk"]
        self.metadatas = [{"source": "doc", "page": page} for page in (1, 2, 3)]

    def get(self, where, include):
        return {
            "ids": self.ids,
            "documents": self.documents,
            "metadatas": self.metadatas,
        }

    def query(self, query_texts, n_results, where, include):
        return {
            "ids": [self.ids[:n_results]],
            "documents": [[self.documents[self.ids.index(item)] for item in self.ids[:n_results]]],
            "metadatas": [[self.metadatas[self.ids.index(item)] for item in self.ids[:n_results]]],
            "distances": [[float(rank) for rank in range(n_results)]],
        }


class RetrievalEngineTests(unittest.TestCase):
    def test_negation_is_preserved_for_bm25(self):
        self.assertIn("not", tokenize_technical("Do not operate the pump"))

    def test_oversized_candidate_does_not_block_smaller_context(self):
        retriever = HybridRetriever(FakeCollection())

        items, _ = retriever.retrieve(
            query="unmatched query",
            source="doc",
            top_k=2,
            candidate_k=3,
            max_context_chars=100,
        )

        self.assertEqual([item["id"] for item in items], ["small-1", "small-2"])
        self.assertLessEqual(sum(len(item["document"]) for item in items), 100)

    def test_explicit_page_reference_prioritizes_that_page(self):
        retriever = HybridRetriever(FakeCollection())

        items, _ = retriever.retrieve(
            query="Show the evidence on page 3",
            source="doc",
            top_k=1,
            candidate_k=3,
            max_context_chars=100,
        )

        self.assertEqual([item["id"] for item in items], ["small-2"])


if __name__ == "__main__":
    unittest.main()
