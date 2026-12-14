import math
import unittest

from retrieval_engine import HybridRetriever, OkapiBM25, tokenize_technical


class MultiDocFakeCollection:
    """In-memory multi-source fake ChromaDB collection for deterministic unit tests."""

    _embedding_function = None

    def __init__(self, records):
        # records: list of (doc_id, text, metadata)
        self.records = list(records)
        self.vector_distances = {}
        self.vector_order = [r[0] for r in self.records]
        self.get_calls = 0

    def add_record(self, doc_id, text, metadata):
        self.records.append((doc_id, text, metadata))
        self.vector_order.append(doc_id)

    def _matches_where(self, meta, where):
        if not where:
            return True
        cond = where.get("source")
        if isinstance(cond, dict) and "$in" in cond:
            return meta.get("source") in set(cond["$in"])
        if cond is not None:
            return meta.get("source") == cond
        return True

    def get(self, where=None, include=None):
        self.get_calls += 1
        filtered = [r for r in self.records if self._matches_where(r[2], where)]
        return {
            "ids": [r[0] for r in filtered],
            "documents": [r[1] for r in filtered],
            "metadatas": [r[2] for r in filtered],
        }

    def query(self, n_results=10, where=None, include=None, query_texts=None, query_embeddings=None):
        allowed = {r[0]: r for r in self.records if self._matches_where(r[2], where)}
        ordered = [allowed[doc_id] for doc_id in self.vector_order if doc_id in allowed][:n_results]
        return {
            "ids": [[r[0] for r in ordered]],
            "documents": [[r[1] for r in ordered]],
            "metadatas": [[r[2] for r in ordered]],
            "distances": [[self.vector_distances.get(r[0], 0.8 + 0.05 * idx) for idx, r in enumerate(ordered)]],
        }


class MultiDocRetrievalTests(unittest.TestCase):
    def test_pooled_bm25_matches_unified_corpus_mathematically(self):
        doc_a = ["Pump P-101 seal replacement and bearing inspection procedure."]
        doc_b = [f"Filler section {i} about electrical switchgear testing." for i in range(25)] + [
            "Valve V-202 hydrotest pressure is 25 bar and P-101 standby pump is ready."
        ]
        unified = OkapiBM25(doc_a + doc_b)
        b_a = OkapiBM25(doc_a)
        b_b = OkapiBM25(doc_b)

        query = "P-101 hydrotest 25 bar"
        q_tokens = tokenize_technical(query)
        n_total = b_a.doc_count + b_b.doc_count
        avgdl_total = (b_a.total_tokens + b_b.total_tokens) / n_total
        pooled_idf = {}
        for term in set(q_tokens):
            df_g = b_a.term_df.get(term, 0) + b_b.term_df.get(term, 0)
            if df_g > 0:
                pooled_idf[term] = math.log(1.0 + (n_total - df_g + 0.5) / (df_g + 0.5))

        expected = dict(unified.score_indices(query, top_k=30))
        pooled = {}
        for idx, score, _ in b_a.score_with_corpus_stats(q_tokens, pooled_idf, avgdl_total, top_k=30):
            pooled[idx] = score
        for idx, score, _ in b_b.score_with_corpus_stats(q_tokens, pooled_idf, avgdl_total, top_k=30):
            pooled[idx + len(doc_a)] = score

        self.assertEqual(set(expected.keys()), set(pooled.keys()))
        for doc_idx, score in expected.items():
            self.assertAlmostEqual(score, pooled[doc_idx], places=12)

    def test_retrieve_multi_spans_documents_excludes_unauthorized_and_deduplicates(self):
        col = MultiDocFakeCollection([
            ("a_1", "Reactor pressure vessel hydrotest limit is 45 kg/cm2g.", {"source": "doc_a.pdf", "page": 3, "document_type": "pdf"}),
            ("b_1", "Refinery CDU-1 capacity is 300000 barrels per day with standby feed pump.", {"source": "doc_b.pdf", "page": 2, "document_type": "pdf"}),
            ("b_dup", "Refinery CDU-1 capacity is 300000 barrels per day with standby feed pump.", {"source": "doc_b_copy.pdf", "page": 2, "document_type": "pdf"}),
            ("sec_1", "CONFIDENTIAL reactor catalyst secret tolerance 999 bar.", {"source": "secret.pdf", "page": 1, "document_type": "pdf"}),
        ])
        ret = HybridRetriever(col)

        items, timings = ret.retrieve_multi(
            query="What is the reactor pressure limit and CDU-1 barrels per day?",
            sources=["doc_a.pdf", "doc_b.pdf", "doc_b_copy.pdf"],
            top_k=5,
        )
        returned_ids = {item["id"] for item in items}
        returned_sources = {item["metadata"]["source"] for item in items}

        self.assertTrue(timings["relevance_passed"])
        self.assertNotIn("sec_1", returned_ids)
        self.assertNotIn("secret.pdf", returned_sources)
        self.assertIn("doc_a.pdf", returned_sources)
        # Duplicate text between b_1 and b_dup must only appear once.
        self.assertEqual(sum(1 for it in items if "300000 barrels" in it["document"]), 1)

        # Second call uses cached BM25 without re-calling collection.get
        calls_before = col.get_calls
        ret.retrieve_multi(query="reactor pressure", sources=["doc_a.pdf", "doc_b.pdf"], top_k=3)
        self.assertEqual(col.get_calls, calls_before)

    def test_newly_indexed_document_becomes_searchable_automatically(self):
        col = MultiDocFakeCollection([
            ("a_1", "Boiler feedwater pH specification is 8.5 to 9.2.", {"source": "doc_a.pdf", "page": 1, "document_type": "pdf"}),
        ])
        ret = HybridRetriever(col)
        ret.retrieve_multi("boiler pH", ["doc_a.pdf"], top_k=2)

        # Simulate newly uploaded document added to ChromaDB + BM25 cache warmed
        new_id = "c_1"
        new_doc = "Flare header relief valve PSV-404 set pressure is 12.5 bar."
        new_meta = {"source": "new_upload.pdf", "page": 4, "document_type": "pdf"}
        col.add_record(new_id, new_doc, new_meta)
        ret.warm_source_bm25("new_upload.pdf", [new_id], [new_doc], [new_meta])

        items, _ = ret.retrieve_multi(
            query="What is PSV-404 relief valve set pressure?",
            sources=["doc_a.pdf", "new_upload.pdf"],
            top_k=3,
        )
        self.assertTrue(any(it["metadata"]["source"] == "new_upload.pdf" and it["metadata"]["page"] == 4 for it in items))

    def test_off_topic_relevance_threshold_rejects_unrelated_queries(self):
        col = MultiDocFakeCollection([
            ("a_1", "Heat exchanger E-104 tube side design temperature 240 C.", {"source": "doc_a.pdf", "page": 5, "document_type": "pdf"}),
            ("b_1", "Pump seal flush plan 32 cooling water pressure 6 bar.", {"source": "doc_b.pdf", "page": 2, "document_type": "pdf"}),
        ])
        col.vector_distances = {"a_1": 1.65, "b_1": 1.72}
        ret = HybridRetriever(col)

        items, timings = ret.retrieve_multi(
            query="chocolate fudge cake baking recipe",
            sources=["doc_a.pdf", "doc_b.pdf"],
            top_k=4,
        )
        self.assertEqual(items, [])
        self.assertFalse(timings["relevance_passed"])


if __name__ == "__main__":
    unittest.main()
