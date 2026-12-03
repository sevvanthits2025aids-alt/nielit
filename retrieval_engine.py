import hashlib
import json
import math
import os
import re
import time
from collections import Counter
from typing import Any, Dict, List, Optional, Tuple


_TOKEN_RE = re.compile(r"[a-z0-9]+(?:[-./_][a-z0-9]+)*")
_SUBTOKEN_SPLIT_RE = re.compile(r"[-./_]+")
_STOPWORDS = frozenset({
    "the", "is", "are", "was", "were", "be", "been", "being",
    "what", "which", "who", "whom", "whose", "when", "where", "why", "how",
    "about", "for", "from", "with", "that", "this", "these", "those",
    "and", "or", "but", "not", "into", "onto", "upon", "of", "in", "on", "to", "at", "by",
    "do", "does", "did", "can", "could", "should", "would", "will", "shall", "may", "might",
    "have", "has", "had", "an", "as", "if", "it", "its", "their", "there", "here",
})


def tokenize_technical(text: str) -> List[str]:
    """Tokenize industrial text while preserving compound codes and sub-tokens."""
    if not text:
        return []
    tokens: List[str] = []
    for match in _TOKEN_RE.findall(text.lower()):
        if match in _STOPWORDS:
            continue
        tokens.append(match)
        if any(sep in match for sep in ("-", ".", "/", "_")):
            for part in _SUBTOKEN_SPLIT_RE.split(match):
                if part and part != match and part not in _STOPWORDS:
                    tokens.append(part)
    return tokens


def compute_file_sha256(file_path: str) -> str:
    """Compute SHA-256 digest for a file on disk without loading it all at once."""
    digest = hashlib.sha256()
    with open(file_path, "rb") as handle:
        for block in iter(lambda: handle.read(65536), b""):
            digest.update(block)
    return digest.hexdigest()


class JsonCacheStore:
    """Lightweight atomic JSON key-value cache stored locally on disk."""

    def __init__(self, path: str):
        self.path = path
        self._data: Dict[str, Any] = self._load()

    def _load(self) -> Dict[str, Any]:
        if not os.path.exists(self.path):
            return {}
        try:
            with open(self.path, "r", encoding="utf-8") as handle:
                loaded = json.load(handle)
                return loaded if isinstance(loaded, dict) else {}
        except (OSError, json.JSONDecodeError):
            return {}

    def get(self, key: str) -> Optional[Any]:
        return self._data.get(key)

    def set(self, key: str, value: Any) -> None:
        self._data[key] = value
        tmp_path = f"{self.path}.tmp"
        with open(tmp_path, "w", encoding="utf-8") as handle:
            json.dump(self._data, handle, indent=2)
        os.replace(tmp_path, self.path)

    def count(self) -> int:
        return len(self._data)


class OkapiBM25:
    """Pure-Python Okapi BM25 retriever tailored for technical industrial terms."""

    def __init__(self, documents: List[str], k1: float = 1.5, b: float = 0.75):
        self.k1 = k1
        self.b = b
        self.doc_count = len(documents)
        self.doc_freqs: List[Counter] = []
        self.doc_lengths: List[int] = []
        self.idf: Dict[str, float] = {}

        df: Counter = Counter()
        total_len = 0
        for doc in documents:
            tokens = tokenize_technical(doc)
            tf = Counter(tokens)
            self.doc_freqs.append(tf)
            doc_len = len(tokens)
            self.doc_lengths.append(doc_len)
            total_len += doc_len
            for term in tf.keys():
                df[term] += 1

        self.avgdl = (total_len / self.doc_count) if self.doc_count else 0.0
        for term, freq in df.items():
            # Robertson-Sparck Jones IDF with +1 floor to stay non-negative on tiny corpora.
            self.idf[term] = math.log(1.0 + (self.doc_count - freq + 0.5) / (freq + 0.5))

    def score_indices(self, query: str, top_k: int = 10) -> List[Tuple[int, float]]:
        if not self.doc_count or self.avgdl == 0.0:
            return []
        query_tokens = tokenize_technical(query)
        if not query_tokens:
            return []

        scores: List[Tuple[int, float]] = []
        for idx, tf in enumerate(self.doc_freqs):
            doc_len = self.doc_lengths[idx]
            denom_norm = self.k1 * (1.0 - self.b + self.b * (doc_len / self.avgdl))
            score = 0.0
            for term in query_tokens:
                freq = tf.get(term, 0)
                if freq <= 0:
                    continue
                idf = self.idf.get(term, 0.0)
                score += idf * ((freq * (self.k1 + 1.0)) / (freq + denom_norm))
            if score > 0.0:
                scores.append((idx, score))

        scores.sort(key=lambda item: item[1], reverse=True)
        return scores[:top_k]


class HybridRetriever:
    """Combines ChromaDB HNSW vector search and Okapi BM25 using Reciprocal Rank Fusion."""

    def __init__(self, collection: Any):
        self.collection = collection
        self._bm25_cache: Dict[str, Dict[str, Any]] = {}

    def invalidate_source(self, source: str) -> None:
        self._bm25_cache.pop(source, None)

    def warm_source_bm25(self, source: str, ids: List[str], documents: List[str], metadatas: List[Dict[str, Any]]) -> None:
        self._bm25_cache[source] = {
            "ids": list(ids),
            "documents": list(documents),
            "metadatas": list(metadatas),
            "bm25": OkapiBM25(documents),
        }

    def _ensure_source_index(self, source: str) -> Optional[Dict[str, Any]]:
        if source in self._bm25_cache:
            return self._bm25_cache[source]

        stored = self.collection.get(
            where={"source": source},
            include=["documents", "metadatas"],
        )
        ids = stored.get("ids") or []
        documents = stored.get("documents") or []
        metadatas = stored.get("metadatas") or []
        if not ids:
            return None

        self.warm_source_bm25(source, ids, documents, metadatas)
        return self._bm25_cache[source]

    def embed_texts(self, texts: List[str]) -> Optional[List[List[float]]]:
        """Compute embeddings explicitly via the collection's existing embedding function."""
        ef = getattr(self.collection, "_embedding_function", None)
        if ef is None:
            return None
        raw = ef(texts)
        return [[float(val) for val in vec] for vec in raw]

    def retrieve(
        self,
        query: str,
        source: str,
        top_k: int = 4,
        candidate_k: int = 12,
        max_context_chars: int = 4200,
        rrf_k: int = 60,
        vector_weight: float = 1.0,
        bm25_weight: float = 1.2,
    ) -> Tuple[List[Dict[str, Any]], Dict[str, float]]:
        """Retrieve relevant chunks for a source using Hybrid Search (Vector + BM25 + RRF)."""
        timings: Dict[str, float] = {
            "embedding_generation": 0.0,
            "vector_retrieval": 0.0,
            "bm25_retrieval": 0.0,
            "rrf_fusion": 0.0,
            "chromadb_retrieval": 0.0,
        }

        retrieval_start = time.perf_counter()
        source_index = self._ensure_source_index(source)
        if source_index is None:
            timings["chromadb_retrieval"] = time.perf_counter() - retrieval_start
            return [], timings

        total_chunks = len(source_index["ids"])

        # Fast path for single-chunk documents (e.g., drawings or short guidelines).
        if total_chunks == 1:
            chunk_entry = {
                "id": source_index["ids"][0],
                "document": source_index["documents"][0],
                "metadata": source_index["metadatas"][0],
                "score": 1.0,
                "vector_rank": 1,
                "bm25_rank": 1,
            }
            timings["chromadb_retrieval"] = time.perf_counter() - retrieval_start
            return [chunk_entry], timings

        fetch_k = max(1, min(candidate_k, total_chunks))

        # 1. Query embedding generation (separated for accurate benchmarking)
        emb_start = time.perf_counter()
        query_embeddings = self.embed_texts([query])
        timings["embedding_generation"] = time.perf_counter() - emb_start

        # 2. ChromaDB HNSW vector search
        vec_start = time.perf_counter()
        if query_embeddings is not None:
            vec_results = self.collection.query(
                query_embeddings=query_embeddings,
                n_results=fetch_k,
                where={"source": source},
                include=["documents", "metadatas", "distances"],
            )
        else:
            vec_results = self.collection.query(
                query_texts=[query],
                n_results=fetch_k,
                where={"source": source},
                include=["documents", "metadatas", "distances"],
            )
        timings["vector_retrieval"] = time.perf_counter() - vec_start

        # 3. BM25 keyword search
        bm25_start = time.perf_counter()
        bm25_ranked = source_index["bm25"].score_indices(query, top_k=fetch_k)
        timings["bm25_retrieval"] = time.perf_counter() - bm25_start

        # 4. Reciprocal Rank Fusion (RRF)
        rrf_start = time.perf_counter()
        id_to_item: Dict[str, Dict[str, Any]] = {}
        for idx, doc_id in enumerate(source_index["ids"]):
            id_to_item[doc_id] = {
                "id": doc_id,
                "document": source_index["documents"][idx],
                "metadata": source_index["metadatas"][idx],
                "score": 0.0,
                "vector_rank": None,
                "bm25_rank": None,
            }

        vec_ids = (vec_results.get("ids") or [[]])[0]
        for rank, doc_id in enumerate(vec_ids, start=1):
            item = id_to_item.get(doc_id)
            if item is not None:
                item["vector_rank"] = rank
                item["score"] += vector_weight / (rrf_k + rank)

        for rank, (doc_idx, _bm25_score) in enumerate(bm25_ranked, start=1):
            doc_id = source_index["ids"][doc_idx]
            item = id_to_item[doc_id]
            item["bm25_rank"] = rank
            item["score"] += bm25_weight / (rrf_k + rank)

        candidates = [item for item in id_to_item.values() if item["score"] > 0.0]
        candidates.sort(
            key=lambda x: (
                x["score"],
                1 if x["bm25_rank"] is not None else 0,
                -(x["vector_rank"] or 9999),
            ),
            reverse=True,
        )

        # Enforce both top_k and character budget so CPU LLM prompt eval stays fast.
        selected: List[Dict[str, Any]] = []
        used_chars = 0
        for item in candidates:
            doc_len = len(item["document"])
            if selected and (len(selected) >= top_k or used_chars + doc_len > max_context_chars):
                break
            selected.append(item)
            used_chars += doc_len

        timings["rrf_fusion"] = time.perf_counter() - rrf_start
        timings["chromadb_retrieval"] = time.perf_counter() - retrieval_start
        return selected, timings
