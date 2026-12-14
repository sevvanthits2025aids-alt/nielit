import hashlib
import json
import logging
import math
import os
import re
import threading
import time
from collections import Counter
from typing import Any, Dict, List, Optional, Tuple


_TOKEN_RE = re.compile(r"[a-z0-9]+(?:[-./_][a-z0-9]+)*")
_SUBTOKEN_SPLIT_RE = re.compile(r"[-./_]+")
_PAGE_REFERENCE_RE = re.compile(r"\b(?:page|p\.)\s*(\d+)\b", re.IGNORECASE)
_STOPWORDS = frozenset({
    "the", "is", "are", "was", "were", "be", "been", "being",
    "what", "which", "who", "whom", "whose", "when", "where", "why", "how",
    "about", "for", "from", "with", "that", "this", "these", "those",
    "and", "or", "but", "into", "onto", "upon", "of", "in", "on", "to", "at", "by",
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
    """Lightweight atomic JSON key-value cache stored locally on disk.

    Thread-safe: every dictionary access and the whole persistence step
    (mutate -> serialize -> atomic replace) are serialized behind an
    internal lock, so concurrent Flask request threads can never share
    the temporary file or observe a dictionary resize mid-serialization.
    Both doc_cache and image_cache share this class.

    Persistence failures never propagate: the entry stays in memory for
    the process lifetime, the temporary file is removed, and the failure
    is logged, so a completed AI analysis is not discarded just because
    the cache file could not be rewritten.
    """

    def __init__(self, path: str):
        self.path = path
        self._lock = threading.Lock()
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
        with self._lock:
            return self._data.get(key)

    def set(self, key: str, value: Any) -> None:
        with self._lock:
            self._data[key] = value
            self._persist_locked()

    def _persist_locked(self) -> None:
        """Serialize the whole cache and atomically replace the on-disk file.

        Must be called with self._lock held. Any failure is contained:
        the temporary file is cleaned up and the error is logged, but the
        in-memory entry survives so callers never lose a completed result.
        """
        tmp_path = f"{self.path}.tmp"
        try:
            with open(tmp_path, "w", encoding="utf-8") as handle:
                json.dump(self._data, handle, indent=2)
            os.replace(tmp_path, self.path)
        except Exception:
            try:
                if os.path.exists(tmp_path):
                    os.unlink(tmp_path)
            except OSError:
                pass
            logging.getLogger(__name__).exception(
                "Could not persist cache %s; the new entry remains in memory "
                "for this process lifetime.",
                self.path,
            )

    def count(self) -> int:
        with self._lock:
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
        self.term_df: Counter = Counter()
        self.postings: Dict[str, List[Tuple[int, int]]] = {}

        df: Counter = Counter()
        total_len = 0
        for idx, doc in enumerate(documents):
            tokens = tokenize_technical(doc)
            tf = Counter(tokens)
            self.doc_freqs.append(tf)
            doc_len = len(tokens)
            self.doc_lengths.append(doc_len)
            total_len += doc_len
            for term, count in tf.items():
                df[term] += 1
                self.postings.setdefault(term, []).append((idx, count))

        self.total_tokens = total_len
        self.term_df = df
        self.avgdl = (total_len / self.doc_count) if self.doc_count else 0.0
        for term, freq in df.items():
            # Robertson-Sparck Jones IDF with +1 floor to stay non-negative on tiny corpora.
            self.idf[term] = math.log(1.0 + (self.doc_count - freq + 0.5) / (freq + 0.5))

    def score_with_corpus_stats(
        self,
        query_tokens: List[str],
        idf_map: Dict[str, float],
        avgdl: float,
        top_k: int = 10,
    ) -> List[Tuple[int, float, int]]:
        """Score chunks using an inverted posting index and supplied IDF/avgdl.

        Returns `(chunk_idx, score, matched_unique_query_terms)` tuples sorted descending.
        """
        if not self.doc_count or avgdl <= 0.0 or not query_tokens:
            return []

        scores_by_idx: Dict[int, float] = {}
        matched_terms_by_idx: Dict[int, set] = {}

        for term in query_tokens:
            idf = idf_map.get(term, 0.0)
            if idf <= 0.0:
                continue
            posting = self.postings.get(term)
            if not posting:
                continue
            for idx, freq in posting:
                doc_len = self.doc_lengths[idx]
                denom_norm = self.k1 * (1.0 - self.b + self.b * (doc_len / avgdl))
                term_score = idf * ((freq * (self.k1 + 1.0)) / (freq + denom_norm))
                if term_score > 0.0:
                    scores_by_idx[idx] = scores_by_idx.get(idx, 0.0) + term_score
                    matched = matched_terms_by_idx.get(idx)
                    if matched is None:
                        matched = set()
                        matched_terms_by_idx[idx] = matched
                    matched.add(term)

        ranked = [
            (idx, score, len(matched_terms_by_idx.get(idx, ())))
            for idx, score in scores_by_idx.items()
            if score > 0.0
        ]
        ranked.sort(key=lambda item: item[1], reverse=True)
        return ranked[:top_k]

    def score_indices(self, query: str, top_k: int = 10) -> List[Tuple[int, float]]:
        if not self.doc_count or self.avgdl == 0.0:
            return []
        query_tokens = tokenize_technical(query)
        if not query_tokens:
            return []

        ranked = self.score_with_corpus_stats(query_tokens, self.idf, self.avgdl, top_k=top_k)
        return [(idx, score) for idx, score, _matched in ranked]


class HybridRetriever:
    """Combines ChromaDB HNSW vector search and Okapi BM25 using Reciprocal Rank Fusion."""

    def __init__(self, collection: Any):
        self.collection = collection
        self._bm25_cache: Dict[str, Dict[str, Any]] = {}

    def invalidate_source(self, source: str) -> None:
        self._bm25_cache.pop(source, None)

    def source_has_chunks(self, source: str) -> bool:
        idx = self._ensure_source_index(source)
        return bool(idx and idx.get("ids"))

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

    def _ensure_sources_indexed(self, sources: List[str]) -> List[str]:
        """Warm BM25 caches only for sources not yet cached; never rebuild cached sources."""
        unique_sources = list(dict.fromkeys(s for s in sources if s))
        missing = [s for s in unique_sources if s not in self._bm25_cache]
        if missing:
            if len(missing) == 1:
                self._ensure_source_index(missing[0])
            else:
                try:
                    stored = self.collection.get(
                        where={"source": {"$in": missing}},
                        include=["documents", "metadatas"],
                    )
                    ids = stored.get("ids") or []
                    documents = stored.get("documents") or []
                    metadatas = stored.get("metadatas") or []
                    grouped: Dict[str, Dict[str, List[Any]]] = {}
                    for i, doc_id in enumerate(ids):
                        meta = metadatas[i] if i < len(metadatas) and isinstance(metadatas[i], dict) else {}
                        src = meta.get("source")
                        if not src or src not in missing:
                            continue
                        bucket = grouped.setdefault(src, {"ids": [], "documents": [], "metadatas": []})
                        bucket["ids"].append(doc_id)
                        bucket["documents"].append(documents[i] if i < len(documents) else "")
                        bucket["metadatas"].append(meta)
                    for src, bucket in grouped.items():
                        self.warm_source_bm25(src, bucket["ids"], bucket["documents"], bucket["metadatas"])
                except Exception:
                    for src in missing:
                        self._ensure_source_index(src)

        return [
            src
            for src in unique_sources
            if src in self._bm25_cache and len(self._bm25_cache[src]["ids"]) > 0
        ]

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
        """Retrieve relevant chunks for a single source using Hybrid Search (Vector + BM25 + RRF)."""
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

        page_match = _PAGE_REFERENCE_RE.search(query)
        if page_match:
            requested_page = int(page_match.group(1))
            page_boost = 2.0 / (rrf_k + 1)
            for item in id_to_item.values():
                if item["metadata"].get("page") == requested_page:
                    item["score"] += page_boost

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
            if len(selected) >= top_k:
                break
            doc_len = len(item["document"])
            if used_chars + doc_len > max_context_chars:
                continue
            selected.append(item)
            used_chars += doc_len

        timings["rrf_fusion"] = time.perf_counter() - rrf_start
        timings["chromadb_retrieval"] = time.perf_counter() - retrieval_start
        return selected, timings

    def retrieve_multi(
        self,
        query: str,
        sources: List[str],
        top_k: int = 5,
        candidate_k: int = 20,
        max_context_chars: int = 4200,
        rrf_k: int = 60,
        vector_weight: float = 1.0,
        bm25_weight: float = 1.2,
        max_per_source: int = 4,
        max_vector_distance: float = 1.42,
        min_bm25_rescue: float = 9.0,
        min_term_coverage_rescue: float = 0.5,
    ) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
        """Retrieve relevant chunks across multiple authorized sources via pooled BM25 + Vector + RRF.

        Uses exact unified corpus-wide IDF and avgdl across `sources` so documents of
        different chunk counts rank fairly without rebuilding per-source BM25 indexes.
        """
        timings: Dict[str, Any] = {
            "embedding_generation": 0.0,
            "vector_retrieval": 0.0,
            "bm25_retrieval": 0.0,
            "rrf_fusion": 0.0,
            "chromadb_retrieval": 0.0,
            "relevance_passed": True,
            "min_vector_distance": None,
            "max_bm25_score": 0.0,
        }

        retrieval_start = time.perf_counter()
        active_sources = self._ensure_sources_indexed(sources)
        if not active_sources:
            timings["relevance_passed"] = False
            timings["chromadb_retrieval"] = time.perf_counter() - retrieval_start
            return [], timings

        allowed_set = set(active_sources)
        total_chunks = sum(len(self._bm25_cache[src]["ids"]) for src in active_sources)
        fetch_k = max(1, min(candidate_k, total_chunks))

        # 1. Compute query embedding ONCE across all authorized documents.
        emb_start = time.perf_counter()
        query_embeddings = self.embed_texts([query])
        timings["embedding_generation"] = time.perf_counter() - emb_start

        # 2. Single ChromaDB HNSW vector query filtered to authorized sources.
        vec_start = time.perf_counter()
        where_filter: Dict[str, Any] = (
            {"source": active_sources[0]}
            if len(active_sources) == 1
            else {"source": {"$in": active_sources}}
        )
        if query_embeddings is not None:
            vec_results = self.collection.query(
                query_embeddings=query_embeddings,
                n_results=fetch_k,
                where=where_filter,
                include=["documents", "metadatas", "distances"],
            )
        else:
            vec_results = self.collection.query(
                query_texts=[query],
                n_results=fetch_k,
                where=where_filter,
                include=["documents", "metadatas", "distances"],
            )
        timings["vector_retrieval"] = time.perf_counter() - vec_start

        # 3. Exact pooled cross-document Okapi BM25 scoring using cached per-source postings.
        bm25_start = time.perf_counter()
        query_tokens = tokenize_technical(query)
        unique_q_terms = list(dict.fromkeys(query_tokens))
        bm25_global_hits: List[Tuple[float, str, int, int]] = []  # (score, source, local_idx, matched_terms)

        if query_tokens:
            pooled_total_docs = 0
            pooled_total_tokens = 0
            for src in active_sources:
                bm25_obj = self._bm25_cache[src]["bm25"]
                pooled_total_docs += bm25_obj.doc_count
                pooled_total_tokens += bm25_obj.total_tokens

            pooled_avgdl = (pooled_total_tokens / pooled_total_docs) if pooled_total_docs else 0.0
            pooled_idf: Dict[str, float] = {}
            if pooled_total_docs and pooled_avgdl > 0.0:
                for term in unique_q_terms:
                    df_global = sum(
                        self._bm25_cache[src]["bm25"].term_df.get(term, 0)
                        for src in active_sources
                    )
                    if df_global > 0:
                        pooled_idf[term] = math.log(
                            1.0 + (pooled_total_docs - df_global + 0.5) / (df_global + 0.5)
                        )

                for src in active_sources:
                    bm25_obj = self._bm25_cache[src]["bm25"]
                    for local_idx, score, matched_terms in bm25_obj.score_with_corpus_stats(
                        query_tokens, pooled_idf, pooled_avgdl, top_k=fetch_k
                    ):
                        bm25_global_hits.append((score, src, local_idx, matched_terms))

                bm25_global_hits.sort(key=lambda item: item[0], reverse=True)
                bm25_global_hits = bm25_global_hits[:fetch_k]

        timings["bm25_retrieval"] = time.perf_counter() - bm25_start

        # 4. Calibrated relevance check (reject only when BOTH semantic distance & lexical signal fail).
        vec_ids = (vec_results.get("ids") or [[]])[0]
        vec_docs = (vec_results.get("documents") or [[]])[0]
        vec_metas = (vec_results.get("metadatas") or [[]])[0]
        vec_dists = (vec_results.get("distances") or [[]])[0]

        authorized_distances: List[float] = []
        for idx, meta in enumerate(vec_metas):
            src = meta.get("source") if isinstance(meta, dict) else None
            if src not in allowed_set:
                continue
            if idx < len(vec_dists) and vec_dists[idx] is not None:
                authorized_distances.append(float(vec_dists[idx]))

        min_distance = min(authorized_distances) if authorized_distances else None
        max_bm25_score = bm25_global_hits[0][0] if bm25_global_hits else 0.0
        best_matched_terms = max((h[3] for h in bm25_global_hits), default=0)
        term_coverage = (best_matched_terms / len(unique_q_terms)) if unique_q_terms else 0.0

        timings["min_vector_distance"] = round(min_distance, 4) if min_distance is not None else None
        timings["max_bm25_score"] = round(max_bm25_score, 4)

        if min_distance is not None and min_distance > max_vector_distance:
            lexical_ok = (
                max_bm25_score >= min_bm25_rescue
                or (max_bm25_score > 0.0 and term_coverage >= min_term_coverage_rescue)
            )
            if not lexical_ok:
                timings["relevance_passed"] = False
                timings["chromadb_retrieval"] = time.perf_counter() - retrieval_start
                return [], timings

        # 5. Global Reciprocal Rank Fusion (RRF) across authorized candidates.
        rrf_start = time.perf_counter()
        id_to_item: Dict[str, Dict[str, Any]] = {}

        def _ensure_candidate(doc_id: str, doc_text: str, meta: Dict[str, Any]) -> Dict[str, Any]:
            item = id_to_item.get(doc_id)
            if item is None:
                item = {
                    "id": doc_id,
                    "document": doc_text,
                    "metadata": meta,
                    "score": 0.0,
                    "vector_rank": None,
                    "bm25_rank": None,
                    "vector_distance": None,
                }
                id_to_item[doc_id] = item
            return item

        vec_rank = 0
        for i, doc_id in enumerate(vec_ids):
            meta = vec_metas[i] if i < len(vec_metas) and isinstance(vec_metas[i], dict) else {}
            if meta.get("source") not in allowed_set:
                continue
            vec_rank += 1
            doc_text = vec_docs[i] if i < len(vec_docs) else ""
            item = _ensure_candidate(doc_id, doc_text, meta)
            item["vector_rank"] = vec_rank
            if i < len(vec_dists) and vec_dists[i] is not None:
                item["vector_distance"] = float(vec_dists[i])
            item["score"] += vector_weight / (rrf_k + vec_rank)

        for rank, (_bm25_score, src, local_idx, _matched) in enumerate(bm25_global_hits, start=1):
            src_idx = self._bm25_cache[src]
            doc_id = src_idx["ids"][local_idx]
            item = _ensure_candidate(doc_id, src_idx["documents"][local_idx], src_idx["metadatas"][local_idx])
            item["bm25_rank"] = rank
            item["score"] += bm25_weight / (rrf_k + rank)

        page_match = _PAGE_REFERENCE_RE.search(query)
        if page_match:
            requested_page = int(page_match.group(1))
            page_boost = 2.0 / (rrf_k + 1)
            for item in id_to_item.values():
                if item["score"] > 0.0 and isinstance(item["metadata"], dict) and item["metadata"].get("page") == requested_page:
                    item["score"] += page_boost

        candidates = [item for item in id_to_item.values() if item["score"] > 0.0]
        candidates.sort(
            key=lambda x: (
                x["score"],
                1 if x["bm25_rank"] is not None else 0,
                -(x["vector_rank"] or 9999),
            ),
            reverse=True,
        )

        # Deduplicate identical chunk content while preserving highest-scoring authorized attribution,
        # and apply a soft per-source diversity cap first so multi-doc answers surface multiple docs.
        selected: List[Dict[str, Any]] = []
        used_chars = 0
        seen_ids = set()
        seen_norm_texts = set()
        source_counts: Dict[str, int] = {}
        deferred: List[Dict[str, Any]] = []
        enforce_diversity = len({(c["metadata"] or {}).get("source") for c in candidates}) > 1 and max_per_source > 0

        for item in candidates:
            if len(selected) >= top_k:
                break
            doc_id = item["id"]
            if doc_id in seen_ids:
                continue
            norm_text = " ".join((item["document"] or "").split()).lower()
            if norm_text and norm_text in seen_norm_texts:
                continue
            doc_len = len(item["document"] or "")
            if used_chars + doc_len > max_context_chars:
                continue

            src = (item["metadata"] or {}).get("source", "")
            if enforce_diversity and source_counts.get(src, 0) >= max_per_source:
                deferred.append(item)
                continue

            seen_ids.add(doc_id)
            if norm_text:
                seen_norm_texts.add(norm_text)
            source_counts[src] = source_counts.get(src, 0) + 1
            selected.append(item)
            used_chars += doc_len

        # Fill remaining slots if diversity cap left budget unused on single-document multi-page queries.
        for item in deferred:
            if len(selected) >= top_k:
                break
            doc_id = item["id"]
            if doc_id in seen_ids:
                continue
            norm_text = " ".join((item["document"] or "").split()).lower()
            if norm_text and norm_text in seen_norm_texts:
                continue
            doc_len = len(item["document"] or "")
            if used_chars + doc_len > max_context_chars:
                continue
            seen_ids.add(doc_id)
            if norm_text:
                seen_norm_texts.add(norm_text)
            selected.append(item)
            used_chars += doc_len

        timings["rrf_fusion"] = time.perf_counter() - rrf_start
        timings["chromadb_retrieval"] = time.perf_counter() - retrieval_start
        return selected, timings
