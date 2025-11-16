# app/retrieval/hybrid_search.py
from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple
import hashlib
import math

from opensearchpy import OpenSearch
from app.utils.logger import get_logger

logger = get_logger("app.retrieval.hybrid_search")


class HybridSearcher:
    """
    Hybrid search over OpenSearch:
      - Vector (kNN on content_vector)
      - Keyword (BM25 on content + metadata.section_header)
      - Merge with alpha ∈ [0,1] -> hybrid_score

    Returns schema (per hit):
      {
        "id": str,
        "title": str,
        "content": str,
        "snippet": Optional[str],
        "province": Optional[str],
        "category": Optional[str],
        "url": Optional[str],
        "bm25_score": Optional[float],
        "vector_score": Optional[float],
        "hybrid_score": Optional[float],
        "metadata": dict
      }
    """

    def __init__(
        self,
        host: str = "localhost",
        port: int = 9200,
        index_name: str = "thai_tourism_full",
        timeout: int = 30,
        use_ssl: bool = False,
        verify_certs: bool = False,
    ):
        self.client = OpenSearch(
            hosts=[{"host": host, "port": port}],
            http_compress=True,
            timeout=timeout,
            use_ssl=use_ssl,
            verify_certs=verify_certs,
        )
        self.index = index_name
        logger.info(f"HybridSearcher initialized: {host}:{port}, index={index_name}")

    # ---------------------------
    # Public API
    # ---------------------------
    def search(
        self,
        query: str,
        top_k: int = 10,
        alpha: float = 0.5,
        filters: Optional[Dict[str, Any]] = None,
        query_embedding: Optional[List[float]] = None,
    ) -> Dict[str, Any]:
        """
        Run hybrid search. If either branch fails, fallback to the other.
        alpha=1 -> vector only; alpha=0 -> keyword only
        """
        q = (query or "").strip()
        if not q:
            return {"results": [], "total": 0}

        logger.info("Hybrid search with alpha=%.2f", alpha)

        vec_hits: List[Dict[str, Any]] = []
        kw_hits: List[Dict[str, Any]] = []

        # Vector search
        if alpha > 0:
            try:
                vec_hits = self._vector_search(q, top_k, query_embedding)
                logger.info("Vector search returned %d results", len(vec_hits))
            except Exception as e:
                logger.error("Vector search error: %s", e)
                vec_hits = []

        # Keyword search
        if alpha < 1:
            try:
                kw_hits = self._keyword_search(q, top_k, filters)
                logger.info("Keyword search returned %d results", len(kw_hits))
            except Exception as e:
                logger.error("Keyword search error: %s", e)
                kw_hits = []

        # Merge
        results = self._merge_results(vec_hits, kw_hits, alpha, top_k)
        return {"results": results[:top_k], "total": len(results)}
   # --- Backward-compatible alias (for old SearchPipeline) ---
    def hybrid_search(self, *args, **kwargs):
        """Alias to .search(...) for older callers"""
        return self.search(*args, **kwargs)
    # ---------------------------
    # Internal: Vector search
    # ---------------------------
    def _vector_search(
        self,
        query: str,
        top_k: int,
        query_embedding: Optional[List[float]] = None,
    ) -> List[Dict[str, Any]]:
        """
        kNN search on content_vector. If no embedding provided, rely on
        OpenSearch knn script fields that accept vector via body (supported in recent builds).
        For simplicity, assume external embedder is used upstream; otherwise
        vector search may not run.
        """
        if query_embedding is None:
            # If you need to embed here, wire your embedder and set query_embedding
            # to avoid depending on server-side.
            raise RuntimeError("query_embedding is required for vector search in this build")

        body = {
            "size": top_k,
            "query": {
                "knn": {
                    "content_vector": {
                        "vector": query_embedding,
                        "k": top_k
                    }
                }
            },
            "_source": {"excludes": ["content_vector"]},
        }
        resp = self.client.search(index=self.index, body=body)
        hits = resp.get("hits", {}).get("hits", []) or []
        return self._parse_hits(hits, tag_vector=True)

    # ---------------------------
    # Internal: Keyword search
    # ---------------------------
    def _keyword_search(
        self,
        query: str,
        top_k: int,
        filters: Optional[Dict[str, Any]] = None,
    ) -> List[Dict[str, Any]]:
        must: List[Dict[str, Any]] = [
            {
                "multi_match": {
                    "query": query,
                    "fields": [
                        "content^1.0",
                        "metadata.section_header^2.0",
                        "metadata.poi_name^2.0",
                        "metadata.address^0.5",
                    ],
                    "type": "best_fields",
                    "operator": "or",
                }
            }
        ]

        # Optional term filters (keyword fields only)
        if filters:
            for k, v in (filters or {}).items():
                if v is None:
                    continue
                must.append({"term": {f"metadata.{k}.keyword": v}})

        body = {
            "size": top_k,
            "query": {"bool": {"must": must}},
            "_source": {"excludes": ["content_vector"]},
        }
        resp = self.client.search(index=self.index, body=body)
        hits = resp.get("hits", {}).get("hits", []) or []
        return self._parse_hits(hits, tag_keyword=True)

    # ---------------------------
    # Merge & scoring
    # ---------------------------
    def _merge_results(
        self,
        vec_hits: List[Dict[str, Any]],
        kw_hits: List[Dict[str, Any]],
        alpha: float,
        top_k: int,
    ) -> List[Dict[str, Any]]:
        # Index by id for dedup
        by_id: Dict[str, Dict[str, Any]] = {}

        # Normalize helpers
        def collect(scores: List[Optional[float]]) -> Tuple[float, float]:
            vals = [s for s in scores if isinstance(s, (int, float))]
            if not vals:
                return (0.0, 0.0)
            return (min(vals), max(vals))

        # Put vector hits
        for i, h in enumerate(vec_hits):
            rid = h.get("id") or h.get("chunk_id")
            if not rid:
                continue
            by_id[rid] = dict(h)

        # Merge keyword hits
        for i, h in enumerate(kw_hits):
            rid = h.get("id") or h.get("chunk_id")
            if not rid:
                continue
            if rid in by_id:
                # fill missing fields
                for k, v in h.items():
                    if by_id[rid].get(k) in (None, "", []) and v not in (None, "", []):
                        by_id[rid][k] = v
            else:
                by_id[rid] = dict(h)

        items = list(by_id.values())

        # collect score ranges
        vec_scores = [h.get("vector_score") for h in items]
        kw_scores = [h.get("bm25_score") for h in items]
        v_min, v_max = collect(vec_scores)
        k_min, k_max = collect(kw_scores)

        def norm(x: Optional[float], lo: float, hi: float) -> float:
            if not isinstance(x, (int, float)):
                return 0.0
            if hi <= lo:
                return 0.0
            return (float(x) - lo) / (hi - lo)

        # compute hybrid_score
        for h in items:
            nv = norm(h.get("vector_score"), v_min, v_max) if alpha > 0 else 0.0
            nk = norm(h.get("bm25_score"), k_min, k_max) if alpha < 1 else 0.0
            h["hybrid_score"] = alpha * nv + (1.0 - alpha) * nk

        # sort by hybrid_score desc (fallback bm25/vector if hybrid==0)
        items.sort(
            key=lambda x: (
                x.get("hybrid_score") or 0.0,
                x.get("bm25_score") or 0.0,
                x.get("vector_score") or 0.0,
            ),
            reverse=True,
        )
        return items[:top_k]

    # ---------------------------
    # Hit parsing
    # ---------------------------
    def _parse_hits(self, hits: List[Dict[str, Any]], tag_vector: bool = False, tag_keyword: bool = False) -> List[Dict[str, Any]]:
        results: List[Dict[str, Any]] = []
        for h in hits:
            src = h.get("_source", {}) or {}

            def pick(obj: Dict[str, Any], paths: List[Tuple[str, ...]], default=None):
                for p in paths:
                    try:
                        v = obj
                        for key in p:
                            v = v[key]
                        if v is not None and v != "":
                            return v
                    except Exception:
                        continue
                return default

            # --- id (สำคัญมาก) ---
            rid = h.get("_id") or src.get("chunk_id")
            if not rid:
                rid = hashlib.md5(
                    (str(src.get("content", ""))[:128] + str(src.get("metadata", {})))
                    .encode("utf-8")
                ).hexdigest()

            # --- title / metadata ---
            title = pick(
                src,
                [
                    ("title",),
                    ("metadata", "section_header"),
                    ("metadata", "title"),
                    ("snippet",),
                    ("content",),
                ],
            )

            province = pick(src, [("province",), ("metadata", "province")])
            category = pick(src, [("category",), ("metadata", "category")])
            url = pick(
                src,
                [("url",), ("metadata", "url"), ("link",), ("metadata", "link")],
            )

            # --- content (fallback หลายคีย์) ---
            content = pick(
                src,
                [
                    ("content",),
                    ("text",),
                    ("body",),
                    ("metadata", "content"),
                    ("metadata", "text"),
                ],
                default="",
            )

            snippet = pick(src, [("snippet",)], default=None)
            if not snippet and isinstance(content, str) and content:
                snippet = content[:200]

            if not title:
                if isinstance(snippet, str) and snippet:
                    title = (snippet[:60] + "…")
                else:
                    title = "ไม่ทราบชื่อ"

            # --- scores ---
            bm25 = h.get("_score")
            vec = None
            if tag_vector:
                # Some servers put the knn score in _score as well. Keep bm25 in bm25_score,
                # mark vector_score same as _score when vector branch is used.
                vec = bm25

            res = {
                "id": rid,
                "title": title,
                "content": content or snippet or "",
                "snippet": snippet,
                "province": province,
                "category": category,
                "url": url,
                "bm25_score": bm25 if tag_keyword else (bm25 if not tag_vector else None),
                "vector_score": vec,
                "metadata": src.get("metadata", {}) or {},
            }
            # If this came from keyword branch, ensure bm25_score is present
            if tag_keyword and res["bm25_score"] is None:
                res["bm25_score"] = bm25
            results.append(res)
        return results


__all__ = ["HybridSearcher"]
