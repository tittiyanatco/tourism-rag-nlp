# app/retrieval/search_pipeline.py
"""
Complete search pipeline orchestrating all components
- Preprocess & (optionally) expand query
- Embed query (numpy vector)
- Hybrid search (keyword + vector) on OpenSearch
- Optional reranking
- Return a stable response schema for UI/agents
"""

from __future__ import annotations
from typing import List, Dict, Optional, Any

from app.utils.config import settings
from app.utils.logger import get_logger
from app.retrieval.hybrid_search import HybridSearcher
from app.retrieval.reranker import Reranker

# ใช้ของจริงจาก app.query_processor (ที่เราพึ่งเติม process_query + embed ไปแล้ว)
try:
    from app.query_processor import QueryPreprocessor, QueryEmbedder
except ImportError:
    # เผื่อโปรเจ็กต์ใช้ชื่อ QueryProcessor เดิม
    from app.query_processor import QueryProcessor as QueryPreprocessor, QueryEmbedder


class SearchPipeline:
    """End-to-end search pipeline"""

    def __init__(
        self,
        opensearch_host: str = "localhost",
        opensearch_port: int = 9200,
        index_name: str = "thai_tourism_full",
        embedding_model: str = "intfloat/multilingual-e5-base",
        reranker_model: str = "BAAI/bge-reranker-v2-m3",
        use_reranker: bool = False,
        
    ):
        # ✅ instance logger
        self.logger = get_logger("app.retrieval.search_pipeline")

        # --- config ---
        self.opensearch_host = opensearch_host
        self.opensearch_port = opensearch_port
        self.index_name = index_name
        self.embedding_model = embedding_model
        self.reranker_model = reranker_model
        self.use_reranker = use_reranker

        self.logger.info("🚀 Initializing Search Pipeline")

        # --- query utils ---
        self.query_processor = QueryPreprocessor()
        self.query_embedder = QueryEmbedder(
            model_name=embedding_model,
            dim=int(getattr(settings, "embedding_dim", 768)),
        )

        # --- retrieval + reranker ---
        try:
            self.searcher = HybridSearcher(
                host=opensearch_host,
                port=opensearch_port,
                index_name=index_name,
                # บางเวอร์ชันของ HybridSearcher ไม่รองรับ embedding_model - try/except ด้านล่างจะจัดการ
                embedding_model=embedding_model,  # type: ignore
            )
        except TypeError:
            self.searcher = HybridSearcher(
                host=opensearch_host,
                port=opensearch_port,
                index_name=index_name,
            )

        # หมายเหตุ: เวอร์ชัน Reranker ของคุณอาจรับ model_name/หรือรับ model ตรง ๆ
        # บรรทัดนี้คงตามโปรเจ็กต์คุณ (จาก log: "Loading reranker model: BAAI/bge-reranker-v2-m3")
        self.reranker = Reranker(model_name=reranker_model) if use_reranker else None  # type: ignore

        self.logger.info("✅ Search Pipeline ready")

    # ---------------------------------------------------------------------
    # Public API
    # ---------------------------------------------------------------------
    def search(
        self,
        query: str,
        top_k: int = 10,
        alpha: float = 0.5,
        filters: Optional[Dict[str, Any]] = None,
        use_reranker: Optional[bool] = None,
    ) -> Dict[str, Any]:
        """Run a single hybrid search (+ optional rerank)."""

        # กันไว้กรณี instance เก่าที่ไม่มี logger
        if not hasattr(self, "logger") or self.logger is None:
            self.logger = get_logger("app.retrieval.search_pipeline")

        # 1) preprocess/expand
        processed = self.query_processor.process_query(query=query, language="th")
        if isinstance(processed, dict):
            query_text = processed.get("expanded_query") or processed.get("query") or (query or "")
        else:
            query_text = str(processed) if processed else (query or "")

        self.logger.info(f"🔍 Search query: '{query_text}'")

        # 2) hybrid search
        flag_rerank = self.use_reranker if use_reranker is None else bool(use_reranker)
        # ถ้าจะ rerank ให้ดึงมาเผื่อไว้ 2 เท่า
        try:
            top_k_int = int(top_k)
        except Exception:
            top_k_int = 10
        initial_k = max(1, (top_k_int * 2) if flag_rerank else top_k_int)

        # embed (numpy vector → list[float])
        emb = None
        try:
            emb_vec = self.query_embedder.embed([query_text])[0]
            emb = emb_vec.tolist() if hasattr(emb_vec, "tolist") else emb_vec
        except Exception as e:
            self.logger.error(f"Embed error: {e}")
            emb = None

        # เรียก hybrid_search (รองรับทั้ง named/positional signatures)
        try:
            if emb is not None:
                resp = self.searcher.hybrid_search(  # alias -> .search(...)
                    query=query_text,
                    query_embedding=emb,
                    top_k=initial_k,
                    alpha=alpha,
                    filters=filters,
                )
            else:
                resp = self.searcher.hybrid_search(
                    query=query_text,
                    top_k=initial_k,
                    alpha=alpha,
                    filters=filters,
                )
        except TypeError:
            # Fallback: positional signature (กรณีเวอร์ชันเก่า)
            try:
                if emb is not None:
                    resp = self.searcher.hybrid_search(query_text, emb, initial_k, alpha, filters)  # type: ignore
                else:
                    resp = self.searcher.hybrid_search(query_text, initial_k, alpha, filters)  # type: ignore
            except Exception as e:
                self.logger.error(f"Hybrid search error: {e}")
                return {
                    "success": False,
                    "query": query_text,
                    "results": [],
                    "total": 0,
                    "error": str(e),
                    "search_params": {
                        "alpha": alpha,
                        "top_k": top_k_int,
                        "filters": filters,
                        "reranked": False,
                    },
                }

        # รองรับทั้งแบบที่คืน {"results":[...]} หรือคืน list[...] ตรง ๆ
        if isinstance(resp, dict):
            results = resp.get("results") or []
        else:
            results = resp or []

        if not isinstance(results, list):
            results = []

        # 3) rerank (optional)
        reranked = False
        if flag_rerank and self.reranker and results:
            try:
                results = self.reranker.rerank(query_text, results)  # ✅ ส่ง (query, docs)
                reranked = True
            except Exception as e:
                self.logger.error(f"Rerank error: {e}")
                # ถ้าล้ม ให้คงลิสต์เดิม
                reranked = False

        # จำกัดจำนวนผลลัพธ์อย่างปลอดภัย
        results = results[:top_k_int]

        # 4) assemble response
        resp_dict: Dict[str, Any] = {
            "success": True,
            "query": {
                "original": query,
                "processed": query_text,
            },
            "results": results,
            "total": len(results),
            "search_params": {
                "alpha": alpha,
                "top_k": top_k_int,
                "filters": filters,
                "reranked": reranked,
            },
        }

        self.logger.info(f"✅ Search complete: {len(results)} results")
        return resp_dict

    def batch_search(
        self,
        queries: List[str],
        top_k: int = 10,
        alpha: float = 0.7,
        filters: Optional[Dict[str, Any]] = None,
    ) -> List[Dict[str, Any]]:
        """Execute batch search for multiple queries"""
        self.logger.info(f"📦 Batch search for {len(queries)} queries")
        out: List[Dict[str, Any]] = []
        for q in queries:
            out.append(self.search(query=q, top_k=top_k, alpha=alpha, filters=filters))
        self.logger.info("✅ Batch search complete")
        return out

    def format_results(
        self,
        search_response: Dict[str, Any],
        include_scores: bool = True,
        max_content_length: int = 200,
    ) -> str:
        """Format search results for display (text)"""
        parts: List[str] = []
        q_block = search_response.get("query", {})
        if isinstance(q_block, dict):
            parts.append(f"Query: {q_block.get('original', '')}")
        else:
            parts.append(f"Query: {q_block}")
        parts.append(f"Found {search_response.get('total', 0)} results\n")

        for i, r in enumerate(search_response.get("results", []), 1):
            parts.append(f"{i}. {r.get('province', 'Unknown')} - {r.get('category', 'N/A')}")
            content = r.get("content", "")
            if isinstance(content, str) and len(content) > max_content_length:
                content = content[:max_content_length] + "..."
            parts.append(f"   {content}")

            if include_scores:
                if "rerank_score" in r and isinstance(r["rerank_score"], (int, float)):
                    parts.append(f"   Rerank: {r['rerank_score']:.3f}")
                if "hybrid_score" in r and isinstance(r["hybrid_score"], (int, float)):
                    parts.append(f"   Hybrid: {r['hybrid_score']:.3f}")
            parts.append("")
        return "\n".join(parts)


__all__ = ["SearchPipeline"]
