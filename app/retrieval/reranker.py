# app/retrieval/reranker.py
"""
Reranker module using cross-encoder models
"""
from typing import List, Dict, Any
from app.utils.logger import get_logger

logger = get_logger(__name__)


class Reranker:
    """Cross-encoder reranker for search results"""

    def __init__(self, model_name: str = "BAAI/bge-reranker-v2-m3"):
        self.model_name = model_name
        self.model = None
        logger.info(f"Loading reranker model: {model_name}")

        try:
            from sentence_transformers import CrossEncoder
            self.model = CrossEncoder(model_name)
            logger.info("Reranker model loaded successfully")
        except Exception as e:
            logger.warning(f"Failed to load reranker model: {e}")
            self.model = None

    def rerank(self, query: str, documents: List[Dict[str, Any]], top_k: int = None) -> List[Dict[str, Any]]:
        """
        Rerank documents based on query relevance

        Args:
            query: Search query
            documents: List of document dicts with 'content' field
            top_k: Optional limit on results

        Returns:
            Reranked list of documents with rerank_score added
        """
        if not documents:
            return []

        if self.model is None:
            logger.warning("Reranker model not available, returning original order")
            return documents

        try:
            # Prepare pairs for cross-encoder
            pairs = []
            for doc in documents:
                content = doc.get("content", "")
                if isinstance(content, str):
                    pairs.append([query, content])
                else:
                    pairs.append([query, str(content)])

            # Get scores
            scores = self.model.predict(pairs)

            # Add scores to documents
            for i, doc in enumerate(documents):
                doc["rerank_score"] = float(scores[i])

            # Sort by rerank score (descending)
            reranked = sorted(documents, key=lambda x: x.get("rerank_score", 0), reverse=True)

            if top_k:
                reranked = reranked[:top_k]

            logger.info(f"Reranked {len(reranked)} documents")
            return reranked

        except Exception as e:
            logger.error(f"Reranking failed: {e}")
            return documents


__all__ = ["Reranker"]
