# app/query_processor.py
"""
Query processing and optimization
- Thai-aware normalization + light expansion
- Embedder with e5 'query: ' prefix (auto)
- Backward-compatible API (process_query, embed_query(s), embed)
"""
from __future__ import annotations
from typing import List, Dict, Optional
import re
import numpy as np

from sentence_transformers import SentenceTransformer
from app.utils.logger import get_logger

logger = get_logger("app.query_processor")

# (optional) PyThaiNLP — ถ้าไม่มี ก็ทำงานต่อได้
try:
    from pythainlp import word_tokenize
except Exception:
    word_tokenize = None
try:
    from pythainlp.spell import correct
except Exception:
    correct = None


# -----------------------------
# Query Preprocessor
# -----------------------------
class QueryPreprocessor:
    """
    Preprocess and expand queries for better recall.
    มีเมธอด process_query(...) ตามที่ SearchPipeline เรียกใช้
    """
    def __init__(self, language: str = "th"):
        self.language = language

        # Synonyms (เติมได้ตามโดเมน)
        self.synonyms = {
            "วัด": ["วัด", "วัดสวย", "พระอาราม", "temple"],
            "ชายหาด": ["ชายหาด", "หาด", "ทะเล", "beach", "sea"],
            "ภูเขา": ["ภูเขา", "ดอย", "mountain", "เขา"],
            "น้ำตก": ["น้ำตก", "waterfall"],
            "ตลาด": ["ตลาด", "ตลาดน้ำ", "market"],
            "กรุงเทพ": ["กรุงเทพ", "กรุงเทพมหานคร", "Bangkok", "กทม", "กทม."],
            "เชียงใหม่": ["เชียงใหม่", "Chiang Mai", "chiangmai"],
            "ภูเก็ต": ["ภูเก็ต", "Phuket"],
        }

        self.stop_words = {"ที่", "การ", "และ", "คือ", "the", "and", "a", "an"}

    # --- helpers ---
    def _basic_clean(self, text: str) -> str:
        t = (text or "").strip()
        t = re.sub(r"\s+", " ", t)
        # keep Thai/EN/numbers; drop punctuation noise
        t = re.sub(r"[^\u0E00-\u0E7Fa-zA-Z0-9\s]", "", t)
        return t

    def _light_correct(self, text: str) -> str:
        if correct is None:
            return text
        if 2 <= len(text) <= 60 and not re.search(r"https?://|\d", text):
            try:
                return correct(text)
            except Exception:
                return text
        return text

    def _tokenize(self, text: str) -> List[str]:
        if self.language == "th" and word_tokenize:
            try:
                return word_tokenize(text, engine="newmm")
            except Exception:
                return text.split()
        return text.split()

    def expand_query(self, query: str) -> List[str]:
        """ขยาย query เบา ๆ ด้วย synonyms"""
        base = query
        toks = self._tokenize(base)

        variants = [base]
        added = set()
        for tok in toks:
            for key, syns in self.synonyms.items():
                if key in tok and key not in added:
                    variants.extend(syns)
                    added.add(key)

        # de-dup & limit
        out, seen = [], set()
        for s in variants:
            s = s.strip()
            if s and s not in seen:
                out.append(s)
                seen.add(s)
        return out[:8]

    def remove_stopwords(self, query: str) -> str:
        toks = self._tokenize(query)
        toks = [t for t in toks if t not in self.stop_words]
        return " ".join(toks)

    # --- PUBLIC API used by SearchPipeline ---
    def process_query(
        self,
        query: str,
        expand: bool = True,
        correct_spell: bool = True,
        language: Optional[str] = None,
    ) -> Dict[str, str]:
        """
        คืน dict ที่มี key อย่างน้อย: 'query' (cleaned) และ 'expanded_query' (optional)
        ให้เข้ากันได้กับหลายเวอร์ชันของ SearchPipeline
        """
        if language:
            self.language = language

        logger.info(f"Processing query: {query}")
        cleaned = self._basic_clean(query)
        if correct_spell:
            cleaned = self._light_correct(cleaned)

        # ลบ stop words เบา ๆ (เลือกได้)
        cleaned = self.remove_stopwords(cleaned)

        expanded_str = None
        if expand:
            variants = self.expand_query(cleaned)
            # รวมเป็นสตริง space-joined เพื่อให้ BM25 เห็นหลายเทอม
            expanded_str = " ".join(variants)

        out: Dict[str, str] = {
            "original": query,
            "query": cleaned,                 # ให้ pipeline อ่านได้
        }
        if expanded_str:
            out["expanded_query"] = expanded_str

        logger.info(
            "Processed query -> cleaned='%s'%s",
            cleaned,
            f", expanded='{expanded_str}'" if expanded_str else ""
        )
        return out


# -----------------------------
# Query Embedder
# -----------------------------
class QueryEmbedder:
    """
    SentenceTransformer embedder
    - เติม prefix 'query: ' อัตโนมัติเมื่อใช้ e5
    - รองรับ API ทั้ง embed_query, embed_queries และ embed([...])
    - ยอมรับ dim/embedding_dim/**kwargs เพื่อเข้ากันได้กับ caller เดิม
    """
    def __init__(
        self,
        model_name: str = "intfloat/multilingual-e5-base",
        normalize: bool = True,
        embedding_dim: Optional[int] = None,
        dim: Optional[int] = None,
        **kwargs,
    ):
        self.model_name = model_name
        self.normalize = normalize

        logger.info(f"Loading sentence-transformers model: {model_name}")
        self.model = SentenceTransformer(model_name)
        logger.info("✅ SentenceTransformer loaded successfully")

        try:
            model_dim = self.model.get_sentence_embedding_dimension()
        except Exception:
            model_dim = None
        self.embedding_dim = embedding_dim or dim or model_dim or 768
        logger.info(f"Embedding dimension (configured): {self.embedding_dim}")

    def _needs_e5_prefix(self) -> bool:
        name = (self.model_name or "").lower()
        return ("intfloat/multilingual-e5" in name) or name.endswith("e5-base") or ("e5-" in name)

    def _prefix_queries(self, texts: List[str]) -> List[str]:
        if self._needs_e5_prefix():
            return [f"query: {t}" if isinstance(t, str) else "" for t in texts]
        return texts

    def _maybe_normalize(self, vecs: np.ndarray) -> np.ndarray:
        if not self.normalize:
            return vecs
        norms = np.linalg.norm(vecs, axis=1, keepdims=True)
        norms[norms == 0.0] = 1.0
        return vecs / norms

    # ---- Back-compat methods used by various SearchPipeline versions ----
    def embed_query(self, query: str) -> np.ndarray:
        texts = self._prefix_queries([query])
        vec = self.model.encode(texts, convert_to_numpy=True, show_progress_bar=False)
        vec = self._maybe_normalize(vec)
        return vec[0]

    def embed_queries(self, queries: List[str]) -> np.ndarray:
        texts = self._prefix_queries(queries)
        vecs = self.model.encode(texts, convert_to_numpy=True, show_progress_bar=False)
        vecs = self._maybe_normalize(vecs)
        return vecs

    def embed(self, inputs) -> np.ndarray:
        """
        Wrapper ให้เข้ากันได้กับโค้ดที่เรียก embed([...])[0]
        - ถ้า inputs เป็น string -> คืน (1, dim) np.ndarray
        - ถ้าเป็น list[str] -> คืน (N, dim) np.ndarray
        """
        if isinstance(inputs, str):
            texts = [inputs]
        else:
            texts = list(inputs or [])
        texts = self._prefix_queries(texts)
        vecs = self.model.encode(texts, convert_to_numpy=True, show_progress_bar=False)
        vecs = self._maybe_normalize(vecs)
        return vecs


__all__ = ["QueryPreprocessor", "QueryEmbedder"]
