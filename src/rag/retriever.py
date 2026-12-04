"""检索层：查询编码、Top-k、阈值过滤、文档过滤。"""

from __future__ import annotations

from src.rag.config import MIN_SCORE, QUERY_PREFIX, SEARCH_POOL, TOP_K
from src.rag.embedding import BaseEmbedder
from src.rag.index import VectorIndex
from src.rag.schema import Retrieved


class Retriever:
    def __init__(
        self,
        index: VectorIndex,
        embedder: BaseEmbedder,
        top_k: int = TOP_K,
        min_score: float | None = None,
        query_prefix: str = QUERY_PREFIX,
        pool: int = SEARCH_POOL,
    ) -> None:
        self.index = index
        self.embedder = embedder
        self.top_k = top_k
        self.min_score = (
            float(embedder.default_min_score) if min_score is None else float(min_score)
        )
        self.query_prefix = query_prefix
        self.pool = pool

    def _encode_query(self, question: str):
        text = (self.query_prefix + question).strip() if self.query_prefix else question
        return self.embedder.embed_one(text)

    def retrieve(
        self,
        question: str,
        doc_ids: list[str] | None = None,
        top_k: int | None = None,
        min_score: float | None = None,
    ) -> list[Retrieved]:
        """返回按相似度降序、已过滤阈值与文档范围的片段。"""
        limit = int(top_k or self.top_k)
        threshold = self.min_score if min_score is None else float(min_score)
        allowed = set(doc_ids) if doc_ids else None

        pool = max(self.pool, limit * 4)
        query_vector = self._encode_query(question)
        pairs = self.index.search(query_vector, pool)

        results: list[Retrieved] = []
        for position, score in pairs:
            if score < threshold:
                continue
            chunk = self.index.chunks[position]
            if allowed is not None and chunk.doc_id not in allowed:
                continue
            results.append(Retrieved(chunk=chunk, score=score))
            if len(results) >= limit:
                break
        return results

    def score_all(self, question: str) -> list[tuple[str, float]]:
        """调试/评测用：返回全部块的 (chunk_id, score)。"""
        query_vector = self._encode_query(question)
        pairs = self.index.search(query_vector, self.index.size)
        return [(self.index.chunks[i].chunk_id, s) for i, s in pairs]
