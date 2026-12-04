"""FAISS 向量索引：构建、原子保存、加载校验、检索。

FAISS 不可用时自动降级为 NumPy 精确余弦检索（课程规模数据可直接用），
并在 manifest 中记录 backend 以示区别。
"""

from __future__ import annotations

import hashlib
import json
import os
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from src.rag.config import (
    CHUNK_OVERLAP,
    CHUNK_SIZE,
    CHUNKS_PATH,
    INDEX_PATH,
    MANIFEST_PATH,
    VECTORS_PATH,
)
from src.rag.embedding import BaseEmbedder
from src.rag.schema import Chunk

try:  # pragma: no cover - 取决于环境
    import faiss

    FAISS_AVAILABLE = True
except Exception:  # pragma: no cover
    faiss = None
    FAISS_AVAILABLE = False


class VectorIndexError(Exception):
    """索引与元数据不一致或文件损坏。"""


def _atomic_write_bytes(path: Path, writer) -> None:
    """先写临时文件再替换，避免中断产生半截文件。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + ".tmp")
    writer(temp)
    os.replace(temp, path)


class VectorIndex:
    def __init__(
        self,
        chunks: list[Chunk],
        vectors: np.ndarray,
        embedder_name: str,
        backend: str,
    ) -> None:
        if len(chunks) != len(vectors):
            raise VectorIndexError(
                f"块数 {len(chunks)} 与向量数 {len(vectors)} 不一致"
            )
        self.chunks = chunks
        self.vectors = np.ascontiguousarray(vectors, dtype="float32")
        self.embedder_name = embedder_name
        self.backend = backend
        self.dim = int(self.vectors.shape[1]) if len(vectors) else 0
        self._faiss_index = None

    # ---- 构建 ----
    @classmethod
    def build(cls, chunks: list[Chunk], embedder: BaseEmbedder) -> "VectorIndex":
        if not chunks:
            raise VectorIndexError("没有可索引的块")
        vectors = embedder.embed([chunk.text for chunk in chunks])
        backend = "faiss" if FAISS_AVAILABLE else "numpy"
        return cls(chunks, vectors, embedder.name, backend)

    def _ensure_faiss(self):
        if not FAISS_AVAILABLE:
            return None
        if self._faiss_index is None:
            index = faiss.IndexFlatIP(self.dim)
            index.add(self.vectors)
            self._faiss_index = index
        return self._faiss_index

    # ---- 保存 ----
    def save(
        self,
        index_path: Path = INDEX_PATH,
        vectors_path: Path = VECTORS_PATH,
        chunks_path: Path = CHUNKS_PATH,
        manifest_path: Path = MANIFEST_PATH,
    ) -> dict:
        def write_vectors(temp: Path) -> None:
            with open(temp, "wb") as handle:
                np.save(handle, self.vectors)

        _atomic_write_bytes(vectors_path, write_vectors)

        if FAISS_AVAILABLE:
            def write_index(temp: Path) -> None:
                faiss.write_index(self._ensure_faiss(), str(temp))

            _atomic_write_bytes(index_path, write_index)
            self.backend = "faiss"
        else:
            self.backend = "numpy"

        chunks_payload = json.dumps(
            [chunk.to_dict() for chunk in self.chunks], ensure_ascii=False, indent=2
        )

        def write_chunks(temp: Path) -> None:
            temp.write_text(chunks_payload, encoding="utf-8")

        _atomic_write_bytes(chunks_path, write_chunks)

        manifest = {
            "embedder": self.embedder_name,
            "dim": self.dim,
            "chunk_count": len(self.chunks),
            "backend": self.backend,
            "chunk_size": CHUNK_SIZE,
            "chunk_overlap": CHUNK_OVERLAP,
            "chunks_sha256": hashlib.sha256(chunks_payload.encode("utf-8")).hexdigest(),
            "created_at": datetime.now(timezone.utc).isoformat(),
        }

        def write_manifest(temp: Path) -> None:
            temp.write_text(
                json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
            )

        _atomic_write_bytes(manifest_path, write_manifest)
        return manifest

    # ---- 加载 ----
    @classmethod
    def load(
        cls,
        index_path: Path = INDEX_PATH,
        vectors_path: Path = VECTORS_PATH,
        chunks_path: Path = CHUNKS_PATH,
        manifest_path: Path = MANIFEST_PATH,
        expected_embedder: str | None = None,
    ) -> "VectorIndex":
        for path in (vectors_path, chunks_path, manifest_path):
            if not path.exists():
                raise VectorIndexError(f"索引文件缺失：{path.name}，请先重建索引")

        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        chunks_payload = chunks_path.read_text(encoding="utf-8")
        chunks = [Chunk.from_dict(item) for item in json.loads(chunks_payload)]

        if manifest.get("chunks_sha256") != hashlib.sha256(
            chunks_payload.encode("utf-8")
        ).hexdigest():
            raise VectorIndexError("chunks.json 与 manifest 校验和不一致，索引可能已损坏")

        with open(vectors_path, "rb") as handle:
            vectors = np.load(handle)

        if len(chunks) != len(vectors):
            raise VectorIndexError(
                f"块数 {len(chunks)} 与向量数 {len(vectors)} 不一致"
            )
        if int(manifest.get("chunk_count", -1)) != len(chunks):
            raise VectorIndexError("manifest 记录块数与实际块数不一致")
        if int(manifest.get("dim", -1)) != int(vectors.shape[1]):
            raise VectorIndexError("manifest 记录维度与向量维度不一致")
        if expected_embedder and manifest.get("embedder") != expected_embedder:
            raise VectorIndexError(
                f"索引由 {manifest.get('embedder')} 建立，与当前 embedder "
                f"{expected_embedder} 不一致，请重建索引"
            )

        backend = manifest.get("backend", "numpy")
        if backend == "faiss" and not FAISS_AVAILABLE:
            backend = "numpy"
        index = cls(chunks, vectors, manifest["embedder"], backend)
        return index

    # ---- 检索 ----
    def search(self, query_vector: np.ndarray, k: int) -> list[tuple[int, float]]:
        if not self.chunks:
            return []
        k = max(1, min(int(k), len(self.chunks)))
        query = np.asarray(query_vector, dtype="float32").reshape(1, -1)

        if self.backend == "faiss" and FAISS_AVAILABLE:
            search_index = self._ensure_faiss()
            scores, indices = search_index.search(query, k)
            pairs = [
                (int(idx), float(score))
                for idx, score in zip(indices[0], scores[0])
                if idx >= 0
            ]
        else:
            scores = (self.vectors @ query.T).ravel()
            order = np.argsort(-scores)[:k]
            pairs = [(int(idx), float(scores[idx])) for idx in order]

        return [(idx, score) for idx, score in pairs]

    @property
    def size(self) -> int:
        return len(self.chunks)
