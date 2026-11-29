"""Embedding 后端：Ollama（主）与字符 n-gram 哈希（离线兜底）。"""

from __future__ import annotations

import hashlib
import json
import urllib.error
import urllib.request

import numpy as np

from src.rag.config import EMBED_MODEL, HASH_DIM, OLLAMA_BASE_URL, OLLAMA_TIMEOUT


class EmbeddingError(Exception):
    """Embedding 服务不可用或返回异常。"""


def l2_normalize(matrix: np.ndarray) -> np.ndarray:
    """按行做 L2 归一化，保证内积等于余弦相似度。"""
    array = np.asarray(matrix, dtype="float32")
    if array.ndim == 1:
        array = array.reshape(1, -1)
    norms = np.linalg.norm(array, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return array / norms


class BaseEmbedder:
    """Embedding 接口。"""

    name: str = "base"
    offline: bool = False
    # 不同嵌入模型的相似度分布不同，阈值需分别标定。
    default_min_score: float = 0.35

    def embed(self, texts: list[str]) -> np.ndarray:  # pragma: no cover - 抽象
        raise NotImplementedError

    def embed_one(self, text: str) -> np.ndarray:
        return self.embed([text])[0]


class OllamaEmbedder(BaseEmbedder):
    """调用 Ollama /api/embed 获取向量。"""

    # bge-m3 的余弦相似度偏高；0.64 由开发集 q01-q10 标定，
    # 详见 artifacts/eval/threshold_calibration_ollama.json。
    default_min_score: float = 0.64

    def __init__(
        self,
        model: str = EMBED_MODEL,
        base_url: str = OLLAMA_BASE_URL,
        timeout: float = OLLAMA_TIMEOUT,
        batch_size: int = 16,
    ) -> None:
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self.batch_size = batch_size
        self.name = f"ollama:{model}"

    @staticmethod
    def health(base_url: str = OLLAMA_BASE_URL, timeout: float = 3.0) -> bool:
        try:
            with urllib.request.urlopen(f"{base_url.rstrip('/')}/api/tags", timeout=timeout):
                return True
        except Exception:
            return False

    def _request(self, texts: list[str]) -> np.ndarray:
        payload = json.dumps({"model": self.model, "input": texts}).encode("utf-8")
        request = urllib.request.Request(
            f"{self.base_url}/api/embed",
            data=payload,
            headers={"Content-Type": "application/json"},
        )
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                data = json.loads(response.read().decode("utf-8"))
        except urllib.error.URLError as exc:
            raise EmbeddingError(
                f"无法连接 Ollama（{self.base_url}），请确认 ollama serve 已启动"
            ) from exc
        except Exception as exc:
            raise EmbeddingError(f"Ollama embedding 调用失败：{exc}") from exc

        embeddings = data.get("embeddings")
        if not embeddings:
            raise EmbeddingError("Ollama 未返回 embeddings，请确认模型已拉取")
        return np.asarray(embeddings, dtype="float32")

    def embed(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, 1), dtype="float32")
        batches: list[np.ndarray] = []
        for start in range(0, len(texts), self.batch_size):
            batches.append(self._request(texts[start : start + self.batch_size]))
        return l2_normalize(np.vstack(batches))


class HashingEmbedder(BaseEmbedder):
    """离线兜底：字符 n-gram 哈希到固定维度。

    仅用于无 Ollama 环境下的单元测试与离线降级演示，检索质量明显弱于 BGE，
    结果必须在界面与报告中明确标注。
    """

    offline = True
    # 字符哈希的余弦相似度整体偏低；0.25 由开发集 q01-q10 标定，
    # 详见 artifacts/eval/threshold_calibration.json。
    default_min_score: float = 0.25

    def __init__(self, dim: int = HASH_DIM) -> None:
        self.dim = dim
        self.name = f"fallback:hashing-char-ngram-{dim}"

    def _bucket(self, gram: str) -> int:
        digest = hashlib.blake2b(gram.encode("utf-8"), digest_size=8).digest()
        return int.from_bytes(digest, "big") % self.dim

    def embed(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim), dtype="float32")
        matrix = np.zeros((len(texts), self.dim), dtype="float32")
        for row, text in enumerate(texts):
            cleaned = "".join(text.lower().split())
            for n, weight in ((2, 1.0), (1, 0.35)):
                for index in range(len(cleaned) - n + 1):
                    matrix[row, self._bucket(cleaned[index : index + n])] += weight
        return l2_normalize(matrix)


def build_embedder(kind: str = "auto", model: str = EMBED_MODEL) -> BaseEmbedder:
    """kind: auto | ollama | hashing。"""
    if kind == "hashing":
        return HashingEmbedder()
    if kind == "ollama":
        return OllamaEmbedder(model=model)
    if OllamaEmbedder.health():
        return OllamaEmbedder(model=model)
    return HashingEmbedder()
