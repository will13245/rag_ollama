"""pytest 共享 fixture。"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.rag.chunking import chunk_documents  # noqa: E402
from src.rag.config import DOCS_DIR, EVAL_DIR  # noqa: E402
from src.rag.embedding import HashingEmbedder  # noqa: E402
from src.rag.eval import load_questions, resolve_gold_chunks  # noqa: E402
from src.rag.generator import EvidenceGenerator  # noqa: E402
from src.rag.index import VectorIndex  # noqa: E402
from src.rag.loaders import scan_documents  # noqa: E402
from src.rag.pipeline import RAGPipeline  # noqa: E402
from src.rag.retriever import Retriever  # noqa: E402


@pytest.fixture(scope="session")
def embedder() -> HashingEmbedder:
    """离线哈希嵌入，保证测试不依赖 Ollama。"""
    return HashingEmbedder()


@pytest.fixture(scope="session")
def documents():
    docs, _duplicates, _failures = scan_documents(DOCS_DIR)
    return docs


@pytest.fixture(scope="session")
def chunks(documents):
    return chunk_documents(documents)


@pytest.fixture(scope="session")
def index(chunks, embedder):
    return VectorIndex.build(chunks, embedder)


@pytest.fixture(scope="session")
def retriever(index, embedder):
    # 阈值交给 embedder 的标定值，避免用 BGE 的尺度衡量哈希嵌入
    return Retriever(index=index, embedder=embedder, top_k=4)


@pytest.fixture(scope="session")
def pipeline(retriever):
    return RAGPipeline(retriever=retriever, generator=EvidenceGenerator())


@pytest.fixture(scope="session")
def questions():
    return load_questions(EVAL_DIR / "questions.json")


@pytest.fixture(scope="session")
def gold_map(questions, chunks):
    return resolve_gold_chunks(questions, chunks)


@pytest.fixture(scope="session")
def retrieval_report(retriever, questions, gold_map):
    from src.rag.eval import evaluate_retrieval

    return evaluate_retrieval(retriever, questions, gold_map)
