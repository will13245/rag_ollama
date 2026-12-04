"""全局配置：路径、分块参数、检索参数、Ollama 模型。"""

from __future__ import annotations

import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = PROJECT_ROOT / "data"
DOCS_DIR = DATA_DIR / "docs"
EVAL_DIR = DATA_DIR / "eval"

STORAGE_DIR = PROJECT_ROOT / "storage"
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
ARTIFACTS_EVAL_DIR = ARTIFACTS_DIR / "eval"
ARTIFACTS_TESTS_DIR = ARTIFACTS_DIR / "tests"

INDEX_PATH = STORAGE_DIR / "index.faiss"
VECTORS_PATH = STORAGE_DIR / "vectors.npy"
CHUNKS_PATH = STORAGE_DIR / "chunks.json"
MANIFEST_PATH = STORAGE_DIR / "manifest.json"

# ---- 分块 ----
CHUNK_SIZE = int(os.getenv("RAG_CHUNK_SIZE", "400"))
CHUNK_OVERLAP = int(os.getenv("RAG_CHUNK_OVERLAP", "80"))

# ---- 检索 ----
TOP_K = int(os.getenv("RAG_TOP_K", "4"))
SEARCH_POOL = int(os.getenv("RAG_SEARCH_POOL", "20"))
MIN_SCORE = float(os.getenv("RAG_MIN_SCORE", "0.64"))

# bge-small-zh 类模型需要查询指令；bge-m3 不需要，默认留空。
QUERY_PREFIX = os.getenv("RAG_QUERY_PREFIX", "")

# ---- Ollama ----
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://127.0.0.1:11434")
EMBED_MODEL = os.getenv("RAG_EMBED_MODEL", "bge-m3")
GEN_MODEL = os.getenv("RAG_GEN_MODEL", "deepseek-r1:1.5b")
GEN_MAX_TOKENS = int(os.getenv("RAG_GEN_MAX_TOKENS", "1024"))
GEN_TEMPERATURE = float(os.getenv("RAG_GEN_TEMPERATURE", "0.0"))
# 小模型容易陷入重复循环，用重复惩罚抑制（实测 1.05 可消除 q07 的循环且不误拒）。
GEN_REPEAT_PENALTY = float(os.getenv("RAG_GEN_REPEAT_PENALTY", "1.05"))
OLLAMA_TIMEOUT = float(os.getenv("RAG_OLLAMA_TIMEOUT", "300"))

# ---- 文档 ----
SUPPORTED_SUFFIXES = {".txt", ".md", ".pdf"}
MAX_DOC_BYTES = 5 * 1024 * 1024
MIN_DOC_CHARS = 20

# 离线兜底嵌入维度（仅在 Ollama 不可用时用于单元测试）
HASH_DIM = int(os.getenv("RAG_HASH_DIM", "512"))

REFUSAL_TEXT = "证据不足，无法回答。"
