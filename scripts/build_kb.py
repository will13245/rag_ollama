"""构建知识库索引：扫描 data/docs → 解析 → 分块 → 嵌入 → FAISS → 保存。

用法：
    python -m scripts.build_kb
    python -m scripts.build_kb --embedder hashing
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.rag.chunking import chunk_documents
from src.rag.config import CHUNK_OVERLAP, CHUNK_SIZE, DOCS_DIR
from src.rag.embedding import build_embedder
from src.rag.index import VectorIndex
from src.rag.loaders import scan_documents


def main() -> int:
    parser = argparse.ArgumentParser(description="构建 RAG 知识库索引")
    parser.add_argument("--docs", default=str(DOCS_DIR), help="文档目录")
    parser.add_argument(
        "--embedder", default="auto", choices=["auto", "ollama", "hashing"],
        help="嵌入后端：auto 优先 Ollama，不可用时降级为 hashing",
    )
    parser.add_argument("--chunk-size", type=int, default=CHUNK_SIZE)
    parser.add_argument("--overlap", type=int, default=CHUNK_OVERLAP)
    args = parser.parse_args()

    documents, duplicates, failures = scan_documents(Path(args.docs))
    if not documents:
        print("没有可用文档，请检查 data/docs。")
        return 1

    for item in duplicates:
        print(f"[跳过重复] {item['file']}（与 {item['duplicate_of']} 内容相同）")
    for item in failures:
        print(f"[解析失败] {item['file']}：{item['reason']}")

    chunks = chunk_documents(documents, args.chunk_size, args.overlap)
    print(f"文档 {len(documents)} 个，块 {len(chunks)} 个，chunk_size={args.chunk_size}, overlap={args.overlap}")

    embedder = build_embedder(args.embedder)
    print(f"嵌入后端：{embedder.name}")
    index = VectorIndex.build(chunks, embedder)
    manifest = index.save()

    print(json.dumps(manifest, ensure_ascii=False, indent=2))
    print(f"索引已保存：{ROOT / 'storage'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
