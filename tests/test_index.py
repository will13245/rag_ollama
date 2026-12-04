"""索引与分块测试（对应 PDF：索引测试 ≥5 项）。"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from src.rag.chunking import chunk_block
from src.rag.index import VectorIndex, VectorIndexError
from src.rag.schema import Block, ParsedDocument


def _paths(tmp_path: Path) -> dict[str, Path]:
    return {
        "index_path": tmp_path / "index.faiss",
        "vectors_path": tmp_path / "vectors.npy",
        "chunks_path": tmp_path / "chunks.json",
        "manifest_path": tmp_path / "manifest.json",
    }


def test_build_chunk_and_vector_counts_match(chunks, index):
    assert index.size == len(chunks)
    assert len(index.vectors) == len(chunks)
    assert index.dim > 0


def test_chunk_metadata_is_preserved(chunks):
    for chunk in chunks:
        assert chunk.doc_id
        assert chunk.source.endswith((".md", ".txt", ".pdf"))
        assert chunk.text.strip()
        assert chunk.start >= 0 and chunk.end > chunk.start
        assert len(chunk.sha256) == 64
        assert chunk.locate()


def test_save_and_load_roundtrip(chunks, index, embedder, tmp_path):
    paths = _paths(tmp_path)
    manifest = index.save(**paths)

    assert manifest["chunk_count"] == len(chunks)
    assert paths["vectors_path"].exists()
    assert paths["manifest_path"].exists()

    loaded = VectorIndex.load(**paths, expected_embedder=embedder.name)

    assert loaded.size == index.size
    assert loaded.embedder_name == index.embedder_name
    assert np.allclose(loaded.vectors, index.vectors)


def test_search_returns_sorted_top_k(index, embedder):
    query = embedder.embed_one("本科生一次最多可以借多少册图书？")
    pairs = index.search(query, 5)

    assert len(pairs) == 5
    scores = [score for _, score in pairs]
    assert scores == sorted(scores, reverse=True)
    assert all(0 <= position < index.size for position, _ in pairs)


def test_load_detects_chunk_count_mismatch(chunks, index, embedder, tmp_path):
    paths = _paths(tmp_path)
    index.save(**paths)

    payload = json.loads(paths["chunks_path"].read_text(encoding="utf-8"))
    payload = payload[:-1]
    paths["chunks_path"].write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    with pytest.raises(VectorIndexError):
        VectorIndex.load(**paths, expected_embedder=embedder.name)


def test_load_detects_dim_mismatch(index, embedder, tmp_path):
    paths = _paths(tmp_path)
    index.save(**paths)

    manifest = json.loads(paths["manifest_path"].read_text(encoding="utf-8"))
    manifest["dim"] = int(manifest["dim"]) + 7
    paths["manifest_path"].write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    with pytest.raises(VectorIndexError):
        VectorIndex.load(**paths, expected_embedder=embedder.name)


def test_load_rejects_embedder_mismatch(index, tmp_path):
    paths = _paths(tmp_path)
    index.save(**paths)

    with pytest.raises(VectorIndexError):
        VectorIndex.load(**paths, expected_embedder="ollama:bge-m3")


def test_chunk_block_respects_size_and_overlap():
    document = ParsedDocument(
        doc_id="doc-x",
        filename="demo.md",
        sha256="0" * 64,
        doc_type="markdown",
        blocks=[Block(text="甲" * 1000, page=None, heading="测试")],
    )
    chunks = chunk_block(document, document.blocks[0], 0, size=200, overlap=50)

    assert len(chunks) > 1
    assert all(len(chunk.text) <= 200 for chunk in chunks)
    assert all(chunk.heading == "测试" for chunk in chunks)
    assert [chunk.chunk_id for chunk in chunks] == sorted(
        [chunk.chunk_id for chunk in chunks]
    )
