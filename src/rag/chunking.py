"""分块：按块内滑动窗口切分，保留 doc/page/heading 元数据与字符偏移。"""

from __future__ import annotations

import hashlib

from src.rag.config import CHUNK_OVERLAP, CHUNK_SIZE
from src.rag.schema import Block, Chunk, ParsedDocument

SENTENCE_ENDINGS = "。！？；\n"


def _chunk_id(doc_id: str, block_index: int, part: int) -> str:
    return f"{doc_id}-b{block_index}-c{part}"


def _find_cut(text: str, start: int, size: int) -> int:
    """在窗口末段找一个句末标点，避免把一句话切断。"""
    limit = min(len(text), start + size)
    if limit >= len(text):
        return limit
    search_from = start + int(size * 0.6)
    for position in range(limit, max(search_from, start), -1):
        if text[position - 1] in SENTENCE_ENDINGS:
            return position
    return limit


def chunk_block(
    doc: ParsedDocument,
    block: Block,
    block_index: int,
    size: int = CHUNK_SIZE,
    overlap: int = CHUNK_OVERLAP,
) -> list[Chunk]:
    """把单个 block 切成若干块；块不跨 page/heading，保证来源准确。"""
    if size <= 0:
        raise ValueError("chunk size 必须为正整数")
    if overlap < 0 or overlap >= size:
        raise ValueError("overlap 必须满足 0 <= overlap < size")

    text = block.text.strip()
    if not text:
        return []

    chunks: list[Chunk] = []
    start = 0
    part = 0
    while start < len(text):
        end = _find_cut(text, start, size)
        piece = text[start:end].strip()
        if piece:
            chunks.append(
                Chunk(
                    chunk_id=_chunk_id(doc.doc_id, block_index, part),
                    doc_id=doc.doc_id,
                    source=doc.filename,
                    text=piece,
                    start=start,
                    end=end,
                    sha256=hashlib.sha256(piece.encode("utf-8")).hexdigest(),
                    page=block.page,
                    heading=block.heading,
                )
            )
            part += 1
        if end >= len(text):
            break
        start = max(end - overlap, start + 1)
    return chunks


def chunk_document(
    doc: ParsedDocument,
    size: int = CHUNK_SIZE,
    overlap: int = CHUNK_OVERLAP,
) -> list[Chunk]:
    """对一个文档的全部 block 分块。"""
    chunks: list[Chunk] = []
    for index, block in enumerate(doc.blocks):
        chunks.extend(chunk_block(doc, block, index, size, overlap))
    return chunks


def chunk_documents(
    documents: list[ParsedDocument],
    size: int = CHUNK_SIZE,
    overlap: int = CHUNK_OVERLAP,
) -> list[Chunk]:
    chunks: list[Chunk] = []
    for document in documents:
        chunks.extend(chunk_document(document, size, overlap))
    return chunks
