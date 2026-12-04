"""数据结构定义：文档、块、检索结果、回答。"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class Block:
    """解析后的原始段落/页面，保留来源位置。"""

    text: str
    page: int | None = None
    heading: str | None = None


@dataclass
class ParsedDocument:
    """解析结果。"""

    doc_id: str
    filename: str
    sha256: str
    doc_type: str
    blocks: list[Block] = field(default_factory=list)

    @property
    def char_count(self) -> int:
        return sum(len(block.text) for block in self.blocks)


@dataclass
class Chunk:
    """索引单元，携带完整来源元数据。"""

    chunk_id: str
    doc_id: str
    source: str
    text: str
    start: int
    end: int
    sha256: str
    page: int | None = None
    heading: str | None = None

    def locate(self) -> str:
        """人类可读的定位串，例如「library.md 第 2 页」。"""
        if self.page is not None:
            return f"{self.source} 第 {self.page} 页"
        if self.heading:
            return f"{self.source} · {self.heading}"
        return self.source

    def to_dict(self) -> dict[str, Any]:
        return {
            "chunk_id": self.chunk_id,
            "doc_id": self.doc_id,
            "source": self.source,
            "text": self.text,
            "start": self.start,
            "end": self.end,
            "sha256": self.sha256,
            "page": self.page,
            "heading": self.heading,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Chunk":
        return cls(
            chunk_id=data["chunk_id"],
            doc_id=data["doc_id"],
            source=data["source"],
            text=data["text"],
            start=int(data["start"]),
            end=int(data["end"]),
            sha256=data["sha256"],
            page=data.get("page"),
            heading=data.get("heading"),
        )


@dataclass
class Retrieved:
    """一条检索结果。"""

    chunk: Chunk
    score: float


@dataclass
class Answer:
    """一次问答的完整结果。"""

    question: str
    text: str
    mode: str
    refused: bool = False
    reason: str | None = None
    citations: list[Retrieved] = field(default_factory=list)
    citation_ids: list[int] = field(default_factory=list)
    unverified_citations: list[int] = field(default_factory=list)
    empty_answer: bool = False
    latency_ms: float = 0.0
    model: str | None = None

    @property
    def trustworthy(self) -> bool:
        """有有效引用、正文非空且未被拒答，才算可核对答案。"""
        return (
            (not self.refused)
            and bool(self.citation_ids)
            and not self.unverified_citations
            and not self.empty_answer
        )
