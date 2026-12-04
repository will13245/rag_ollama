"""RAG 编排：检索 → 证据约束生成 → 引用校验 → 拒答判定。"""

from __future__ import annotations

import re
import time

from src.rag.config import REFUSAL_TEXT
from src.rag.generator import BaseGenerator, strip_thinking
from src.rag.prompts import looks_like_refusal
from src.rag.retriever import Retriever
from src.rag.schema import Answer

CITATION_RE = re.compile(r"\[S(\d+)\]")

# 小模型常在有答案时再追加一句拒答，属于噪声，需在句末剥离。
TRAILING_REFUSAL_RE = re.compile(
    r"[\s，。；,.;]*(?:证据不足|evidence\s*不足)[，,、]?\s*无法回答[。.]?\s*$",
    re.IGNORECASE,
)


def clean_answer(text: str) -> str:
    """剥离答案末尾多余的拒答句；如果剥离后为空，保留原样交给拒答逻辑判断。"""
    stripped = TRAILING_REFUSAL_RE.sub("", text).strip()
    return stripped or text.strip()


class RAGPipeline:
    def __init__(self, retriever: Retriever, generator: BaseGenerator) -> None:
        self.retriever = retriever
        self.generator = generator

    def answer(self, question: str, doc_ids: list[str] | None = None) -> Answer:
        started = time.perf_counter()

        if not question or not question.strip():
            return Answer(
                question=question,
                text="请输入问题。",
                mode=self.generator.mode,
                refused=True,
                reason="空问题",
                latency_ms=0.0,
                model=self.generator.model,
            )

        retrieved = self.retriever.retrieve(question, doc_ids=doc_ids)
        if not retrieved:
            return Answer(
                question=question,
                text=REFUSAL_TEXT,
                mode=self.generator.mode,
                refused=True,
                reason="未检索到相似度高于阈值的片段",
                latency_ms=round((time.perf_counter() - started) * 1000, 1),
                model=self.generator.model,
            )

        raw = self.generator.generate(question, retrieved)
        text = clean_answer(strip_thinking(raw))

        numbers = [int(value) for value in CITATION_RE.findall(text)]
        valid_ids = sorted({value for value in numbers if 1 <= value <= len(retrieved)})
        invalid_ids = sorted(
            {value for value in numbers if value < 1 or value > len(retrieved)}
        )

        # 去掉引用标记与标点后若无实际内容，说明模型没有给出正文。
        body = CITATION_RE.sub("", text).strip(" \n\t[]()（）【】。.，,；;：:")
        empty_answer = not body

        refused = looks_like_refusal(text)
        reason: str | None = None
        if refused:
            reason = "生成模型判定证据不足"
        elif empty_answer:
            reason = "答案正文为空，需人工核对"
        elif invalid_ids:
            reason = f"存在越界引用 {invalid_ids}，需人工核对"
        elif not valid_ids:
            reason = "答案未标注引用编号，需人工核对"

        return Answer(
            question=question,
            text=text,
            mode=self.generator.mode,
            refused=refused,
            reason=reason,
            citations=retrieved,
            citation_ids=valid_ids,
            unverified_citations=invalid_ids,
            empty_answer=empty_answer,
            latency_ms=round((time.perf_counter() - started) * 1000, 1),
            model=self.generator.model,
        )
