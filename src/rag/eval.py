"""检索评测与回答证据审查。"""

from __future__ import annotations

import json
import re
import statistics
import time
from pathlib import Path

from src.rag.retriever import Retriever
from src.rag.schema import Answer, Chunk

NUMBER_RE = re.compile(r"\d+(?:\.\d+)?")
CITATION_MARK_RE = re.compile(r"\[S\d+\]")


def load_questions(path: Path) -> list[dict]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data, list):
        raise ValueError("问题集必须是 JSON 数组")
    return data


def resolve_gold_chunks(questions: list[dict], chunks: list[Chunk]) -> dict[str, list[str]]:
    """用锚点文本把问题映射到标准证据块 ID。

    锚点必须在块文本中原样出现，否则该问题视为标注错误。
    """
    by_text: dict[str, list[str]] = {}
    for chunk in chunks:
        by_text.setdefault(chunk.text, []).append(chunk.chunk_id)

    resolved: dict[str, list[str]] = {}
    for question in questions:
        if not question.get("in_domain", True):
            resolved[question["id"]] = []
            continue
        gold: list[str] = []
        for anchor in question.get("gold_anchors", []):
            for chunk in chunks:
                if anchor in chunk.text and chunk.chunk_id not in gold:
                    gold.append(chunk.chunk_id)
        if not gold:
            raise ValueError(
                f"问题 {question['id']} 的锚点未命中任何块：{question.get('gold_anchors')}"
            )
        resolved[question["id"]] = gold
    return resolved


def _percentile(values: list[float], ratio: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    position = min(len(ordered) - 1, max(0, int(round(ratio * (len(ordered) - 1)))))
    return ordered[position]


def evaluate_retrieval(
    retriever: Retriever,
    questions: list[dict],
    gold: dict[str, list[str]],
    ks: tuple[int, ...] = (1, 3, 5),
    rank_depth: int = 10,
) -> dict:
    """在冻结的问题集上计算 Recall@k、MRR、无答案误命中率与延迟。"""
    max_k = max(ks)
    depth = max(rank_depth, max_k)

    recall_hits = {k: [] for k in ks}
    reciprocal_ranks: list[float] = []
    latencies: list[float] = []
    details: list[dict] = []

    in_domain = [q for q in questions if q.get("in_domain", True)]
    out_domain = [q for q in questions if not q.get("in_domain", True)]

    for question in in_domain:
        start = time.perf_counter()
        ranked = retriever.retrieve(question["question"], top_k=depth, min_score=0.0)
        latencies.append((time.perf_counter() - start) * 1000)

        ranked_ids = [item.chunk.chunk_id for item in ranked]
        gold_ids = set(gold[question["id"]])

        for k in ks:
            found = len(gold_ids & set(ranked_ids[:k]))
            recall_hits[k].append(found / len(gold_ids))

        first_rank = next(
            (index + 1 for index, cid in enumerate(ranked_ids) if cid in gold_ids),
            None,
        )
        reciprocal_ranks.append(1.0 / first_rank if first_rank else 0.0)

        details.append(
            {
                "id": question["id"],
                "question": question["question"],
                "gold_chunk_ids": sorted(gold_ids),
                "top_ids": ranked_ids[:max_k],
                "first_relevant_rank": first_rank,
            }
        )

    false_hits = 0
    out_details: list[dict] = []
    for question in out_domain:
        start = time.perf_counter()
        # 使用实际阈值，检验会不会对库外问题强行给出证据
        hits = retriever.retrieve(question["question"])
        latencies.append((time.perf_counter() - start) * 1000)
        if hits:
            false_hits += 1
        out_details.append(
            {
                "id": question["id"],
                "question": question["question"],
                "false_hit": bool(hits),
                "max_score": round(hits[0].score, 4) if hits else 0.0,
            }
        )

    return {
        "in_domain_count": len(in_domain),
        "out_of_domain_count": len(out_domain),
        "thresholds": {"min_score": retriever.min_score, "top_k": retriever.top_k},
        "embedder": retriever.embedder.name,
        "recall_at": {
            f"recall@{k}": round(statistics.fmean(recall_hits[k]), 4)
            if recall_hits[k] else 0.0
            for k in ks
        },
        "mrr": round(statistics.fmean(reciprocal_ranks), 4) if reciprocal_ranks else 0.0,
        "no_answer_false_hit_rate": round(false_hits / len(out_domain), 4)
        if out_domain else 0.0,
        "latency_ms": {
            "mean": round(statistics.fmean(latencies), 1) if latencies else 0.0,
            "p95": round(_percentile(latencies, 0.95), 1),
        },
        "details": details,
        "out_of_domain_details": out_details,
    }


def automated_evidence_check(answer: Answer) -> dict:
    """程序辅助初筛：引用编号是否有效、答案中的数字能否在被引片段中找到。

    这是自动初筛，不能替代人工逐题核对。
    """
    cited_text = "\n".join(item.chunk.text for item in answer.citations)
    plain_answer = CITATION_MARK_RE.sub("", answer.text)
    numbers = NUMBER_RE.findall(plain_answer)
    unsupported = [value for value in numbers if value not in cited_text]
    return {
        "question": answer.question,
        "mode": answer.mode,
        "refused": answer.refused,
        "reason": answer.reason,
        "answer": answer.text,
        "citation_ids": answer.citation_ids,
        "unverified_citations": answer.unverified_citations,
        "citation_valid": bool(answer.citation_ids) and not answer.unverified_citations,
        "empty_answer": answer.empty_answer,
        "numbers_in_answer": numbers,
        "numbers_not_in_cited_text": unsupported,
        "citations": [
            {
                "index": index,
                "source": item.chunk.locate(),
                "score": round(item.score, 4),
                "chunk_id": item.chunk.chunk_id,
            }
            for index, item in enumerate(answer.citations, start=1)
        ],
        "latency_ms": answer.latency_ms,
    }
