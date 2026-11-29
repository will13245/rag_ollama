"""运行 20 题检索评测 + 10 题回答证据审查，结果写入 artifacts/eval/。

用法：
    python -m scripts.run_eval
    python -m scripts.run_eval --answer-review --generator ollama
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.rag.config import ARTIFACTS_EVAL_DIR, EVAL_DIR, TOP_K
from src.rag.embedding import build_embedder
from src.rag.eval import (
    automated_evidence_check,
    evaluate_retrieval,
    load_questions,
    resolve_gold_chunks,
)
from src.rag.generator import build_generator
from src.rag.index import VectorIndex
from src.rag.pipeline import RAGPipeline
from src.rag.retriever import Retriever

REVIEW_IDS = [f"q{i:02d}" for i in range(1, 11)]


def main() -> int:
    parser = argparse.ArgumentParser(description="运行检索评测")
    parser.add_argument("--questions", default=str(EVAL_DIR / "questions.json"))
    parser.add_argument("--embedder", default="auto", choices=["auto", "ollama", "hashing"])
    parser.add_argument("--answer-review", action="store_true", help="同时运行 10 题回答审查")
    parser.add_argument("--generator", default="auto", choices=["auto", "ollama", "evidence"])
    parser.add_argument("--top-k", type=int, default=TOP_K)
    args = parser.parse_args()

    embedder = build_embedder(args.embedder)
    index = VectorIndex.load(expected_embedder=embedder.name)
    retriever = Retriever(index=index, embedder=embedder, top_k=args.top_k)

    questions = load_questions(Path(args.questions))
    gold = resolve_gold_chunks(questions, index.chunks)
    report = evaluate_retrieval(retriever, questions, gold)

    ARTIFACTS_EVAL_DIR.mkdir(parents=True, exist_ok=True)
    retrieval_path = ARTIFACTS_EVAL_DIR / "retrieval_report.json"
    retrieval_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    print(f"嵌入后端：{report['embedder']}")
    print(f"问题集：{report['in_domain_count']} 域内 + {report['out_of_domain_count']} 域外")
    for key, value in report["recall_at"].items():
        print(f"  {key}: {value}")
    print(f"  MRR: {report['mrr']}")
    print(f"  无答案误命中率: {report['no_answer_false_hit_rate']}")
    print(f"  延迟 mean={report['latency_ms']['mean']}ms p95={report['latency_ms']['p95']}ms")
    print(f"已保存：{retrieval_path}")

    if args.answer_review:
        generator = build_generator(args.generator)
        pipeline = RAGPipeline(retriever=retriever, generator=generator)
        rows = []
        for question in questions:
            if question["id"] not in REVIEW_IDS:
                continue
            answer = pipeline.answer(question["question"])
            rows.append(automated_evidence_check(answer))
        review_path = ARTIFACTS_EVAL_DIR / "answer_review.json"
        review_path.write_text(
            json.dumps(
                {
                    "note": "自动初筛结果，人工复核栏需逐题填写；不得以自动结果代替人工审查。",
                    "generator": generator.mode,
                    "rows": rows,
                },
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )
        print(f"回答审查（{generator.mode} 模式）：{review_path}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
