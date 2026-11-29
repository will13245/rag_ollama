"""阈值标定：用开发集问题选阈值，再在保留问题上验证，避免在评价集上调参。

协议：
- 开发集 = 问题 q01–q10（全部域内）
- 保留集 = 其余问题（q11–q16 域内，q17–q20 域外）
- 阈值 = 开发集域内最低分与全部域外最高分的中点（若不可分则取域内最低分）

用法：
    python -m scripts.calibrate_threshold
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
from src.rag.config import ARTIFACTS_EVAL_DIR, DOCS_DIR, EVAL_DIR
from src.rag.embedding import build_embedder
from src.rag.eval import load_questions, resolve_gold_chunks
from src.rag.index import VectorIndex
from src.rag.loaders import scan_documents
from src.rag.retriever import Retriever

DEV_IDS = {f"q{index:02d}" for index in range(1, 11)}


def main() -> int:
    parser = argparse.ArgumentParser(description="标定检索相似度阈值")
    parser.add_argument(
        "--embedder", default="hashing", choices=["hashing", "ollama"],
        help="标定所用的嵌入后端；需与建索引时一致",
    )
    args = parser.parse_args()

    documents, _duplicates, _failures = scan_documents(DOCS_DIR)
    chunks = chunk_documents(documents)
    embedder = build_embedder(args.embedder)
    index = VectorIndex.build(chunks, embedder)
    retriever = Retriever(index=index, embedder=embedder, top_k=10, min_score=0.0)

    questions = load_questions(EVAL_DIR / "questions.json")
    gold = resolve_gold_chunks(questions, chunks)

    in_scores: dict[str, float] = {}
    out_scores: dict[str, float] = {}

    for question in questions:
        ranked = retriever.retrieve(question["question"], top_k=10, min_score=0.0)
        if question["in_domain"]:
            gold_ids = set(gold[question["id"]])
            in_scores[question["id"]] = round(
                max(
                    (item.score for item in ranked if item.chunk.chunk_id in gold_ids),
                    default=0.0,
                ),
                4,
            )
        else:
            out_scores[question["id"]] = round(
                max((item.score for item in ranked), default=0.0), 4
            )

    dev_values = [score for qid, score in in_scores.items() if qid in DEV_IDS]
    out_values = list(out_scores.values())

    dev_min = min(dev_values)
    out_max = max(out_values)
    if out_max < dev_min:
        threshold = round((dev_min + out_max) / 2, 2)
    else:
        threshold = round(dev_min, 2)

    holdout_in = [
        (qid, score) for qid, score in in_scores.items() if qid not in DEV_IDS
    ]
    holdout_hit = [qid for qid, score in holdout_in if score >= threshold]
    dev_hit = [qid for qid, score in in_scores.items() if qid in DEV_IDS and score >= threshold]
    false_hits = [qid for qid, score in out_scores.items() if score >= threshold]

    report = {
        "embedder": embedder.name,
        "protocol": "开发集 q01-q10 选阈值，保留集 q11-q20 验证",
        "in_domain_scores": in_scores,
        "out_of_domain_scores": out_scores,
        "dev_min": round(dev_min, 4),
        "out_of_domain_max": round(out_max, 4),
        "suggested_threshold": threshold,
        "dev_coverage": f"{len(dev_hit)}/{len(dev_values)}",
        "holdout_domain_coverage": f"{len(holdout_hit)}/{len(holdout_in)}",
        "holdout_missed": [qid for qid, _ in holdout_in if qid not in holdout_hit],
        "out_of_domain_false_hits": false_hits,
    }

    ARTIFACTS_EVAL_DIR.mkdir(parents=True, exist_ok=True)
    name = (
        "threshold_calibration.json"
        if args.embedder == "hashing"
        else f"threshold_calibration_{args.embedder}.json"
    )
    path = ARTIFACTS_EVAL_DIR / name
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    print("== 域内标准证据最高分 ==")
    for qid, score in sorted(in_scores.items()):
        print(f"  {qid}: {score}")
    print("== 域外最高分 ==")
    for qid, score in sorted(out_scores.items()):
        print(f"  {qid}: {score}")
    print(f"\n开发集最低 {dev_min:.4f}｜域外最高 {out_max:.4f}")
    print(f"选定阈值：{threshold}")
    print(f"开发集覆盖：{report['dev_coverage']}")
    print(f"保留集覆盖：{report['holdout_domain_coverage']}（未命中 {report['holdout_missed']}）")
    print(f"域外误命中：{false_hits or '无'}")
    print(f"已保存：{path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
