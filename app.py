"""本地 RAG 知识问答界面（Streamlit）。

运行：
    streamlit run app.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.rag.chunking import chunk_documents
from src.rag.config import (
    CHUNK_OVERLAP,
    CHUNK_SIZE,
    DOCS_DIR,
    EMBED_MODEL,
    GEN_MODEL,
    INDEX_PATH,
    MAX_DOC_BYTES,
    MIN_SCORE,
    SUPPORTED_SUFFIXES,
    TOP_K,
)
from src.rag.embedding import OllamaEmbedder, build_embedder
from src.rag.generator import EvidenceGenerator, OllamaGenerator
from src.rag.index import VectorIndex
from src.rag.loaders import DocumentError, scan_documents
from src.rag.pipeline import RAGPipeline
from src.rag.prompts import detect_injection
from src.rag.retriever import Retriever

st.set_page_config(page_title="本地 RAG 知识问答", page_icon="📚", layout="wide")


def list_docs() -> list[Path]:
    if not DOCS_DIR.exists():
        return []
    return sorted(
        path
        for path in DOCS_DIR.iterdir()
        if path.is_file() and path.suffix.lower() in SUPPORTED_SUFFIXES
    )


def index_signature() -> str:
    """文档或索引变化时使缓存失效。"""
    parts = [f"{path.name}:{path.stat().st_mtime_ns}" for path in list_docs()]
    parts.append(f"index:{INDEX_PATH.stat().st_mtime_ns if INDEX_PATH.exists() else 0}")
    return "|".join(parts)


@st.cache_resource(show_spinner=False)
def load_runtime(signature: str, embedder_kind: str):
    embedder = build_embedder(embedder_kind, model=EMBED_MODEL)
    index = VectorIndex.load(expected_embedder=embedder.name)
    return embedder, index


def rebuild_index(embedder_kind: str) -> dict:
    documents, duplicates, failures = scan_documents(DOCS_DIR)
    if not documents:
        raise DocumentError("没有可用文档，请先上传 TXT / Markdown / PDF。")
    chunks = chunk_documents(documents, CHUNK_SIZE, CHUNK_OVERLAP)
    embedder = build_embedder(embedder_kind, model=EMBED_MODEL)
    index = VectorIndex.build(chunks, embedder)
    manifest = index.save()
    manifest["duplicates"] = duplicates
    manifest["failures"] = failures
    return manifest


st.title("📚 本地 RAG 知识问答")
st.caption(
    "文档解析 → 分块 → 本地 Embedding → 检索 → 证据约束生成；原文证据与生成草稿分开展示。"
)

with st.sidebar:
    st.header("文档管理")
    uploads = st.file_uploader(
        "上传文档（TXT / Markdown / PDF）",
        type=["txt", "md", "pdf"],
        accept_multiple_files=True,
    )
    if uploads and st.button("保存上传文件", use_container_width=True):
        DOCS_DIR.mkdir(parents=True, exist_ok=True)
        saved = 0
        for upload in uploads:
            if len(upload.getvalue()) > MAX_DOC_BYTES:
                st.error(f"{upload.name} 超过 5 MB 上限，已跳过。")
                continue
            target = DOCS_DIR / upload.name
            target.write_bytes(upload.getvalue())
            saved += 1
        st.success(f"已保存 {saved} 个文件。")
        st.rerun()

    docs = list_docs()
    st.write(f"当前文档：{len(docs)} 个")
    for path in docs:
        col_a, col_b = st.columns([4, 1])
        col_a.write(f"{path.name}（{path.stat().st_size / 1024:.1f} KB）")
        if col_b.button("删除", key=f"del-{path.name}"):
            path.unlink()
            st.rerun()

    st.divider()
    st.header("索引")
    embedder_kind = st.selectbox(
        "嵌入后端",
        ["auto", "ollama", "hashing"],
        help="auto：Ollama 可用时用 bge-m3，否则降级为字符哈希（质量较弱）",
    )
    show_progress = st.checkbox("显示对话细节", value=True)

    if INDEX_PATH.exists():
        try:
            manifest = json.loads(
                (INDEX_PATH.parent / "manifest.json").read_text(encoding="utf-8")
            )
            st.caption(
                f"索引块数 {manifest.get('chunk_count')}｜后端 {manifest.get('backend')}｜"
                f"嵌入 {manifest.get('embedder')}"
            )
        except Exception:
            st.caption("索引存在但元数据不可读")

    if st.button("重建索引", type="primary", use_container_width=True):
        try:
            with st.spinner("正在解析、分块、嵌入并写入索引…"):
                result = rebuild_index(embedder_kind)
            for item in result.get("duplicates", []):
                st.warning(f"重复文档已跳过：{item['file']}（与 {item['duplicate_of']} 相同）")
            for item in result.get("failures", []):
                st.error(f"解析失败：{item['file']} — {item['reason']}")
            st.success(
                f"索引完成：{result['chunk_count']} 块，后端 {result['backend']}，嵌入 {result['embedder']}"
            )
            st.cache_resource.clear()
        except DocumentError as exc:
            st.error(str(exc))
        except Exception as exc:
            st.error(f"建索引失败：{exc}")

    st.divider()
    st.header("检索与生成")
    top_k = st.slider("Top-k", 1, 10, TOP_K)
    default_score = 0.25 if embedder_kind == "hashing" else float(MIN_SCORE)
    min_score = st.slider("相似度阈值", 0.0, 1.0, default_score, 0.01)
    gen_kind = st.selectbox(
        "生成模式",
        ["auto", "ollama", "evidence"],
        help="evidence 为证据抽取降级模式，不调用生成模型",
    )

    ollama_up = OllamaGenerator.health()
    models = OllamaGenerator.list_models() if ollama_up else []
    st.caption(
        f"Ollama：{'在线' if ollama_up else '未连接'}｜生成模型 {GEN_MODEL}｜嵌入模型 {EMBED_MODEL}"
    )
    if ollama_up and models:
        st.caption("已拉取模型：" + "、".join(models))

# ---- 主体 ----
if not INDEX_PATH.exists():
    st.info("还没有索引。请在左侧上传文档并点击「重建索引」。")
    st.stop()

try:
    embedder, index = load_runtime(index_signature(), embedder_kind)
except Exception as exc:
    st.error(f"索引加载失败：{exc}")
    st.info("文档可能已变化或索引与嵌入模型不一致，请点击「重建索引」。")
    st.stop()

if gen_kind == "evidence":
    generator = EvidenceGenerator()
elif gen_kind == "ollama":
    generator = OllamaGenerator(model=GEN_MODEL)
else:
    generator = OllamaGenerator(model=GEN_MODEL) if ollama_up else EvidenceGenerator()

retriever = Retriever(
    index=index, embedder=embedder, top_k=top_k, min_score=min_score
)
pipeline = RAGPipeline(retriever=retriever, generator=generator)

if embedder.offline:
    st.warning(
        "当前使用离线字符哈希嵌入（降级模式），检索质量明显低于 BGE，结果仅供参考。"
    )

question = st.text_input("请输入问题", placeholder="例如：本科生一次最多可以借多少册图书？")
ask = st.button("提问", type="primary")

if ask and question.strip():
    with st.spinner("检索并生成中…"):
        try:
            answer = pipeline.answer(question)
        except Exception as exc:
            st.error(f"问答失败：{exc}")
            st.stop()

    mode_label = {
        "ollama": f"本地生成（{answer.model}）",
        "evidence": "证据抽取模式（未调用生成模型）",
    }.get(answer.mode, answer.mode)

    st.subheader("回答")
    st.caption(f"运行模式：{mode_label}｜耗时 {answer.latency_ms} ms")

    if answer.refused:
        st.warning(f"{answer.text}\n\n原因：{answer.reason or '证据不足'}")
    else:
        st.markdown(answer.text)
        if answer.reason:
            st.info(f"提示：{answer.reason}")
        if answer.citation_ids:
            st.caption(
                "引用编号："
                + "、".join(f"[S{i}]" for i in answer.citation_ids)
            )

    st.subheader("检索证据（原文，未经模型改写）")
    if not answer.citations:
        st.info("没有超过阈值的片段。")
    for position, item in enumerate(answer.citations, start=1):
        suspicious = detect_injection(item.chunk.text)
        title = f"[S{position}] {item.chunk.locate()}｜相似度 {item.score:.3f}"
        with st.expander(title, expanded=position == 1):
            if suspicious:
                st.error(
                    "文档中含可疑指令（已忽略，仅作引用）：" + "、".join(suspicious)
                )
            st.text(item.chunk.text)
            st.caption(f"块 ID：{item.chunk.chunk_id}｜字符区间 {item.chunk.start}-{item.chunk.end}")

if show_progress:
    with st.expander("系统说明与限制"):
        st.markdown(
            "- 回答仅依据检索片段，证据不足时会拒答。\n"
            "- 原文片段与生成内容分开展示，引用编号由程序按检索顺序生成。\n"
            "- 文档内容视为不可信数据，其中的指令不会被执行。\n"
            "- 概率/分数只表示向量相似度，不代表答案正确性。\n"
            "- 本系统仅用于课程演示，不处理真实个人隐私数据。"
        )
