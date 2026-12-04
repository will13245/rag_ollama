"""文档解析：TXT / Markdown / PDF，保留文件、页码、标题等来源元数据。"""

from __future__ import annotations

import hashlib
import re
from pathlib import Path

from src.rag.config import MAX_DOC_BYTES, MIN_DOC_CHARS, SUPPORTED_SUFFIXES
from src.rag.schema import Block, ParsedDocument

HEADING_RE = re.compile(r"^(#{1,6})\s+(.*\S)\s*$")


class DocumentError(Exception):
    """文档不可用（格式、空文档、超限等）。"""


class EmptyDocumentError(DocumentError):
    """抽取为空，通常是扫描件或加密 PDF。"""


class UnsupportedFormatError(DocumentError):
    """不支持的扩展名。"""


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _read_text(path: Path) -> str:
    """依次尝试常见编码，全部失败则报错而不是静默乱码。"""
    raw = path.read_bytes()
    for encoding in ("utf-8", "utf-8-sig", "gb18030"):
        try:
            return raw.decode(encoding)
        except UnicodeDecodeError:
            continue
    raise DocumentError(f"无法解码文本文件（尝试 utf-8 / gb18030 均失败）：{path.name}")


def _split_by_heading(text: str) -> list[Block]:
    """按 Markdown 标题切分，标题随块保存；无标题时按空行分段。"""
    blocks: list[Block] = []
    heading: str | None = None
    buffer: list[str] = []

    def flush() -> None:
        body = "\n".join(buffer).strip()
        if body:
            blocks.append(Block(text=body, page=None, heading=heading))
        buffer.clear()

    for line in text.splitlines():
        match = HEADING_RE.match(line.strip())
        if match:
            flush()
            heading = match.group(2).strip()
            continue
        buffer.append(line)
    flush()

    if blocks:
        return blocks

    # 没有标题也没有内容块时，退化为按空行分段
    for paragraph in re.split(r"\n\s*\n", text):
        paragraph = paragraph.strip()
        if paragraph:
            blocks.append(Block(text=paragraph, page=None, heading=None))
    return blocks


def _parse_pdf(path: Path) -> list[Block]:
    try:
        from pypdf import PdfReader
    except ImportError as exc:  # pragma: no cover - 依赖缺失时给出明确提示
        raise DocumentError("缺少依赖 pypdf，请先 pip install pypdf") from exc

    try:
        reader = PdfReader(str(path))
    except Exception as exc:
        raise DocumentError(f"PDF 读取失败（可能已加密或损坏）：{path.name}") from exc

    if getattr(reader, "is_encrypted", False):
        raise DocumentError(f"PDF 已加密，无法解析：{path.name}")

    blocks: list[Block] = []
    empty_pages = 0
    for index, page in enumerate(reader.pages, start=1):
        try:
            text = page.extract_text() or ""
        except Exception:
            text = ""
        text = text.strip()
        if not text:
            empty_pages += 1
            continue
        blocks.append(Block(text=text, page=index, heading=None))

    total_pages = len(reader.pages)
    extracted = sum(len(block.text) for block in blocks)
    if not blocks or extracted < MIN_DOC_CHARS:
        raise EmptyDocumentError(
            f"PDF 未抽取到有效文本（共 {total_pages} 页，仅 {extracted} 字符，"
            f"空页 {empty_pages} 页），可能是扫描件，需要 OCR，当前未索引：{path.name}"
        )
    return blocks


def parse_document(path: Path) -> ParsedDocument:
    """解析单个文档为带来源元数据的块列表。"""
    path = Path(path)
    if not path.exists():
        raise DocumentError(f"文件不存在：{path}")
    if not path.is_file():
        raise DocumentError(f"不是文件：{path}")

    suffix = path.suffix.lower()
    if suffix not in SUPPORTED_SUFFIXES:
        raise UnsupportedFormatError(
            f"不支持的格式 {suffix}，仅支持 {sorted(SUPPORTED_SUFFIXES)}"
        )

    size = path.stat().st_size
    if size > MAX_DOC_BYTES:
        raise DocumentError(
            f"文件过大（{size / 1024 / 1024:.1f} MB），上限 {MAX_DOC_BYTES / 1024 / 1024:.0f} MB：{path.name}"
        )
    if size == 0:
        raise EmptyDocumentError(f"文件为空：{path.name}")

    if suffix == ".pdf":
        blocks = _parse_pdf(path)
        doc_type = "pdf"
    else:
        text = _read_text(path)
        blocks = _split_by_heading(text)
        doc_type = "markdown" if suffix == ".md" else "txt"

    total_chars = sum(len(block.text) for block in blocks)
    if total_chars < MIN_DOC_CHARS:
        raise EmptyDocumentError(
            f"文本过短（{total_chars} 字符），无法建立有效索引：{path.name}"
        )

    digest = sha256_bytes(path.read_bytes())
    doc_id = f"{path.stem}-{digest[:8]}"
    return ParsedDocument(
        doc_id=doc_id,
        filename=path.name,
        sha256=digest,
        doc_type=doc_type,
        blocks=blocks,
    )


def scan_documents(docs_dir: Path) -> tuple[list[ParsedDocument], list[dict], list[dict]]:
    """扫描目录，返回 (成功文档, 重复文档, 失败记录)。

    重复判定依据文件内容 SHA256，而不是文件名。
    """
    docs_dir = Path(docs_dir)
    parsed: list[ParsedDocument] = []
    duplicates: list[dict] = []
    failures: list[dict] = []
    seen: dict[str, str] = {}

    if not docs_dir.exists():
        return parsed, duplicates, failures

    for path in sorted(docs_dir.iterdir()):
        if not path.is_file() or path.suffix.lower() not in SUPPORTED_SUFFIXES:
            continue
        try:
            document = parse_document(path)
        except DocumentError as exc:
            failures.append({"file": path.name, "reason": str(exc)})
            continue
        except Exception as exc:  # 兜底，避免单个坏文件中断整批
            failures.append({"file": path.name, "reason": f"未知错误：{exc}"})
            continue

        if document.sha256 in seen:
            duplicates.append(
                {"file": path.name, "duplicate_of": seen[document.sha256]}
            )
            continue
        seen[document.sha256] = path.name
        parsed.append(document)

    return parsed, duplicates, failures
