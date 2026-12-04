"""解析测试（对应 PDF：解析测试 ≥6 项）。"""

from __future__ import annotations

from pathlib import Path

import pytest
from pdf_factory import make_pdf

from src.rag.loaders import (
    DocumentError,
    EmptyDocumentError,
    UnsupportedFormatError,
    parse_document,
    scan_documents,
)


def test_txt_parses_with_metadata(tmp_path: Path):
    path = tmp_path / "note.txt"
    path.write_text(
        "第一段内容：本科生一次最多可借 8 册图书。\n\n第二段内容：图书借阅期限为 30 天。",
        encoding="utf-8",
    )

    document = parse_document(path)

    assert document.doc_type == "txt"
    assert document.filename == "note.txt"
    assert len(document.blocks) >= 1
    assert "第一段内容" in document.blocks[0].text
    assert document.blocks[0].page is None
    assert len(document.sha256) == 64


def test_markdown_keeps_heading(tmp_path: Path):
    path = tmp_path / "rule.md"
    path.write_text(
        "# 借阅规则\n\n本科生一次最多可借 8 册图书。\n研究生一次最多可借 12 册图书。\n",
        encoding="utf-8",
    )

    document = parse_document(path)

    assert document.doc_type == "markdown"
    headings = [block.heading for block in document.blocks]
    assert "借阅规则" in headings


def test_pdf_keeps_page_numbers(tmp_path: Path):
    path = make_pdf(tmp_path / "doc.pdf", "RAG PDF content", pages=2)

    document = parse_document(path)

    assert document.doc_type == "pdf"
    assert len(document.blocks) == 2
    assert [block.page for block in document.blocks] == [1, 2]
    assert all("RAG PDF content" in block.text for block in document.blocks)


def test_empty_file_is_rejected(tmp_path: Path):
    path = tmp_path / "empty.txt"
    path.write_bytes(b"")

    with pytest.raises(EmptyDocumentError):
        parse_document(path)


def test_blank_pdf_reports_ocr_hint(tmp_path: Path):
    path = make_pdf(tmp_path / "blank.pdf", " ", pages=1)

    with pytest.raises(EmptyDocumentError) as error:
        parse_document(path)

    assert "OCR" in str(error.value)


def test_unsupported_suffix_is_rejected(tmp_path: Path):
    path = tmp_path / "data.csv"
    path.write_text("a,b\n1,2\n", encoding="utf-8")

    with pytest.raises(UnsupportedFormatError):
        parse_document(path)


def test_duplicate_document_detected_by_sha256(tmp_path: Path):
    content = (
        "# 重复测试\n\n"
        "这是同样的内容，用于验证基于 SHA256 的去重逻辑是否生效。\n"
        "第二行补充足够长度，避免触发过短文档保护。\n"
    )
    (tmp_path / "a.md").write_text(content, encoding="utf-8")
    (tmp_path / "b.md").write_text(content, encoding="utf-8")

    documents, duplicates, failures = scan_documents(tmp_path)

    assert len(documents) == 1
    assert len(duplicates) == 1
    assert failures == []


def test_gb18030_encoding_is_supported(tmp_path: Path):
    text = "本科生一次最多可借 8 册图书，研究生一次最多可借 12 册图书。"
    path = tmp_path / "gbk.txt"
    path.write_bytes(text.encode("gb18030"))

    document = parse_document(path)

    assert "本科生一次最多可借 8 册图书" in document.blocks[0].text


def test_missing_file_raises_document_error(tmp_path: Path):
    with pytest.raises(DocumentError):
        parse_document(tmp_path / "not-exists.txt")
