"""生成最小可用 PDF 的测试辅助函数（不依赖第三方 PDF 生成库）。"""

from __future__ import annotations

from pathlib import Path


def make_pdf(path: Path, text: str, pages: int = 1) -> Path:
    """写一个带可抽取文本的最小 PDF，用于解析测试。"""
    objects: list[bytes] = []
    page_ids = []
    content_ids = []

    # 预留对象编号：1 目录, 2 页面树, 3..N 页面与内容流, 最后字体
    font_id = 3 + pages * 2
    for index in range(pages):
        page_obj = 3 + index * 2
        content_obj = page_obj + 1
        page_ids.append(page_obj)
        content_ids.append(content_obj)

    objects.append(b"<</Type/Catalog/Pages 2 0 R>>")
    kids = " ".join(f"{pid} 0 R" for pid in page_ids)
    objects.append(f"<</Type/Pages/Kids[{kids}]/Count {pages}>>".encode("ascii"))

    for index in range(pages):
        page_obj = page_ids[index]
        content_obj = content_ids[index]
        objects.append(
            (
                f"<</Type/Page/Parent 2 0 R/MediaBox[0 0 400 200]"
                f"/Resources<</Font<</F1 {font_id} 0 R>>>>/Contents {content_obj} 0 R>>"
            ).encode("ascii")
        )
        stream = f"BT /F1 12 Tf 20 100 Td ({text} page {index + 1}) Tj ET".encode("ascii")
        objects.append(
            b"<</Length " + str(len(stream)).encode("ascii") + b">>stream\n" + stream + b"\nendstream"
        )

    objects.append(b"<</Type/Font/Subtype/Type1/BaseFont/Helvetica>>")

    output = bytearray(b"%PDF-1.4\n")
    offsets: list[int] = []
    for number, body in enumerate(objects, start=1):
        offsets.append(len(output))
        output += f"{number} 0 obj\n".encode("ascii") + body + b"\nendobj\n"

    xref_position = len(output)
    output += f"xref\n0 {len(objects) + 1}\n".encode("ascii")
    output += b"0000000000 65535 f \n"
    for offset in offsets:
        output += f"{offset:010d} 00000 n \n".encode("ascii")
    output += (
        b"trailer\n<</Size "
        + str(len(objects) + 1).encode("ascii")
        + b"/Root 1 0 R>>\nstartxref\n"
        + str(xref_position).encode("ascii")
        + b"\n%%EOF\n"
    )

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(bytes(output))
    return path
