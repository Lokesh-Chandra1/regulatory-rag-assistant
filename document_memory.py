"""Scope-isolated local document indexing. The generated cache is document_index.json."""
from __future__ import annotations

import csv
import hashlib
import json
import re
import xml.etree.ElementTree as ET
from html.parser import HTMLParser
from pathlib import Path

from docx import Document
from openpyxl import load_workbook
from pypdf import PdfReader

ROOT = Path(__file__).resolve().parent
INDEX_PATH = ROOT / "data" / "document_index.json"
SUPPORTED = {".pdf", ".docx", ".xlsx", ".txt", ".md", ".csv", ".html", ".xml"}


class TextExtractor(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.parts: list[str] = []

    def handle_data(self, data: str) -> None:
        self.parts.append(data)


def fingerprint(path: Path) -> str:
    stat = path.stat()
    return f"{stat.st_mtime_ns}:{stat.st_size}"


def split_chunks(text: str, size: int = 900) -> list[str]:
    sentences = re.split(r"(?<=[.!?])\s+|\n{2,}", re.sub(r"\s+", " ", text).strip())
    chunks, current = [], ""
    for sentence in sentences:
        if len(current) + len(sentence) + 1 > size and current:
            chunks.append(current)
            current = ""
        current = (current + " " + sentence).strip()
    return chunks + ([current] if current else [])


def text_units(path: Path) -> list[tuple[str, str]]:
    suffix = path.suffix.lower()
    if suffix == ".pdf":
        return [(f"page {number}", page.extract_text() or "") for number, page in enumerate(PdfReader(str(path)).pages, start=1)]
    if suffix == ".docx":
        document = Document(str(path))
        text = "\n".join(paragraph.text for paragraph in document.paragraphs)
        text += "\n" + "\n".join(" | ".join(str(cell.text) for cell in row.cells) for table in document.tables for row in table.rows)
        return [("document", text)]
    if suffix == ".xlsx":
        workbook = load_workbook(path, read_only=True, data_only=True)
        return [(f"sheet {sheet.title}", "\n".join(" | ".join("" if value is None else str(value) for value in row) for row in sheet.iter_rows(values_only=True))) for sheet in workbook.worksheets]
    if suffix == ".csv":
        with path.open(encoding="utf-8-sig", errors="replace", newline="") as file:
            return [("document", "\n".join(" | ".join(row) for row in csv.reader(file)))]
    if suffix == ".html":
        parser = TextExtractor(); parser.feed(path.read_text(encoding="utf-8", errors="replace"))
        return [("document", " ".join(parser.parts))]
    if suffix == ".xml":
        return [("document", " ".join(ET.parse(path).getroot().itertext()))]
    return [("document", path.read_text(encoding="utf-8", errors="replace"))]


def load_index() -> dict:
    if not INDEX_PATH.exists():
        return {"version": 2, "scopes": {}}
    try:
        return json.loads(INDEX_PATH.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return {"version": 2, "scopes": {}}


def refresh_scope(scope_name: str, folder: Path) -> tuple[list[dict], str | None]:
    """Refresh only when the scoped folder's supported files changed."""
    if not folder.is_dir():
        return [], f"{scope_name} source folder is not available."
    files = [path for path in sorted(folder.rglob("*")) if path.is_file() and path.suffix.lower() in SUPPORTED]
    signatures = {path.relative_to(folder).as_posix(): fingerprint(path) for path in files}
    index = load_index(); scopes = index.setdefault("scopes", {}); cached = scopes.get(scope_name, {})
    if cached.get("signatures") == signatures:
        return cached.get("chunks", []), None
    chunks: list[dict] = []
    for path in files:
        relative = path.relative_to(folder).as_posix()
        try:
            for unit, text in text_units(path):
                for chunk_number, text_chunk in enumerate(split_chunks(text), start=1):
                    chunks.append({"source_file": relative, "source_unit": unit, "chunk_number": chunk_number, "text": text_chunk})
        except Exception as error:
            chunks.append({"source_file": relative, "source_unit": "indexing error", "chunk_number": 0, "text": f"Unable to read this source: {error}"})
    scopes[scope_name] = {"folder": str(folder), "signatures": signatures, "chunks": chunks}
    INDEX_PATH.parent.mkdir(parents=True, exist_ok=True)
    INDEX_PATH.write_text(json.dumps(index, indent=2), encoding="utf-8")
    return chunks, None
