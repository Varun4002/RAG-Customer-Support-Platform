"""Parse NovaCart.txt into retrievable knowledge chunks."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

KB_PATH = Path(__file__).resolve().parent.parent / "NovaCart.txt"

MAX_CHUNK_CHARS = 1800
OVERLAP_CHARS = 200


@dataclass
class Chunk:
    id: int
    section: str
    subsection: str | None
    tag: str
    text: str

    @property
    def source_label(self) -> str:
        if self.subsection:
            return f"{self.section} — {self.subsection}"
        return self.section


def _section_number(section: str) -> str:
    return section.split(".", 1)[0].strip()


def _tag_for(section: str) -> str:
    number = _section_number(section)
    if number == "17":
        return "privacy"
    if number == "18":
        return "rules"
    return ""


def _clean_text(lines: list[str]) -> str:
    while lines and lines[-1].strip() in ("", "---"):
        lines.pop()
    text = "\n".join(lines)
    return "\n".join(line for line in text.splitlines() if line.strip() != "---").strip()


def _split_long_text(text: str, limit: int = MAX_CHUNK_CHARS, overlap: int = OVERLAP_CHARS) -> list[str]:
    text = text.strip()
    if len(text) <= limit:
        return [text]
    parts: list[str] = []
    start = 0
    while start < len(text):
        end = start + limit
        if end < len(text):
            boundary = text.rfind("\n", start, end)
            if boundary > start:
                end = boundary
        parts.append(text[start:end].strip())
        next_start = max(end - overlap, start + 1)
        if next_start <= start:
            break
        start = next_start
    return parts or [text]


def _iter_sections(lines: list[str]):
    section: str | None = None
    subsection: str | None = None
    buffer: list[str] = []
    for line in lines:
        stripped = line.strip()
        if stripped.startswith("## ") and not stripped.startswith("### "):
            if section is not None and buffer:
                yield section, subsection, buffer
            section = stripped[3:].strip()
            subsection = None
            buffer = []
        elif stripped.startswith("### "):
            if section is None:
                continue
            if buffer:
                yield section, subsection, buffer
            subsection = stripped[4:].strip()
            buffer = []
        else:
            buffer.append(line)
    if section is not None and buffer:
        yield section, subsection, buffer


def parse_kb(path: Path = KB_PATH) -> list[Chunk]:
    lines = path.read_text(encoding="utf-8").splitlines()
    chunks: list[Chunk] = []
    next_id = 0
    for section, subsection, buffer in _iter_sections(lines):
        text = _clean_text(buffer)
        if not text:
            continue
        tag = _tag_for(section)
        for piece in _split_long_text(text):
            chunks.append(
                Chunk(
                    id=next_id,
                    section=section,
                    subsection=subsection,
                    tag=tag,
                    text=piece,
                )
            )
            next_id += 1
    return chunks