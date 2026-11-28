"""Structure-aware chunking.

1. Split each document into its numbered sections ("4.2 Sick Leave"), so a chunk
   never mixes two policy rules and every chunk can be cited by section.
2. Only sections longer than `chunk_size` are split further, with overlap.
3. Each chunk's text starts with a short context header
   ("Leave Policy > 4. Types of Leave > 4.2 Sick Leave"). The header is embedded
   with the body, so a chunk that only says "10 days per year" still matches a
   question about sick leave (contextual chunk headers).
"""

import hashlib
import re
from dataclasses import dataclass

from langchain_text_splitters import RecursiveCharacterTextSplitter

from app.rag.documents import PolicyDocument

MD_HEADING = re.compile(r"^(#{1,4})\s+(.+?)\s*$")
# PDF text has no '#'. Detect numbered headings such as "4." / "4.2" followed by a Title.
PDF_HEADING = re.compile(r"^(\d{1,2}(?:\.\d{1,2})*)\.?\s+([A-Z][^.:;]{2,80})$")


@dataclass
class Chunk:
    chunk_id: str
    text: str  # what gets embedded / indexed (context header + body)
    body: str  # body only, for display
    metadata: dict


@dataclass
class _Section:
    path: list[str]  # e.g. ["4. Types of Leave", "4.2 Sick Leave"]
    lines: list[str]
    page: int = -1


def _md_sections(text: str) -> list[_Section]:
    sections: list[_Section] = []
    stack: list[tuple[int, str]] = []  # (level, heading)
    current = _Section(path=[], lines=[])
    in_code = False
    for line in text.splitlines():
        if line.strip().startswith("```"):
            in_code = not in_code
        match = None if in_code else MD_HEADING.match(line)
        if match:
            level, heading = len(match.group(1)), match.group(2).strip()
            sections.append(current)
            if level == 1:  # document title, not a section
                stack = []
                current = _Section(path=[], lines=[])
                continue
            stack = [(lvl, h) for lvl, h in stack if lvl < level] + [(level, heading)]
            current = _Section(path=[h for _, h in stack], lines=[])
        else:
            current.lines.append(line)
    sections.append(current)
    return sections


def _pdf_sections(pages: list[tuple[int, str]]) -> list[_Section]:
    sections: list[_Section] = []
    stack: list[tuple[int, str]] = []
    current = _Section(path=[], lines=[], page=pages[0][0] if pages else -1)
    for page_no, page_text in pages:
        for line in page_text.splitlines():
            stripped = line.strip()
            match = PDF_HEADING.match(stripped)
            if match:
                number = match.group(1)
                level = number.count(".") + 2  # "4" -> 2 (like ##), "4.2" -> 3 (like ###)
                heading = f"{number}{'.' if '.' not in number else ''} {match.group(2).strip()}"
                sections.append(current)
                stack = [(lvl, h) for lvl, h in stack if lvl < level] + [(level, heading)]
                current = _Section(path=[h for _, h in stack], lines=[], page=page_no)
            else:
                current.lines.append(stripped)
    sections.append(current)
    # Text before the first numbered heading in a PDF is the title block; skip it.
    return [s for s in sections if s.path]


def _chunk_id(doc_id: str, index: int, text: str) -> str:
    digest = hashlib.sha1(text.encode("utf-8")).hexdigest()[:10]
    return f"{doc_id}::{index:03d}::{digest}"


def chunk_document(doc: PolicyDocument, *, chunk_size: int = 1000, chunk_overlap: int = 150) -> list[Chunk]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n| ", "\n- ", "\n", ". ", " "],
    )
    sections = _pdf_sections(doc.pages) if doc.file_type == "pdf" else _md_sections(doc.text)

    chunks: list[Chunk] = []
    for section in sections:
        body = "\n".join(section.lines).strip()
        body = re.sub(r"\n{3,}", "\n\n", body)
        if not body or re.fullmatch(r"[-=\s]+", body):
            continue
        section_title = section.path[-1] if section.path else "Overview"
        section_path = " > ".join(section.path) if section.path else "Overview"
        header = f"{doc.title} > {section_path}"
        pieces = [body] if len(body) <= chunk_size else splitter.split_text(body)
        for part_no, piece in enumerate(pieces):
            text = f"{header}\n\n{piece}"
            index = len(chunks)
            chunks.append(
                Chunk(
                    chunk_id=_chunk_id(doc.doc_id, index, text),
                    text=text,
                    body=piece,
                    metadata={
                        **doc.metadata(),
                        "section": section_title,
                        "section_path": section_path,
                        "page": section.page,
                        "chunk_index": index,
                        "part": part_no,
                    },
                )
            )
    return chunks
