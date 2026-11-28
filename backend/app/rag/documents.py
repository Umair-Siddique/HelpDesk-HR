"""Load policy documents (Markdown, text, PDF) with their metadata.

Markdown/text files carry YAML front matter (doc_id, title, category, version,
effective_date, status, owner, applies_to, keywords). PDFs carry the same fields
in the PDF document-info dictionary (written by scripts/build_pdfs.py).
"""

import hashlib
import re
from dataclasses import dataclass, field
from pathlib import Path

import yaml
from pypdf import PdfReader

SUPPORTED_SUFFIXES = {".md", ".txt", ".pdf"}
FRONT_MATTER = re.compile(r"^---\s*\n(.*?)\n---\s*\n", re.DOTALL)
PDF_META_KEYS = {
    "/DocId": "doc_id",
    "/Category": "category",
    "/Version": "version",
    "/EffectiveDate": "effective_date",
    "/Status": "status",
    "/Owner": "owner",
    "/AppliesTo": "applies_to",
    "/Keywords": "keywords",
    "/Title": "title",
}


@dataclass
class PolicyDocument:
    doc_id: str
    title: str
    category: str
    version: str
    effective_date: str
    status: str
    owner: str
    applies_to: str
    keywords: list[str]
    source: str  # file name inside the policies directory
    file_type: str  # md | txt | pdf
    text: str  # body text (front matter removed)
    sha256: str
    # For PDFs: (page_number, text) so chunks can cite a page.
    pages: list[tuple[int, str]] = field(default_factory=list)

    def metadata(self) -> dict:
        return {
            "doc_id": self.doc_id,
            "title": self.title,
            "category": self.category,
            "version": self.version,
            "effective_date": self.effective_date,
            "status": self.status,
            "owner": self.owner,
            "applies_to": self.applies_to,
            "keywords": ", ".join(self.keywords),
            "source": self.source,
            "file_type": self.file_type,
        }


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _keywords(value) -> list[str]:
    if not value:
        return []
    if isinstance(value, str):
        return [k.strip() for k in value.split(",") if k.strip()]
    return [str(k).strip() for k in value]


def _build(meta: dict, *, path: Path, file_type: str, text: str, digest: str, pages=None) -> PolicyDocument:
    title = str(meta.get("title") or path.stem.replace("-", " ").title())
    return PolicyDocument(
        doc_id=str(meta.get("doc_id") or path.stem),
        title=title,
        category=str(meta.get("category") or "general"),
        version=str(meta.get("version") or "1.0"),
        effective_date=str(meta.get("effective_date") or ""),
        status=str(meta.get("status") or "active"),
        owner=str(meta.get("owner") or "Human Resources"),
        applies_to=str(meta.get("applies_to") or ""),
        keywords=_keywords(meta.get("keywords")),
        source=path.name,
        file_type=file_type,
        text=text.strip(),
        sha256=digest,
        pages=pages or [],
    )


def load_markdown(path: Path) -> PolicyDocument:
    raw = path.read_bytes()
    content = raw.decode("utf-8")
    meta: dict = {}
    match = FRONT_MATTER.match(content)
    if match:
        meta = yaml.safe_load(match.group(1)) or {}
        content = content[match.end():]
    return _build(meta, path=path, file_type=path.suffix.lstrip("."), text=content, digest=_sha256(raw))


def load_pdf(path: Path) -> PolicyDocument:
    raw = path.read_bytes()
    reader = PdfReader(path)
    info = reader.metadata or {}
    meta = {name: info.get(key) for key, name in PDF_META_KEYS.items() if info.get(key)}
    pages = [(i + 1, (page.extract_text() or "").strip()) for i, page in enumerate(reader.pages)]
    text = "\n\n".join(t for _, t in pages)
    return _build(meta, path=path, file_type="pdf", text=text, digest=_sha256(raw), pages=pages)


def load_document(path: Path) -> PolicyDocument:
    if path.suffix.lower() == ".pdf":
        return load_pdf(path)
    return load_markdown(path)


def load_policy_documents(directory: Path) -> list[PolicyDocument]:
    docs = [
        load_document(p)
        for p in sorted(directory.iterdir())
        if p.is_file() and p.suffix.lower() in SUPPORTED_SUFFIXES and not p.name.startswith(".")
    ]
    seen: dict[str, str] = {}
    for d in docs:
        if d.doc_id in seen:
            raise ValueError(f"Duplicate doc_id '{d.doc_id}' in {seen[d.doc_id]} and {d.source}")
        seen[d.doc_id] = d.source
    return docs
