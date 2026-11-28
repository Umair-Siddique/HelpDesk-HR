"""Render selected Markdown policies to PDF (real HR knowledge bases are mixed-format).

    python scripts/build_pdfs.py

Sources live in data/policy_sources/*.md; PDFs are written to data/policies/.
Front-matter fields are stored in the PDF document-info dictionary so the loader
can recover doc_id, version, effective date, etc.
"""

import re
import sys
from pathlib import Path

import yaml
from pypdf import PdfReader, PdfWriter
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import ListFlowable, ListItem, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

BACKEND = Path(__file__).resolve().parents[1]
SOURCES = BACKEND / "data" / "policy_sources"
OUT = BACKEND / "data" / "policies"
FRONT_MATTER = re.compile(r"^---\s*\n(.*?)\n---\s*\n", re.DOTALL)

styles = getSampleStyleSheet()
H1 = ParagraphStyle("H1", parent=styles["Title"], fontSize=18, spaceAfter=4)
META = ParagraphStyle("Meta", parent=styles["Normal"], fontSize=8, textColor=colors.grey, spaceAfter=10)
H2 = ParagraphStyle("H2", parent=styles["Heading2"], fontSize=13, spaceBefore=10, spaceAfter=4)
H3 = ParagraphStyle("H3", parent=styles["Heading3"], fontSize=11, spaceBefore=6, spaceAfter=3)
BODY = ParagraphStyle("Body", parent=styles["BodyText"], fontSize=9.5, leading=13)
CELL = ParagraphStyle("Cell", parent=BODY, fontSize=8.5, leading=11)


def inline(text: str) -> str:
    text = text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    text = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", text)
    return re.sub(r"(?<!\*)\*(?!\*)(.+?)\*", r"<i>\1</i>", text)


def render(md_path: Path) -> Path:
    content = md_path.read_text(encoding="utf-8")
    match = FRONT_MATTER.match(content)
    meta = yaml.safe_load(match.group(1)) if match else {}
    body = content[match.end():] if match else content

    story, bullets, table = [], [], []

    def flush():
        nonlocal bullets, table
        if bullets:
            story.append(ListFlowable([ListItem(Paragraph(inline(b), BODY)) for b in bullets], bulletType="bullet", leftIndent=12))
            bullets = []
        if table:
            rows = [r for r in table if not re.fullmatch(r"\|?[\s:|-]+\|?", "".join(r))]
            data = [[Paragraph(inline(c), CELL) for c in r] for r in rows]
            t = Table(data, repeatRows=1, hAlign="LEFT")
            t.setStyle(TableStyle([
                ("GRID", (0, 0), (-1, -1), 0.4, colors.lightgrey),
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#eef2f7")),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
            ]))
            story.append(t)
            story.append(Spacer(1, 4))
            table = []

    for line in body.splitlines():
        s = line.strip()
        if s.startswith("|"):
            if bullets:
                flush()
            table.append([c.strip() for c in s.strip("|").split("|")])
            continue
        if re.match(r"^[-*]\s+", s):
            if table:
                flush()
            bullets.append(re.sub(r"^[-*]\s+", "", s))
            continue
        flush()
        if not s:
            continue
        if s.startswith("# "):
            story.append(Paragraph(inline(s[2:]), H1))
            story.append(Paragraph(
                f"Version {meta.get('version')} · Effective {meta.get('effective_date')} · Owner: {meta.get('owner')}", META))
        elif s.startswith("## "):
            story.append(Paragraph(inline(s[3:]), H2))
        elif s.startswith("### "):
            story.append(Paragraph(inline(s[4:]), H3))
        else:
            story.append(Paragraph(inline(s), BODY))
    flush()

    out = OUT / f"{md_path.stem}.pdf"
    doc = SimpleDocTemplate(
        str(out), pagesize=A4, leftMargin=18 * mm, rightMargin=18 * mm, topMargin=16 * mm, bottomMargin=16 * mm,
        title=str(meta.get("title", "")), author=str(meta.get("owner", "")), subject=str(meta.get("category", "")),
        keywords=", ".join(meta.get("keywords") or []),
    )
    doc.build(story)
    _write_custom_metadata(out, meta)
    return out


def _write_custom_metadata(path: Path, meta: dict) -> None:
    """Store front-matter fields as custom PDF info keys (read back by app/rag/documents.py)."""
    reader = PdfReader(path)
    writer = PdfWriter(clone_from=reader)
    writer.add_metadata({
        "/Title": str(meta.get("title", "")),
        "/Keywords": ", ".join(meta.get("keywords") or []),
        "/DocId": str(meta.get("doc_id", "")),
        "/Category": str(meta.get("category", "")),
        "/Version": str(meta.get("version", "")),
        "/EffectiveDate": str(meta.get("effective_date", "")),
        "/Status": str(meta.get("status", "active")),
        "/Owner": str(meta.get("owner", "")),
        "/AppliesTo": str(meta.get("applies_to", "")),
    })
    with open(path, "wb") as f:
        writer.write(f)


if __name__ == "__main__":
    SOURCES.mkdir(parents=True, exist_ok=True)
    sources = sorted(SOURCES.glob("*.md"))
    if not sources:
        sys.exit(f"No Markdown sources in {SOURCES}")
    for src in sources:
        print("wrote", render(src).relative_to(BACKEND))
