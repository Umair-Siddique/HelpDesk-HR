"""Extract concrete rules from the policy documents with an LLM (run once, output reviewed).

    python -m app.graph.extract                       # uses LLM_MODEL
    python -m app.graph.extract --model gpt-5.4-mini  # a stronger model for a one-off job

Writes data/graph/policy_rules.json. The graph build reads that file, so building the
graph needs no LLM calls. Every extracted rule must quote its policy word for word:
rules whose quote is not in the document, or whose number is not in the quote, are
rejected, so an invented rule cannot reach the graph.
"""

import argparse
import hashlib
import json
import re
from datetime import datetime
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

from app.core.config import DATA_DIR, get_settings
from app.rag.chunking import chunk_document
from app.rag.documents import PolicyDocument, load_policy_documents

RULES_FILE = DATA_DIR / "graph" / "policy_rules.json"
LEAVE_CODES = {"annual": "ANNUAL", "sick": "SICK", "casual": "CASUAL", "maternity": "MATERNITY",
               "paternity": "PATERNITY", "bereavement": "BEREAVEMENT", "unpaid": "UNPAID"}
SHIFTS = ["Split", "Morning", "General", "Late Morning", "Flexible", "Afternoon", "Evening", "Night"]
STREAMS = ["Support", "Development", "Analytics", "Compliance", "Testing"]
EXPENSE_CATEGORIES = ["travel", "accommodation", "meals", "equipment", "training", "internet", "other"]


class ExtractedRule(BaseModel):
    subject_type: Literal["leave_type", "shift", "expense_category", "stream", "employment_type", "role", "general"]
    subject: str = Field(description="What the rule applies to, e.g. CASUAL, Night, accommodation, contract, manager")
    attribute: str = Field(description="snake_case name, e.g. max_consecutive_days, allowance_per_shift")
    value: str = Field(description="The number or short value exactly as written, e.g. 2, INR 7,000, 60")
    unit: str | None = Field(description="e.g. days, INR, months, percent; null if none")
    condition: str | None = Field(description="When the rule applies, if it has a condition; else null")
    quote: str = Field(description="The exact sentence or table row from the policy, copied word for word")


class ExtractedRules(BaseModel):
    rules: list[ExtractedRule]


PROMPT = """Extract the concrete rules from this HR policy of ABC Corporation.
A rule is a specific entitlement, limit, allowance, amount, deadline, notice period, approval
requirement or eligibility condition. Skip purpose, scope, contact details and general statements
that have no concrete value or condition. Never invent a rule.

For each rule:
- subject_type and subject: what it applies to.
  leave_type: ANNUAL, SICK, CASUAL, MATERNITY, PATERNITY, BEREAVEMENT or UNPAID
  shift: {shifts}
  expense_category: {categories}
  stream: {streams}
  employment_type: full_time or contract
  role: e.g. manager
  general: anything else, with a 1-3 word topic as the subject
- attribute: snake_case, e.g. annual_entitlement_days, max_consecutive_days, allowance_per_shift,
  hotel_limit_per_night, claim_deadline_days, notice_period_days, approval_threshold
- value and unit, condition (or null)
- quote: the exact sentence or table row from the policy, copied word for word.

Policy: {title} (version {version}, effective {effective})

{text}"""


def _norm(text: str) -> str:
    text = text.replace("’", "'").replace("“", '"').replace("”", '"').replace("–", "-").replace("—", "-")
    return re.sub(r"\s+", " ", text.replace("|", " ")).strip().lower()


def _digits(text: str) -> set[str]:
    return set(re.findall(r"\d+(?:\.\d+)?", text.replace(",", "")))


def normalise_subject(rule: ExtractedRule) -> tuple[str, str]:
    kind, subject = rule.subject_type, rule.subject.strip()
    low = subject.lower().replace(" leave", "").strip()
    if kind == "leave_type":
        code = subject.upper() if subject.upper() in LEAVE_CODES.values() else LEAVE_CODES.get(low)
        return ("leave_type", code) if code else ("general", subject)
    if kind == "shift":
        match = next((s for s in SHIFTS if s.lower() == low or s.lower() == low.replace(" shift", "")), None)
        return ("shift", match) if match else ("general", subject)
    if kind == "expense_category":
        return ("expense_category", low) if low in EXPENSE_CATEGORIES else ("general", subject)
    if kind == "stream":
        match = next((s for s in STREAMS if s.lower() == low), None)
        return ("stream", match) if match else ("general", subject)
    if kind == "employment_type":
        value = "contract" if "contract" in low else "full_time" if "full" in low else None
        return ("employment_type", value) if value else ("general", subject)
    return kind, subject


def validate(doc: PolicyDocument, rules: list[ExtractedRule]) -> tuple[list[dict], list[dict]]:
    """Keep only rules quoted word for word, and locate each quote's section."""
    doc_text = _norm(doc.text)
    chunks = chunk_document(doc)
    kept, rejected, seen = [], [], set()
    for r in rules:
        quote = _norm(r.quote)
        reason = None
        if len(quote) < 12 or quote not in doc_text:
            reason = "quote not found in the policy"
        elif _digits(r.value) and not _digits(r.value) <= _digits(r.quote):
            reason = "value not in the quote"
        chunk = next((c for c in chunks if quote[:80] in _norm(c.body)), None)
        if reason is None and chunk is None:
            reason = "section not found"
        if reason:
            rejected.append({"doc_id": doc.doc_id, "quote": r.quote[:200], "reason": reason})
            continue
        kind, subject = normalise_subject(r)
        attribute = re.sub(r"[^a-z0-9]+", "_", r.attribute.lower()).strip("_")
        key = (kind, subject, attribute, quote)
        if key in seen:
            continue
        seen.add(key)
        kept.append({
            "rule_id": f"{doc.doc_id}:{hashlib.sha1('|'.join(key).encode()).hexdigest()[:10]}",
            "doc_id": doc.doc_id, "section": chunk.metadata["section"], "section_path": chunk.metadata["section_path"],
            "subject_type": kind, "subject": subject, "attribute": attribute, "value": r.value.strip(),
            "unit": r.unit, "condition": r.condition, "text": r.quote.strip(),
        })
    return kept, rejected


def extract(model: str | None = None) -> dict:
    from app.rag.llm import build_chat_model

    settings = get_settings()
    # Long output (a list of rules) plus reasoning: needs more room than the per-answer cap.
    llm = build_chat_model(settings, model, max_tokens=16000).with_structured_output(ExtractedRules)
    out = {"generated_at": datetime.now().isoformat(timespec="seconds"), "model": model or settings.llm_model,
           "documents": {}, "rules": [], "rejected": []}
    for doc in load_policy_documents(settings.policies_dir):
        result: ExtractedRules = llm.invoke(PROMPT.format(
            shifts=", ".join(SHIFTS), categories=", ".join(EXPENSE_CATEGORIES), streams=", ".join(STREAMS),
            title=doc.title, version=doc.version, effective=doc.effective_date, text=doc.text,
        ))
        kept, rejected = validate(doc, result.rules)
        out["documents"][doc.doc_id] = {"sha256": doc.sha256, "rules": len(kept), "rejected": len(rejected)}
        out["rules"] += kept
        out["rejected"] += rejected
        print(f"  {doc.doc_id:<34} {len(kept):>3} rules kept, {len(rejected)} rejected")
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", help="model for this one-off extraction (default: LLM_MODEL)")
    args = parser.parse_args()
    result = extract(args.model)
    RULES_FILE.parent.mkdir(parents=True, exist_ok=True)
    RULES_FILE.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n{len(result['rules'])} rules saved to {RULES_FILE.relative_to(Path.cwd()) if RULES_FILE.is_relative_to(Path.cwd()) else RULES_FILE}"
          f" ({len(result['rejected'])} rejected). Review the file before building the graph.")


if __name__ == "__main__":
    main()
