"""Static checks for LLM-written Cypher (the first of the graph's safety layers).

The others are in store.py: HR queries run in a READ transaction (Neo4j itself rejects
writes there); scoped queries run in a transaction that is always rolled back; plus a
time limit and a row cap.
"""

import re

from app.core.errors import DomainError

MAX_CYPHER_LENGTH = 4000
_STRING = re.compile(r"'(?:[^'\\]|\\.)*'|\"(?:[^\"\\]|\\.)*\"")
_COMMENT = re.compile(r"//[^\n]*|/\*.*?\*/", re.S)
# Write clauses and procedure calls. Admin commands (SHOW, GRANT, START DATABASE, ...) are whole
# statements, so the STARTS check already rules them out.
FORBIDDEN = re.compile(
    r"\b(CREATE|MERGE|DELETE|DETACH|SET|REMOVE|DROP|FOREACH|LOAD\s+CSV)\b|\bCALL\s+(?!\{)|\b(apoc|dbms|gds)\.",
    re.I,
)
STARTS = re.compile(r"^(OPTIONAL\s+MATCH|MATCH|WITH|UNWIND|RETURN|CALL\s*\{)\b", re.I)


class UnsafeCypherError(DomainError):
    status_code = 422


def validate_cypher(cypher: str) -> str:
    """Returns the query without comments or trailing semicolons, or raises UnsafeCypherError."""
    text = (cypher or "").strip()
    masked = _COMMENT.sub(" ", _STRING.sub("''", text)).strip()
    while masked.endswith(";"):
        masked = masked[:-1].rstrip()
    if not masked:
        raise UnsafeCypherError("Empty query")
    if len(text) > MAX_CYPHER_LENGTH:
        raise UnsafeCypherError("Query is too long")
    if ";" in masked:
        raise UnsafeCypherError("Only a single statement is allowed")
    if not STARTS.match(masked):
        raise UnsafeCypherError("Only read queries (MATCH ... RETURN) are allowed")
    for bad in FORBIDDEN.finditer(masked):
        before = masked[: bad.start()]
        if before.endswith(".") or re.search(r"\bAS\s*$", before, re.I):
            continue  # a property (n.set) or a column alias (AS remove), not a clause
        raise UnsafeCypherError(f"'{bad.group(0).strip()}' is not allowed: the knowledge graph is read-only")
    if not re.search(r"\bRETURN\b", masked, re.I):
        raise UnsafeCypherError("The query must RETURN something")
    # strip comments from the original too (keeps string literals intact), then trailing semicolons
    clean = _COMMENT.sub(" ", text).strip()
    while clean.endswith(";"):
        clean = clean[:-1].rstrip()
    return clean


# Relationships between two different node types: there is only one possible direction, so a
# query that writes the arrow the wrong way round would silently return nothing. Matching
# them undirected removes that whole class of mistake. Relationships between nodes of the
# same type keep their direction, because it carries meaning (who reports to whom, which
# policy replaced which): REPORTS_TO, SUPERSEDES, RELATED_TO.
DIRECTION_FREE = {"REQUESTED", "OF_TYPE", "BREAKS", "HAS_SECTION", "DEFINED_IN", "APPLIES_TO",
                  "HAS_ROLE", "WORKS_SHIFT", "IN_STREAM"}
_REL = re.compile(r"(<-|-)\[([^\]]*)\](->|-)")


def relax_directions(cypher: str) -> str:
    def fix(m: re.Match) -> str:
        types = set(re.findall(r"[A-Z_]{3,}", m.group(2).split("{")[0]))
        if types and types <= DIRECTION_FREE:
            return f"-[{m.group(2)}]-"
        return m.group(0)

    return _REL.sub(fix, cypher)
