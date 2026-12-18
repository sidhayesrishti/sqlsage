"""Pull the SQL query out of a free-form model reply.

Local models are asked for one fenced ```sql block, but replies vary:
prose before and after the block, a bare ``` fence, a missing closing fence
(truncated output), ``<think>...</think>`` reasoning from reasoning models,
"SQL:" prefixes, or no fence at all. Extraction tries, in order:

1. fenced blocks tagged ``sql`` (or ``sqlite``/``postgresql``/...). If
   there are several, the *last* one that contains a query wins, because
   models that "think out loud" put their final answer last. A tagged block
   holding some other statement (``DELETE ...``) is still returned: rejecting
   it is the validator's job, and its message says *why*;
2. untagged fenced blocks that contain a query;
3. an unterminated fence (output cut off by ``max_tokens``);
4. the first ``SELECT``/``WITH`` statement in the raw text, up to a
   semicolon or a blank line followed by prose.

The result is stripped of comments-only lines at the ends and of trailing
semicolons. Anything else (safety, parsing) is the validator's job.
"""

from __future__ import annotations

import re

from sqlsage.core.errors import SQLExtractionError

_THINK = re.compile(r"<think>.*?(</think>|$)", re.DOTALL | re.IGNORECASE)
_FENCE = re.compile(r"```[ \t]*([A-Za-z0-9_+-]*)[ \t]*\n(.*?)```", re.DOTALL)
_OPEN_FENCE = re.compile(r"```[ \t]*([A-Za-z0-9_+-]*)[ \t]*\n(.*)$", re.DOTALL)
_SQL_TAGS = {"sql", "sqlite", "postgres", "postgresql", "pgsql", "psql", "mysql", "tsql", "ansi"}
_QUERY_START = re.compile(r"^\s*(\(\s*)*(SELECT|WITH)\b", re.IGNORECASE)
# Upper-case keyword anywhere ("Here it is: SELECT ..."), else a lower-case query at a
# line start. A bare case-insensitive search would fire on prose ("I will select ...").
_INLINE_QUERY = re.compile(r"\bSELECT\b|\bWITH\b(?=\s+\w+\s+AS\s*\()")
_LINE_QUERY = re.compile(r"^[ \t]*(select|with)\b", re.IGNORECASE | re.MULTILINE)
_PREFIX = re.compile(r"^\s*(SQL(\s+query)?|Query|Answer)\s*:\s*", re.IGNORECASE)


def _looks_like_query(text: str) -> bool:
    body = "\n".join(line for line in text.splitlines() if not line.strip().startswith("--"))
    return bool(_QUERY_START.match(_PREFIX.sub("", body)))


def _clean(sql: str) -> str:
    sql = _PREFIX.sub("", sql.strip())
    lines = sql.splitlines()
    while lines and (not lines[-1].strip() or lines[-1].strip().startswith("--")):
        lines.pop()
    while lines and (not lines[0].strip() or lines[0].strip().startswith("--")):
        lines.pop(0)
    return "\n".join(lines).strip().rstrip(";").strip()


def _from_prose(text: str) -> str | None:
    match = _INLINE_QUERY.search(text) or _LINE_QUERY.search(text)
    if match is None:
        return None
    rest = text[match.start() :]
    end = rest.find(";")
    if end != -1:
        rest = rest[:end]
    # Stop at a blank line followed by something that is not SQL-ish prose.
    paragraphs = re.split(r"\n\s*\n", rest)
    sql = paragraphs[0]
    for para in paragraphs[1:]:
        if re.match(
            r"^\s*(FROM|WHERE|JOIN|GROUP|ORDER|HAVING|LIMIT|UNION|AND|OR|ON)\b", para, re.I
        ):
            sql += "\n" + para
        else:
            break
    return sql


def extract_sql(text: str) -> str:
    """Return the SQL query in ``text`` or raise :class:`SQLExtractionError`."""
    reply = _THINK.sub("", text or "").strip()
    if not reply:
        raise SQLExtractionError("The model returned an empty reply.", text or "")

    fenced = _FENCE.findall(reply)
    tagged = [body for tag, body in fenced if tag.lower() in _SQL_TAGS and _clean(body)]
    queries = [body for body in tagged if _looks_like_query(body)]
    if queries:
        return _clean(queries[-1])
    if tagged:
        # A SQL block that is not a query (e.g. DELETE): hand it to the validator, whose
        # "only SELECT is allowed" feedback is more useful than "no SQL found".
        return _clean(tagged[-1])
    untagged = [body for tag, body in fenced if _looks_like_query(body)]
    if untagged:
        return _clean(untagged[-1])

    if not fenced:
        open_fence = _OPEN_FENCE.search(reply)
        if open_fence and _looks_like_query(open_fence.group(2)):
            return _clean(open_fence.group(2))

    candidate = _from_prose(reply if not fenced else _FENCE.sub("", reply))
    if candidate and _clean(candidate):
        return _clean(candidate)
    raise SQLExtractionError(
        "No SQL query found in the reply. Answer with a single SELECT query "
        "inside a ```sql code block.",
        text,
    )
