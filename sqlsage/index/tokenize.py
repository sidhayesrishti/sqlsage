"""Identifier-aware tokenisation shared by BM25, value matching and documents.

Schema identifiers and natural language must land in the same token space:
``InvoiceLine``, ``invoice_line`` and "invoice lines" should all produce
``invoice`` + ``line``. So we

* split snake_case, kebab-case, camelCase/PascalCase and letter/digit runs
  (``HTTPServer2xx`` -> ``http server 2 xx``),
* lower-case,
* apply a deliberately light plural stemmer (``customers`` -> ``customer``,
  ``categories`` -> ``category``) that leaves ``status``/``address`` alone,
* drop English stopwords (but never in identifiers, where ``by``/``to`` can
  be meaningful parts of a name — we only filter for natural-language queries).
"""

from __future__ import annotations

import re
from collections.abc import Iterable

_CAMEL_BOUNDARY = re.compile(
    r"""
    (?<=[a-z])(?=[A-Z])            # fooBar   -> foo|Bar
    | (?<=[A-Z])(?=[A-Z][a-z])     # HTTPServer -> HTTP|Server
    | (?<=[A-Za-z])(?=[0-9])       # col2     -> col|2
    | (?<=[0-9])(?=[A-Za-z])       # 2nd      -> 2|nd
    """,
    re.VERBOSE,
)
_WORD = re.compile(r"[A-Za-z0-9]+")

STOPWORDS = frozenset(
    """
    a an the and or of in on at to for from by with without as is are was were be been being
    what which who whom whose when where why how all any each every some many much more most
    do does did done have has had having i me my we our you your they their them it its this
    that these those there here than then so such not no nor only own same too very can will
    just should would could shall may might must per into onto over under between about above
    below up down out off again further once show list give find get tell return display
    please number count
    """.split()  # noqa: SIM905 - a word block is easier to maintain than a list literal
)
# "number"/"count" are stopped because they describe the *aggregate*, not the
# schema ("number of customers" is about customers). They are only removed
# from queries, never from documents.

_KEEP_S = ("ss", "us", "is", "os", "as", "ys")


def stem(token: str) -> str:
    if len(token) <= 3 or token.isdigit():
        return token
    if token.endswith("ies") and len(token) > 4:
        return token[:-3] + "y"
    if token.endswith(("ches", "shes", "xes", "sses", "zes")):
        return token[:-2]
    if token.endswith("s") and not token.endswith(_KEEP_S):
        return token[:-1]
    return token


def split_identifier(text: str, *, lower: bool = True) -> list[str]:
    """Split into word pieces (lower-cased by default), without stemming or stopwords."""
    pieces: list[str] = []
    for word in _WORD.findall(text):
        pieces.extend(p.lower() if lower else p for p in _CAMEL_BOUNDARY.split(word) if p)
    return pieces


def tokenize(text: str, *, remove_stopwords: bool = False) -> list[str]:
    tokens = [stem(t) for t in split_identifier(text)]
    if remove_stopwords:
        tokens = [t for t in tokens if t not in STOPWORDS]
    return tokens


def identifier_tokens(name: str) -> list[str]:
    """Tokens for a schema identifier, plus its whole lower-cased form.

    The joined form lets a question that literally contains ``invoiceline``
    or ``customer_id`` match exactly, while the pieces handle paraphrases.
    """
    tokens = tokenize(name)
    whole = re.sub(r"[^a-z0-9]", "", name.lower())
    if len(tokens) > 1 and whole:
        tokens.append(whole)
    return tokens


def humanize(name: str) -> str:
    """``InvoiceLine`` / ``invoice_line`` -> ``invoice line`` (for dense documents)."""
    return " ".join(split_identifier(name))


def query_tokens(text: str) -> list[str]:
    return tokenize(text, remove_stopwords=True)


def unique(tokens: Iterable[str]) -> list[str]:
    return list(dict.fromkeys(tokens))
