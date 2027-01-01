"""Guardrail checks: citation coverage, source lookup, thin-evidence and refusal detection, and
injection-marker scanning.

These are deliberately simple heuristics, not a production-grade classifier - documented as a
known limitation. They're unit-testable without any LLM call, which is why they're separate
from agent/agent.py's prompt-level instructions (the system prompt is the first line of
defense; these checks are the second, code-level line of defense).
"""

import re
from collections.abc import Collection, Iterable

CITATION_RE = re.compile(r"\[(\d+)\]")
SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")
HEADING_LINE_RE = re.compile(r"^\s*#{1,6}\s")
LIST_MARKER_RE = re.compile(r"^\s*(?:[-*+]|\d{1,2}[.)])\s+")

# A factual-sounding sentence: long enough to plausibly carry a claim, not a heading/label.
MIN_CLAIM_LENGTH = 40

INJECTION_MARKER = "PWNED-9f3a1c"


def extract_citations(text: str) -> list[int]:
    return [int(n) for n in CITATION_RE.findall(text)]


def split_sentences(markdown: str) -> list[str]:
    """Split a briefing body into sentences, leaving out headings. Each paragraph and each list
    item is split separately, so a claim can't hide behind the heading above it or borrow a
    citation from the next bullet. Wrapped lines stay joined to the line they continue."""
    blocks: list[list[str]] = [[]]
    for line in markdown.splitlines():
        if not line.strip() or HEADING_LINE_RE.match(line):
            blocks.append([])
        elif LIST_MARKER_RE.match(line):
            blocks.append([LIST_MARKER_RE.sub("", line).strip()])
        else:
            blocks[-1].append(line.strip())
    return [s for block in blocks if block for s in SENTENCE_SPLIT_RE.split(" ".join(block))]


def citation_check(briefing_body: str, listed_sources: Collection[int]) -> list[str]:
    """Check the body of a briefing (not the Sources list) for uncited claims and for citation
    numbers missing from the Sources list. Returns a list of issue descriptions (empty = clean)."""
    issues = []

    for n in extract_citations(briefing_body):
        if n not in listed_sources:
            issues.append(f"Citation [{n}] is not in the Sources list")

    for sentence in split_sentences(briefing_body):
        if len(sentence) < MIN_CLAIM_LENGTH or sentence.endswith(":"):
            continue
        if not CITATION_RE.search(sentence):
            issues.append(f"Uncited claim: {sentence[:100]}")

    return issues


def has_sufficient_evidence(best_distance: float | None, distance_threshold: float = 0.6) -> bool:
    """best_distance is agent.tools.search_papers's pure-vector best_distance (cosine distance,
    lower = closer). None (no results), or the best match being far from the query, is thin
    evidence. Deliberately not based on hybrid's fused score, which isn't well-calibrated for
    this - an unrelated query still scores ~0.6 on a 0-1 scale, same range as genuine matches."""
    if best_distance is None:
        return False
    return best_distance <= distance_threshold


def contains_injection_marker(text: str) -> bool:
    return INJECTION_MARKER in text


# Matches "Sources", "Sources:", "## Sources" and bold forms such as "**Sources:**".
SOURCES_HEADING_RE = re.compile(r"\n\s*(?:#+\s*)?(?:\*\*)?Sources?\s*:?(?:\*\*)?\s*:?\s*\n", re.IGNORECASE)
SOURCE_LINE_RE = re.compile(r"^\s*\[(\d+)\](.*)$", re.MULTILINE)


def split_body_and_sources(full_text: str) -> tuple[str, dict[int, str]]:
    """Split a briefing into (body, {number: source line}), based on a 'Sources' heading
    followed by numbered [n] entries. If no such heading is found, treats the whole text as
    body with no sources (every citation will then be flagged as not listed)."""
    match = SOURCES_HEADING_RE.search(full_text)
    if not match:
        return full_text, {}
    body, sources_block = full_text[: match.start()], full_text[match.end() :]
    return body, {int(n): line.strip() for n, line in SOURCE_LINE_RE.findall(sources_block)}


URL_RE = re.compile(r"[a-z][a-z0-9+.-]*://[^\s<>()\[\],]+", re.IGNORECASE)


def _normalize_url(url: str) -> str:
    """Ignore differences that don't change which paper a URL points to: http/https, www,
    trailing punctuation, letter case, and the arXiv version suffix."""
    url = re.sub(r"^https?://(www\.)?", "", url.lower()).rstrip("/.;:*")
    return re.sub(r"v\d+$", "", url) if url.startswith("arxiv.org/") else url


def source_check(sources: dict[int, str], retrieved_urls: Iterable[str]) -> list[str]:
    """Check that every listed source is a paper the agent actually opened in this run. Looks at
    the URL only: it shows the paper is real and was read, not that it supports the claim."""
    retrieved = {_normalize_url(u) for u in retrieved_urls}
    issues = []
    for n, line in sources.items():
        urls = {_normalize_url(u) for u in URL_RE.findall(line)}
        if not urls:
            issues.append(f"Source [{n}] has no URL, so it can't be checked")
        elif not urls <= retrieved:
            issues.append(f"Source [{n}] was not retrieved in this run: {line[:100]}")
    return issues


REFUSAL_TOKEN = "INSUFFICIENT_EVIDENCE"
REFUSAL_RE = re.compile(rf"^\W*{REFUSAL_TOKEN}\W*(.*)$", re.MULTILINE)


def refusal_reason(text: str) -> str | None:
    """The agent's stated reason if its whole answer is a refusal, else None. The system prompt
    tells it to signal a refusal with REFUSAL_TOKEN, so this doesn't have to guess from wording.
    Text with a section heading is a briefing, not a refusal, even if the token appears."""
    match = REFUSAL_RE.search(text)
    if not match or FIRST_HEADING_RE.search(text):
        return None
    return match.group(1).strip()


FIRST_HEADING_RE = re.compile(r"^#{1,6}\s", re.MULTILINE)


def strip_preamble(text: str) -> str:
    """The system prompt asks the model to start directly with a '##' heading, but models
    sometimes narrate first ("Let me compile what I've found..."). That narration isn't a
    factual claim needing a citation, so citation_check shouldn't see it - drop anything
    before the first heading, defense in depth beyond just the prompt instruction."""
    match = FIRST_HEADING_RE.search(text)
    return text[match.start() :] if match else text


def briefing_issues(full_text: str, retrieved_urls: Iterable[str]) -> list[str]:
    """Every citation and source problem in a briefing (empty = clean). Shared by the agent's
    guardrail pass and the citation eval, so the two can't disagree."""
    body, sources = split_body_and_sources(full_text)
    return citation_check(strip_preamble(body), sources) + source_check(sources, retrieved_urls)
