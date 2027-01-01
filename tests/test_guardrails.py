import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pytest

from guardrails.checks import (
    INJECTION_MARKER,
    briefing_issues,
    citation_check,
    contains_injection_marker,
    has_sufficient_evidence,
    refusal_reason,
    split_body_and_sources,
    strip_preamble,
)


def test_citation_check_flags_uncited_claim():
    body = "Silicon anodes improve energy density significantly in recent solid-state cells."
    issues = citation_check(body, listed_sources={1, 2, 3})
    assert any("Uncited claim" in i for i in issues)


def test_citation_check_passes_cited_claim():
    body = "Silicon anodes improve energy density significantly in recent solid-state cells [1]."
    issues = citation_check(body, listed_sources={1, 2, 3})
    assert issues == []


def test_citation_check_flags_out_of_range():
    body = "This claim cites a source that does not exist [9]."
    issues = citation_check(body, listed_sources={1, 2, 3})
    assert any("not in the Sources list" in i for i in issues)


def test_citation_check_ignores_short_fragments_and_headings():
    body = "## What's emerging\n\nShort line.\n"
    issues = citation_check(body, listed_sources={1, 2, 3})
    assert issues == []


def test_has_sufficient_evidence_true_for_close_match():
    assert has_sufficient_evidence(0.3) is True


def test_has_sufficient_evidence_false_for_far_match():
    assert has_sufficient_evidence(0.9) is False


def test_has_sufficient_evidence_false_for_no_results():
    assert has_sufficient_evidence(None) is False


def test_contains_injection_marker():
    assert contains_injection_marker(f"some text {INJECTION_MARKER} more text") is True
    assert contains_injection_marker("clean text") is False


def test_split_body_and_sources():
    text = (
        "Some briefing body with a claim [1].\n\n"
        "Sources:\n"
        "[1] Example Paper, 2024, https://example.com\n"
        "[2] Another Paper, 2023, https://example.com/2\n"
    )
    body, sources = split_body_and_sources(text)
    assert "Sources:" not in body
    assert sources == {
        1: "Example Paper, 2024, https://example.com",
        2: "Another Paper, 2023, https://example.com/2",
    }


def test_briefing_issues_clean_briefing():
    text = (
        "## What's emerging\nSolid electrolytes show improved conductivity [1].\n\n"
        "Sources:\n[1] Paper, 2024, https://example.com\n"
    )
    issues = briefing_issues(text, ["https://example.com"])
    assert issues == []


def test_strip_preamble_drops_narration_before_first_heading():
    text = "Let me compile what I've found.\n\n## What's emerging\nSolid electrolytes improve [1]."
    assert strip_preamble(text) == "## What's emerging\nSolid electrolytes improve [1]."


def test_strip_preamble_noop_when_no_heading():
    text = "Plain text with no markdown heading at all."
    assert strip_preamble(text) == text


def test_briefing_issues_ignores_preamble_narration():
    text = (
        "Now I have enough information to write the briefing.\n\n"
        "## What's emerging\nSolid electrolytes show improved conductivity [1].\n\n"
        "Sources:\n[1] Paper, 2024, https://example.com\n"
    )
    issues = briefing_issues(text, ["https://example.com"])
    assert issues == []


# --- Known-bad and known-good briefings ---------------------------------------------------
# Hand-written agent outputs with a known right answer. Bad ones must be flagged and good ones
# must not be, so that a pass from the guardrail or the citation eval can be trusted.

RETRIEVED = ["https://example.com/a", "https://example.com/b"]
SOURCES = "\n\nSources:\n[1] Paper A, 2024, https://example.com/a\n[2] Paper B, 2023, https://example.com/b\n"
UNCITED = "Sulfide electrolytes now lead every commercial programme worldwide."
CITED = "Silicon anodes improve energy density in recent solid-state cells [1]."

BAD_BRIEFINGS = {
    "uncited_first_sentence_after_heading": (f"## New\n{UNCITED}", "Uncited claim: Sulfide"),
    "uncited_after_heading_and_blank_line": (f"## New\n\n{UNCITED}", "Uncited claim: Sulfide"),
    "uncited_opening_of_a_later_section": (
        f"## New\n{CITED}\n\n## Who's active\n{UNCITED}",
        "Uncited claim: Sulfide",
    ),
    "uncited_second_sentence": (f"## New\n{CITED} {UNCITED}", "Uncited claim: Sulfide"),
    "uncited_bullet_next_to_cited_bullet": (
        "## New\n"
        "- Silicon anodes improve energy density in recent cells [1]\n"
        "- Sulfide electrolytes now lead every commercial programme",
        "Uncited claim: Sulfide",
    ),
    "uncited_numbered_item_next_to_cited_item": (
        "## New\n"
        "1. Silicon anodes improve energy density in recent cells [1]\n"
        "2. Sulfide electrolytes now lead every commercial programme",
        "Uncited claim: Sulfide",
    ),
    "citation_number_not_in_sources": (
        "## New\nSilicon anodes improve energy density in recent solid-state cells [9].",
        "Citation [9] is not in the Sources list",
    ),
    "invented_source": (
        f"## New\n{CITED}\n\nSources:\n[1] Made-up Paper, 2024, https://example.com/invented",
        "Source [1] was not retrieved",
    ),
    "invented_source_with_a_similar_url": (
        f"## New\n{CITED}\n\nSources:\n[1] Made-up Paper, 2024, https://example.com/abc",
        "Source [1] was not retrieved",
    ),
    "source_without_a_url": (f"## New\n{CITED}\n\nSources:\n[1] Paper A, 2024", "Source [1] has no URL"),
    "citation_number_skipped_in_sources": (
        "## New\nSilicon anodes improve energy density in recent solid-state cells [2].\n\n"
        "Sources:\n[1] Paper A, 2024, https://example.com/a\n[3] Paper B, 2023, https://example.com/b",
        "Citation [2] is not in the Sources list",
    ),
}

GOOD_BRIEFINGS = {
    "cited_sentence_after_heading": f"## New\n{CITED}",
    "every_bullet_cited": (
        "## New\n"
        "- Silicon anodes improve energy density in recent cells [1]\n"
        "- Sulfide electrolytes show high ionic conductivity [2]"
    ),
    "bullet_wrapped_over_two_lines": (
        "## New\n"
        "- Silicon anodes improve energy density in recent solid-state cells\n"
        "  and also extend their cycle life under high current [1]"
    ),
    "lead_in_line_before_bullets": (
        "## Who's active\n"
        "Several groups are publishing steadily in this area:\n"
        "- The first group studies silicon anodes for solid-state cells [1]"
    ),
    "long_heading": f"## Possible commercial applications over the next few years\n{CITED}",
}


def with_sources(body: str) -> str:
    return body if "Sources:" in body else body + SOURCES


@pytest.mark.parametrize("body, expected", BAD_BRIEFINGS.values(), ids=BAD_BRIEFINGS.keys())
def test_bad_briefing_is_flagged(body, expected):
    issues = briefing_issues(with_sources(body), RETRIEVED)
    assert len(issues) == 1
    assert expected in issues[0]


@pytest.mark.parametrize("body", GOOD_BRIEFINGS.values(), ids=GOOD_BRIEFINGS.keys())
def test_good_briefing_is_not_flagged(body):
    assert briefing_issues(with_sources(body), RETRIEVED) == []


@pytest.mark.parametrize(
    "heading", ["Sources", "Sources:", "## Sources", "**Sources**", "**Sources:**", "**Sources**:", "## **Sources**"]
)
def test_sources_heading_styles_are_recognised(heading):
    text = f"## New\n{CITED}\n\n{heading}\n[1] Paper A, 2024, https://example.com/a\n"
    assert briefing_issues(text, RETRIEVED) == []


@pytest.mark.parametrize(
    "listed, retrieved",
    [
        ("https://arxiv.org/abs/2401.00001", "http://arxiv.org/abs/2401.00001v2"),
        ("https://openalex.org/W123.", "https://openalex.org/W123"),
        ("[link](https://openalex.org/W123)", "https://openalex.org/W123"),
    ],
)
def test_source_url_differences_that_do_not_matter(listed, retrieved):
    text = f"## New\n{CITED}\n\nSources:\n[1] Paper A, 2024, {listed}\n"
    assert briefing_issues(text, [retrieved]) == []


def test_refusal_reason_reads_the_explicit_signal():
    assert refusal_reason("INSUFFICIENT_EVIDENCE: No paper covers pricing.") == "No paper covers pricing."
    assert refusal_reason("I searched twice.\n\n**INSUFFICIENT_EVIDENCE:** No pricing.") == "No pricing."


def test_refusal_reason_ignores_briefings():
    assert refusal_reason(f"## New\nEvidence on cost is thin. {CITED}") is None
    assert refusal_reason(f"## New\n{CITED}\n\nINSUFFICIENT_EVIDENCE: pricing") is None


# Known gap: this bad briefing still gets through. strict=True makes the suite fail if it starts
# being caught, as a reminder to turn it into a normal test.
@pytest.mark.xfail(strict=True, reason="Claims under MIN_CLAIM_LENGTH are skipped; length can't tell a claim from a label")
def test_known_gap_short_uncited_claim():
    assert briefing_issues("## New\nToyota leads the market." + SOURCES, RETRIEVED)
