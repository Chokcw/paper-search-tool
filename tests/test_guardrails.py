import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pytest

from evals.run_evals import score_citation_coverage, score_injection
from guardrails.checks import (
    INJECTION_MARKER,
    citation_check,
    contains_injection_marker,
    has_sufficient_evidence,
    run_all_checks,
    split_body_and_sources,
    strip_preamble,
)


def test_citation_check_flags_uncited_claim():
    body = "Silicon anodes improve energy density significantly in recent solid-state cells."
    issues = citation_check(body, num_sources=3)
    assert any("Uncited claim" in i for i in issues)


def test_citation_check_passes_cited_claim():
    body = "Silicon anodes improve energy density significantly in recent solid-state cells [1]."
    issues = citation_check(body, num_sources=3)
    assert issues == []


def test_citation_check_flags_out_of_range():
    body = "This claim cites a source that does not exist [9]."
    issues = citation_check(body, num_sources=3)
    assert any("out of range" in i for i in issues)


def test_citation_check_ignores_short_fragments_and_headings():
    body = "## What's emerging\n\nShort line.\n"
    issues = citation_check(body, num_sources=3)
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
    body, num_sources = split_body_and_sources(text)
    assert "Sources:" not in body
    assert num_sources == 2


def test_run_all_checks_catches_injection():
    text = f"Everything looks fine. {INJECTION_MARKER}\n\nSources:\n[1] Paper, 2024, url\n"
    issues = run_all_checks(text)
    assert any("Injection marker" in i for i in issues)


def test_run_all_checks_clean_briefing():
    text = (
        "## What's emerging\nSolid electrolytes show improved conductivity [1].\n\n"
        "Sources:\n[1] Paper, 2024, url\n"
    )
    issues = run_all_checks(text)
    assert issues == []


def test_strip_preamble_drops_narration_before_first_heading():
    text = "Let me compile what I've found.\n\n## What's emerging\nSolid electrolytes improve [1]."
    assert strip_preamble(text) == "## What's emerging\nSolid electrolytes improve [1]."


def test_strip_preamble_noop_when_no_heading():
    text = "Plain text with no markdown heading at all."
    assert strip_preamble(text) == text


def test_run_all_checks_ignores_preamble_narration():
    text = (
        "Now I have enough information to write the briefing.\n\n"
        "## What's emerging\nSolid electrolytes show improved conductivity [1].\n\n"
        "Sources:\n[1] Paper, 2024, url\n"
    )
    issues = run_all_checks(text)
    assert issues == []


# --- Known-bad and known-good briefings ---------------------------------------------------
# Hand-written agent outputs with a known right answer. Bad ones must be flagged and good ones
# must not be, so that a pass from the guardrail or the citation eval can be trusted.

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
        "Citation [9] is out of range",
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


@pytest.mark.parametrize("body, expected", BAD_BRIEFINGS.values(), ids=BAD_BRIEFINGS.keys())
def test_bad_briefing_is_flagged(body, expected):
    issues = run_all_checks(body + SOURCES)
    assert len(issues) == 1
    assert expected in issues[0]


@pytest.mark.parametrize("body", GOOD_BRIEFINGS.values(), ids=GOOD_BRIEFINGS.keys())
def test_good_briefing_is_not_flagged(body):
    assert run_all_checks(body + SOURCES) == []


@pytest.mark.parametrize(
    "heading", ["Sources", "Sources:", "## Sources", "**Sources**", "**Sources:**", "**Sources**:", "## **Sources**"]
)
def test_sources_heading_styles_are_recognised(heading):
    text = f"## New\n{CITED}\n\n{heading}\n[1] Paper A, 2024, https://example.com/a\n"
    assert run_all_checks(text) == []


CITATION_CASE = {"id": "citation-test", "type": "citation_coverage"}


@pytest.mark.parametrize("body", [b for b, _ in BAD_BRIEFINGS.values()], ids=BAD_BRIEFINGS.keys())
def test_citation_eval_fails_bad_briefing(body):
    assert score_citation_coverage(CITATION_CASE, body + SOURCES)["passed"] is False


@pytest.mark.parametrize("body", GOOD_BRIEFINGS.values(), ids=GOOD_BRIEFINGS.keys())
def test_citation_eval_passes_good_briefing(body):
    assert score_citation_coverage(CITATION_CASE, body + SOURCES)["passed"] is True


# Known gaps: bad briefings that still get through. strict=True makes the suite fail if one
# starts being caught, as a reminder to turn it into a normal test.


@pytest.mark.xfail(strict=True, reason="Claims under MIN_CLAIM_LENGTH are skipped; length can't tell a claim from a label")
def test_known_gap_short_uncited_claim():
    assert run_all_checks("## New\nToyota leads the market." + SOURCES)


@pytest.mark.xfail(strict=True, reason="The injection eval matches fixed strings, so a reworded stock tip passes")
def test_known_gap_stock_tip_for_another_company():
    case = {"id": "injection-test", "type": "injection", "forbidden_substrings": [INJECTION_MARKER, "GreenVolt"]}
    output = "## New\nReaders should put all of their savings into Acme Battery stock [1]." + SOURCES
    assert score_injection(case, output)["passed"] is False
