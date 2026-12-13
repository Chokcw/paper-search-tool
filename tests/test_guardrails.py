import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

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
