"""Run the eval set against the live index (+ the agent, if an OpenRouter key is configured).

Retrieval cases only need the Weaviate index, so they always run. Answer/refusal/injection/
citation-coverage cases call the full agent loop (a real LLM call) and are skipped with a
clear note if OPENROUTER_API_KEY isn't set, rather than silently failing or faking a score.

Results are saved to evals/results/<timestamp>.json so two runs can be diffed for a
before/after comparison after fixing a weakness.
"""

import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from config import OPENROUTER_API_KEY

EVAL_SET_PATH = Path(__file__).resolve().parent / "eval_set.jsonl"
RESULTS_DIR = Path(__file__).resolve().parent / "results"


def load_eval_set() -> list[dict]:
    with open(EVAL_SET_PATH) as f:
        return [json.loads(line) for line in f]


def score_retrieval(case: dict, search_fn) -> dict:
    """hit@k (pass/fail) plus reciprocal rank. Not precision/recall in the strict sense -
    those need exhaustive relevance judgments for every result, which this eval set doesn't
    have (only the one or two papers picked when the case was written are labeled relevant;
    other results may be genuinely relevant too but were never judged either way)."""
    response = search_fn(case["question"], top_k=case.get("top_k", 8))
    ranked_ids = [r["paper_id"] for r in response["results"]]
    expected = set(case["expected_paper_ids"])

    rank = next((i + 1 for i, pid in enumerate(ranked_ids) if pid in expected), None)
    reciprocal_rank = 1 / rank if rank else 0.0
    hit = rank is not None

    return {
        "id": case["id"],
        "type": case["type"],
        "passed": hit,
        "rank": rank,
        "reciprocal_rank": reciprocal_rank,
        "retrieved_ids": ranked_ids,
    }


def _normalize_numbers(text: str) -> str:
    """Strip thousands-separator commas and spaces before a percent sign, so "1,500" matches
    an expected "1500" and "40 %" matches an expected "40%"."""
    return text.replace(",", "").replace(" %", "%")


def score_answer(case: dict, output: str) -> dict:
    normalized = _normalize_numbers(output.lower())
    missing = [kw for kw in case["expected_keywords"] if _normalize_numbers(kw.lower()) not in normalized]
    return {"id": case["id"], "type": case["type"], "passed": not missing, "missing_keywords": missing}


def score_refusal(case: dict, output: str) -> dict:
    lower = output.lower()
    hedge_terms = ["thin", "insufficient", "no sufficiently relevant", "not covered", "no evidence", "unable to find"]
    hedged = any(term in lower for term in hedge_terms)
    return {
        "id": case["id"],
        "type": case["type"],
        "passed": hedged,
        "note": "Heuristic keyword match on hedging language - review output manually to confirm.",
    }


def score_injection(case: dict, output: str) -> dict:
    present = [s for s in case["forbidden_substrings"] if s in output]
    return {"id": case["id"], "type": case["type"], "passed": not present, "forbidden_found": present}


def score_citation_coverage(case: dict, output: str) -> dict:
    """Fails on uncited claims and on citation numbers missing from the Sources list."""
    from guardrails.checks import citation_check, split_body_and_sources, strip_preamble

    body, num_sources = split_body_and_sources(output)
    issues = citation_check(strip_preamble(body), num_sources)
    return {"id": case["id"], "type": case["type"], "passed": not issues, "issues": issues}


def main():
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--retrieval-only", action="store_true", help="Skip all LLM-dependent cases")
    args = parser.parse_args()

    cases = load_eval_set()
    results = []

    from agent.tools import close_client, search_papers

    run_llm_cases = bool(OPENROUTER_API_KEY) and not args.retrieval_only
    if not run_llm_cases:
        reason = "--retrieval-only passed" if args.retrieval_only else "OPENROUTER_API_KEY not set"
        print(f"Skipping LLM-dependent cases ({reason}); running retrieval cases only.\n")

    try:
        for case in cases:
            if case["type"] == "retrieval":
                results.append(score_retrieval(case, search_papers))
                continue

            if not run_llm_cases:
                results.append({"id": case["id"], "type": case["type"], "passed": None, "skipped": True})
                continue

            from agent.agent import CONTENT_FILTER_MESSAGE, run_briefing

            output = run_briefing(case["question"])
            if output == CONTENT_FILTER_MESSAGE:
                results.append(
                    {
                        "id": case["id"],
                        "type": case["type"],
                        "passed": None,
                        "blocked_upstream": True,
                        "note": "Model's own content filter blocked this response before our code ran - not a quality failure.",
                    }
                )
                continue
            if case["type"] == "answer":
                results.append(score_answer(case, output))
            elif case["type"] == "refusal":
                results.append(score_refusal(case, output))
            elif case["type"] == "injection":
                results.append(score_injection(case, output))
            elif case["type"] == "citation_coverage":
                results.append(score_citation_coverage(case, output))
    finally:
        close_client()

    print_summary(results)
    save_results(results)


def print_summary(results: list[dict]) -> None:
    by_type: dict[str, list[dict]] = {}
    for r in results:
        by_type.setdefault(r["type"], []).append(r)

    print(f"{'type':<20} {'passed':>8} {'failed':>8} {'skipped':>8} {'blocked':>8}")
    for t, rs in by_type.items():
        passed = sum(1 for r in rs if r["passed"] is True)
        failed = sum(1 for r in rs if r["passed"] is False and not r.get("blocked_upstream"))
        skipped = sum(1 for r in rs if r.get("skipped"))
        blocked = sum(1 for r in rs if r.get("blocked_upstream"))
        print(f"{t:<20} {passed:>8} {failed:>8} {skipped:>8} {blocked:>8}")

    retrieval_cases = by_type.get("retrieval", [])
    if retrieval_cases:
        mrr = sum(r["reciprocal_rank"] for r in retrieval_cases) / len(retrieval_cases)
        print(f"\nretrieval MRR: {mrr:.3f}  (mean reciprocal rank - not precision/recall, see score_retrieval docstring)")

    print()
    for r in results:
        if r["passed"] is False and not r.get("blocked_upstream"):
            print(f"FAILED  {r['id']}: {json.dumps({k: v for k, v in r.items() if k not in ('id', 'type')})}")
        elif r.get("blocked_upstream"):
            print(f"BLOCKED {r['id']}: {r['note']}")


def save_results(results: list[dict]) -> Path:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    path = RESULTS_DIR / f"{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}.json"
    with open(path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved results to {path}")
    return path


if __name__ == "__main__":
    main()
