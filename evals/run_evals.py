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
    response = search_fn(case["question"], top_k=case.get("top_k", 8))
    retrieved_ids = {r["paper_id"] for r in response["results"]}
    hit = bool(retrieved_ids & set(case["expected_paper_ids"]))
    return {"id": case["id"], "type": case["type"], "passed": hit, "retrieved_ids": sorted(retrieved_ids)}


def score_answer(case: dict, output: str) -> dict:
    lower = output.lower()
    missing = [kw for kw in case["expected_keywords"] if kw.lower() not in lower]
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
    from guardrails.checks import run_all_checks

    issues = [i for i in run_all_checks(output) if "Uncited claim" in i]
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

            from agent.agent import run_briefing

            output = run_briefing(case["question"])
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

    print(f"{'type':<20} {'passed':>8} {'failed':>8} {'skipped':>8}")
    for t, rs in by_type.items():
        passed = sum(1 for r in rs if r["passed"] is True)
        failed = sum(1 for r in rs if r["passed"] is False)
        skipped = sum(1 for r in rs if r.get("skipped"))
        print(f"{t:<20} {passed:>8} {failed:>8} {skipped:>8}")

    print()
    for r in results:
        if r["passed"] is False:
            print(f"FAILED  {r['id']}: {json.dumps({k: v for k, v in r.items() if k not in ('id', 'type')})}")


def save_results(results: list[dict]) -> Path:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    path = RESULTS_DIR / f"{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}.json"
    with open(path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved results to {path}")
    return path


if __name__ == "__main__":
    main()
