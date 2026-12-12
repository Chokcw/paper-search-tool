"""Fetch papers for TOPIC from arXiv and OpenAlex, normalize, and save to data/papers.jsonl."""

import json
import sys
from pathlib import Path

import arxiv
import requests

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from config import MIN_YEAR, TOPIC

OUTPUT_PATH = Path(__file__).resolve().parent.parent / "data" / "papers.jsonl"
MAX_RESULTS_PER_SOURCE = 60
# arXiv's API has no min-date filter, so we over-fetch a relevance-ranked
# pool and filter by year client-side; this bounds how far we'll look.
ARXIV_RAW_POOL_SIZE = 400


def fetch_arxiv(topic: str, max_results: int, min_year: int) -> list[dict]:
    client = arxiv.Client()
    # Quoted phrase search in both title and abstract. An unquoted query matches
    # terms independently (e.g. "solid state" OR "batteries"), which pulls in
    # unrelated physics - quantum batteries, solid-state detectors, superconductivity.
    phrase_query = f'ti:"{topic}" OR abs:"{topic}"'
    search = arxiv.Search(
        query=phrase_query,
        max_results=ARXIV_RAW_POOL_SIZE,
        sort_by=arxiv.SortCriterion.Relevance,
    )
    papers = []
    for result in client.results(search):
        if result.published.year < min_year:
            continue
        papers.append(
            {
                "id": f"arxiv:{result.get_short_id()}",
                "source": "arxiv",
                "title": result.title.strip(),
                "abstract": result.summary.strip().replace("\n", " "),
                "authors": [a.name for a in result.authors],
                "year": result.published.year,
                "url": result.entry_id,
            }
        )
        if len(papers) >= max_results:
            break
    return papers


OPENALEX_HEADERS = {"User-Agent": "tech-foresighting-agent-portfolio-project (mailto:anonymous@example.com)"}


def fetch_openalex(topic: str, max_results: int, min_year: int) -> list[dict]:
    papers = []
    per_page = min(max_results, 50)
    page = 1
    while len(papers) < max_results:
        resp = requests.get(
            "https://api.openalex.org/works",
            params={
                "search": f'"{topic}"',
                "per-page": per_page,
                "page": page,
                "filter": f"has_abstract:true,from_publication_date:{min_year}-01-01",
            },
            headers=OPENALEX_HEADERS,
            timeout=30,
        )
        resp.raise_for_status()
        data = resp.json()
        results = data.get("results", [])
        if not results:
            break
        for work in results:
            abstract = _reconstruct_abstract(work.get("abstract_inverted_index"))
            if not abstract:
                continue
            papers.append(
                {
                    "id": f"openalex:{work['id'].rsplit('/', 1)[-1]}",
                    "source": "openalex",
                    "title": (work.get("title") or "").strip(),
                    "abstract": abstract,
                    "authors": [
                        a["author"]["display_name"]
                        for a in work.get("authorships", [])
                        if a.get("author")
                    ],
                    "year": work.get("publication_year"),
                    "url": work.get("id"),
                }
            )
            if len(papers) >= max_results:
                break
        page += 1
    return papers


def _reconstruct_abstract(inverted_index: dict | None) -> str:
    if not inverted_index:
        return ""
    positions: dict[int, str] = {}
    for word, idxs in inverted_index.items():
        for i in idxs:
            positions[i] = word
    return " ".join(positions[i] for i in sorted(positions))


def dedupe(papers: list[dict]) -> list[dict]:
    seen_titles = set()
    unique = []
    for p in papers:
        key = p["title"].lower().strip()
        if key and key not in seen_titles:
            seen_titles.add(key)
            unique.append(p)
    return unique


def main():
    print(f"Fetching papers for topic: {TOPIC!r} (published {MIN_YEAR} or later)")

    arxiv_papers = fetch_arxiv(TOPIC, MAX_RESULTS_PER_SOURCE, MIN_YEAR)
    print(f"  arXiv: {len(arxiv_papers)} papers")

    openalex_papers = fetch_openalex(TOPIC, MAX_RESULTS_PER_SOURCE, MIN_YEAR)
    print(f"  OpenAlex: {len(openalex_papers)} papers")

    all_papers = dedupe(arxiv_papers + openalex_papers)
    print(f"  Total after dedup: {len(all_papers)} papers")

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(OUTPUT_PATH, "w") as f:
        for p in all_papers:
            f.write(json.dumps(p) + "\n")

    print(f"Saved to {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
