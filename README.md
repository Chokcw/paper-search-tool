# Tech Foresighting Agent

Takes a technology area, searches research papers (arXiv + OpenAlex), retrieves relevant ones, and produces a short cited briefing: what's emerging, who's active, and possible commercial applications.

Built as a 3-day portfolio project — see `A STAR Senior AI Engineer 3-day portfolio project plan.md` for the design rationale.

**How it works, and its main limitation:** the agent only ever reads paper **abstracts**, not full paper text. Ingestion pulls each paper's title, authors, year, URL, and published abstract from arXiv/OpenAlex — it never fetches the PDF or full body (methods, results, figures). Everything downstream (chunking, embedding, retrieval, and the briefing itself) works from that abstract text only. This keeps the project fast and free to build, but it means the agent can only speak to what a paper *claims* in its abstract, not its methodology or detailed results — a natural production extension would be full-text ingestion.

## Stack

- **Data**: arXiv API, OpenAlex API
- **Embeddings**: `sentence-transformers` (local)
- **Vector store**: Weaviate (embedded)
- **Agent LLM**: OpenRouter
- **Tracing**: LangSmith

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env  # fill in OPENROUTER_API_KEY, LANGSMITH_API_KEY
```

## Structure

- `ingest/` — fetch papers, chunk, embed, store in Weaviate
- `agent/` — tools + agent loop (search_papers, retrieve_chunks)
- `guardrails/` — citation check, thin-evidence refusal, prompt-injection test
- `evals/` — eval question set + scoring script
- `app.py` — optional Streamlit demo

## Evals

`evals/eval_set.jsonl` has 18 cases (11 retrieval, 3 answer-accuracy, 2 thin-evidence refusal, 1 prompt-injection, 1 citation-coverage). `evals/run_evals.py` scores retrieval cases directly against the live index; the rest run the full agent loop and need a real `OPENROUTER_API_KEY`.

**How the cases were written, and the bias that comes with it:** each case was written by hand after reading the real corpus — surveying all paper titles, picking a paper, then writing a question around it (or, for the two refusal cases, deliberately combining real topic vocabulary with specifics that don't exist in the corpus). Because the paper was chosen *before* the question was written, every retrieval case is a clean, unambiguous match almost by construction — the question was phrased from the paper's own title/abstract, not asked independently of it. This is a weaker test than holding out a random sample of papers never looked at while writing questions, or having someone else write the questions blind. It's enough to catch real regressions (it did — see below), but it likely overstates how well retrieval would do on genuinely novel phrasing from a real user.

**A real regression it caught:** running the suite found that a recycling-strategy question wasn't retrieving its paper at all under pure vector search (MiniLM under-ranked a topically-exact match against competing papers). Fixed by switching `search_papers` to hybrid (vector + keyword) search. Before: 10/11 retrieval cases passing. After: 11/11.

## Status

Scaffolding only — see TODO checklists in the project plan doc for the day-by-day build order.

<!-- TODO: architecture diagram, eval results table, cost-per-query, known limitations, "what I'd do for production" -->
