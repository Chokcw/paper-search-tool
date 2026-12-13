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

## Status

Scaffolding only — see TODO checklists in the project plan doc for the day-by-day build order.

<!-- TODO: architecture diagram, eval results table, cost-per-query, known limitations, "what I'd do for production" -->
