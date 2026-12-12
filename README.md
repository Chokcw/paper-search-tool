# Tech Foresighting Agent

Takes a technology area, searches research papers (arXiv + OpenAlex), retrieves relevant ones, and produces a short cited briefing: what's emerging, who's active, and possible commercial applications.

Built as a 3-day portfolio project — see `A STAR Senior AI Engineer 3-day portfolio project plan.md` for the design rationale.

## Stack

- **Data**: arXiv API, OpenAlex API
- **Embeddings**: `sentence-transformers` (local)
- **Vector store**: Weaviate (embedded)
- **Agent LLM**: OpenRouter
- **Tracing**: Langfuse

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env  # fill in OPENROUTER_API_KEY, LANGFUSE_* keys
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
