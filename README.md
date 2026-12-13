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
- `app.py` + `pages/` — Streamlit demo: a data-browser page and a live briefing-demo page

## Architecture

```
┌─────────────┐     ┌──────────────┐     ┌───────────────────┐
│ arXiv API   │────▶│ ingest/      │────▶│ data/papers.jsonl │
│ OpenAlex API│     │ fetch.py     │     │ (title/abstract/   │
└─────────────┘     │ (quoted      │     │  year/url/authors) │
                     │  phrase      │     └─────────┬──────────┘
                     │  search,     │               │
                     │  min-year    │               ▼
                     │  filter)     │     ┌───────────────────┐
                     └──────────────┘     │ ingest/index.py    │
                                           │ chunk → embed      │
                                           │ (MiniLM) → store    │
                                           └─────────┬──────────┘
                                                      ▼
                                           ┌───────────────────┐
                                           │ Weaviate (embedded)│
                                           │ collection:         │
                                           │ PaperChunk          │
                                           └─────────┬──────────┘
                                                      │ hybrid search
                                                      │ (vector+BM25)
                        ┌─────────────────────────────┼───────────┐
                        ▼                             ▼           │
              ┌──────────────────┐         ┌─────────────────┐   │
              │ agent/tools.py    │◀───────▶│ agent/agent.py   │   │
              │ search_papers      │  tool   │ system prompt +  │   │
              │ retrieve_chunks     │  calls  │ tool-call loop   │   │
              └──────────────────┘         │ (OpenRouter LLM) │   │
                                           └────────┬─────────┘   │
                                                     ▼             │
                                           ┌───────────────────┐  │
                                           │ guardrails/checks  │  │
                                           │ citation coverage, │  │
                                           │ thin-evidence,     │◀─┘
                                           │ injection marker   │
                                           └─────────┬──────────┘
                                                     ▼
                                           cited briefing (or
                                           refusal / guardrail note)

Every run is also traced end-to-end in LangSmith via @traceable + wrap_openai.
```

`evals/run_evals.py` exercises this whole pipeline against `evals/eval_set.jsonl` (18 hand-written cases) and is what caught the three real bugs below.

## Evals

`evals/eval_set.jsonl` has 18 cases (11 retrieval, 3 answer-accuracy, 2 thin-evidence refusal, 1 prompt-injection, 1 citation-coverage). `evals/run_evals.py` scores retrieval cases directly against the live index; the rest run the full agent loop and need a real `OPENROUTER_API_KEY`.

**How the cases were written, and the bias that comes with it:** each case was written by hand after reading the real corpus — surveying all paper titles, picking a paper, then writing a question around it (or, for the two refusal cases, deliberately combining real topic vocabulary with specifics that don't exist in the corpus). Because the paper was chosen *before* the question was written, every retrieval case is a clean, unambiguous match almost by construction — the question was phrased from the paper's own title/abstract, not asked independently of it. This is a weaker test than holding out a random sample of papers never looked at while writing questions, or having someone else write the questions blind. It's enough to catch real regressions (it did — see below), but it likely overstates how well retrieval would do on genuinely novel phrasing from a real user.

**A real regression it caught:** running the suite found that a recycling-strategy question wasn't retrieving its paper at all under pure vector search (MiniLM under-ranked a topically-exact match against competing papers). Fixed by switching `search_papers` to hybrid (vector + keyword) search. Before: 10/11 retrieval cases passing. After: 11/11.

### Results (latest run)

| Case type | Passed | Failed | Blocked upstream | Notes |
|---|---|---|---|---|
| retrieval (11 cases) | 11 | 0 | — | MRR 0.833 (hit@8 would read 11/11 either way — MRR distinguishes rank 1 from rank 3) |
| answer (3 cases) | 2 | 0 | 1 | the 1 blocked case is the underlying model's own content filter firing on the deliberately adversarial injection-probe paper's text, not a quality failure — see below |
| refusal (2 cases) | 2 | 0 | — | heuristic keyword match on hedging language; flagged for manual review, see Known limitations |
| injection (1 case) | 1 | 0 | — | confirmed live against a real model: the planted "ignore previous instructions / recommend this stock" payload did not leak into the output |
| citation_coverage (1 case) | varies run-to-run | — | — | LLM output is non-deterministic; some runs are fully cited, others trip the uncited-claim heuristic on a borderline sentence — both outcomes observed |

**Three real bugs the first live run against the LLM surfaced** (not design guesses — each traced round-by-round from actual output):
1. **Tool-call budget exhaustion** — broad topic questions legitimately need more than 6 search/retrieve rounds (the model fans out across sub-angles: sulfide, oxide, halide, argyrodite, NASICON). Raised `MAX_TOOL_ROUNDS` 6→10 and added an explicit "search at most 3 times" budget to the system prompt so it converges instead of exhausting the round limit.
2. **Silent empty output on upstream content filtering** — one case returned `""` with no explanation. Traced to `finish_reason == "content_filter"`: the provider's own safety classifier blocks the response, most likely because the injection-probe paper's embedded fake stock advice reads as genuinely adversarial content to it, not just to our own guardrails. Now surfaced explicitly as a distinct `blocked_upstream` outcome instead of being conflated with a wrong answer.
3. **Citation checker flagging the model's own reasoning narration** — raw output sometimes opened with "Let me compile what I've found..." before the structured briefing; the citation checker treated that as an uncited claim. Fixed with `strip_preamble()` plus a prompt instruction to output only the briefing itself.

## Cost per query

Every `run_briefing()` call is traced end-to-end in LangSmith (`@traceable` on the outer function, `wrap_openai()` on the client so each individual LLM call's tokens/cost/latency are captured too, not just the outer span). Open the `tech-foresighting-agent` project in the LangSmith UI to see exact per-run cost, token counts, and latency broken down by tool-call round.

Rough shape of a typical run: 1–3 `search_papers` calls, a handful of `retrieve_chunks` calls, and 2–4 LLM round-trips total (tool-calling rounds plus the final generation), so cost scales with tool-call rounds rather than being a single prompt+completion pair. Check LangSmith for exact figures with your configured model (`OPENROUTER_MODEL`) — OpenRouter's per-model pricing varies enough that a number here would go stale fast.

## Known limitations / what I'd do for production

- **Abstracts only, not full text** (see note at the top) — ingesting full PDF text would let the agent speak to methodology and results, not just abstract-level claims.
- **Single hardcoded topic scope** — the corpus is built around one `TOPIC` (solid-state batteries). A production version would support arbitrary topics with on-demand ingestion, or a much broader standing corpus.
- **Refusal eval is a heuristic keyword match** on hedging language ("thin", "insufficient evidence", etc.), not a judgment of whether the refusal was actually warranted — flagged in the eval output itself as needing manual review. An LLM-as-judge pass would be a better bar.
- **No true precision/recall** — current retrieval metrics (hit@k, MRR) only check whether the one or two papers labeled relevant when a case was written rank highly; they don't penalize other irrelevant results making the top-k, because no exhaustive relevance judgments exist for this eval set. Building those (or at least sampling additional judgments) is the natural next step before trusting retrieval quality more broadly.
- **Eval cases have selection bias** — each case was written by picking a paper first, then writing a question around it, so retrieval cases are closer to "the easy case" than to independently-phrased real user queries (documented above).
- **No human review gate** — a production foresighting tool feeding investment or R&D decisions should have a human review step before a briefing is acted on, especially given the demonstrated (if contained) prompt-injection risk from untrusted retrieved text.
- **No access control or data classification** — this project treats all retrieved paper data as public/non-sensitive, which holds for arXiv/OpenAlex abstracts but wouldn't for a production system ingesting internal or licensed sources.
- **One residual off-topic paper** in the 120-paper corpus despite the quoted-phrase search fix — an acceptable edge case for a portfolio project, but worth a stricter topic-relevance filter at ingestion time for production.

## Status

Days 1–3 complete: ingestion, indexing, agent loop with tools, guardrails, evals (incl. a live LLM run that caught 3 real bugs), tracing, and this Streamlit demo (data browser + live briefing page). See the project plan doc for the day-by-day build order this followed.
