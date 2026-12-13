# A\*STAR Senior AI Engineer: 3-day portfolio project plan

Dec 11, 2026 · @Chin Wee

## Overview

A small project built in 3 days can show the practices the Senior AI Engineer, Tech-Biz Foresighting role cares most about: agents, retrieval, evaluation, guardrails and monitoring. It won't prove production experience, so it should be paired with the Retention RCA agent as the real deployed example. Its topic should match the team's work so it reads as relevant, not generic.

## Recommended project: tech foresighting agent

The agent takes a technology area (e.g. "solid-state batteries" or "AI for drug discovery"), searches research papers, retrieves the relevant ones, and produces a short cited briefing: what's emerging, who's active, and possible commercial applications.

It mirrors the team's own work. The posting describes AI applications and agents that support research and commercial decisions, so an interviewer can picture it in their world.

## Requirements coverage

The project covers six of the role's core requirements, based on the [job posting](https://careers.a-star.edu.sg/default/job/Senior-AI-Engineer%2C-Tech-Biz-Foresighting/3595-en_GB).

| Role requirement | How the project shows it |
| --- | --- |
| Agents with tool/API integration (e.g. MCP) | An agent with a paper search tool (arXiv and OpenAlex APIs, both free) plus retrieval; exposing search as an MCP server is a bonus |
| RAG over data | Paper abstracts chunked, embedded and retrieved with citations |
| Evaluation datasets and regression tests | 15–20 test questions with expected sources or facts, run automatically on each change |
| Guardrails and safety | A citation check (no claim without a source) and one prompt-injection test case (a planted abstract containing instructions) |
| Monitoring cost, latency and quality | LangSmith tracing showing tokens, cost and latency per run |
| Clear documentation | A README with architecture diagram, design decisions, eval results and known limitations |

## 3-day plan

Day 1 builds a working core, Day 2 makes it trustworthy, and Day 3 packages it.

### Day 1: Working core

- [x] Ingest papers for one topic from arXiv/OpenAlex, then chunk, embed and store them
- [x] Build a small Streamlit data-browser page to validate the ingested corpus (titles, years, sources, abstract previews, dedup/date-filter sanity checks) before building on top of it
- [x] Build the agent with two tools (search papers, retrieve chunks) and output a cited briefing
- [x] Add LangSmith tracing from the start

### Day 2: Make it trustworthy

- [x] Write the eval set (15–20 questions) and a script that scores retrieval hits and answer accuracy
- [x] Add guardrails: a citation check, a refusal when evidence is thin, and the prompt-injection test
- [x] Run evals, fix one weakness, and record before/after scores

### Day 3: Package it

- [x] Write the README: architecture diagram, eval results table, cost per query, and a "what I'd do for production" section (human review, access control, data classification)
- [x] Extend the Day 1 Streamlit app with an agent-facing demo page (query the topic, show the cited briefing and sources) alongside the existing data-browser page
- [ ] Optional: demo video
- [ ] Push to GitHub

## Evals, alternative and framing

The evals and the before/after numbers are what set the project apart. Many candidates can show a working RAG demo; few can say "my eval set caught a regression, and here's how I fixed it." That gives a concrete answer to "How do you know your agent is good enough?"

**Lower-risk alternative:** if 3 days is tight alongside work, add the evals, guardrails and tracing layer to the existing HDB rental RAG assistant. It shows the same skills with less to build, but is less tailored to A\*STAR.

**Framing:** present it as a personal project that shows how you'd approach the role's requirements, not as production experience. Pair it with the Retention RCA agent as the real deployed example.
