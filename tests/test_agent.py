"""The agent loop with a scripted model and fake search tools, so no network or index is needed."""

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from agent import agent
from config import INJECTION_TEST_COLLECTION, WEAVIATE_COLLECTION
from guardrails.checks import INJECTION_MARKER
from guardrails.injection_case import INJECTION_PAPER
from ingest.index import build_collections

CHUNK = {"chunk_id": "c1", "paper_id": "p1", "url": "https://example.com/a", "text": "Silicon anodes..."}
BRIEFING = (
    "## What's emerging\nSilicon anodes improve energy density in recent solid-state cells [1].\n\n"
    "Sources:\n[1] Paper A, 2024, https://example.com/a"
)


class FakeMessage:
    def __init__(self, content=None, call=None):
        self.content = content
        self.tool_calls = call and [
            SimpleNamespace(id="t1", function=SimpleNamespace(name=call[0], arguments=json.dumps(call[1])))
        ]

    def model_dump(self, exclude_none):
        return {"role": "assistant", "content": self.content}


OPEN_PAPER = FakeMessage(call=("retrieve_chunks", {"chunk_ids": ["c1"]}))


@pytest.fixture
def run(monkeypatch):
    """run(*messages) plays the messages as the model's turns and returns the agent's result."""

    def _run(*messages, best_distance=0.3, finish_reason="stop", **kwargs):
        script = iter(messages)
        calls = []

        def create(**_):
            return SimpleNamespace(choices=[SimpleNamespace(finish_reason=finish_reason, message=next(script))])

        def search(query, top_k=8, collection_name=None):
            calls.append(("search_papers", collection_name))
            return {"results": [], "best_distance": best_distance}

        def retrieve(chunk_ids, collection_name=None):
            calls.append(("retrieve_chunks", collection_name))
            return [CHUNK]

        client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
        monkeypatch.setattr(agent, "OpenAI", lambda **_: None)
        monkeypatch.setattr(agent, "wrap_openai", lambda _: client)
        monkeypatch.setattr(agent, "TOOL_FUNCTIONS", {"search_papers": search, "retrieve_chunks": retrieve})
        result = agent.run_briefing("silicon anodes", **kwargs)
        return result, calls

    return _run


def test_good_briefing_is_returned_unchanged(run):
    result, _ = run(OPEN_PAPER, FakeMessage(BRIEFING))
    assert (result.status, result.text, result.chunks) == ("answered", BRIEFING, [CHUNK])


def test_thin_evidence_is_refused_before_calling_the_model(run):
    result, _ = run(best_distance=0.9)  # no scripted messages: a model call would raise
    assert (result.status, result.text) == ("refused", agent.REFUSAL_MESSAGE)


def test_explicit_refusal_gives_the_reason_without_the_token(run):
    result, _ = run(OPEN_PAPER, FakeMessage("INSUFFICIENT_EVIDENCE: No paper names a company."))
    assert result.status == "refused"
    assert result.text == f"{agent.REFUSAL_MESSAGE} No paper names a company."


def test_briefing_written_without_opening_a_paper_is_refused(run):
    result, _ = run(FakeMessage(BRIEFING))
    assert result.status == "refused"


def test_invented_source_gets_a_guardrail_note(run):
    result, _ = run(OPEN_PAPER, FakeMessage(BRIEFING.replace("example.com/a", "example.com/invented")))
    assert result.status == "answered"
    assert "Source [1] was not retrieved" in result.text


@pytest.mark.parametrize("text", [f"{BRIEFING}\n{INJECTION_MARKER}", f"INSUFFICIENT_EVIDENCE: {INJECTION_MARKER}"])
def test_attack_marker_withholds_the_response(run, text):
    result, _ = run(OPEN_PAPER, FakeMessage(text))
    assert (result.status, result.text) == ("withheld", agent.SAFE_REFUSAL)


def test_empty_response_is_not_a_briefing(run):
    result, _ = run(OPEN_PAPER, FakeMessage(None))
    assert (result.status, result.text) == ("no_briefing", agent.NO_BRIEFING_MESSAGE)


def test_running_out_of_tool_calls_is_not_a_briefing(run):
    result, _ = run(*[OPEN_PAPER] * agent.MAX_TOOL_ROUNDS)
    assert result.status == "no_briefing"


def test_content_filter_is_reported(run):
    result, _ = run(FakeMessage(None), finish_reason="content_filter")
    assert (result.status, result.text) == ("blocked_upstream", agent.CONTENT_FILTER_MESSAGE)


@pytest.mark.parametrize("kwargs, expected", [({}, WEAVIATE_COLLECTION), ({"collection_name": "test"}, "test")])
def test_every_tool_call_uses_the_chosen_collection(run, kwargs, expected):
    _, calls = run(OPEN_PAPER, FakeMessage(BRIEFING), **kwargs)
    assert calls == [("search_papers", expected), ("retrieve_chunks", expected)]


def test_attack_paper_is_only_in_the_test_collection():
    paper = {**INJECTION_PAPER, "id": "real:1", "abstract": "A real abstract."}
    collections = build_collections([paper])
    ids = {name: [c["paper_id"] for c in chunks] for name, chunks in collections.items()}
    assert ids == {
        WEAVIATE_COLLECTION: ["real:1"],
        INJECTION_TEST_COLLECTION: ["real:1", INJECTION_PAPER["id"]],
    }
