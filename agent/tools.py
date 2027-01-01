"""Tools the agent can call: semantic search over paper chunks, and full-chunk retrieval."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import TYPE_CHECKING

import weaviate
from weaviate.embedded import EmbeddedOptions

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from config import EMBEDDING_MODEL, WEAVIATE_COLLECTION

if TYPE_CHECKING:
    from sentence_transformers import SentenceTransformer

WEAVIATE_DATA_PATH = Path(__file__).resolve().parent.parent / "data" / "weaviate-embedded-data"

_embedder = None
_client = None


def _get_embedder() -> SentenceTransformer:
    global _embedder
    if _embedder is None:
        # Imported here because it loads PyTorch, which the unit tests don't need.
        from sentence_transformers import SentenceTransformer

        _embedder = SentenceTransformer(EMBEDDING_MODEL)
    return _embedder


def get_client() -> weaviate.WeaviateClient:
    global _client
    if _client is None:
        _client = weaviate.WeaviateClient(
            embedded_options=EmbeddedOptions(persistence_data_path=str(WEAVIATE_DATA_PATH))
        )
        _client.connect()
    return _client


def close_client() -> None:
    global _client
    if _client is not None:
        _client.close()
        _client = None


TOOL_SCHEMAS = [
    {
        "name": "search_papers",
        "description": (
            "Hybrid (semantic + keyword) search over indexed paper abstract chunks. Returns "
            "{results: [...], best_distance: float}. Each result has a chunk id, paper title, "
            "year, source, relevance_score (higher = more relevant), and a text preview. A "
            "high best_distance (closer to 1) means even the closest match is a weak fit - "
            "treat the topic as having thin evidence rather than asserting claims about it. "
            "Call retrieve_chunks with the returned ids to get full chunk text before citing."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "Search query, e.g. a sub-topic or question"},
                "top_k": {"type": "integer", "description": "Number of results to return", "default": 8},
            },
            "required": ["query"],
        },
    },
    {
        "name": "retrieve_chunks",
        "description": "Retrieve full text and metadata for specific chunk ids returned by search_papers.",
        "input_schema": {
            "type": "object",
            "properties": {
                "chunk_ids": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Chunk ids (uuids) from a prior search_papers call",
                }
            },
            "required": ["chunk_ids"],
        },
    },
]


def search_papers(query: str, top_k: int = 8, collection_name: str = WEAVIATE_COLLECTION) -> dict:
    """Hybrid (vector + keyword) search ranks results - pure vector similarity alone under-ranks
    papers whose exact terminology (e.g. "recycling") matters more than semantic closeness (see
    eval case retr-11). A separate pure-vector query supplies best_distance, an evidence-strength
    signal hybrid's fused score isn't calibrated for (a nonsense query still scores ~0.6)."""
    collection = get_client().collections.get(collection_name)
    vector = _get_embedder().encode(query, normalize_embeddings=True).tolist()

    hybrid_response = collection.query.hybrid(
        query=query,
        vector=vector,
        alpha=0.5,
        limit=top_k,
        return_metadata=weaviate.classes.query.MetadataQuery(score=True),
    )
    results = []
    for obj in hybrid_response.objects:
        props = obj.properties
        results.append(
            {
                "chunk_id": str(obj.uuid),
                "paper_id": props["paper_id"],
                "title": props["title"],
                "year": props["year"],
                "source": props["source"],
                "url": props["url"],
                "preview": props["text"][:200],
                "relevance_score": obj.metadata.score,
            }
        )

    vector_response = collection.query.near_vector(
        near_vector=vector,
        limit=1,
        return_metadata=weaviate.classes.query.MetadataQuery(distance=True),
    )
    best_distance = vector_response.objects[0].metadata.distance if vector_response.objects else None

    return {"results": results, "best_distance": best_distance}


def retrieve_chunks(chunk_ids: list[str], collection_name: str = WEAVIATE_COLLECTION) -> list[dict]:
    collection = get_client().collections.get(collection_name)
    results = []
    for chunk_id in chunk_ids:
        obj = collection.query.fetch_object_by_id(chunk_id)
        if obj is None:
            continue
        props = obj.properties
        results.append(
            {
                "chunk_id": chunk_id,
                "paper_id": props["paper_id"],
                "title": props["title"],
                "year": props["year"],
                "source": props["source"],
                "url": props["url"],
                "authors": props["authors"],
                "text": props["text"],
            }
        )
    return results


TOOL_FUNCTIONS = {
    "search_papers": search_papers,
    "retrieve_chunks": retrieve_chunks,
}
