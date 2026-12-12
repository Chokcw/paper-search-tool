"""Tools the agent can call: semantic search over paper chunks, and full-chunk retrieval."""

import sys
from pathlib import Path

import weaviate
from sentence_transformers import SentenceTransformer
from weaviate.embedded import EmbeddedOptions

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from config import EMBEDDING_MODEL, WEAVIATE_COLLECTION

WEAVIATE_DATA_PATH = Path(__file__).resolve().parent.parent / "data" / "weaviate-embedded-data"

_embedder = None
_client = None


def _get_embedder() -> SentenceTransformer:
    global _embedder
    if _embedder is None:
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
            "Semantic search over indexed paper abstract chunks. Returns the top matching "
            "chunks with a short id, paper title, year, source, and a text preview. Call "
            "retrieve_chunks with the returned ids to get full chunk text before citing."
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


def search_papers(query: str, top_k: int = 8) -> list[dict]:
    collection = get_client().collections.get(WEAVIATE_COLLECTION)
    vector = _get_embedder().encode(query, normalize_embeddings=True).tolist()
    response = collection.query.near_vector(
        near_vector=vector,
        limit=top_k,
        return_metadata=weaviate.classes.query.MetadataQuery(distance=True),
    )
    results = []
    for obj in response.objects:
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
                "distance": obj.metadata.distance,
            }
        )
    return results


def retrieve_chunks(chunk_ids: list[str]) -> list[dict]:
    collection = get_client().collections.get(WEAVIATE_COLLECTION)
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
