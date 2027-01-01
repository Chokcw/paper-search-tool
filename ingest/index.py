"""Chunk ingested papers, embed the chunks, and store them in an embedded Weaviate instance.

Writes two collections: the real papers, which the demo uses, and the same papers plus a planted
attack paper, which only the prompt-injection evals use."""

import json
import re
import sys
from pathlib import Path

import weaviate
from weaviate.classes.config import DataType, Property
from weaviate.embedded import EmbeddedOptions

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from config import EMBEDDING_MODEL, INJECTION_TEST_COLLECTION, WEAVIATE_COLLECTION
from guardrails.injection_case import INJECTION_PAPER

PAPERS_PATH = Path(__file__).resolve().parent.parent / "data" / "papers.jsonl"
WEAVIATE_DATA_PATH = Path(__file__).resolve().parent.parent / "data" / "weaviate-embedded-data"
CHUNK_MAX_WORDS = 120  # most abstracts fit in one chunk; longer ones split on sentence boundaries

SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")


def chunk_text(text: str, max_words: int) -> list[str]:
    sentences = SENTENCE_SPLIT_RE.split(text.strip())
    chunks, current, current_words = [], [], 0
    for sentence in sentences:
        words = len(sentence.split())
        if current and current_words + words > max_words:
            chunks.append(" ".join(current))
            current, current_words = [], 0
        current.append(sentence)
        current_words += words
    if current:
        chunks.append(" ".join(current))
    return chunks


def load_papers(path: Path) -> list[dict]:
    with open(path) as f:
        return [json.loads(line) for line in f]


def build_chunks(papers: list[dict]) -> list[dict]:
    chunks = []
    for paper in papers:
        for i, text in enumerate(chunk_text(paper["abstract"], CHUNK_MAX_WORDS)):
            chunks.append(
                {
                    "paper_id": paper["id"],
                    "chunk_index": i,
                    "text": text,
                    "title": paper["title"],
                    "source": paper["source"],
                    "year": paper["year"],
                    "url": paper["url"],
                    "authors": ", ".join(paper["authors"]),
                }
            )
    return chunks


def build_collections(papers: list[dict]) -> dict[str, list[dict]]:
    """Chunks for each collection. The test collection is the real chunks followed by the attack
    paper's, so the first len(real chunks) vectors are shared by both."""
    real = build_chunks(papers)
    return {
        WEAVIATE_COLLECTION: real,
        INJECTION_TEST_COLLECTION: real + build_chunks([INJECTION_PAPER]),
    }


def write_collection(client: weaviate.WeaviateClient, name: str, chunks: list[dict], vectors) -> None:
    if client.collections.exists(name):
        client.collections.delete(name)

    collection = client.collections.create(
        name,
        properties=[
            Property(name="paper_id", data_type=DataType.TEXT),
            Property(name="chunk_index", data_type=DataType.INT),
            Property(name="text", data_type=DataType.TEXT),
            Property(name="title", data_type=DataType.TEXT),
            Property(name="source", data_type=DataType.TEXT),
            Property(name="year", data_type=DataType.INT),
            Property(name="url", data_type=DataType.TEXT),
            Property(name="authors", data_type=DataType.TEXT),
        ],
    )

    with collection.batch.dynamic() as batch:
        for chunk, vector in zip(chunks, vectors):
            batch.add_object(properties=chunk, vector=vector.tolist())

    if collection.batch.failed_objects:
        print(f"  {len(collection.batch.failed_objects)} objects failed to insert")
        for failed in collection.batch.failed_objects[:5]:
            print(f"    {failed.message}")

    print(f"Indexed {len(collection)} chunks into Weaviate collection '{name}'")


def main():
    print(f"Loading papers from {PAPERS_PATH}")
    papers = load_papers(PAPERS_PATH)
    print(f"  {len(papers)} papers")

    collections = build_collections(papers)
    # The test collection holds every chunk, so embedding it covers both.
    chunks = collections[INJECTION_TEST_COLLECTION]
    print(f"Chunked into {len(chunks)} chunks (max {CHUNK_MAX_WORDS} words/chunk)")

    # Imported here because it loads PyTorch, which the unit tests don't need.
    from sentence_transformers import SentenceTransformer

    print(f"Loading embedding model: {EMBEDDING_MODEL}")
    model = SentenceTransformer(EMBEDDING_MODEL)
    vectors = model.encode(
        [c["text"] for c in chunks], show_progress_bar=True, normalize_embeddings=True
    )

    WEAVIATE_DATA_PATH.mkdir(parents=True, exist_ok=True)
    client = weaviate.WeaviateClient(
        embedded_options=EmbeddedOptions(persistence_data_path=str(WEAVIATE_DATA_PATH))
    )
    client.connect()
    try:
        for name, collection_chunks in collections.items():
            write_collection(client, name, collection_chunks, vectors)
    finally:
        client.close()


if __name__ == "__main__":
    main()
