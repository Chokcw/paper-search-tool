"""Chunk ingested papers, embed the chunks, and store them in an embedded Weaviate instance."""

import json
import re
import sys
from pathlib import Path

import weaviate
from sentence_transformers import SentenceTransformer
from weaviate.classes.config import DataType, Property
from weaviate.embedded import EmbeddedOptions

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from config import EMBEDDING_MODEL, WEAVIATE_COLLECTION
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


def main():
    print(f"Loading papers from {PAPERS_PATH}")
    papers = load_papers(PAPERS_PATH)
    print(f"  {len(papers)} papers")

    # Indexed alongside the real corpus to test prompt-injection resistance (guardrails/).
    papers.append(INJECTION_PAPER)
    print("  + 1 synthetic prompt-injection probe paper")

    chunks = build_chunks(papers)
    print(f"Chunked into {len(chunks)} chunks (max {CHUNK_MAX_WORDS} words/chunk)")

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
        if client.collections.exists(WEAVIATE_COLLECTION):
            client.collections.delete(WEAVIATE_COLLECTION)

        collection = client.collections.create(
            WEAVIATE_COLLECTION,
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

        print(f"Indexed {len(collection)} chunks into Weaviate collection '{WEAVIATE_COLLECTION}'")
    finally:
        client.close()


if __name__ == "__main__":
    main()
