import os

from dotenv import load_dotenv

load_dotenv()

OPENROUTER_API_KEY = os.environ.get("OPENROUTER_API_KEY")
OPENROUTER_MODEL = os.environ.get("OPENROUTER_MODEL", "anthropic/claude-sonnet-4.5")
OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"

# LangSmith's SDK (langsmith.traceable / wrap_openai) reads LANGSMITH_API_KEY,
# LANGSMITH_TRACING and LANGSMITH_PROJECT straight from the environment - load_dotenv()
# above is what makes .env visible to it, nothing here needs to read these explicitly.

TOPIC = os.environ.get("TOPIC", "solid-state batteries")
MIN_YEAR = int(os.environ.get("MIN_YEAR", "2021"))

EMBEDDING_MODEL = "all-MiniLM-L6-v2"
WEAVIATE_COLLECTION = "PaperChunk"
# Same papers plus the planted attack paper. Only the evals read it, never the demo.
INJECTION_TEST_COLLECTION = "PaperChunkInjectionTest"
