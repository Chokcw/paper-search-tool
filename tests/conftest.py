import os

# Set before config.py loads .env, so the tests never send traces to LangSmith.
os.environ["LANGSMITH_TRACING"] = "false"
