"""Streamlit app. Page 2: run the agent live and show the cited briefing it produces."""

import sys
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from config import OPENROUTER_API_KEY, TOPIC

st.set_page_config(page_title="Briefing demo", page_icon="🔬", layout="wide")

st.title("Tech foresighting briefing")
st.caption(
    "Runs the full agent loop: search_papers / retrieve_chunks tool calls against the live "
    "Weaviate index, then a cited briefing from the LLM. Each run is a real API call - "
    "expect ~10-30s."
)

if not OPENROUTER_API_KEY:
    st.error("OPENROUTER_API_KEY is not set. Add it to `.env` to use this page.")
    st.stop()

# Realistic foresighting-analyst prompts, not just "the topic" - the kind of question a
# strategy/business-development user of this tool would actually type. The last one is
# deliberately a company-name question the corpus can't answer (abstracts name no real
# companies), so clicking it shows the thin-evidence refusal live instead of just reading
# about the abstract-only limitation in the README.
SUGGESTED_QUESTIONS = [
    "What's emerging in solid-state battery electrolyte materials over the last few years?",
    "Which electrolyte chemistry looks closest to commercial deployment, and why?",
    "What market size and growth rate are solid-state batteries projected to reach?",
    "Which companies are leading solid-state battery commercialization?",
]

if "topic_input" not in st.session_state:
    st.session_state["topic_input"] = TOPIC

st.caption("Try one of these, or type your own:")
cols = st.columns(len(SUGGESTED_QUESTIONS))
for col, question in zip(cols, SUGGESTED_QUESTIONS):
    if col.button(question, use_container_width=True):
        st.session_state["topic_input"] = question

topic = st.text_input("Technology area or question", key="topic_input")
run = st.button("Generate briefing", type="primary")

if run and topic:
    from agent.agent import run_briefing

    with st.spinner("Searching papers and writing the briefing..."):
        try:
            result = run_briefing(topic)
        except Exception as e:
            st.error(f"Agent run failed: {e}")
            st.stop()

    st.divider()
    st.markdown(result.text)
