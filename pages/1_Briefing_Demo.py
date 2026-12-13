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

topic = st.text_input("Technology area", value=TOPIC)
run = st.button("Generate briefing", type="primary")

if run and topic:
    from agent.agent import run_briefing

    with st.spinner("Searching papers and writing the briefing..."):
        try:
            output = run_briefing(topic)
        except Exception as e:
            st.error(f"Agent run failed: {e}")
            st.stop()

    st.divider()
    st.markdown(output)
