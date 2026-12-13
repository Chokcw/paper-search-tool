"""Streamlit app. Page 1: validate the ingested corpus before building on top of it."""

import json
from pathlib import Path

import pandas as pd
import streamlit as st

from config import MIN_YEAR, TOPIC

PAPERS_PATH = Path(__file__).resolve().parent / "data" / "papers.jsonl"

st.set_page_config(page_title="Tech Foresighting Agent", page_icon="🔬", layout="wide")


@st.cache_data
def load_papers(path: Path) -> pd.DataFrame:
    rows = [json.loads(line) for line in open(path)]
    df = pd.DataFrame(rows)
    df["num_authors"] = df["authors"].apply(len)
    df["abstract_len"] = df["abstract"].str.len()
    return df


st.title("Data validation")
st.caption(f"Topic: **{TOPIC}** · min year: **{MIN_YEAR}** · see **Briefing Demo** in the sidebar to run the agent")

if not PAPERS_PATH.exists():
    st.error(f"No data found at `{PAPERS_PATH}`. Run `python ingest/fetch.py` first.")
    st.stop()

df = load_papers(PAPERS_PATH)

col1, col2, col3, col4 = st.columns(4)
col1.metric("Total papers", len(df))
col2.metric("arXiv", int((df["source"] == "arxiv").sum()))
col3.metric("OpenAlex", int((df["source"] == "openalex").sum()))
col4.metric("Duplicate titles", int(df["title"].str.lower().duplicated().sum()))

st.divider()

with st.sidebar:
    st.header("Filters")
    sources = st.multiselect("Source", sorted(df["source"].unique()), default=list(df["source"].unique()))
    year_min, year_max = int(df["year"].min()), int(df["year"].max())
    year_range = st.slider("Year", year_min, year_max, (year_min, year_max))
    search = st.text_input("Search title/abstract")
    min_abstract_len = st.number_input("Min abstract length (chars)", min_value=0, value=0, step=50)

filtered = df[
    df["source"].isin(sources)
    & df["year"].between(*year_range)
    & (df["abstract_len"] >= min_abstract_len)
]
if search:
    needle = search.lower()
    filtered = filtered[
        filtered["title"].str.lower().str.contains(needle)
        | filtered["abstract"].str.lower().str.contains(needle)
    ]

st.subheader(f"Papers by year ({len(filtered)} shown)")
st.bar_chart(filtered["year"].value_counts().sort_index())

st.subheader("Papers")
display_cols = ["id", "source", "year", "title", "num_authors", "abstract_len"]
st.dataframe(filtered[display_cols], use_container_width=True, height=350)

st.subheader("Inspect one paper")
selected_id = st.selectbox("Paper id", filtered["id"].tolist())
if selected_id:
    row = filtered[filtered["id"] == selected_id].iloc[0]
    st.markdown(f"**{row['title']}**")
    st.caption(f"{row['source']} · {row['year']} · {', '.join(row['authors']) or 'no authors listed'}")
    st.write(row["abstract"])
    st.markdown(f"[Source]({row['url']})")
