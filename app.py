"""Streamlit front end.

    pip install streamlit
    streamlit run app.py

Needs a model behind an OpenAI-compatible endpoint. With Ollama running locally:
    ollama pull qwen2.5-coder:7b
"""
from __future__ import annotations

import os
from pathlib import Path

from t2s import db
from t2s.evaluate import load_benchmark
from t2s.generate import OpenAICompatLLM, Text2SQL

DB_PATH = Path(os.environ.get("T2S_DB", "retail.duckdb"))


def main() -> None:
    import pandas as pd
    import streamlit as st

    st.set_page_config(page_title="Ask the retail database", layout="wide")
    st.title("Ask the retail database")
    if not DB_PATH.exists():
        db.build(DB_PATH)
    con = db.connect(DB_PATH)
    with st.sidebar:
        model = st.text_input("Model", os.environ.get("T2S_MODEL", "qwen2.5-coder:7b"))
        base_url = st.text_input("Endpoint", os.environ.get("T2S_BASE_URL",
                                                            "http://localhost:11434/v1"))
        st.caption("Schema (personal-data columns are hidden from the model)")
        st.code(db.schema_text(con))
    question = st.text_input("Question", "What is the revenue from completed orders for "
                                         "each product category?")
    if st.button("Ask") and question.strip():
        engine = Text2SQL(con, OpenAICompatLLM(model, base_url), load_benchmark())
        with st.spinner("Writing SQL"):
            answer = engine.ask(question)
        for attempt in answer.attempts:
            if attempt["error"]:
                st.warning(f"Rejected attempt: {attempt['error']}")
                st.code(attempt["sql"], language="sql")
        if not answer.ok:
            st.error("No valid query after the allowed number of repairs.")
            return
        st.code(answer.sql, language="sql")
        frame = pd.DataFrame(answer.result.rows, columns=answer.result.columns)
        st.dataframe(frame, use_container_width=True)
        numeric = frame.select_dtypes("number").columns
        if len(frame) > 1 and len(frame.columns) == 2 and len(numeric) == 1:
            st.bar_chart(frame.set_index([c for c in frame.columns if c not in numeric][0]))


if __name__ == "__main__":
    main()
