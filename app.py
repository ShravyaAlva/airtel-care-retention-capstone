import streamlit as st
import json
import csv
from pathlib import Path
from rag import chunk_kb, embed_chunks, answer_question, FALLBACK, REFUSAL
from guards import guard

# Setup path and config
OUTPUTS_DIR = Path("outputs")
CONFIG_PATH = OUTPUTS_DIR / "rag_choice.json"

@st.cache_resource
def load_rag_data():
    """Load RAG configuration and build chunk store once."""
    with open(CONFIG_PATH, "r") as f:
        config = json.load(f)

    article_chunks, window_chunks = chunk_kb()
    if config["strategy"] == "article":
        chunks, vecs = article_chunks, embed_chunks(article_chunks)
    else:
        chunks, vecs = window_chunks, embed_chunks(window_chunks)

    return chunks, vecs, config

def main():
    st.title("Airtel Care Desk Console")

    # Initialize history
    if "history" not in st.session_state:
        st.session_state.history = []

    # Load RAG resources
    chunks, vecs, config = load_rag_data()

    question = st.text_input("Ask the care desk", key="question")

    if st.button("Ask", key="ask"):
        decision = guard(question)
        entry = {"question": question, "outcome": decision}

        if decision != "allow":
            st.warning(f"Blocked: {decision}")
        else:
            ans, ans_type = answer_question(
                question, chunks, vecs,
                config["strategy"], config["k"], config["threshold"]
            )
            entry["outcome"] = ans
            if ans in [FALLBACK, REFUSAL]:
                st.error(ans)
            else:
                st.success(ans)

        st.session_state.history.append(entry)

    # Sidebar history
    st.sidebar.title("History")
    for entry in reversed(st.session_state.history):
        st.sidebar.markdown(f"**Q:** {entry['question']}")
        st.sidebar.markdown(f"**A:** {entry['outcome']}")
        st.sidebar.divider()

if __name__ == "__main__":
    main()
