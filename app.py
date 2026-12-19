"""Part E4: the care console. Runs locally and offline:  streamlit run app.py"""
import json
from pathlib import Path

import streamlit as st

from guards import guard
from mock_llm import FALLBACK, REFUSAL
from rag import answer, build_store

ROOT = Path(__file__).resolve().parent


@st.cache_resource
def load_assistant():
    """Read the selected retrieval configuration and build its chunk store once."""
    with open(ROOT / "outputs" / "rag_choice.json", encoding="utf-8") as f:
        choice = json.load(f)
    return choice, build_store(choice["strategy"])


choice, store = load_assistant()
if "history" not in st.session_state:
    st.session_state.history = []

st.title("Care Desk Assistant")
st.caption(f"Answers only from help-centre articles ({choice['strategy']} chunks, k={choice['k']}, "
           f"similarity threshold {choice['threshold']}).")

question = st.text_input("Ask the care desk", key="question")
if st.button("Ask", key="ask"):
    decision = guard(question)
    if decision != "allow":
        outcome = f"Blocked: {decision}"
        st.warning(outcome)
    else:
        outcome = answer(store, question, choice["k"], choice["threshold"])
        if outcome in (FALLBACK, REFUSAL):
            st.error(outcome)
        else:
            st.success(outcome)
    st.session_state.history.append({"question": question, "outcome": outcome})

st.sidebar.markdown("### History")
for item in st.session_state.history:
    st.sidebar.markdown(f"**Q:** {item['question']}  \n**A:** {item['outcome']}")
    st.sidebar.divider()
