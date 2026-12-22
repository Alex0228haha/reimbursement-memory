import json
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

# Allow importing from project root
ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from memory.core import ReimbursementMemory
from memory.raw_rag import RawRAGBaseline

st.set_page_config(page_title="Reimbursement Memory Assistant", layout="wide")


@st.cache_resource
def load_systems():
    rm = ReimbursementMemory()
    rag = RawRAGBaseline(ROOT / "data/mini_set")
    return rm, rag


rm, rag = load_systems()

st.title("Mem0 Personal Reimbursement Assistant")
st.caption("HKU ECE Senior Design Project — Vertical Slice Demo (Add-Only Memory + Consolidation + Abstention)")

# Quick preset buttons matching mid-term demo queries
st.subheader("Ask a question")
if "query_input" not in st.session_state:
    st.session_state["query_input"] = "How much was my Hong Kong hotel?"

preset_cols = st.columns(3)
if preset_cols[0].button("Q1 Conflict: Hong Kong hotel"):
    st.session_state["query_input"] = "How much was my Hong Kong hotel?"
if preset_cols[1].button("Q2 Abstention: Airport taxi"):
    st.session_state["query_input"] = "How much was the airport taxi?"
if preset_cols[2].button("Q3 Hidden Link: Trip total"):
    st.session_state["query_input"] = "What is my total reimbursable spend for the Hong Kong trip?"

query = st.text_input("Query", key="query_input")
compare_rag = st.checkbox("Compare side-by-side with Raw-RAG baseline", value=True)
run_btn = st.button("Run Query", type="primary")

if run_btn and query.strip():
    if compare_rag:
        col_mem, col_rag = st.columns(2)
    else:
        col_mem = st.container()
        col_rag = None

    with col_mem:
        st.markdown("### Proposed System (Mem0 + Schema + Consolidation)")
        with st.spinner("Retrieving & checking authority..."):
            res = rm.answer_query(query)
        if res["abstained"]:
            st.warning("Abstained (No Grounded Evidence)")
        else:
            st.success("Grounded Answer")
        st.write(res["answer"])
        with st.expander("Active Evidence Passed to LLM"):
            st.dataframe(
                pd.DataFrame(
                    [
                        {
                            "source": r["source"],
                            "type": r["type"],
                            "amount": f"{r['currency']} {r['amount']:.2f}",
                            "date": r["date"],
                            "authority": r["authority"],
                            "score": r["score"],
                        }
                        for r in res["active_evidence"]
                    ]
                ),
                use_container_width=True,
                hide_index=True,
            )

    if col_rag is not None:
        with col_rag:
            st.markdown("### Baseline (Raw-RAG, No Schema / No Consolidation)")
            with st.spinner("Running Raw-RAG..."):
                rag_res = rag.answer_query(query)
            st.info("Raw-RAG Output")
            st.write(rag_res["answer"])
            with st.expander("Top-3 Raw Retrieved Chunks"):
                for r in rag_res["retrieved"]:
                    st.markdown(f"**{r['source']}** (score `{r['score']}`)")
                    st.code(r["text"], language="text")

# Sidebar: Memory Inspector
with st.sidebar:
    st.header("Memory Inspector (SQLite Registry)")
    st.caption("All original records preserved (add-only). Superseded entries are flagged, never deleted.")
    rows = rm.registry.all_records()
    if not rows:
        st.info("Registry is empty. Run `python test_phrase1.py` first.")
    else:
        df = pd.DataFrame(
            [
                {
                    "source": r["source"],
                    "type": r["type"],
                    "amount": f"{r['currency']} {r['amount']:.2f}",
                    "auth": r["authority"],
                    "superseded": "YES" if r["superseded"] else "no",
                }
                for r in rows
            ]
        )
        st.dataframe(df, use_container_width=True, hide_index=True)
        st.metric("Total Stored (Add-Only)", len(rows))
        st.metric("Superseded Flagged", sum(1 for r in rows if r["superseded"]))
