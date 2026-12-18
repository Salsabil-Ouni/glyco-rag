"""Streamlit interface for the glycobiology RAG.

Run:  streamlit run app.py   (after python ingest.py)
"""
import streamlit as st

from src.embeddings import get_embedding_model
from src.lexical import get_bm25_corpus
from src.reranker import get_reranker

from src.config import (CANDIDATES_PER_RETRIEVER, DISTANCE_THRESHOLD, GROQ_MODEL, TOP_K, USE_HYBRID,
                        USE_RERANKER)
from src.generation import answer_question
from src.prompt import doc_name

st.set_page_config(page_title="Glyco RAG", page_icon="🧬", layout="wide")
st.title("🧬 Glycobiology RAG: glycomics & glycoproteomics")
st.caption("Questions in French or English. Answers come only from the indexed open-access documents.")

with st.sidebar:
    st.header("Options")
    diagnostic = st.checkbox("Mode diagnostic", value=False)
    st.markdown(f"**LLM:** `{GROQ_MODEL}` (T = 0)  \n**Top-k:** {TOP_K}  \n**Distance threshold:** {DISTANCE_THRESHOLD}  \n**Retrieval:** {'hybrid (dense + BM25, ' + str(CANDIDATES_PER_RETRIEVER) + ' each)' if USE_HYBRID else 'dense'}  \n**Re-ranker:** {'on' if USE_RERANKER else 'off'}")
    if st.button("Effacer l'historique / Clear history"):
        st.session_state.history = []

@st.cache_resource(show_spinner="Loading models...")
def warm_up() -> bool:
    """Load the embedding model, the cross-encoder and the BM25 index once, at start-up,
    so the first question is not slowed down by model loading."""
    get_embedding_model(); get_reranker(); get_bm25_corpus()
    return True


warm_up()

if "history" not in st.session_state:
    st.session_state.history = []


def render_turn(turn: dict, show_chunks: bool) -> None:
    with st.chat_message("user"):
        st.write(turn["question"])
    with st.chat_message("assistant"):
        st.write(turn["answer"])
        if turn["sources"]:
            st.markdown("**Sources:** " + ", ".join(turn["sources"]))
        if turn.get("invalid_citations"):
            st.warning("Citation(s) not found in the retrieved context: " + ", ".join(turn["invalid_citations"]))
        if turn["refused"]:
            st.caption(f"Refused by: {turn['refusal_reason']}")
        if show_chunks and turn.get("citation_fixes"):
            st.caption("Citation page check: " + " | ".join(turn["citation_fixes"]))
        if show_chunks:
            with st.expander(f"Diagnostic: Top-{len(turn['chunks'])} chunks (best distance {turn['best_distance']:.3f})", expanded=True):
                for i, c in enumerate(turn["chunks"], start=1):
                    st.markdown(f"**#{i}  [{doc_name(c['source'])}, p. {c['page']}]  chunk {c['chunk_index']}  "
                                f"distance = `{c['distance']:.4f}`"
                                + (f"  rerank score = `{c['rerank_score']:.3f}`" if "rerank_score" in c else "")
                                + (f"  found by {c['found_by']}" if "found_by" in c else "") + "**")
                    st.text(c["text"])
                if turn.get("context"):
                    added = [c for c in turn["context"] if not c.get("retrieved")]
                    st.caption(f"Context sent to the LLM: {len(turn['context'])} passages "
                               f"({len(turn['context']) - len(added)} retrieved + {len(added)} neighbouring chunks: "
                               + ", ".join(f"{doc_name(c['source'])} p. {c['page']} chunk {c['chunk_index']}" for c in added) + ")")


for turn in st.session_state.history:
    render_turn(turn, diagnostic)

question = st.chat_input("Posez votre question / Ask your question")
if question:
    with st.spinner("Recherche et génération..."):
        try:
            result = answer_question(question)
        except Exception as exc:  # show API / config errors in the UI instead of crashing
            st.error(f"Error: {exc}")
            st.stop()
    turn = {"question": question, **result}
    st.session_state.history.append(turn)
    render_turn(turn, diagnostic)
