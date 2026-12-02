"""Streamlit interface for CircuitScholar AI."""

import json
import logging
from pathlib import Path

import streamlit as st

from circuitscholar.application import (
    HYBRID, MAX_QUESTION_CHARS, RERANKED, ResourceError, get_application,
)
from circuitscholar.pdf_extraction import BOOKS

ROOT = Path(__file__).resolve().parent
LOGGER = logging.getLogger(__name__)
MODES = {HYBRID: "Hybrid", RERANKED: "Challenge reranking"}
MODE_HELP = {
    HYBRID: "Combines semantic and keyword search and considers up to 12 chunks.",
    RERANKED: "TinyBERT reranks the top 15 hybrid chunks. The answer uses the best five.",
}
EXAMPLES = (
    "What does Kirchhoff's current law say about current entering and leaving a node?",
    "What current flows through a 3 kΩ resistor with 6 V across it?",
    "How do a light-emitting diode and a photodiode differ?",
)
STYLE = """
<style>
[data-testid="stAppViewContainer"] .block-container { max-width: 61rem; padding-top: 2.7rem; }
[data-testid="stSidebar"] { border-right: 1px solid #d8e2eb; }
.cs-hero { padding: 1.7rem 2rem; background: #142b45; border-radius: 14px;
           border-left: 5px solid #1aa89b; margin-bottom: .8rem; }
.cs-hero h1 { color: #fff; padding: 0; font-size: clamp(2rem, 5vw, 2.8rem); letter-spacing: -.045em; }
.cs-hero p { color: #d5ebe9; margin: .2rem 0 0; font-size: 1.05rem; }
[data-testid="stChatMessage"] { background: #fff; border: 1px solid #dde6ef; border-radius: 12px; }
[data-testid="stText"] { white-space: pre-wrap; overflow-wrap: anywhere; }
[data-testid="stText"] pre { white-space: pre-wrap; overflow-wrap: anywhere; }
[data-testid="stExpander"] { background: #f4f8fa; border-radius: 8px; }
[data-testid="stButton"] button { text-align: left; min-height: 2.8rem; }
</style>
"""


def reset_conversation():
    st.session_state.history = []
    st.session_state.pop("example", None)


def use_example(question):
    st.session_state.example = question


def draw_answer(result):
    if result.get("error"):
        st.error(result["error"])
        return
    if result["status"] == "insufficient_evidence":
        st.warning(result["text"])
    elif result["steps"]:
        with st.container(border=True):
            st.markdown("**Numerical solution**")
            for index, step in enumerate(result["steps"], 1):
                if index == len(result["steps"]):
                    st.success(f"**{index}. {step['label']}**")
                else:
                    st.markdown(f"**{index}. {step['label']}**")
                if index == 1:
                    st.text(step["text"])
                st.latex(step["latex"])
    else:
        st.markdown("**Textbook answer**")
        st.text(result["text"])

    for index, item in enumerate(result["evidence"], 1):
        citation = item["citation"]
        title = f"Source {index} · {citation['textbook_title']} · PDF page {citation['pdf_page']}"
        with st.expander(title):
            if citation.get("section_heading"):
                st.caption(citation["section_heading"])
            st.text(item["text"])
            if "equation_review" in citation["quality_flags"]:
                st.caption("The PDF text layer may flatten formulas. Inspect the cited page for layout.")
    st.caption(f"{MODES[result['mode']]} · {result['latency_ms'] / 1000:.2f} s response time")


def sidebar(application_loader=get_application):
    with st.sidebar:
        st.subheader("Study workspace")
        st.button("New conversation", on_click=reset_conversation, width="stretch")
        st.divider()
        mode = st.radio("Retrieval mode", list(MODES), format_func=MODES.get)
        st.caption(MODE_HELP[mode])
        app = None
        try:
            with st.spinner("Checking local knowledge base…"):
                app = application_loader()
                app.retriever(mode)
            st.success("Knowledge base ready")
            stats = app.statistics
            st.caption(f"{stats['textbooks']} textbooks · {stats['indexed_pages']:,} indexed PDF pages "
                       f"· {stats['chunks']:,} chunks")
        except ResourceError as exc:
            st.error(str(exc))
            app = None
        st.divider()
        st.markdown("**Textbooks**")
        for book in BOOKS:
            st.write(book.textbook_title)
    return app, mode


def evaluation():
    try:
        retrieval = json.loads((ROOT / "evaluation/retrieval_comparison_summary.json").read_text(
            encoding="utf-8"))
        rerank = json.loads((ROOT / "evaluation/reranking_summary.json").read_text(encoding="utf-8"))
        quality = json.loads((ROOT / "evaluation/answer_quality_summary.json").read_text(
            encoding="utf-8"))["structured"]["subsets"]["frozen"]
    except (OSError, ValueError, KeyError):
        st.info("Historical benchmark summaries are unavailable.")
        return
    st.subheader("Supporting-page retrieval")
    st.caption(f"Historical retrieval measurements on {retrieval['question_count']} frozen textbook questions.")
    rows = [{"Method": name, "Top-five page hits": f"{stats['top_5_hits']}/{retrieval['question_count']}"}
            for name, stats in zip(("Vector", "BM25", "Hybrid"),
                                   (retrieval["methods"][key] for key in ("vector", "bm25", "hybrid")))]
    prior_rerank = rerank["depths"]["20"]["reranked"]["top_5_hits"]
    rows.append({"Method": "Hybrid + TinyBERT", "Top-five page hits":
                 f"{prior_rerank}/{rerank['question_count']}"})
    st.dataframe(rows, hide_index=True, width="stretch")
    st.subheader("Answer correctness")
    correct = quality["manual_correctness"]["correct"]
    st.metric("Fully correct, historical structured hybrid (top 12)",
              f"{correct}/{quality['supported_count']}")
    try:
        challenge = json.loads((ROOT / "evaluation/challenge_top_five_summary.json").read_text(
            encoding="utf-8"))["subsets"]["frozen"]
        st.metric("Fully correct, challenge reranking (top 5)",
                  f"{challenge['manual_correctness']['correct']}/{challenge['supported_count']}")
    except (OSError, ValueError, KeyError):
        pass
    st.caption("Answer scores use manual grading. The historical hybrid score is from Milestone 7. "
               "A retrieval hit alone does not establish answer correctness.")


def respond(app, question, mode):
    if app is None:
        return {"error": "Select an available retrieval mode before asking a question."}
    try:
        return app.answer(question, mode)
    except (ValueError, ResourceError) as exc:
        return {"error": str(exc)}
    except (RuntimeError, OSError, KeyError):
        LOGGER.exception("Answer request failed")
        return {"error": "The local answer engine could not complete this request. Try again."}


def main(application_loader=get_application):
    st.set_page_config(page_title="CircuitScholar AI", page_icon="⚡", layout="wide",
                       initial_sidebar_state="expanded")
    st.markdown(STYLE, unsafe_allow_html=True)
    st.session_state.setdefault("history", [])
    app, mode = sidebar(application_loader)
    st.markdown(
        '<div class="cs-hero"><h1>CircuitScholar AI</h1>'
        '<p>Understand concepts. Solve problems. Verify sources.</p></div>',
        unsafe_allow_html=True,
    )
    assistant, benchmarks = st.tabs(["Ask a question", "Evaluation"])
    with assistant:
        st.caption("Ask one complete question at a time. Previous messages stay visible for reference.")
        history = st.session_state.history
        if not history:
            st.markdown("### Start with an electronics question")
            for index, question in enumerate(EXAMPLES):
                st.button(question, key=f"example_{index}", on_click=use_example,
                          args=(question,), width="stretch", disabled=app is None)
        for exchange in history:
            with st.chat_message("user"):
                st.text(exchange["question"])
            with st.chat_message("assistant"):
                draw_answer(exchange["answer"])
        typed = st.chat_input("Ask about a textbook concept or circuit calculation",
                              max_chars=MAX_QUESTION_CHARS, disabled=app is None)
        question = typed or st.session_state.pop("example", None)
        if question:
            with st.chat_message("user"):
                st.text(question)
            with st.chat_message("assistant"):
                with st.spinner("Finding textbook evidence…"):
                    result = respond(app, question, mode)
                draw_answer(result)
            history.append({"question": question, "answer": result})
            # Place the input after all recorded messages on the next render.
            st.rerun()
    with benchmarks:
        evaluation()


if __name__ == "__main__":
    main()
