"""Full-width answers with native HTML evidence drawer, without popover portals."""
from html import escape
import json
import streamlit as st


def render_result_styles():
    st.markdown("""
    <style>
    .st-key-result_answer { padding: clamp(1.2rem,3vw,2.5rem); background: white;
        color: #17233a; border: 1px solid #dce3ed; border-top: 4px solid #009aa6;
        border-radius: 16px; box-shadow: 0 12px 36px #08285f0c; }
    .st-key-result_answer p, .st-key-result_answer li { color: #17233a; line-height: 1.85; }
    .st-key-result_answer a { color: #007c88; }
    .st-key-result_answer table { width: 100%; }
    .st-key-result_answer th { background: #eef4fa; color: #08285f; }
    .st-key-result_answer td, .st-key-result_answer th { padding: .85rem; }
    .st-key-result_answer [data-testid="stMarkdown"] { overflow-x: auto; }
    .coep-evidence-drawer > summary {
        position: fixed; top: .55rem; right: .65rem; z-index: 1000001;
        width: 42px; height: 44px; display: grid; place-items: center;
        background: #061d47; color: white; cursor: pointer; list-style: none;
        border: 1px solid #ffffff59; border-radius: 4px;
        box-shadow: 0 4px 12px #061d4733; font: 28px Arial,sans-serif;
    }
    .coep-evidence-drawer > summary::-webkit-details-marker { display: none; }
    .coep-evidence-drawer > summary:focus-visible { outline: 3px solid #009aa6; }
    .coep-evidence-drawer[open] > summary { background: #009aa6; }
    .coep-evidence-drawer[open] > summary span { transform: rotate(180deg); }
    .coep-evidence-drawer:not([open]) > .coep-evidence-panel { display: none; }
    .coep-evidence-panel {
        position: fixed; top: 0; right: 0; bottom: 0; z-index: 1000000;
        width: min(420px,92vw); box-sizing: border-box; overflow-y: auto;
        padding: 4rem 1.5rem 1.5rem; background: white; color: #17233a;
        border-left: 1px solid #dce3ed; box-shadow: -12px 0 36px #061d4730;
    }
    .coep-evidence-panel h2 { color: #08285f !important; }
    .coep-evidence-panel p { color: #17233a; line-height: 1.65; }
    .coep-evidence-panel details { margin: 1rem 0; padding: 1rem; background: #f3f6fa; border-radius: 8px; }
    .coep-evidence-panel details summary { cursor: pointer; color: #08285f; font-weight: 600; }
    .coep-evidence-panel pre { white-space: pre-wrap; overflow-wrap: anywhere;
        color: #17233a; background: transparent; max-height: 400px; overflow-y: auto;
        font: .88rem/1.7 "Segoe UI",sans-serif; }
    [data-testid="stSidebar"] { position: fixed !important; top: 3.6rem !important;
        bottom: 0 !important; height: calc(100dvh - 3.6rem) !important;
        max-width: 92vw !important; z-index: 999999 !important; background: white !important;
        box-shadow: 12px 0 36px #061d4730; border-right: 1px solid #dce3ed; }
    [data-testid="stSidebar"] *, [data-testid="stSidebar"] h2,
    [data-testid="stSidebar"] h3 { color: #17233a !important; }
    [data-testid="stMain"] { margin-left: 0 !important; }
    </style>
    """, unsafe_allow_html=True)


def build_drawer_html(question, hyde_query, hits, *, hyde_enabled=False, debug=None):
    """Escape retrieved content before inserting it into the document."""
    parts = [f'<h2>Your Question</h2><p>{escape(question)}</p>']
    if hyde_enabled:
        parts.append(f'<details><summary>Expanded search query (HyDE)</summary><pre>{escape(hyde_query)}</pre></details>')
    if debug is not None:
        parts.append(f'<details><summary>Retrieval diagnostics</summary><pre>{escape(json.dumps(debug, indent=2))}</pre></details>')
    parts.append(f'<h2>Sources &amp; Evidence</h2><p>{len(hits)} retrieved passages</p>')
    if not hits:
        parts.append('<p>Ask a question to see supporting passages here.</p>')
    for i, hit in enumerate(hits):
        score = f'<p>Relevance score: {hit["score"]:.4f}</p>' if hit.get('score') is not None else ''
        parts.append(f'<details><summary>Source passage {i + 1}</summary>{score}<pre>{escape(hit["doc"].page_content)}</pre></details>')
    return ('<details class="coep-evidence-drawer"><summary aria-label="Toggle question and evidence sidebar" title="Question and evidence"><span>‹</span></summary>'
            '<aside class="coep-evidence-panel" aria-label="Question and evidence sidebar"><p>Click the top-right arrow to close.</p>'
            + ''.join(parts) + '</aside></details>')


def render_result(answer, question, hyde_query, hits, *, hyde_enabled=False, debug=None):
    st.html(build_drawer_html(question, hyde_query, hits, hyde_enabled=hyde_enabled, debug=debug))
    with st.container(key="result_answer"):
        st.caption("COEP INFORMATION ASSISTANT")
        st.subheader("Your answer")
        st.markdown(answer)
