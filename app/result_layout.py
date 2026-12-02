"""Answer-first layout with an on-demand evidence drawer (Streamlit 1.45+)."""

import streamlit as st


def render_result_styles():
    st.markdown(
        """
        <style>
        .st-key-result_answer {
            padding: clamp(1.2rem, 3vw, 2.5rem);
            background: #fff; color: #17233a;
            border: 1px solid #dce3ed; border-top: 4px solid #009aa6;
            border-radius: 16px; box-shadow: 0 12px 36px #08285f0c;
        }
        .st-key-result_answer p, .st-key-result_answer li {
            line-height: 1.85; color: #17233a;
        }
        .st-key-result_answer a { color: #007c88; text-decoration: underline; }
        .st-key-result_answer table { width: 100%; font-size: .95rem; }
        .st-key-result_answer th { background: #eef4fa; color: #08285f; }
        .st-key-result_answer td, .st-key-result_answer th { padding: .85rem 1rem; }
        .st-key-result_answer [data-testid="stMarkdown"] { overflow-x: auto; }
        .st-key-result_tools { height: 0; min-height: 0; }
        .st-key-result_tools [data-testid="stPopover"] {
            position: fixed; top: .55rem; right: 3.5rem;
            width: 42px; z-index: 1000000;
        }
        .st-key-result_tools [data-testid="stPopover"] button {
            width: 42px; height: 44px; min-height: 44px;
            background: #061d47 !important; color: #fff !important;
            border: 1px solid #ffffff59 !important;
            border-radius: 4px; padding: 0;
            box-shadow: 0 4px 12px #061d4733;
        }
        .st-key-result_tools [data-testid="stPopover"] button:hover {
            background: #08285f !important; border-color: #8fe2e5 !important;
        }
        .st-key-result_tools [data-testid="stPopover"] button:focus-visible {
            outline: 3px solid #009aa6; outline-offset: 3px;
        }
        .st-key-result_tools [data-testid="stPopover"] button p {
            color: #fff !important; font-size: 1.7rem;
            font-family: Arial, sans-serif; line-height: 1;
        }
        .st-key-result_tools [data-testid="stPopover"] button svg {
            display: none;
        }
        /* The app's single popover becomes a scrollable right-side drawer.
           Native popover focus, Escape, and outside-click dismissal are retained. */
        [data-testid="stPopoverBody"] {
            position: fixed !important; inset: 3.5rem 1rem 1rem auto !important;
            width: min(460px, calc(100vw - 2rem)) !important;
            min-width: 0 !important; max-width: calc(100vw - 2rem) !important;
            max-height: calc(100dvh - 4.5rem) !important;
            overflow-y: auto; padding: 1.4rem !important;
            background: #fff !important; color: #17233a !important;
            border: 1px solid #dce3ed !important; border-radius: 16px !important;
            box-shadow: -12px 8px 50px #061d4730 !important;
        }
        [data-testid="stPopoverBody"] p,
        [data-testid="stPopoverBody"] label { color: #17233a !important; }
        [data-testid="stPopoverBody"] code { white-space: pre-wrap; overflow-wrap: anywhere; }
        [data-testid="stPopoverBody"] textarea:disabled {
            background: #f3f6fa; color: #26354b;
            -webkit-text-fill-color: #26354b; opacity: 1;
        }
        @media (max-width: 640px) {
            .st-key-result_answer { padding: 1.1rem; border-radius: 12px; }
            [data-testid="stPopoverBody"] {
                inset: 3.5rem .5rem .5rem auto !important;
                width: calc(100vw - 1rem) !important;
                max-width: calc(100vw - 1rem) !important;
                padding: 1rem !important;
            }
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_result(answer, question, hyde_query, hits, *, hyde_enabled=False, debug=None):
    """Keep the answer full width; opening evidence does not regenerate it."""
    with st.container(key="result_tools"):
        with st.popover("❮", help="Open your question and sources"):
            st.subheader("Answer details")
            st.caption("Click outside this panel or press Escape to close.")
            question_tab, sources_tab = st.tabs(["Your Question", "Sources & Evidence"])
            with question_tab:
                st.info(question)
                if hyde_enabled:
                    with st.expander("Expanded search query (HyDE)"):
                        st.code(hyde_query, language=None)
                if debug is not None:
                    with st.expander("Retrieval diagnostics"):
                        st.json(debug)
            with sources_tab:
                st.caption(f"{len(hits)} retrieved passages supporting this answer")
                if not hits:
                    st.info("No matching source passages were retrieved.")
                for i, hit in enumerate(hits):
                    with st.expander(f"Source passage {i + 1}", expanded=i == 0):
                        if hit.get("score") is not None:
                            st.caption(f"Relevance score: {hit['score']:.4f}")
                        st.text_area(
                            f"Source passage {i + 1} text",
                            value=hit["doc"].page_content,
                            height=220,
                            disabled=True,
                            key=f"evidence_passage_{i}",
                            label_visibility="collapsed",
                        )
    with st.container(key="result_answer"):
        st.caption("COEP INFORMATION ASSISTANT")
        st.subheader("Your answer")
        st.markdown(answer)
