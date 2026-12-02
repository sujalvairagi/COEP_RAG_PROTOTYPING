"""Embed the supplied campus assistant in an isolated, on-demand chat window."""

from html import escape
from pathlib import Path

import streamlit as st


def build_chatbot_html(document):
    # srcdoc keeps the supplied scripts/styles isolated from the main RAG app.
    # Do not use st.html here: it strips the scripts required by this document.
    return '''<style>
.coep-chat-widget { position: relative; z-index: 999990; }
.coep-chat-widget > summary {
  position: fixed; right: 28px; bottom: 28px; z-index: 999992;
  display: flex; align-items: center; gap: 10px; cursor: pointer;
  padding: 16px 22px; border-radius: 999px; list-style: none;
  background: linear-gradient(135deg, #08285f, #007e91);
  color: #fff; border: 1px solid #ffffff80;
  box-shadow: 0 8px 28px #08285f50; font: 600 15px/1.3 "Segoe UI", sans-serif;
  transition: transform .2s, box-shadow .2s;
}
.coep-chat-widget > summary::-webkit-details-marker { display: none; }
.coep-chat-widget > summary:hover { transform: translateY(-3px); box-shadow: 0 12px 36px #08285f70; }
.coep-chat-widget > summary:focus-visible { outline: 3px solid #d7ad36; outline-offset: 4px; }
.coep-chat-icon { font-size: 24px; }
.coep-chat-dot { width: 8px; height: 8px; border-radius: 50%; background: #6ee7b7; box-shadow: 0 0 0 4px #6ee7b720; }
.coep-chat-close { display: none; }
.coep-chat-widget[open] .coep-chat-open { display: none; }
.coep-chat-widget[open] .coep-chat-close { display: inline; }
.coep-chat-widget:not([open]) > .coep-chat-window { display: none; }
.coep-chat-window {
  position: fixed; right: 28px; bottom: 104px; z-index: 999991;
  width: min(1080px, calc(100vw - 56px));
  height: min(760px, calc(100dvh - 150px));
  overflow: hidden; background: #050a17;
  border: 1px solid #ffffff40; border-radius: 20px;
  box-shadow: 0 24px 80px #061d4760;
}
.coep-chat-window iframe { display: block; width: 100%; height: 100%; border: 0; }
@media (max-width: 640px) {
  .coep-chat-widget > summary { right: 14px; bottom: 16px; padding: 14px 18px; }
  .coep-chat-window { right: 8px; bottom: 88px; width: calc(100vw - 16px);
    height: calc(100dvh - 112px); border-radius: 14px; }
}
@media (prefers-reduced-motion: reduce) { .coep-chat-widget > summary { transition: none; } }
</style><details class="coep-chat-widget"><summary aria-label="Open or close campus chatbot" title="Campus chatbot">
<span class="coep-chat-icon" aria-hidden="true">💬</span><span class="coep-chat-open">Campus assistant</span>
<span class="coep-chat-close">Close assistant ×</span><span class="coep-chat-dot" aria-hidden="true"></span>
</summary><section class="coep-chat-window" aria-label="Campus chatbot window">
<iframe title="COEP campus chatbot" loading="lazy" sandbox="allow-scripts allow-forms allow-popups allow-popups-to-escape-sandbox" allow="microphone" srcdoc="''' + escape(document, quote=True).replace("\n", "&#10;") + '''"></iframe>
</section></details>'''


def render_floating_chatbot():
    document = (Path(__file__).parent / "assets" / "collegeassistant.html").read_text(encoding="utf-8")
    st.markdown(build_chatbot_html(document), unsafe_allow_html=True)
