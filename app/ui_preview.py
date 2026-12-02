"""Standalone visual preview for the proposed COEP information assistant.

This file intentionally contains no retrieval, embedding, or LLM calls.
Run with: streamlit run app/ui_preview.py
"""

from __future__ import annotations

import streamlit as st


st.set_page_config(
    page_title="Ask COEP | UI Preview",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="collapsed",
)

st.markdown(
    """
    <style>
    :root {
        --navy: #08285f;
        --navy-deep: #061d47;
        --teal: #009aa6;
        --gold: #d7ad36;
        --ink: #17233a;
        --muted: #657287;
        --line: #dce3ed;
        --background: #f4f6f9;
    }

    html, body, [class*="css"] { font-family: "Segoe UI", Arial, sans-serif; }
    .stApp {
        background: radial-gradient(circle at 88% 5%, rgba(0,154,166,.09), transparent 22rem), var(--background);
        color: var(--ink);
    }
    [data-testid="stHeader"] { display: none; }
    [data-testid="stToolbar"] { visibility: hidden; }
    [data-testid="stDecoration"] { display: none; }
    [data-testid="stMainBlockContainer"] {
        max-width: 1440px;
        margin: 0 auto;
        padding: 0 clamp(1rem, 5vw, 5rem);
    }
    [data-testid="stAppViewContainer"] { overflow-x: hidden; }
    #MainMenu, footer { visibility: hidden; }

    h1, h2, h3 {
        color: var(--navy) !important;
        font-family: Georgia, "Times New Roman", serif !important;
    }

    .top-strip {
        min-height: 34px;
        width: 100%;
        margin: 0;
        padding: .5rem clamp(1rem, 3vw, 2rem);
        background: var(--navy-deep);
        border-top: 5px solid #465469;
        color: #dbe6f7;
        display: flex;
        justify-content: flex-end;
        align-items: center;
        gap: 1.25rem;
        font-size: .72rem;
        font-weight: 650;
    }
    .masthead {
        width: 100%;
        margin: 0;
        padding: .9rem clamp(1rem, 3vw, 2rem);
        background: var(--navy);
        display: flex;
        justify-content: space-between;
        align-items: center;
        gap: 1.5rem;
        box-shadow: 0 8px 24px rgba(6,29,71,.22);
    }
    .brand-lockup { display: flex; align-items: center; gap: .9rem; min-width: 0; }
    .masthead img {
        width: 64px;
        height: 64px;
        object-fit: contain;
    }
    .brand-name {
        color: white;
        font-family: Georgia, "Times New Roman", serif;
        font-size: 1.18rem;
        font-weight: 700;
        line-height: 1.2;
    }
    .brand-subtitle {
        margin-top: .3rem;
        color: #dce8f8;
        font-size: .66rem;
        line-height: 1.35;
    }
    .assistant-tag {
        color: white;
        border: 1px solid rgba(255,255,255,.35);
        border-radius: 4px;
        padding: .55rem .85rem;
        font-size: .76rem;
        font-weight: 750;
        letter-spacing: .08em;
        text-transform: uppercase;
        white-space: nowrap;
    }
    .nav-row {
        width: 100%;
        margin: 0;
        padding: .6rem clamp(1rem, 3vw, 2rem);
        background: white;
        border-bottom: 1px solid var(--line);
        color: var(--navy);
        display: flex;
        justify-content: center;
        gap: clamp(.8rem, 2vw, 2rem);
        font-size: .76rem;
        font-weight: 750;
    }
    .hero {
        position: relative;
        overflow: hidden;
        margin: 2rem 0 1.25rem;
        padding: clamp(1.8rem, 4.5vw, 3.8rem);
        border-radius: 7px;
        background: linear-gradient(115deg, rgba(6,29,71,.99), rgba(8,40,95,.93) 64%, rgba(0,154,166,.84));
        box-shadow: 0 18px 42px rgba(8,40,95,.18);
    }
    .hero::after {
        content: "";
        position: absolute;
        width: 270px;
        height: 270px;
        right: -95px;
        top: -130px;
        border: 1px solid rgba(255,255,255,.18);
        border-radius: 50%;
        box-shadow: 0 0 0 42px rgba(255,255,255,.035), 0 0 0 84px rgba(255,255,255,.025);
    }
    .eyebrow {
        position: relative;
        z-index: 1;
        color: #8fe2e5;
        font-size: .78rem;
        font-weight: 800;
        letter-spacing: .14em;
        text-transform: uppercase;
    }
    .hero h1 {
        position: relative;
        z-index: 1;
        margin: .35rem 0 .65rem;
        color: white !important;
        font-size: clamp(2.4rem, 5vw, 4.6rem) !important;
        line-height: 1;
    }
    .hero p {
        position: relative;
        z-index: 1;
        max-width: 780px;
        margin: 0;
        color: #edf4ff;
        font-size: 1.03rem;
        line-height: 1.65;
    }
    .gold-rule { width: 60px; height: 4px; margin-top: 1rem; background: var(--gold); }

    .section-label {
        margin: 1.5rem 0 .65rem;
        color: var(--navy);
        font-size: .76rem;
        font-weight: 800;
        letter-spacing: .11em;
        text-transform: uppercase;
    }
    .question-shell {
        padding: .45rem;
        border: 1px solid #cbd5e3;
        border-radius: 7px;
        background: white;
        box-shadow: 0 10px 30px rgba(8,40,95,.09);
    }
    .question-shell-inner {
        display: flex;
        align-items: center;
        gap: .75rem;
        min-height: 60px;
        padding: 0 .8rem;
        color: #758195;
    }
    .search-icon {
        display: grid;
        place-items: center;
        width: 34px;
        height: 34px;
        flex: 0 0 auto;
        border-radius: 50%;
        background: #eaf6f7;
        color: var(--teal);
        font-size: 1rem;
    }
    .ask-button {
        margin-left: auto;
        padding: .72rem 1.15rem;
        border-radius: 4px;
        background: var(--navy);
        color: white;
        font-size: .82rem;
        font-weight: 750;
    }
    .topic-row {
        display: flex;
        flex-wrap: wrap;
        gap: .55rem;
        margin: .85rem 0 1.8rem;
    }
    .topic {
        padding: .48rem .75rem;
        border: 1px solid #ccd7e5;
        border-radius: 999px;
        background: white;
        color: var(--navy);
        font-size: .78rem;
        font-weight: 650;
    }

    .conversation-title {
        margin: .5rem 0 .9rem;
        color: var(--navy);
        font-family: Georgia, "Times New Roman", serif;
        font-size: 1.7rem;
        font-weight: 700;
    }
    .user-message {
        max-width: 760px;
        margin: 0 0 1rem auto;
        padding: 1rem 1.15rem;
        border-radius: 12px 12px 3px 12px;
        background: var(--navy);
        color: white;
        line-height: 1.55;
        box-shadow: 0 8px 24px rgba(8,40,95,.14);
    }
    .answer-card {
        position: relative;
        padding: 1.4rem 1.5rem 1.25rem;
        border: 1px solid var(--line);
        border-top: 4px solid var(--teal);
        border-radius: 6px;
        background: white;
        box-shadow: 0 10px 30px rgba(8,40,95,.07);
    }
    .answer-kicker {
        margin-bottom: .55rem;
        color: var(--teal);
        font-size: .72rem;
        font-weight: 850;
        letter-spacing: .12em;
        text-transform: uppercase;
    }
    .answer-card h3 { margin: 0 0 .7rem; font-size: 1.45rem !important; }
    .answer-card p { margin: 0 0 .8rem; color: #35445a; line-height: 1.7; }
    .answer-note {
        margin-top: 1rem;
        padding: .8rem .9rem;
        border-left: 3px solid var(--gold);
        background: #fbf8ef;
        color: #66562d;
        font-size: .82rem;
        line-height: 1.5;
    }
    .source-card {
        height: 100%;
        padding: 1.1rem;
        border: 1px solid var(--line);
        border-radius: 6px;
        background: white;
        box-shadow: 0 8px 24px rgba(8,40,95,.055);
    }
    .source-number {
        display: inline-grid;
        place-items: center;
        width: 28px;
        height: 28px;
        margin-bottom: .7rem;
        border-radius: 50%;
        background: #e7f5f6;
        color: var(--teal);
        font-size: .75rem;
        font-weight: 850;
    }
    .source-card h4 { margin: 0 0 .4rem; color: var(--navy); font-size: .95rem; }
    .source-card p { margin: 0; color: var(--muted); font-size: .78rem; line-height: 1.5; }
    .source-link { margin-top: .7rem; color: var(--teal); font-size: .78rem; font-weight: 750; }

    .feedback-row {
        display: flex;
        justify-content: space-between;
        align-items: center;
        margin: 1rem 0 2rem;
        padding: .75rem 0;
        color: var(--muted);
        font-size: .78rem;
    }
    .feedback-actions { display: flex; gap: .5rem; }
    .feedback-chip {
        padding: .38rem .65rem;
        border: 1px solid var(--line);
        border-radius: 4px;
        background: white;
        color: var(--navy);
    }
    .site-footer {
        width: 100%;
        margin: 2rem 0 0;
        padding: 1.25rem clamp(1rem, 3vw, 2rem);
        border-top: 4px solid var(--teal);
        background: var(--navy-deep);
        color: #dbe6f7;
        text-align: center;
        font-size: .8rem;
        line-height: 1.55;
    }
    @media (max-width: 800px) {
        .top-strip { display: none; }
        .masthead { padding: .75rem 1rem; }
        .masthead img { width: 52px; height: 52px; }
        .brand-name { font-size: .95rem; }
        .brand-subtitle { font-size: .58rem; }
        .assistant-tag { display: none; }
        .nav-row { flex-wrap: wrap; justify-content: center; gap: .55rem 1rem; padding: .65rem 1rem; }
        .hero { margin-top: 1rem; border-radius: 4px; }
        .ask-button { display: none; }
        .feedback-row { align-items: flex-start; gap: .75rem; flex-direction: column; }
        [data-testid="stMainBlockContainer"] { padding-left: 1rem; padding-right: 1rem; }
    }
    </style>

    <div class="top-strip">
        <span>UCMS Login</span><span>COEP Mail</span><span>MIS Login</span>
        <span>Notices / Circulars</span><span>Contact Us</span>
    </div>
    <header class="masthead">
        <div class="brand-lockup">
            <img src="https://www.coeptech.ac.in/wp-content/uploads/2023/10/site-logo-foo.svg"
                 alt="COEP Technological University emblem">
            <div>
                <div class="brand-name">COEP Technological University</div>
                <div class="brand-subtitle">A Unitary Public University of Government of Maharashtra<br>(Formerly College of Engineering Pune)</div>
            </div>
        </div>
        <div class="assistant-tag">Official Information Assistant</div>
    </header>
    <nav class="nav-row" aria-label="College sections">
        <span>About Us</span><span>Administration</span><span>Admissions</span>
        <span>Academics</span><span>Research</span><span>Placement</span>
        <span>Student Life</span><span>Facilities</span>
    </nav>

    <section class="hero">
        <div class="eyebrow">COEP Technological University</div>
        <h1>Ask COEP</h1>
        <p>Find clear answers from official university webpages, notices and published documents. Ask about admissions, academics, student services, campus facilities and more.</p>
        <div class="gold-rule"></div>
    </section>

    <div class="section-label">Ask the university</div>
    <div class="question-shell">
        <div class="question-shell-inner">
            <span class="search-icon">⌕</span>
            <span>What would you like to know about COEP?</span>
            <span class="ask-button">Ask COEP&nbsp; →</span>
        </div>
    </div>
    <div class="topic-row">
        <span class="topic">Undergraduate admissions</span>
        <span class="topic">Fee structure</span>
        <span class="topic">Hostel information</span>
        <span class="topic">Examination notices</span>
        <span class="topic">Departments</span>
    </div>

    <div class="conversation-title">Example conversation</div>
    <div class="user-message">What undergraduate programmes are offered by COEP?</div>

    <div class="answer-card">
        <div class="answer-kicker">COEP Assistant</div>
        <h3>Undergraduate programmes</h3>
        <p>COEP Technological University offers undergraduate engineering programmes through its academic departments, including Civil, Computer Science, Electrical, Electronics and Telecommunication, Mechanical, Metallurgy and Materials, Manufacturing, Instrumentation and Control, and Planning.</p>
        <p>Programme availability and admission requirements may change by academic year. Please confirm the current list, eligibility rules and intake from the official undergraduate admission page.</p>
        <div class="answer-note"><strong>Important:</strong> This preview demonstrates the intended interface. The displayed answer is sample content and is not connected to the retrieval system.</div>
    </div>
    """,
    unsafe_allow_html=True,
)

st.markdown('<div class="section-label">Official sources</div>', unsafe_allow_html=True)
source_columns = st.columns(3)
sources = [
    (
        "01",
        "Undergraduate Admissions",
        "Admission overview, eligibility and programme information.",
    ),
    (
        "02",
        "School of Engineering and Technology",
        "Academic departments and undergraduate disciplines.",
    ),
    (
        "03",
        "Academic Rules and Regulations",
        "Official academic requirements and university regulations.",
    ),
]

for column, (number, title, description) in zip(source_columns, sources):
    with column:
        st.markdown(
            f"""
            <div class="source-card">
                <div class="source-number">{number}</div>
                <h4>{title}</h4>
                <p>{description}</p>
                <div class="source-link">View official source&nbsp; ↗</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

st.markdown(
    """
    <div class="feedback-row">
        <span>Was this answer helpful?</span>
        <div class="feedback-actions">
            <span class="feedback-chip">Yes</span>
            <span class="feedback-chip">Needs improvement</span>
        </div>
    </div>
    <footer class="site-footer">
        <strong>COEP Technological University Information Assistant</strong><br>
        Answers should be verified against the cited official source for important dates, fees and decisions.
    </footer>
    """,
    unsafe_allow_html=True,
)
