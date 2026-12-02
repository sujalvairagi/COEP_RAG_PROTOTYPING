"""
pipeline_runner.py
-------------------
Streamlit UI to run the full RAG data pipeline with live terminal output.
Launch with:  streamlit run app/pipeline_runner.py
"""

from __future__ import annotations

import subprocess
import sys
import time
import os
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import List

import streamlit as st

# ── PATHS ─────────────────────────────────────────────────────────────────────
BASE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = BASE_DIR.parent
VENV_PYTHON = Path(r"E:\RAG_PROTOTYPING\.venv\Scripts\python.exe")

# ── PAGE CONFIG ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="RAG Pipeline Runner",
    page_icon="⚙️",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ── CUSTOM CSS ────────────────────────────────────────────────────────────────
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500&display=swap');

    /* Global */
    .stApp {
        font-family: 'Inter', sans-serif;
    }

    /* Header */
    .pipeline-header {
        background: linear-gradient(135deg, #0f0c29 0%, #302b63 50%, #24243e 100%);
        padding: 2rem 2.5rem;
        border-radius: 16px;
        margin-bottom: 1.5rem;
        border: 1px solid rgba(255, 255, 255, 0.08);
    }
    .pipeline-header h1 {
        color: #ffffff;
        font-size: 2rem;
        font-weight: 700;
        margin: 0 0 0.3rem 0;
        letter-spacing: -0.02em;
    }
    .pipeline-header p {
        color: rgba(255, 255, 255, 0.6);
        font-size: 0.95rem;
        margin: 0;
    }

    /* Phase cards */
    .phase-card {
        background: linear-gradient(145deg, #1a1a2e 0%, #16213e 100%);
        border: 1px solid rgba(255, 255, 255, 0.06);
        border-radius: 12px;
        padding: 1.2rem 1.5rem;
        margin-bottom: 0.8rem;
        transition: all 0.2s ease;
    }
    .phase-card:hover {
        border-color: rgba(99, 102, 241, 0.3);
        box-shadow: 0 4px 20px rgba(99, 102, 241, 0.1);
    }
    .phase-title {
        font-size: 0.85rem;
        font-weight: 600;
        color: #818cf8;
        text-transform: uppercase;
        letter-spacing: 0.08em;
        margin-bottom: 0.3rem;
    }
    .phase-desc {
        font-size: 0.8rem;
        color: rgba(255, 255, 255, 0.5);
        margin: 0;
    }

    /* Step rows */
    .step-row {
        display: flex;
        align-items: center;
        gap: 0.75rem;
        padding: 0.6rem 0.8rem;
        border-radius: 8px;
        margin: 0.3rem 0;
        background: rgba(255, 255, 255, 0.02);
        border: 1px solid rgba(255, 255, 255, 0.04);
    }
    .step-number {
        background: linear-gradient(135deg, #6366f1, #8b5cf6);
        color: white;
        font-size: 0.7rem;
        font-weight: 700;
        width: 24px;
        height: 24px;
        border-radius: 6px;
        display: flex;
        align-items: center;
        justify-content: center;
        flex-shrink: 0;
    }
    .step-name {
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.78rem;
        color: rgba(255, 255, 255, 0.85);
        flex: 1;
    }

    /* Status badges */
    .badge {
        font-size: 0.7rem;
        font-weight: 600;
        padding: 0.2rem 0.6rem;
        border-radius: 20px;
        text-transform: uppercase;
        letter-spacing: 0.05em;
    }
    .badge-pending { background: rgba(100, 116, 139, 0.2); color: #94a3b8; }
    .badge-running { background: rgba(59, 130, 246, 0.2); color: #60a5fa; }
    .badge-done { background: rgba(34, 197, 94, 0.2); color: #4ade80; }
    .badge-error { background: rgba(239, 68, 68, 0.2); color: #f87171; }
    .badge-skipped { background: rgba(234, 179, 8, 0.2); color: #facc15; }

    /* Terminal */
    .terminal-wrapper {
        background: #0d1117;
        border: 1px solid rgba(255, 255, 255, 0.08);
        border-radius: 12px;
        overflow: hidden;
    }
    .terminal-titlebar {
        background: #161b22;
        padding: 0.6rem 1rem;
        display: flex;
        align-items: center;
        gap: 0.5rem;
        border-bottom: 1px solid rgba(255, 255, 255, 0.06);
    }
    .terminal-dot {
        width: 10px; height: 10px; border-radius: 50%;
    }
    .terminal-dot-red { background: #ff5f57; }
    .terminal-dot-yellow { background: #febc2e; }
    .terminal-dot-green { background: #28c840; }
    .terminal-title {
        color: rgba(255, 255, 255, 0.5);
        font-size: 0.75rem;
        font-family: 'JetBrains Mono', monospace;
        margin-left: 0.5rem;
    }

    /* Stats cards */
    .stat-card {
        background: linear-gradient(145deg, #1a1a2e 0%, #16213e 100%);
        border: 1px solid rgba(255, 255, 255, 0.06);
        border-radius: 12px;
        padding: 1rem 1.2rem;
        text-align: center;
    }
    .stat-value {
        font-size: 1.8rem;
        font-weight: 700;
        background: linear-gradient(135deg, #6366f1, #a78bfa);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
    }
    .stat-label {
        font-size: 0.75rem;
        color: rgba(255, 255, 255, 0.5);
        text-transform: uppercase;
        letter-spacing: 0.08em;
        margin-top: 0.2rem;
    }

    /* Sidebar styling */
    section[data-testid="stSidebar"] {
        background: linear-gradient(180deg, #0f0c29 0%, #1a1a2e 100%);
    }

    /* Hide default streamlit elements for cleaner look */
    .stDeployButton { display: none; }
</style>
""", unsafe_allow_html=True)


# ── PIPELINE DEFINITION ──────────────────────────────────────────────────────

@dataclass
class PipelineStep:
    number: int
    name: str
    script: str
    phase: str
    description: str


PIPELINE_STEPS: List[PipelineStep] = [
    PipelineStep(1,  "Crawl Sitemap",         "pipeline/crawl/stage00_crawl_sitemap_in_parallel.py",          "Crawl",              "Discover & download all webpages from the CoEP sitemap"),
    PipelineStep(2,  "Trim Headers/Footers",  "pipeline/crawl/stage01_trim_crawled_output_files.py",          "Cleanup",            "Strip repeated site headers and footers"),
    PipelineStep(3,  "Remove Image Lines",    "pipeline/crawl/stage02_remove_image_lines_from_crawled_output.py", "Cleanup",        "Remove broken image link lines"),
    PipelineStep(4,  "Remove Samarth Text",   "pipeline/crawl/stage03_remove_samarth_lines_from_crawled_output.py", "Cleanup",      "Remove Samarth portal/login text"),
    PipelineStep(5,  "Remove Gymkhana",       "pipeline/crawl/stage04_remove_gymkhana_section.py",            "Cleanup",            "Remove noisy Gymkhana section"),
    PipelineStep(6,  "TF-IDF Analysis",       "pipeline/crawl/stage06_tfidf_similarity_analysis.py",          "Cleanup",            "Detect near-duplicate pages via TF-IDF"),
    PipelineStep(7,  "Smart Cleanup",         "pipeline/crawl/stage07_smart_cleanup.py",                      "Cleanup",            "Remove redundant text, write final clean files"),
    PipelineStep(8,  "Inventory Report",      "pipeline/crawl/stage08_project_inventory_report.py",           "Cleanup",            "Generate summary of surviving pages"),
    PipelineStep(9,  "Download Assets",       "pipeline/crawl/09_download_assets_from_crawled_output.py",     "Assets",             "Download linked PDFs, Word docs, Excel files"),
    PipelineStep(10, "Extract from Assets",   "pipeline/crawl/10_extract_from_downloaded_pdfs.py",            "Assets",             "Extract text from downloaded PDFs/docs"),
    PipelineStep(11, "Chunk Text",            "pipeline/chunking/01_chunk_crawled_output.py",                 "Chunking",           "Split text into ~200 word AI-digestible chunks"),
    PipelineStep(12, "Build Documents",       "pipeline/embedding/12_make_documents.py",                      "Embedding",          "Convert chunks into LangChain Document objects"),
    PipelineStep(13, "Build FAISS Index",     "pipeline/embedding/13_embed_and_build_faiss.py",               "Embedding",          "Embed documents and build the vector search index"),
    PipelineStep(14, "Build BM25 Index",      "pipeline/embedding/14_build_bm25_index.py",                    "Embedding",          "Pre-build keyword search index for fast app startup"),
]

PHASE_COLORS = {
    "Crawl":     "🌐",
    "Cleanup":   "🧹",
    "Assets":    "📄",
    "Chunking":  "✂️",
    "Embedding": "🧠",
}


# ── SESSION STATE ─────────────────────────────────────────────────────────────

def init_session_state():
    if "step_statuses" not in st.session_state:
        st.session_state.step_statuses = {s.number: "pending" for s in PIPELINE_STEPS}
    if "step_outputs" not in st.session_state:
        st.session_state.step_outputs = {s.number: "" for s in PIPELINE_STEPS}
    if "step_durations" not in st.session_state:
        st.session_state.step_durations = {s.number: 0.0 for s in PIPELINE_STEPS}
    if "running" not in st.session_state:
        st.session_state.running = False
    if "current_step" not in st.session_state:
        st.session_state.current_step = 0
    if "run_log" not in st.session_state:
        st.session_state.run_log = []
    if "pipeline_start_time" not in st.session_state:
        st.session_state.pipeline_start_time = None

init_session_state()


# ── CORE RUNNER ───────────────────────────────────────────────────────────────

def run_script(step: PipelineStep, output_placeholder, status_placeholder):
    """Run a single pipeline script and stream its output live."""
    script_path = PROJECT_ROOT / step.script
    if not script_path.exists():
        st.session_state.step_statuses[step.number] = "error"
        st.session_state.step_outputs[step.number] = f"ERROR: Script not found: {script_path}"
        return False

    st.session_state.step_statuses[step.number] = "running"
    st.session_state.current_step = step.number

    # Validate the venv Python exists
    python_exe = str(VENV_PYTHON) if VENV_PYTHON.exists() else sys.executable

    start_time = time.time()
    output_lines: list[str] = []

    try:
        process = subprocess.Popen(
            [python_exe, str(script_path)],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
            cwd=str(PROJECT_ROOT),
            env={**os.environ, "PYTHONUNBUFFERED": "1"},
        )

        for line in iter(process.stdout.readline, ""):
            output_lines.append(line)
            # Keep last 200 lines for display
            display_lines = output_lines[-200:]
            terminal_text = "".join(display_lines)
            output_placeholder.code(terminal_text, language="bash")

        process.wait()
        elapsed = time.time() - start_time
        st.session_state.step_durations[step.number] = elapsed

        full_output = "".join(output_lines)
        st.session_state.step_outputs[step.number] = full_output

        if process.returncode == 0:
            st.session_state.step_statuses[step.number] = "done"
            st.session_state.run_log.append(
                f"✅ Step {step.number} ({step.name}) completed in {elapsed:.1f}s"
            )
            return True
        else:
            st.session_state.step_statuses[step.number] = "error"
            st.session_state.run_log.append(
                f"❌ Step {step.number} ({step.name}) failed (exit code {process.returncode})"
            )
            return False

    except Exception as e:
        elapsed = time.time() - start_time
        st.session_state.step_durations[step.number] = elapsed
        st.session_state.step_statuses[step.number] = "error"
        st.session_state.step_outputs[step.number] = f"EXCEPTION: {e}"
        st.session_state.run_log.append(
            f"❌ Step {step.number} ({step.name}) exception: {e}"
        )
        return False


def run_pipeline(steps: List[PipelineStep], output_placeholder, status_placeholder, stop_on_error: bool = True):
    """Run a list of pipeline steps sequentially."""
    st.session_state.running = True
    st.session_state.pipeline_start_time = time.time()

    for step in steps:
        if not st.session_state.running:
            # Mark remaining as skipped
            for remaining in steps[steps.index(step):]:
                st.session_state.step_statuses[remaining.number] = "skipped"
            break

        status_placeholder.markdown(
            f"**{PHASE_COLORS.get(step.phase, '⚙️')} Running Step {step.number}: {step.name}**"
        )

        success = run_script(step, output_placeholder, status_placeholder)

        if not success and stop_on_error:
            st.session_state.running = False
            for remaining in steps[steps.index(step) + 1:]:
                st.session_state.step_statuses[remaining.number] = "skipped"
            status_placeholder.error(
                f"Pipeline stopped at Step {step.number} due to error. "
                "Fix the issue and re-run from this step."
            )
            return

    st.session_state.running = False
    total_time = time.time() - st.session_state.pipeline_start_time
    status_placeholder.success(f"✅ Pipeline complete! Total time: {total_time:.1f}s")


# ── HELPER: STATUS BADGE ─────────────────────────────────────────────────────

def status_badge(status: str) -> str:
    labels = {
        "pending": "Pending",
        "running": "● Running",
        "done":    "✓ Done",
        "error":   "✗ Failed",
        "skipped": "⊘ Skipped",
    }
    return f'<span class="badge badge-{status}">{labels.get(status, status)}</span>'


# ── SIDEBAR ───────────────────────────────────────────────────────────────────

with st.sidebar:
    st.markdown("### ⚙️ Pipeline Controls")
    st.markdown("---")

    stop_on_error = st.checkbox("Stop on error", value=True, help="Halt the pipeline if a step fails")

    st.markdown("---")
    st.markdown("### 📊 Step Status")

    current_phase = ""
    for step in PIPELINE_STEPS:
        if step.phase != current_phase:
            current_phase = step.phase
            st.markdown(f"**{PHASE_COLORS.get(step.phase, '⚙️')} {step.phase}**")

        status = st.session_state.step_statuses[step.number]
        icon = {"pending": "⬜", "running": "🔵", "done": "✅", "error": "❌", "skipped": "⏭️"}.get(status, "⬜")
        duration = st.session_state.step_durations[step.number]
        dur_str = f" ({duration:.1f}s)" if duration > 0 else ""
        st.markdown(f"{icon} `{step.number:02d}` {step.name}{dur_str}")

    st.markdown("---")

    # Stats
    done_count = sum(1 for s in st.session_state.step_statuses.values() if s == "done")
    fail_count = sum(1 for s in st.session_state.step_statuses.values() if s == "error")
    total_time = sum(st.session_state.step_durations.values())

    st.markdown(f"**Completed:** {done_count}/{len(PIPELINE_STEPS)}")
    st.markdown(f"**Failed:** {fail_count}")
    if total_time > 0:
        st.markdown(f"**Total time:** {total_time:.1f}s")


# ── MAIN LAYOUT ──────────────────────────────────────────────────────────────

# Header
st.markdown("""
<div class="pipeline-header">
    <h1>⚙️ RAG Pipeline Runner</h1>
    <p>Execute, monitor, and debug the full data pipeline — crawl → clean → chunk → embed → index</p>
</div>
""", unsafe_allow_html=True)

# Action buttons row
col_btn1, col_btn2, col_btn3, col_btn4 = st.columns([1, 1, 1, 1])

with col_btn1:
    run_all = st.button("🚀 Run Full Pipeline", use_container_width=True, type="primary")

with col_btn2:
    # Determine the first un-done step for "Resume"
    resume_from = None
    for step in PIPELINE_STEPS:
        if st.session_state.step_statuses[step.number] in ("pending", "error", "skipped"):
            resume_from = step.number
            break
    resume_label = f"▶️ Resume from Step {resume_from}" if resume_from else "▶️ All Done!"
    run_resume = st.button(resume_label, use_container_width=True, disabled=resume_from is None)

with col_btn3:
    selected_step_num = st.selectbox(
        "Run single step",
        options=[s.number for s in PIPELINE_STEPS],
        format_func=lambda n: f"Step {n}: {PIPELINE_STEPS[n-1].name}",
        label_visibility="collapsed",
    )
    run_single = st.button(f"▶ Run Step {selected_step_num}", use_container_width=True)

with col_btn4:
    if st.button("🔄 Reset All", use_container_width=True):
        st.session_state.step_statuses = {s.number: "pending" for s in PIPELINE_STEPS}
        st.session_state.step_outputs = {s.number: "" for s in PIPELINE_STEPS}
        st.session_state.step_durations = {s.number: 0.0 for s in PIPELINE_STEPS}
        st.session_state.running = False
        st.session_state.current_step = 0
        st.session_state.run_log = []
        st.session_state.pipeline_start_time = None
        st.rerun()

st.markdown("")

# ── PIPELINE STEPS OVERVIEW ──────────────────────────────────────────────────

with st.expander("📋 Pipeline Steps Overview", expanded=False):
    current_phase = ""
    for step in PIPELINE_STEPS:
        if step.phase != current_phase:
            current_phase = step.phase
            st.markdown(f"#### {PHASE_COLORS.get(step.phase, '⚙️')} Phase: {step.phase}")

        status = st.session_state.step_statuses[step.number]
        st.markdown(
            f'<div class="step-row">'
            f'<div class="step-number">{step.number}</div>'
            f'<div class="step-name">{step.script.split("/")[-1]}</div>'
            f'{status_badge(status)}'
            f'</div>',
            unsafe_allow_html=True,
        )
        st.caption(f"  ↳ {step.description}")


# ── TERMINAL OUTPUT AREA ─────────────────────────────────────────────────────

st.markdown("""
<div class="terminal-wrapper">
    <div class="terminal-titlebar">
        <div class="terminal-dot terminal-dot-red"></div>
        <div class="terminal-dot terminal-dot-yellow"></div>
        <div class="terminal-dot terminal-dot-green"></div>
        <span class="terminal-title">pipeline — live output</span>
    </div>
</div>
""", unsafe_allow_html=True)

status_placeholder = st.empty()
output_placeholder = st.empty()

# Show existing output if not running
if not st.session_state.running:
    # Show the output of the most recently run step
    last_run_step = 0
    for step in PIPELINE_STEPS:
        if st.session_state.step_statuses[step.number] in ("done", "error"):
            last_run_step = step.number

    if last_run_step > 0:
        step_obj = PIPELINE_STEPS[last_run_step - 1]
        existing_output = st.session_state.step_outputs.get(last_run_step, "")
        if existing_output:
            status_placeholder.markdown(
                f"**Last run: Step {step_obj.number} — {step_obj.name}** "
                f"({st.session_state.step_durations[step_obj.number]:.1f}s)"
            )
            output_placeholder.code(existing_output[-5000:], language="bash")
    else:
        output_placeholder.code(
            "# Pipeline output will appear here when you run a step...\n"
            "# Click '🚀 Run Full Pipeline' to start everything from scratch.\n"
            f"# Project root: {PROJECT_ROOT}\n"
            f"# Venv Python:  {VENV_PYTHON}\n"
            f"# Venv exists:  {VENV_PYTHON.exists()}",
            language="bash",
        )


# ── TRIGGER RUNS ──────────────────────────────────────────────────────────────

if run_all:
    # Reset everything first
    st.session_state.step_statuses = {s.number: "pending" for s in PIPELINE_STEPS}
    st.session_state.step_outputs = {s.number: "" for s in PIPELINE_STEPS}
    st.session_state.step_durations = {s.number: 0.0 for s in PIPELINE_STEPS}
    st.session_state.run_log = []
    run_pipeline(PIPELINE_STEPS, output_placeholder, status_placeholder, stop_on_error)
    st.rerun()

if run_resume and resume_from is not None:
    remaining_steps = [s for s in PIPELINE_STEPS if s.number >= resume_from]
    run_pipeline(remaining_steps, output_placeholder, status_placeholder, stop_on_error)
    st.rerun()

if run_single:
    step = PIPELINE_STEPS[selected_step_num - 1]
    st.session_state.step_statuses[step.number] = "pending"
    st.session_state.step_outputs[step.number] = ""
    st.session_state.step_durations[step.number] = 0.0
    run_pipeline([step], output_placeholder, status_placeholder, stop_on_error=False)
    st.rerun()


# ── STEP OUTPUT VIEWER ────────────────────────────────────────────────────────

st.markdown("---")
st.markdown("### 📜 Step Output Viewer")

view_tabs = st.tabs([f"Step {s.number}" for s in PIPELINE_STEPS])
for i, tab in enumerate(view_tabs):
    step = PIPELINE_STEPS[i]
    with tab:
        status = st.session_state.step_statuses[step.number]
        duration = st.session_state.step_durations[step.number]
        output = st.session_state.step_outputs.get(step.number, "")

        col_info1, col_info2, col_info3 = st.columns(3)
        with col_info1:
            st.markdown(f"**Script:** `{step.script.split('/')[-1]}`")
        with col_info2:
            st.markdown(f"**Status:** {status_badge(status)}", unsafe_allow_html=True)
        with col_info3:
            st.markdown(f"**Duration:** {duration:.1f}s" if duration > 0 else "**Duration:** —")

        if output:
            st.code(output[-8000:], language="bash")
        else:
            st.info("No output yet. Run this step to see its output.")


# ── RUN LOG ───────────────────────────────────────────────────────────────────

if st.session_state.run_log:
    st.markdown("---")
    st.markdown("### 📝 Run Log")
    for entry in st.session_state.run_log:
        st.markdown(f"- {entry}")


# ── FOOTER ────────────────────────────────────────────────────────────────────

st.markdown("---")
st.markdown(
    "<div style='text-align: center; color: rgba(255,255,255,0.3); font-size: 0.8rem;'>"
    "RAG Pipeline Runner — CoEP Tech RAG Prototype"
    "</div>",
    unsafe_allow_html=True,
)
