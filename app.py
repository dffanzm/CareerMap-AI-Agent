"""CareerMap AI Agent — Streamlit Web Application (UAS CPMK0503 NLP)."""

from __future__ import annotations

import html as html_lib

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src import (
    DOMAIN_DISPLAY,
    DOMAIN_LABELS,
    INDOBERT_ENCODER_ID,
    INDOBERT_TOKENIZER_ID,
)
from src.agent import CareerMapAgent
from src.cv_parser import extract_cv_text
from src.predictor import CareerMapModels
from src.preprocessing import preprocess_steps
from src.skills import temukan_skill, temukan_soft_skill

st.set_page_config(
    page_title="CareerMap AI Agent — NLP Career Advisory",
    layout="wide",
    initial_sidebar_state="expanded",
)


def render_html(markup: str) -> None:
    """Render HTML safely as a single line so Streamlit's Markdown parser never turns indented HTML into code blocks."""
    minified = " ".join(line.strip() for line in markup.splitlines() if line.strip())
    st.markdown(minified, unsafe_allow_html=True)


def esc(text: object) -> str:
    return html_lib.escape(str(text))


# ------------------------------------------------------------------------------
# DESIGN SYSTEM & CUSTOM CSS
# ------------------------------------------------------------------------------
render_html(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500&display=swap');

    html, body, [class*="css"] {
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
    }

    .block-container {
        padding-top: 1.5rem;
        padding-bottom: 3rem;
        max-width: 1180px;
    }

    #MainMenu { visibility: hidden; }
    footer { visibility: hidden; }

    /* Sidebar */
    [data-testid="stSidebar"] {
        background-color: #F8FAFC;
        border-right: 1px solid #E2E8F0;
    }
    .sidebar-card {
        background: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-radius: 12px;
        padding: 1rem 1.05rem;
        margin-bottom: 0.9rem;
    }
    .sidebar-title {
        font-size: 1.08rem;
        font-weight: 700;
        color: #0F172A;
        letter-spacing: -0.02em;
    }
    .sidebar-sub {
        font-size: 0.78rem;
        color: #64748B;
        margin-top: 0.15rem;
    }
    .sidebar-id {
        margin-top: 0.65rem;
        padding-top: 0.65rem;
        border-top: 1px solid #F1F5F9;
        font-size: 0.82rem;
        color: #334155;
        line-height: 1.45;
    }
    .sidebar-spec {
        background: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-radius: 10px;
        padding: 0.85rem 0.95rem;
        font-size: 0.78rem;
        color: #475569;
        line-height: 1.65;
    }
    .sidebar-spec code {
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.71rem;
        background: #F1F5F9;
        color: #0F172A;
        padding: 0.12rem 0.35rem;
        border-radius: 4px;
        word-break: break-all;
    }

    /* Page Hero */
    .page-hero {
        background: linear-gradient(135deg, #F8FAFC 0%, #EFF6FF 100%);
        border: 1px solid #DBEAFE;
        border-radius: 14px;
        padding: 1.35rem 1.6rem;
        margin-bottom: 1.25rem;
    }
    .hero-kicker {
        font-size: 0.73rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.08em;
        color: #2563EB;
        margin-bottom: 0.3rem;
    }
    .hero-title {
        font-size: 1.65rem;
        font-weight: 700;
        color: #0F172A;
        letter-spacing: -0.025em;
        margin: 0 0 0.35rem 0;
        line-height: 1.25;
    }
    .hero-desc {
        font-size: 0.92rem;
        color: #475569;
        margin: 0;
        max-width: 820px;
        line-height: 1.55;
    }
    .hero-badges {
        margin-top: 0.85rem;
        display: flex;
        flex-wrap: wrap;
        gap: 0.45rem;
    }
    .hero-badge {
        background: #FFFFFF;
        border: 1px solid #CBD5E1;
        color: #334155;
        font-size: 0.75rem;
        font-weight: 500;
        padding: 0.22rem 0.65rem;
        border-radius: 999px;
    }
    .hero-badge-blue {
        background: #2563EB;
        border: 1px solid #2563EB;
        color: #FFFFFF;
    }

    /* Guide Banner */
    .guide-bar {
        background: #F8FAFC;
        border: 1px solid #E2E8F0;
        border-radius: 10px;
        padding: 0.75rem 1rem;
        margin-bottom: 1rem;
        font-size: 0.84rem;
        color: #334155;
        display: flex;
        flex-wrap: wrap;
        gap: 1.2rem;
        align-items: center;
    }
    .guide-step {
        display: inline-flex;
        align-items: center;
        gap: 0.45rem;
    }
    .guide-num {
        display: inline-flex;
        align-items: center;
        justify-content: center;
        width: 22px;
        height: 22px;
        border-radius: 999px;
        background: #2563EB;
        color: #FFFFFF;
        font-size: 0.74rem;
        font-weight: 700;
        flex-shrink: 0;
    }

    /* KPI Grid */
    .kpi-grid {
        display: grid;
        grid-template-columns: repeat(4, minmax(0, 1fr));
        gap: 0.85rem;
        margin: 0.4rem 0 1.15rem 0;
    }
    @media (max-width: 900px) {
        .kpi-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); }
    }
    .kpi-card {
        background: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-radius: 12px;
        padding: 1rem 1.1rem;
        box-shadow: 0 1px 2px rgba(15, 23, 42, 0.04);
    }
    .kpi-label {
        font-size: 0.73rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        color: #64748B;
        margin-bottom: 0.35rem;
    }
    .kpi-value {
        font-size: 1.35rem;
        font-weight: 700;
        color: #0F172A;
        letter-spacing: -0.02em;
        line-height: 1.25;
    }
    .kpi-sub {
        font-size: 0.78rem;
        color: #64748B;
        margin-top: 0.35rem;
        line-height: 1.35;
    }
    .progress-track {
        width: 100%;
        height: 7px;
        background: #E2E8F0;
        border-radius: 999px;
        overflow: hidden;
        margin-top: 0.5rem;
    }
    .progress-fill {
        height: 100%;
        border-radius: 999px;
    }

    /* Agent Execution Stepper */
    .stepper-grid {
        display: grid;
        grid-template-columns: repeat(5, minmax(0, 1fr));
        gap: 0.6rem;
        margin: 0.35rem 0 0.75rem 0;
    }
    @media (max-width: 1024px) {
        .stepper-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); }
    }
    .step-card {
        background: #F8FAFC;
        border: 1px solid #E2E8F0;
        border-top: 3px solid #2563EB;
        border-radius: 9px;
        padding: 0.7rem 0.8rem;
    }
    .step-phase {
        font-size: 0.68rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.06em;
        color: #2563EB;
    }
    .step-name {
        font-size: 0.82rem;
        font-weight: 600;
        color: #0F172A;
        margin-top: 0.2rem;
        line-height: 1.3;
    }
    .step-summary {
        font-size: 0.75rem;
        color: #475569;
        margin-top: 0.25rem;
        line-height: 1.4;
    }

    /* Skill & Token Chips */
    .chip-wrap {
        display: flex;
        flex-wrap: wrap;
        gap: 0.38rem;
        margin-top: 0.35rem;
    }
    .skill-chip {
        display: inline-block;
        padding: 0.24rem 0.65rem;
        border-radius: 999px;
        font-size: 0.8rem;
        font-weight: 500;
        line-height: 1.35;
    }
    .chip-match { background: #F0FDF4; color: #166534; border: 1px solid #BBF7D0; }
    .chip-gap { background: #FEF2F2; color: #991B1B; border: 1px solid #FECACA; }
    .chip-neutral { background: #EFF6FF; color: #1E40AF; border: 1px solid #BFDBFE; }
    .chip-special { background: #EDE9FE; color: #5B21B6; border: 1px solid #DDD6FE; font-family: 'JetBrains Mono', monospace; font-size: 0.78rem; }
    .chip-subword { background: #FEF3C7; color: #92400E; border: 1px solid #FDE68A; font-family: 'JetBrains Mono', monospace; font-size: 0.78rem; }
    .chip-token { background: #F8FAFC; color: #0F172A; border: 1px solid #CBD5E1; font-family: 'JetBrains Mono', monospace; font-size: 0.78rem; }

    /* Job Recommendation Cards */
    .job-card {
        border: 1px solid #E2E8F0;
        border-radius: 12px;
        padding: 1.05rem 1.2rem;
        margin-bottom: 0.85rem;
        background: #FFFFFF;
        box-shadow: 0 1px 2px rgba(15, 23, 42, 0.03);
    }
    .job-header {
        display: flex;
        justify-content: space-between;
        align-items: flex-start;
        gap: 1rem;
    }
    .job-title {
        font-size: 1rem;
        font-weight: 600;
        color: #0F172A;
    }
    .job-meta {
        font-size: 0.82rem;
        color: #64748B;
        margin-top: 0.15rem;
    }
    .match-badge {
        background: #EFF6FF;
        color: #1D4ED8;
        border: 1px solid #BFDBFE;
        font-weight: 700;
        font-size: 0.84rem;
        padding: 0.25rem 0.65rem;
        border-radius: 8px;
        white-space: nowrap;
    }
    .job-preview {
        margin: 0.6rem 0 0.55rem 0;
        font-size: 0.88rem;
        color: #334155;
        line-height: 1.5;
    }
    .job-link {
        display: inline-block;
        margin-top: 0.6rem;
        font-size: 0.82rem;
        font-weight: 600;
        color: #2563EB !important;
        text-decoration: none;
        padding: 0.3rem 0.75rem;
        border: 1px solid #BFDBFE;
        border-radius: 7px;
        background: #F8FAFC;
    }

    /* Roadmap & Q&A Cards */
    .roadmap-card {
        background: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-left: 4px solid #2563EB;
        border-radius: 10px;
        padding: 0.9rem 1.05rem;
        margin-bottom: 0.75rem;
    }
    .roadmap-week {
        font-size: 0.74rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        color: #2563EB;
    }
    .roadmap-focus {
        font-size: 0.95rem;
        font-weight: 600;
        color: #0F172A;
        margin: 0.15rem 0 0.45rem 0;
    }
    .roadmap-body {
        font-size: 0.85rem;
        color: #334155;
        line-height: 1.55;
    }

    .qa-card {
        background: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-radius: 10px;
        padding: 0.95rem 1.1rem;
        margin-bottom: 0.75rem;
    }
    .qa-tag {
        display: inline-block;
        font-size: 0.72rem;
        font-weight: 600;
        padding: 0.16rem 0.55rem;
        border-radius: 999px;
        margin-bottom: 0.4rem;
    }
    .qa-tag-match { background: #F0FDF4; color: #166534; border: 1px solid #BBF7D0; }
    .qa-tag-gap { background: #FEF2F2; color: #991B1B; border: 1px solid #FECACA; }
    .qa-question {
        font-size: 0.94rem;
        font-weight: 600;
        color: #0F172A;
        margin-bottom: 0.35rem;
    }
    .qa-tip {
        font-size: 0.84rem;
        color: #475569;
        line-height: 1.5;
    }

    /* Architecture 4-Column Grid */
    .arch-grid {
        display: grid;
        grid-template-columns: repeat(4, minmax(0, 1fr));
        gap: 0.85rem;
        margin: 0.7rem 0 1.35rem 0;
    }
    @media (max-width: 960px) {
        .arch-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); }
    }
    .arch-card {
        background: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-top: 4px solid #2563EB;
        border-radius: 12px;
        padding: 1rem 1.05rem;
    }
    .arch-num {
        font-size: 0.72rem;
        font-weight: 700;
        color: #2563EB;
        text-transform: uppercase;
        letter-spacing: 0.06em;
    }
    .arch-title {
        font-size: 0.96rem;
        font-weight: 700;
        color: #0F172A;
        margin: 0.2rem 0 0.5rem 0;
    }
    .arch-list {
        font-size: 0.82rem;
        color: #475569;
        margin: 0;
        padding-left: 1.05rem;
        line-height: 1.55;
    }
    .arch-list code {
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.72rem;
        background: #F1F5F9;
        color: #0F172A;
        padding: 0.1rem 0.3rem;
        border-radius: 4px;
        word-break: break-all;
    }

    .badge-live {
        display: inline-block;
        background: #DCFCE7;
        color: #15803D;
        border: 1px solid #86EFAC;
        font-size: 0.7rem;
        font-weight: 700;
        letter-spacing: 0.05em;
        padding: 0.14rem 0.5rem;
        border-radius: 999px;
        margin-right: 0.35rem;
        vertical-align: middle;
    }
    .badge-fg {
        display: inline-block;
        background: #FEF3C7;
        color: #92400E;
        border: 1px solid #FDE68A;
        font-size: 0.7rem;
        font-weight: 600;
        padding: 0.14rem 0.5rem;
        border-radius: 999px;
        margin-left: 0.3rem;
        vertical-align: middle;
    }
    .stTabs [data-baseweb="tab-list"] {
        gap: 0.45rem;
        border-bottom: 1px solid #E2E8F0;
    }
    .stTabs [data-baseweb="tab"] {
        padding: 0.55rem 1rem;
        font-weight: 500;
        font-size: 0.9rem;
    }
    </style>
    """
)


@st.cache_resource(show_spinner="Memuat model NLP & Pre-trained Transformer dari Hugging Face...")
def load_engine(cache_version: str = "v4-live-job-hunter"):
    import importlib
    import src.agent as agent_mod
    import src.live_jobs as live_mod
    import src.predictor as pred_mod

    importlib.reload(live_mod)
    importlib.reload(pred_mod)
    importlib.reload(agent_mod)
    models = pred_mod.CareerMapModels(artifacts_dir="artifacts")
    models.warmup_transformers()
    agent = agent_mod.CareerMapAgent(models)
    return models, agent


def render_hero(kicker: str, title: str, desc: str, badges: list[tuple[str, bool]] | None = None) -> None:
    badge_html = ""
    if badges:
        pills = "".join(
            f'<span class="hero-badge {"hero-badge-blue" if primary else ""}">{esc(label)}</span>'
            for label, primary in badges
        )
        badge_html = f'<div class="hero-badges">{pills}</div>'

    render_html(
        f"""
        <div class="page-hero">
            <div class="hero-kicker">{esc(kicker)}</div>
            <div class="hero-title">{esc(title)}</div>
            <p class="hero-desc">{esc(desc)}</p>
            {badge_html}
        </div>
        """
    )


def render_kpis(items: list[dict]) -> None:
    cards = []
    for item in items:
        progress_html = ""
        if "progress" in item:
            pct = max(0.0, min(100.0, float(item["progress"])))
            color = "#16A34A" if pct >= 70 else ("#2563EB" if pct >= 40 else "#DC2626")
            progress_html = (
                f'<div class="progress-track">'
                f'<div class="progress-fill" style="width:{pct}%;background:{color};"></div>'
                f"</div>"
            )
        sub_html = f'<div class="kpi-sub">{esc(item["sub"])}</div>' if item.get("sub") else ""
        cards.append(
            f'<div class="kpi-card">'
            f'<div class="kpi-label">{esc(item["label"])}</div>'
            f'<div class="kpi-value">{esc(item["value"])}</div>'
            f"{progress_html}{sub_html}"
            f"</div>"
        )
    render_html(f'<div class="kpi-grid">{"".join(cards)}</div>')


def render_chips(items: list[str], css_class: str, empty_text: str = "-") -> None:
    if not items:
        st.caption(empty_text)
        return
    pills = "".join(f'<span class="skill-chip {css_class}">{esc(item)}</span>' for item in items)
    render_html(f'<div class="chip-wrap">{pills}</div>')


def init_session_state() -> None:
    defaults = {
        "cand_name": "Daffa Najmudin Hanif",
        "cand_skills": "Python, PHP, Laravel, MySQL, Git",
        "job_title": "Junior Backend Developer Intern",
        "job_company": "Tech Inovasi Nusantara",
        "job_desc": (
            "Dibutuhkan Junior Backend Engineer untuk membangun layanan RESTful API "
            "dengan framework Laravel dan PostgreSQL/MySQL. Memahami dasar Docker container, "
            "version control Git, serta terbiasa bekerja kolaboratif."
        ),
        "last_analysis": None,
        "chat_history": [],
    }
    for key, val in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = val


PRESETS = {
    "Backend Developer": {
        "cand_skills": "Python, PHP, Laravel, MySQL, Git",
        "job_title": "Junior Backend Developer Intern",
        "job_company": "Tech Inovasi Nusantara",
        "job_desc": (
            "Dibutuhkan Junior Backend Engineer untuk membangun layanan RESTful API "
            "dengan framework Laravel dan PostgreSQL/MySQL. Memahami dasar Docker container, "
            "version control Git, serta terbiasa bekerja kolaboratif."
        ),
    },
    "Data & AI Analyst": {
        "cand_skills": "Python, Excel, Pandas, Machine Learning",
        "job_title": "Data Analyst & BI Intern",
        "job_company": "Nusantara Data Labs",
        "job_desc": (
            "Menganalisis data transaksi bisnis menggunakan SQL dan Python, membangun "
            "dashboard interaktif di Power BI atau Tableau, serta mendukung proses ETL "
            "dan data visualization untuk manajemen."
        ),
    },
    "UI/UX & Graphic Designer": {
        "cand_skills": "Canva, Photoshop, Social Media",
        "job_title": "UI/UX & Visual Designer Intern",
        "job_company": "Karya Digital Studio",
        "job_desc": (
            "Merancang wireframe, prototype antarmuka aplikasi web dan mobile menggunakan Figma, "
            "serta membuat aset branding dan desain grafis di Adobe Illustrator dan Photoshop."
        ),
    },
    "Digital Marketing": {
        "cand_skills": "Instagram, TikTok, Canva, Copywriting",
        "job_title": "Digital Marketing & SEO Specialist Intern",
        "job_company": "Tumbuh Commerce Indonesia",
        "job_desc": (
            "Mengelola kampanye social media (Instagram dan TikTok), optimasi SEO website, "
            "pembuatan copywriting, serta analisis performa trafik menggunakan Google Analytics dan Google Ads."
        ),
    },
}


# ------------------------------------------------------------------------------
# PAGE 1: CAREERMAP AI AGENT (ANALYZER + INTERACTIVE CHAT)
# ------------------------------------------------------------------------------
def page_agent(models: CareerMapModels, agent: CareerMapAgent) -> None:
    render_hero(
        kicker="Autonomous NLP Agent · Real-Time Live Job Hunter · UAS CPMK0503",
        title="CareerMap AI Agent",
        desc=(
            "Dilatih pada 777 lowongan teknologi Indonesia (Tri-Model Ensemble 97.44%) untuk menembak langsung "
            "lowongan LIVE aktif hari ini di Kalibrr & LinkedIn Indonesia, lalu meranking dan menganalisis Job-Fit secara real-time."
        ),
        badges=[
            ("Live Search: Kalibrr + LinkedIn ID", True),
            ("Tri-Model Ensemble 97.44%", False),
            ("Indo-E5 PyTorch MLP (20 Ep)", False),
            ("100% Hugging Face · Tanpa API Key", False),
        ],
    )

    tab_analyzer, tab_chat = st.tabs(["Job-Fit Analyzer & Action Planner", "Agent Chat Interaktif"])

    # --- SUB-TAB A: ANALYZER ---
    with tab_analyzer:
        render_html(
            """
            <div class="guide-bar">
                <span class="guide-step"><span class="guide-num">1</span> Isi profil/skill atau unggah CV PDF</span>
                <span class="guide-step"><span class="guide-num">2</span> Tempel lowongan target (atau pilih simulasi cepat)</span>
                <span class="guide-step"><span class="guide-num">3</span> Klik <strong>Jalankan Analisis Agent</strong> untuk melihat hasil</span>
            </div>
            """
        )

        with st.container(border=True):
            st.caption("Simulasi Cepat — klik salah satu bidang untuk langsung mengisi contoh profil dan lowongan:")
            preset_cols = st.columns(len(PRESETS))
            for col, (label, vals) in zip(preset_cols, PRESETS.items()):
                if col.button(label, width="stretch"):
                    for k, v in vals.items():
                        st.session_state[k] = v
                    st.rerun()

        col_left, col_right = st.columns(2, gap="medium")

        with col_left:
            with st.container(border=True):
                st.markdown("##### 1. Profil & CV Kandidat")
                cand_name = st.text_input("Nama Kandidat", key="cand_name")
                cand_skills = st.text_area(
                    "Daftar Keterampilan (pisahkan dengan koma)",
                    key="cand_skills",
                    height=88,
                    help="Contoh: Python, SQL, Laravel, Figma, SEO",
                )
                uploaded_cv = st.file_uploader(
                    "Unggah CV Opsional (PDF atau TXT)",
                    type=["pdf", "txt"],
                    help="Agen akan otomatis mengekstrak teks dan skill dari CV yang diunggah.",
                )
                cv_text = ""
                if uploaded_cv is not None:
                    cv_text, cv_msg = extract_cv_text(uploaded_cv)
                    if cv_text:
                        st.success(cv_msg)
                    else:
                        st.warning(cv_msg)

        with col_right:
            with st.container(border=True):
                st.markdown("##### 2. Lowongan Target (Opsional)")
                job_title = st.text_input(
                    "Judul Posisi Target",
                    key="job_title",
                    help="Kosongkan jika ingin Agen merekomendasikan bidang & lowongan langsung dari profil/CV.",
                )
                job_company = st.text_input("Nama Perusahaan", key="job_company")
                job_desc = st.text_area(
                    "Deskripsi / Kualifikasi Lowongan",
                    key="job_desc",
                    height=122,
                    help="Tempel deskripsi lowongan dari Glints, Loker.id, Kalibrr, atau LinkedIn.",
                )

        act_c1, act_c2, act_c3, act_c4 = st.columns([1.4, 1.0, 1.1, 1.1], vertical_alignment="center")
        with act_c1:
            use_live_search = st.toggle(
                "Tembak Lowongan LIVE (Kalibrr + LinkedIn ID)",
                value=True,
                help="Ambil lowongan aktif hari ini secara real-time lalu klasifikasi & ranking dengan model NLP kita.",
            )
        with act_c2:
            live_location = st.selectbox(
                "Lokasi Target",
                options=["Indonesia", "Jakarta", "Bandung", "Surabaya", "Yogyakarta", "Tangerang", "Bali", "Remote"],
                index=0,
                label_visibility="collapsed",
            )
        with act_c3:
            filter_domain = st.checkbox(
                "Prioritaskan domain terprediksi",
                value=True,
            )
        with act_c4:
            run_clicked = st.button("Jalankan Analisis Agent", type="primary", width="stretch")

        if run_clicked:
            spinner_txt = (
                "Menembak lowongan LIVE (Kalibrr + LinkedIn ID) & menjalankan Tri-Model NLP Ranking..."
                if use_live_search
                else "Menjalankan 5 langkah Agent pada korpus latih 777 lowongan..."
            )
            with st.spinner(spinner_txt):
                result = agent.run_full_analysis(
                    candidate_name=cand_name,
                    skills_text=cand_skills,
                    cv_text=cv_text,
                    job_title=job_title,
                    company=job_company,
                    job_desc=job_desc,
                    filter_by_domain=filter_domain,
                    use_live_search=use_live_search,
                    live_location=live_location,
                )
                st.session_state["last_analysis"] = result

        res = st.session_state.get("last_analysis")
        if res is not None:
            st.markdown("---")
            st.markdown("#### Ringkasan Hasil Analisis CareerMap Agent")
            gap = res["gap"]
            clf = res["classification"]
            agree_txt = "3 model sepakat (MLP, RBF-SVM, TF-IDF)" if clf["models_agree"] else "Keputusan Tri-Model Soft Voting"

            render_kpis(
                [
                    {
                        "label": "Domain Terprediksi",
                        "value": res["domain_display"],
                        "sub": agree_txt,
                    },
                    {
                        "label": "Keyakinan Ensemble",
                        "value": f"{clf['confidence']*100:.1f}%",
                        "sub": (
                            f"MLP {clf['indobert']['confidence']*100:.0f}% · "
                            f"RBF {clf['rbf']['confidence']*100:.0f}% · "
                            f"SVM {clf['svm']['confidence']*100:.0f}%"
                        ),
                    },
                    {
                        "label": "Skor Kesiapan (Job-Fit)",
                        "value": f"{gap['readiness_score']:.1f}%",
                        "progress": gap["readiness_score"],
                        "sub": f"{len(gap['matched_skills'])} dari {len(gap['required_skills'])} kualifikasi terpenuhi",
                    },
                    {
                        "label": "Lowongan Ditemukan",
                        "value": f"{len(res['recommended_jobs'])} Posisi",
                        "sub": (
                            f"{'LIVE Portal' if res.get('live_jobs') else 'Korpus Latih'} · Match tertinggi {res['recommended_jobs'][0]['similarity_pct']}%"
                            if res["recommended_jobs"]
                            else "Tidak ditemukan"
                        ),
                    },
                ]
            )

            # Clean collapsible 5-step Agent Execution Trace so main results stay uncluttered
            with st.expander("Lihat Alur Eksekusi Otonom Agent (5 Langkah: Perception -> Reasoning -> Retrieval -> Action)", expanded=True):
                step_cards = "".join(
                    f'<div class="step-card">'
                    f'<div class="step-phase">{step.step_no}. {esc(step.phase)}</div>'
                    f'<div class="step-name">{esc(step.tool_name.split("(")[0].strip())}</div>'
                    f'<div class="step-summary">{esc(step.summary)}</div>'
                    f"</div>"
                    for step in res["trace"]
                )
                render_html(f'<div class="stepper-grid">{step_cards}</div>')

            out_t1, out_t2, out_t3, out_t4 = st.tabs(
                [
                    "1. Skill Gap & Benchmark",
                    "2. Lowongan LIVE Aktif Hari Ini",
                    "3. Roadmap 4 Minggu & Cover Letter",
                    "4. Persiapan Interview",
                ]
            )

            # Result Tab 1: Skill Gap & Dual Model Probabilities
            with out_t1:
                c_left, c_right = st.columns([1.15, 1], gap="large")
                with c_left:
                    with st.container(border=True):
                        st.markdown("**Skill Sudah Terpenuhi (Match)**")
                        render_chips(gap["matched_skills"], "chip-match", "Belum ada skill yang cocok.")

                        st.markdown("---")
                        st.markdown("**Skill Belum Terpenuhi (Prioritas Gap Berdasarkan Pasar)**")
                        gap_labels = [
                            f"{m['skill']} ({m['market_pct']}% pasar)" if m["market_pct"] > 0 else m["skill"]
                            for m in gap["missing_details"]
                        ]
                        render_chips(gap_labels, "chip-gap", "Seluruh kualifikasi inti telah terpenuhi.")

                        if gap["extra_strengths"]:
                            st.markdown("---")
                            st.markdown("**Keterampilan Tambahan Kandidat**")
                            render_chips(gap["extra_strengths"], "chip-neutral")

                        if gap.get("target_soft_skills"):
                            st.markdown("---")
                            st.markdown("**Soft Skills yang Diminta Lowongan**")
                            render_chips(gap["target_soft_skills"], "chip-special")

                    if gap["used_market_fallback"]:
                        st.info(
                            "Deskripsi target minim keyword skill eksplisit, sehingga Agen otomatis "
                            f"melengkapi tolok ukur dengan Top-6 skill pasar kerja domain {res['domain_display']}."
                        )

                with c_right:
                    with st.container(border=True):
                        st.markdown("**Perbandingan Probabilitas 4 Domain (Tri-Model Ensemble)**")
                        prob_rows = []
                        for d in DOMAIN_LABELS:
                            prob_rows.append(
                                {
                                    "Domain": DOMAIN_DISPLAY[d],
                                    "TF-IDF + LinearSVC": round(clf["svm"]["probabilities"][d] * 100, 1),
                                    "Indo-E5 + RBF-SVM": round(clf["rbf"]["probabilities"][d] * 100, 1),
                                    "Indo-E5 + MLP (20 Ep)": round(clf["indobert"]["probabilities"][d] * 100, 1),
                                    "Tri-Model Ensemble": round(clf["ensemble_probabilities"][d] * 100, 1),
                                }
                            )
                        prob_df = pd.DataFrame(prob_rows)
                        fig = px.bar(
                            prob_df.melt(id_vars="Domain", var_name="Model", value_name="Probabilitas (%)"),
                            x="Probabilitas (%)",
                            y="Domain",
                            color="Model",
                            barmode="group",
                            orientation="h",
                            height=300,
                            color_discrete_sequence=["#94A3B8", "#38BDF8", "#0284C7", "#1D4ED8"],
                        )
                        fig.update_layout(
                            margin=dict(l=5, r=10, t=5, b=5),
                            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0, title=None),
                            xaxis=dict(range=[0, 105], gridcolor="#F1F5F9"),
                            yaxis=dict(title=None),
                            plot_bgcolor="#FFFFFF",
                        )
                        st.plotly_chart(fig, width="stretch")

            # Result Tab 2: REAL-TIME LIVE Job Recommendations (Scored by Trained NLP Models)
            with out_t2:
                live_st = res.get("live_status", {})
                if res.get("live_jobs"):
                    st.success(
                        f"Mode LIVE Aktif — Kata kunci '{live_st.get('query', '')}' di {live_st.get('location', 'Indonesia')} "
                        f"(Kalibrr: {live_st.get('kalibrr_count', 0)} · LinkedIn ID: {live_st.get('linkedin_count', 0)} lowongan aktif). "
                        "Seluruh lowongan di bawah ini langsung diklasifikasi & diranking real-time oleh Tri-Model Ensemble + Indo-E5."
                    )
                else:
                    st.info(
                        "Menampilkan referensi dari 777 korpus latih (aktifkan toggle 'Tembak Lowongan LIVE' di atas "
                        "untuk menarik lowongan aktif hari ini dari Kalibrr & LinkedIn Indonesia)."
                    )

                for idx, job in enumerate(res["recommended_jobs"], 1):
                    is_live = bool(job.get("is_live"))
                    live_pill = '<span class="badge-live">LIVE</span>' if is_live else ""
                    fg_pill = '<span class="badge-fg">Fresh Grad / Intern</span>' if job.get("fresh_grad") else ""
                    comp_line = f"{esc(job['company'])} &middot; {esc(job.get('location', 'Indonesia'))}" if job.get("company") else esc(job["source"])
                    domain_conf_str = (
                        f" ({job['domain_confidence_pct']}%)" if "domain_confidence_pct" in job else ""
                    )

                    matched_chips = "".join(
                        f'<span class="skill-chip chip-match">{esc(s)} (Cocok)</span>'
                        for s in job.get("matched_user_skills", [])[:4]
                    )
                    missing_chips = "".join(
                        f'<span class="skill-chip chip-gap">{esc(s)} (Gap)</span>'
                        for s in job.get("missing_user_skills", [])[:3]
                    )
                    if not (matched_chips or missing_chips):
                        other_chips = "".join(
                            f'<span class="skill-chip chip-neutral">{esc(s)}</span>' for s in job["skills"][:7]
                        )
                    else:
                        other_chips = ""

                    render_html(
                        f"""
                        <div class="job-card">
                            <div class="job-header">
                                <div>
                                    <div class="job-title">{live_pill}{idx}. {esc(job['title'])}{fg_pill}</div>
                                    <div class="job-meta">
                                        <strong>{comp_line}</strong> &middot;
                                        Portal: {esc(job['source'])} &middot;
                                        Prediksi Model NLP: <strong>{esc(job['domain_display'])}{domain_conf_str}</strong>
                                    </div>
                                </div>
                                <div class="match-badge">{job['similarity_pct']}% Match</div>
                            </div>
                            <p class="job-preview">{esc(job['description_preview'])}</p>
                            <div class="chip-wrap">{matched_chips}{missing_chips}{other_chips}</div>
                            <a href="{esc(job['url'])}" target="_blank" class="job-link">
                                Lamar di Portal Asli ({esc(job['source'])}) &rarr;
                            </a>
                        </div>
                        """
                    )

                if res.get("live_jobs") and res.get("corpus_jobs"):
                    with st.expander("Lihat Juga 5 Lowongan Pembanding dari Korpus Latih (777 Data)", expanded=False):
                        for c_idx, cjob in enumerate(res["corpus_jobs"], 1):
                            st.markdown(
                                f"{c_idx}. **[{cjob['title']}]({cjob['url']})** — `{cjob['domain_display']}` · "
                                f"{cjob['source']} · Match **{cjob['similarity_pct']}%**"
                            )

            # Result Tab 3: Roadmap & Cover Letter
            with out_t3:
                r_col, c_col = st.columns([1.08, 1], gap="large")
                with r_col:
                    st.markdown("##### Roadmap Pembelajaran Adaptif (4 Minggu)")
                    for week in res["roadmap"]:
                        render_html(
                            f"""
                            <div class="roadmap-card">
                                <div class="roadmap-week">{esc(week['week'])}</div>
                                <div class="roadmap-focus">{esc(week['focus'])}</div>
                                <div class="roadmap-body">
                                    <strong>Materi Inti:</strong> {esc(week['materi'])}<br/>
                                    <strong>Target Praktik:</strong> {esc(week['deliverable'])}
                                </div>
                            </div>
                            """
                        )

                with c_col:
                    st.markdown("##### Draf Cover Letter Resmi")
                    with st.container(border=True):
                        edited_letter = st.text_area(
                            "Sunting teks jika diperlukan",
                            value=res["cover_letter"],
                            height=360,
                            label_visibility="collapsed",
                        )
                        st.download_button(
                            label="Unduh Cover Letter (.txt)",
                            data=edited_letter.encode("utf-8"),
                            file_name=f"cover_letter_{res['domain']}.txt",
                            mime="text/plain",
                            type="primary",
                            width="stretch",
                        )

            # Result Tab 4: Technical Interview Coaching
            with out_t4:
                kit = res["interview_kit"]
                st.markdown("##### Simulasi Pertanyaan Wawancara Teknis")
                for i, q in enumerate(kit["questions"], 1):
                    is_gap = "Gap" in q["category"]
                    tag_cls = "qa-tag-gap" if is_gap else "qa-tag-match"
                    render_html(
                        f"""
                        <div class="qa-card">
                            <span class="qa-tag {tag_cls}">{esc(q['category'])}</span>
                            <div class="qa-question">{i}. {esc(q['question'])}</div>
                            <div class="qa-tip"><strong>Strategi jawaban:</strong> {esc(q['tip'])}</div>
                        </div>
                        """
                    )

                with st.container(border=True):
                    st.markdown("**Pertanyaan Strategis untuk Ditanyakan Balik ke Rekruter**")
                    for q in kit["ask_recruiter"]:
                        st.markdown(f"- {q}")

    # --- SUB-TAB B: INTERACTIVE MULTI-TURN CHAT ---
    with tab_chat:
        with st.container(border=True):
            st.markdown("##### Konsultasi Bahasa Alami dengan CareerMap Agent")
            st.caption(
                "Tanyakan kebutuhan karier Anda dengan kalimat biasa. Agen akan otomatis mendeteksi intensi "
                "dan memilih tool NLP yang relevan (Semantic Job Search, Dual Classifier, Market Stats, Roadmap, atau Interview Coach)."
            )
            quick_prompts = [
                "Carikan lowongan magang Python dan SQL",
                "Skill apa yang paling dicari di bidang Data & AI?",
                "Buatkan roadmap belajar untuk menjadi Backend Developer",
                "Kasih latihan soal interview untuk React dan Git",
                "Buatkan cover letter untuk posisi Data Analyst di Gojek",
                "Cek teks ini masuk bidang apa: Merancang wireframe mobile app dengan Figma",
            ]
            q_cols = st.columns(3)
            selected_quick = None
            for idx, qp in enumerate(quick_prompts):
                if q_cols[idx % 3].button(qp, key=f"qp_{idx}", width="stretch"):
                    selected_quick = qp

        if st.session_state["chat_history"]:
            _, clr_col = st.columns([5, 1])
            if clr_col.button("Reset Chat", width="stretch"):
                st.session_state["chat_history"] = []
                st.rerun()

        if not st.session_state["chat_history"]:
            st.info(
                "Klik salah satu contoh perintah di atas atau tulis pertanyaan Anda pada kolom chat di bawah."
            )

        for msg in st.session_state["chat_history"]:
            with st.chat_message(msg["role"]):
                st.markdown(msg["content"])
                if msg.get("trace"):
                    with st.expander("Lihat Agent Tool Trace", expanded=False):
                        for step in msg["trace"]:
                            st.markdown(f"- **[{step.phase}] {step.tool_name}**: {step.summary}")

        typed_prompt = st.chat_input("Tulis pertanyaan, profil skill, atau tempel deskripsi lowongan...")
        active_prompt = selected_quick or typed_prompt

        if active_prompt:
            st.session_state["chat_history"].append({"role": "user", "content": active_prompt})
            with st.chat_message("user"):
                st.markdown(active_prompt)

            ctx = st.session_state.get("last_analysis") or {}
            with st.chat_message("assistant"):
                with st.spinner("Agen menganalisis intensi dan mengeksekusi tool NLP..."):
                    response = agent.chat(active_prompt, context=ctx)
                st.markdown(response["reply"])
                with st.expander("Lihat Agent Tool Trace", expanded=False):
                    for step in response["trace"]:
                        st.markdown(f"- **[{step.phase}] {step.tool_name}**: {step.summary}")

            st.session_state["chat_history"].append(
                {
                    "role": "assistant",
                    "content": response["reply"],
                    "trace": response["trace"],
                }
            )


# ------------------------------------------------------------------------------
# PAGE 2: INDOBERT & NLP PIPELINE INSPECTOR
# ------------------------------------------------------------------------------
def page_inspector(models: CareerMapModels) -> None:
    render_hero(
        kicker="Transparansi Teknis NLP · Pre-trained Transformer",
        title="IndoBERT WordPiece & Pipeline Inspector",
        desc=(
            f"Uji kalimat lowongan atau profil secara bebas untuk melihat 5 tahap preprocessing, "
            f"pemecahan subword WordPiece ({INDOBERT_TOKENIZER_ID}), komparasi Dual Classifier, dan ekstraksi skill."
        ),
        badges=[
            (f"Tokenizer: {INDOBERT_TOKENIZER_ID}", True),
            (f"Encoder: {INDOBERT_ENCODER_ID}", False),
        ],
    )

    with st.container(border=True):
        sample_text = st.text_area(
            "Masukkan Teks Lowongan atau Profil Bebas",
            value=(
                "Kami mencari Junior Backend Developer yang menguasai Laravel, Docker, "
                "dan RESTful API untuk magang WFO di Jakarta."
            ),
            height=95,
        )
        run_inspect = st.button("Jalankan Inspeksi Pipeline NLP", type="primary")

    if run_inspect:
        if not sample_text.strip():
            st.warning("Masukkan teks terlebih dahulu.")
            return

        steps = preprocess_steps(sample_text)
        wp = models.tokenize_wordpiece(sample_text)
        dual = models.predict_domain_dual(sample_text)
        skills = sorted(temukan_skill(sample_text))
        soft_skills = sorted(temukan_soft_skill(sample_text))

        st.markdown("#### 1. Hasil Tokenisasi WordPiece (IndoBERT Base)")
        render_kpis(
            [
                {"label": "Total Token", "value": str(wp["num_tokens"]), "sub": "Termasuk [CLS] & [SEP]"},
                {"label": "Subword ('##')", "value": str(wp["num_subwords"]), "sub": "Pecahan kata teknis/OOV"},
                {"label": "Ukuran Vocab", "value": f"{wp['vocab_size']:,}", "sub": "Korpus IndoNLU Indo4B"},
                {"label": "Token Khusus", "value": f"{wp['cls_id']} / {wp['sep_id']}", "sub": "[CLS] awal · [SEP] akhir"},
            ]
        )

        with st.container(border=True):
            st.caption("Legenda: Ungu = Token Khusus ([CLS]/[SEP]) · Kuning = Subword Lanjutan (##) · Abu = Token Utuh")
            token_parts = []
            for tok, tid in wp["pairs"]:
                if tok in ("[CLS]", "[SEP]"):
                    cls = "chip-special"
                elif tok.startswith("##"):
                    cls = "chip-subword"
                else:
                    cls = "chip-token"
                token_parts.append(
                    f'<span class="skill-chip {cls}">{esc(tok)} <sub style="opacity:0.65">{tid}</sub></span>'
                )
            render_html(f'<div class="chip-wrap">{"".join(token_parts)}</div>')

            with st.expander("Lihat Output Numerik Mentah (tokens, input_ids, attention_mask)"):
                st.code(
                    f"tokens         = {wp['tokens']}\n"
                    f"input_ids      = {wp['input_ids']}\n"
                    f"attention_mask = {wp['attention_mask']}",
                    language="python",
                )

        st.markdown("#### 2. Perbandingan Prediksi Domain: Supervised ML vs Pre-trained Transformer")
        c1, c2 = st.columns([1.2, 1], gap="large")
        with c1:
            with st.container(border=True):
                comp_rows = []
                for d in DOMAIN_LABELS:
                    comp_rows.append(
                        {
                            "Domain": DOMAIN_DISPLAY[d],
                            "TF-IDF + LinearSVC": round(dual["svm"]["probabilities"][d] * 100, 1),
                            "Pre-trained Indo-E5": round(dual["indobert"]["probabilities"][d] * 100, 1),
                        }
                    )
                comp_df = pd.DataFrame(comp_rows)
                fig_cmp = px.bar(
                    comp_df.melt(id_vars="Domain", var_name="Model", value_name="Probabilitas (%)"),
                    x="Probabilitas (%)",
                    y="Domain",
                    color="Model",
                    barmode="group",
                    orientation="h",
                    height=265,
                    color_discrete_sequence=["#64748B", "#2563EB"],
                )
                fig_cmp.update_layout(
                    margin=dict(l=5, r=10, t=5, b=5),
                    legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0, title=None),
                    xaxis=dict(range=[0, 105], gridcolor="#F1F5F9"),
                    yaxis=dict(title=None),
                    plot_bgcolor="#FFFFFF",
                )
                st.plotly_chart(fig_cmp, width="stretch")

        with c2:
            with st.container(border=True):
                st.markdown("**Ringkasan Keputusan 3 Model + Ensemble**")
                st.markdown(
                    f"- **Indo-E5 + PyTorch MLP (20 Ep)**: `{dual['indobert']['domain_display']}` (**{dual['indobert']['confidence']*100:.1f}%**)\n"
                    f"- **Indo-E5 + RBF-SVM**: `{dual['rbf']['domain_display']}` (**{dual['rbf']['confidence']*100:.1f}%**)\n"
                    f"- **TF-IDF + LinearSVC**: `{dual['svm']['domain_display']}` (**{dual['svm']['confidence']*100:.1f}%**)\n"
                    f"- **Tri-Model Ensemble**: `{dual['domain_display']}` (**{dual['confidence']*100:.1f}%**)"
                )
                st.markdown("---")
                st.markdown("**Hard Skills Terdeteksi**")
                render_chips(skills, "chip-match", "Tidak ada hard skill kamus yang cocok pada kalimat ini.")
                if soft_skills:
                    st.markdown("**Soft Skills Terdeteksi**")
                    render_chips(soft_skills, "chip-special")

        st.markdown("#### 3. Jejak 5 Tahap Preprocessing Teks")
        prep_table = pd.DataFrame(
            [
                {"Tahap": "0. Teks Mentah", "Hasil": steps["raw"]},
                {"Tahap": "1. Pembersihan Tag HTML", "Hasil": steps["step1_html"]},
                {"Tahap": "2. Case Folding", "Hasil": steps["step2_case_folding"]},
                {"Tahap": "3. Hapus URL, Email, Angka & Simbol", "Hasil": steps["step3_clean_symbols"]},
                {"Tahap": "4. Normalisasi Slang Bahasa Indonesia", "Hasil": steps["step4_slang_normalized"]},
                {"Tahap": "5. Stopword Removal (Whitelist KEEP)", "Hasil": steps["step5_text_clean"]},
            ]
        )
        st.dataframe(prep_table, hide_index=True, width="stretch")


# ------------------------------------------------------------------------------
# PAGE 3: MARKET INTELLIGENCE & DEEP VOCABULARY EXPLORER (777 REAL SCRAPED JOBS)
# ------------------------------------------------------------------------------
def page_market(models: CareerMapModels) -> None:
    stats = models.market_stats
    df = models.dataset

    render_hero(
        kicker="Data & Vocabulary Intelligence · 777 Lowongan Tech Indonesia",
        title="Market Intelligence & Vocabulary Explorer",
        desc=(
            "Eksplorasi menyeluruh korpus 777 lowongan: 150+ Hard Skills, 12 Soft Skills, "
            "eksplorasi unigram/bigram TF-IDF khas per bidang, hingga pencarian kata bebas dalam konteks (KWIC)."
        ),
    )

    render_kpis(
        [
            {"label": "Data Mentah Scraped", "value": f"{stats['total_raw']}", "sub": "Glints, Loker.id, Kalibrr"},
            {"label": "Data Bersih Terkurasi", "value": f"{stats['total_clean']}", "sub": "93.2% cakupan >=2 hard skill"},
            {"label": "Kamus Terkurasi", "value": "150+ Skill", "sub": "Hard skills + 12 soft skills"},
            {
                "label": "Sumber Portal",
                "value": "3 Portal",
                "sub": ", ".join(f"{k} ({v})" for k, v in stats["source_counts"].items()),
            },
        ]
    )

    m_tab1, m_tab2, m_tab3 = st.tabs(
        [
            "1. Hard & Soft Skills Pasar",
            "2. Eksplorasi Kosakata & Frasa (TF-IDF)",
            "3. Pencarian Kata (KWIC) & Direktori 777 Lowongan",
        ]
    )

    # --- SUB-TAB 1: HARD & SOFT SKILLS ---
    with m_tab1:
        selected_domain = st.selectbox(
            "Pilih Bidang Pekerjaan untuk Dianalisis",
            options=DOMAIN_LABELS,
            format_func=lambda d: f"{DOMAIN_DISPLAY[d]} ({stats['domain_counts'].get(d, 0)} lowongan)",
            key="market_dom_select",
        )

        col_a, col_b = st.columns([1.3, 1], gap="large")
        with col_a:
            with st.container(border=True):
                st.markdown(f"##### Top-20 Hard Skills — {DOMAIN_DISPLAY[selected_domain]}")
                sk_pct = stats["skill_demand_pct"].get(selected_domain, {})
                sk_cnt = stats["skill_demand_counts"].get(selected_domain, {})
                sk_df = pd.DataFrame(
                    [
                        {"Skill": s, "Persentase (%)": pct, "Jumlah Lowongan": sk_cnt.get(s, 0)}
                        for s, pct in list(sk_pct.items())[:20]
                    ]
                ).sort_values("Persentase (%)", ascending=True)

                fig_sk = px.bar(
                    sk_df,
                    x="Persentase (%)",
                    y="Skill",
                    orientation="h",
                    text="Persentase (%)",
                    hover_data=["Jumlah Lowongan"],
                    height=470,
                    color_discrete_sequence=["#2563EB"],
                )
                fig_sk.update_traces(texttemplate="%{text:.1f}%", textposition="outside")
                fig_sk.update_layout(
                    margin=dict(l=5, r=45, t=5, b=5),
                    xaxis=dict(gridcolor="#F1F5F9", range=[0, max(sk_df["Persentase (%)"].max() * 1.18, 20)]),
                    yaxis=dict(title=None),
                    plot_bgcolor="#FFFFFF",
                )
                st.plotly_chart(fig_sk, width="stretch")

        with col_b:
            with st.container(border=True):
                st.markdown(f"##### Top Soft Skills — {DOMAIN_DISPLAY[selected_domain]}")
                soft_pct = stats.get("soft_skill_demand_pct", {}).get(selected_domain, {})
                if soft_pct:
                    soft_df = pd.DataFrame(
                        [{"Soft Skill": s, "Persentase (%)": pct} for s, pct in list(soft_pct.items())[:10]]
                    ).sort_values("Persentase (%)", ascending=True)
                    fig_soft = px.bar(
                        soft_df,
                        x="Persentase (%)",
                        y="Soft Skill",
                        orientation="h",
                        text="Persentase (%)",
                        height=250,
                        color_discrete_sequence=["#0F172A"],
                    )
                    fig_soft.update_traces(texttemplate="%{text:.1f}%", textposition="outside")
                    fig_soft.update_layout(
                        margin=dict(l=5, r=45, t=5, b=5),
                        xaxis=dict(gridcolor="#F1F5F9", range=[0, max(soft_df["Persentase (%)"].max() * 1.2, 20)]),
                        yaxis=dict(title=None),
                        plot_bgcolor="#FFFFFF",
                    )
                    st.plotly_chart(fig_soft, width="stretch")

            with st.container(border=True):
                st.markdown("##### Distribusi 4 Domain (777 Lowongan)")
                dom_df = pd.DataFrame(
                    [{"Domain": DOMAIN_DISPLAY[k], "Jumlah": v} for k, v in stats["domain_counts"].items()]
                ).sort_values("Jumlah", ascending=True)
                fig_dom = px.bar(
                    dom_df,
                    x="Jumlah",
                    y="Domain",
                    orientation="h",
                    text="Jumlah",
                    height=185,
                    color_discrete_sequence=["#64748B"],
                )
                fig_dom.update_traces(textposition="outside")
                fig_dom.update_layout(
                    margin=dict(l=5, r=35, t=5, b=5),
                    xaxis=dict(gridcolor="#F1F5F9", title=None),
                    yaxis=dict(title=None),
                    plot_bgcolor="#FFFFFF",
                )
                st.plotly_chart(fig_dom, width="stretch")

    # --- SUB-TAB 2: DEEP TF-IDF VOCABULARY & N-GRAM EXPLORER ---
    with m_tab2:
        st.caption(
            "Gali seluruh kosakata & frasa paling khas yang muncul di tiap domain langsung dari korpus "
            "(di luar batasan kamus skill tetap) menggunakan pembobotan kontras TF-IDF."
        )
        v1, v2, v3 = st.columns([1.2, 1.2, 0.8])
        vocab_dom = v1.selectbox(
            "Domain Target",
            options=DOMAIN_LABELS,
            format_func=lambda d: DOMAIN_DISPLAY[d],
            key="vocab_dom",
        )
        ngram_mode = v2.selectbox(
            "Jenis N-gram",
            options=["Bigram (Frasa 2 Kata)", "Unigram (1 Kata)", "Unigram + Bigram"],
            key="vocab_ngram",
        )
        top_n = v3.slider("Jumlah Istilah", min_value=10, max_value=35, value=20, step=5)

        vocab_df = models.explore_domain_vocabulary(vocab_dom, ngram_mode=ngram_mode, top_n=top_n)
        vc1, vc2 = st.columns([1.2, 1], gap="large")
        with vc1:
            with st.container(border=True):
                st.markdown(f"##### Top-{top_n} {ngram_mode} Khas — {DOMAIN_DISPLAY[vocab_dom]}")
                fig_v = px.bar(
                    vocab_df.sort_values("Cakupan (%)", ascending=True),
                    x="Cakupan (%)",
                    y="Istilah / Frasa",
                    orientation="h",
                    text="Cakupan (%)",
                    hover_data=["Jumlah Lowongan", "Skor Khas TF-IDF"],
                    height=max(360, top_n * 21),
                    color_discrete_sequence=["#1D4ED8"],
                )
                fig_v.update_traces(texttemplate="%{text:.1f}%", textposition="outside")
                fig_v.update_layout(
                    margin=dict(l=5, r=45, t=5, b=5),
                    xaxis=dict(gridcolor="#F1F5F9", range=[0, max(vocab_df["Cakupan (%)"].max() * 1.2, 15)]),
                    yaxis=dict(title=None),
                    plot_bgcolor="#FFFFFF",
                )
                st.plotly_chart(fig_v, width="stretch")

        with vc2:
            with st.container(border=True):
                st.markdown("##### Tabel Frekuensi & Skor TF-IDF")
                st.dataframe(vocab_df, hide_index=True, width="stretch", height=max(360, top_n * 21))

    # --- SUB-TAB 3: KEYWORD-IN-CONTEXT (KWIC) & 777 JOB DIRECTORY ---
    with m_tab3:
        with st.container(border=True):
            st.markdown("##### Pencarian Kata Bebas dalam Konteks (Keyword-in-Context / KWIC)")
            st.caption(
                "Ketik kata atau frasa apa pun (contoh: ci cd, capcut, fresh graduate, wfo, llm, microservices, portfolio) "
                "untuk melihat sebaran bidang dan cuplikan kalimat aslinya di 777 lowongan."
            )
            kw_col1, kw_col2 = st.columns([2.5, 1], vertical_alignment="bottom")
            kwic_query = kw_col1.text_input("Kata / Frasa yang Ingin Dieksplorasi", value="ci cd", key="kwic_input")
            kwic_run = kw_col2.button("Cari di 777 Lowongan", type="primary", width="stretch")

            if kwic_query.strip():
                kw_res = models.search_keyword_concordance(kwic_query.strip(), max_samples=6)
                kc1, kc2 = st.columns([1, 1.3], gap="large")
                with kc1:
                    st.metric(
                        f"Total Lowongan Memuat '{kw_res['keyword']}'",
                        f"{kw_res['total_hits']} lowongan ({kw_res['pct_corpus']}%)",
                    )
                    if kw_res["total_hits"] > 0:
                        hit_df = pd.DataFrame(
                            [{"Domain": DOMAIN_DISPLAY[d], "Jumlah": c} for d, c in kw_res["domain_hits"].items()]
                        )
                        fig_kw = px.bar(
                            hit_df,
                            x="Domain",
                            y="Jumlah",
                            text="Jumlah",
                            height=220,
                            color_discrete_sequence=["#2563EB"],
                        )
                        fig_kw.update_layout(
                            margin=dict(l=5, r=5, t=10, b=5),
                            xaxis=dict(title=None),
                            yaxis=dict(gridcolor="#F1F5F9"),
                            plot_bgcolor="#FFFFFF",
                        )
                        st.plotly_chart(fig_kw, width="stretch")
                with kc2:
                    if kw_res["snippets"]:
                        st.markdown("**Cuplikan Konteks Asli (Concordance):**")
                        for sn in kw_res["snippets"]:
                            render_html(
                                f'<div class="roadmap-card" style="padding:0.65rem 0.85rem;margin-bottom:0.5rem;">'
                                f'<div class="roadmap-week">{esc(sn["domain"])} &middot; {esc(sn["source"])}</div>'
                                f'<div class="roadmap-focus" style="font-size:0.88rem;margin:0.1rem 0 0.25rem 0;">{esc(sn["title"])}</div>'
                                f'<div class="roadmap-body" style="font-size:0.8rem;">{esc(sn["snippet"])} '
                                f'<a href="{esc(sn["url"])}" target="_blank" style="color:#2563EB;font-weight:600;">[Buka]</a></div>'
                                f"</div>"
                            )
                    else:
                        st.info(f"Kata '{kwic_query}' tidak ditemukan di korpus 777 lowongan.")

        st.markdown("#### Direktori Lengkap 777 Lowongan Bersih")
        with st.container(border=True):
            f1, f2, f3 = st.columns([1.3, 1, 1.4])
            dom_filter = f1.multiselect(
                "Filter Domain",
                options=DOMAIN_LABELS,
                default=DOMAIN_LABELS,
                format_func=lambda d: DOMAIN_DISPLAY[d],
            )
            src_filter = f2.multiselect(
                "Filter Portal",
                options=sorted(df["source"].unique().tolist()),
                default=sorted(df["source"].unique().tolist()),
            )
            kw_filter = f3.text_input("Filter Judul atau Skill (misal: laravel, sql, figma)")

            view_df = df[df["label"].isin(dom_filter) & df["source"].isin(src_filter)].copy()
            if kw_filter.strip():
                q = kw_filter.strip().lower()
                view_df = view_df[
                    view_df["title"].str.lower().str.contains(q, na=False)
                    | view_df["skills_detected"].fillna("").str.lower().str.contains(q, na=False)
                ]

            st.caption(f"Menampilkan {len(view_df)} dari {len(df)} lowongan.")
            cols_show = ["title", "label", "source", "skills_detected", "url"]
            if "soft_skills_detected" in view_df.columns:
                cols_show = ["title", "label", "source", "skills_detected", "soft_skills_detected", "url"]
            display_df = view_df[cols_show].rename(
                columns={
                    "title": "Judul Lowongan",
                    "label": "Domain",
                    "source": "Portal",
                    "skills_detected": "Hard Skills",
                    "soft_skills_detected": "Soft Skills",
                    "url": "Tautan",
                }
            )
            st.dataframe(
                display_df,
                hide_index=True,
                width="stretch",
                height=380,
                column_config={"Tautan": st.column_config.LinkColumn("Tautan", display_text="Buka")},
            )


# ------------------------------------------------------------------------------
# PAGE 4: MODEL EVALUATION, ARCHITECTURE & REFERENCES
# ------------------------------------------------------------------------------
def page_evaluation(models: CareerMapModels) -> None:
    stats = models.market_stats

    render_hero(
        kicker="Validasi Ilmiah · Benchmark & Arsitektur",
        title="Evaluasi Model, Arsitektur & Paper Acuan",
        desc=(
            "Perbandingan adil 4 pendekatan model pada Unseen Test Set (117 lowongan, input deskripsi saja "
            "tanpa title leakage), arsitektur 4-lapis CareerMap Agent, serta daftar paper rujukan resmi."
        ),
    )

    bench_df = pd.DataFrame(stats["benchmarks"])
    bench_df["Test Accuracy (%)"] = (bench_df["test_accuracy"] * 100).round(2)
    bench_df["Test Macro F1 (%)"] = (bench_df["test_macro_f1"] * 100).round(2)
    bench_df["Val Accuracy (%)"] = (bench_df["val_accuracy"] * 100).round(2)
    bench_df["Status Produksi"] = bench_df["deployed"].map(lambda x: "Aktif di App" if x else "Eksperimen Notebook")

    best_row = bench_df.sort_values("test_accuracy", ascending=False).iloc[0]
    render_kpis(
        [
            {"label": "Model Terbaik (Test)", "value": f"{best_row['Test Accuracy (%)']:.2f}%", "sub": best_row["model"]},
            {"label": "Macro F1 Terbaik", "value": f"{best_row['Test Macro F1 (%)']:.2f}%", "sub": "Seimbang lintas 4 kelas"},
            {"label": "Baseline ML (SVM)", "value": "95.73%", "sub": "TF-IDF + LinearSVC"},
            {"label": "Ukuran Test Set", "value": f"{stats['split']['test']} Data", "sub": "Unseen · Stratified"},
        ]
    )

    st.markdown("#### 1. Perbandingan Benchmark 8 Model (Unseen Test Set — 117 Data)")
    with st.container(border=True):
        st.dataframe(
            bench_df[["model", "type", "Val Accuracy (%)", "Test Accuracy (%)", "Test Macro F1 (%)", "Status Produksi"]].rename(
                columns={"model": "Model", "type": "Pendekatan"}
            ),
            hide_index=True,
            width="stretch",
        )
        fig_bench = px.bar(
            bench_df.melt(
                id_vars="model",
                value_vars=["Test Accuracy (%)", "Test Macro F1 (%)"],
                var_name="Metrik",
                value_name="Skor (%)",
            ),
            x="Skor (%)",
            y="model",
            color="Metrik",
            barmode="group",
            orientation="h",
            text="Skor (%)",
            height=410,
            color_discrete_sequence=["#2563EB", "#94A3B8"],
        )
        fig_bench.update_traces(texttemplate="%{text:.2f}%", textposition="outside")
        fig_bench.update_layout(
            xaxis=dict(range=[0, 108], gridcolor="#F1F5F9"),
            yaxis=dict(title=None, autorange="reversed"),
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0, title=None),
            margin=dict(l=5, r=35, t=20, b=5),
            plot_bgcolor="#FFFFFF",
        )
        st.plotly_chart(fig_bench, width="stretch")

    st.markdown("#### 2. Kurva Pelatihan Per Epoch (Neural Head 20 Epoch vs Partial Fine-Tuning 8 Epoch)")
    mlp_meta = stats.get("mlp_meta")
    ft_meta = stats.get("finetune_meta")
    if mlp_meta or ft_meta:
        ep_t1, ep_t2 = st.tabs(
            [
                "Indo-E5 + PyTorch MLP (20 Epoch — Test 97.44%)",
                "Ablation: Partial Fine-Tuning Layers 10-11 (8 Epoch — Test 93.16%)",
            ]
        )
        for tab_obj, meta, note in [
            (
                ep_t1,
                mlp_meta,
                "Melatih PyTorch Neural MLP Head (20 epoch, AdamW + CosineLR + Dropout) di atas representasi Indo-E5 yang tetap terjaga menghasilkan konvergensi stabil: Val Acc 99.15% dan Test Acc 97.44%.",
            ),
            (
                ep_t2,
                ft_meta,
                "Temuan Ablation Penting: Membuka 3,6 juta parameter Transformer (Layers 10-11) pada hanya 543 data latih membuat Train Acc naik cepat ke 98.71%, namun Test Acc turun ke 93.16% akibat small-sample feature distortion. Ini membuktikan secara empiris keunggulan Tri-Model Ensemble + Neural MLP di rezim data kecil.",
            ),
        ]:
            with tab_obj:
                if meta and meta.get("history"):
                    h_df = pd.DataFrame(meta["history"])
                    lc1, lc2 = st.columns(2, gap="medium")
                    with lc1:
                        with st.container(border=True):
                            fig_loss = px.line(
                                h_df.melt(id_vars="epoch", value_vars=["train_loss", "val_loss"], var_name="Split", value_name="Loss"),
                                x="epoch",
                                y="Loss",
                                color="Split",
                                markers=True,
                                title="Training vs Validation Loss per Epoch",
                                height=290,
                                color_discrete_sequence=["#2563EB", "#DC2626"],
                            )
                            fig_loss.update_layout(margin=dict(l=5, r=10, t=35, b=5), plot_bgcolor="#FFFFFF", yaxis=dict(gridcolor="#F1F5F9"))
                            st.plotly_chart(fig_loss, width="stretch")
                    with lc2:
                        with st.container(border=True):
                            h_acc = h_df.copy()
                            h_acc["train_acc"] = (h_acc["train_acc"] * 100).round(2)
                            h_acc["val_acc"] = (h_acc["val_acc"] * 100).round(2)
                            h_acc["val_macro_f1"] = (h_acc["val_macro_f1"] * 100).round(2)
                            fig_acc = px.line(
                                h_acc.melt(id_vars="epoch", value_vars=["train_acc", "val_acc", "val_macro_f1"], var_name="Metrik", value_name="Skor (%)"),
                                x="epoch",
                                y="Skor (%)",
                                color="Metrik",
                                markers=True,
                                title="Accuracy & Macro F1 per Epoch (%)",
                                height=290,
                                color_discrete_sequence=["#64748B", "#2563EB", "#16A34A"],
                            )
                            fig_acc.update_layout(margin=dict(l=5, r=10, t=35, b=5), plot_bgcolor="#FFFFFF", yaxis=dict(gridcolor="#F1F5F9"))
                            st.plotly_chart(fig_acc, width="stretch")
                    st.info(note)

    st.markdown("#### 3. Confusion Matrix pada Unseen Test Set")
    cm_data = stats["confusion_matrices"]
    labels_disp = [DOMAIN_DISPLAY[l] for l in cm_data["labels"]]
    cm_c1, cm_c2 = st.columns(2, gap="medium")

    for col, title, matrix in [
        (cm_c1, "Tri-Model Production Ensemble (Test Acc: 97.44%)", cm_data.get("ensemble_test", cm_data["indobert_test"])),
        (cm_c2, "TF-IDF (1,2-gram) + LinearSVC (Test Acc: 95.73%)", cm_data["tfidf_svm_test"]),
    ]:
        with col:
            with st.container(border=True):
                fig_cm = go.Figure(
                    data=go.Heatmap(
                        z=matrix,
                        x=labels_disp,
                        y=labels_disp,
                        text=matrix,
                        texttemplate="%{text}",
                        colorscale="Blues",
                        showscale=False,
                    )
                )
                fig_cm.update_layout(
                    title=dict(text=title, font=dict(size=14)),
                    xaxis_title="Prediksi Model",
                    yaxis_title="Label Aktual",
                    yaxis=dict(autorange="reversed"),
                    height=330,
                    margin=dict(l=10, r=10, t=40, b=10),
                )
                st.plotly_chart(fig_cm, width="stretch")

    st.info(
        "**Temuan Error Analysis:** Kesalahan klasifikasi paling sering terjadi pada batas semantik antara "
        "*AI Engineer* (`data_ai`) dan `software_dev`, karena lowongan AI Engineering juga mensyaratkan "
        "pembangunan REST API, deployment container, dan rekayasa Python produksi."
    )

    st.markdown("#### 4. Arsitektur 4-Lapis CareerMap AI Agent")
    render_html(
        f"""
        <div class="arch-grid">
            <div class="arch-card">
                <div class="arch-num">Tahap 1 · Perception</div>
                <div class="arch-title">Tokenizer &amp; Dual Classifier</div>
                <ul class="arch-list">
                    <li>WordPiece Tokenizer (<code>{esc(INDOBERT_TOKENIZER_ID)}</code>)</li>
                    <li>Pre-trained Indo-E5 (97.44%)</li>
                    <li>TF-IDF + LinearSVC (95.73%)</li>
                </ul>
            </div>
            <div class="arch-card">
                <div class="arch-num">Tahap 2 · Reasoning</div>
                <div class="arch-title">Skill Gap &amp; Benchmark</div>
                <ul class="arch-list">
                    <li>Overlap-masked regex (80+ skill)</li>
                    <li>Ekstraksi CV PDF &amp; teks lowongan</li>
                    <li>Prioritas gap berbasis demand 777 lowongan</li>
                </ul>
            </div>
            <div class="arch-card">
                <div class="arch-num">Tahap 3 · Retrieval</div>
                <div class="arch-title">Semantic Job Search</div>
                <ul class="arch-list">
                    <li>Encoder <code>{esc(INDOBERT_ENCODER_ID)}</code></li>
                    <li>75% Indo-E5 Cosine + 25% TF-IDF</li>
                    <li>Top-5 lowongan asli + URL portal</li>
                </ul>
            </div>
            <div class="arch-card">
                <div class="arch-num">Tahap 4 · Action</div>
                <div class="arch-title">Career Advisory Output</div>
                <ul class="arch-list">
                    <li>Roadmap belajar adaptif 4 minggu</li>
                    <li>Draf Cover Letter siap unduh (.txt)</li>
                    <li>Interview Q&amp;A &amp; Multi-Turn Chat</li>
                </ul>
            </div>
        </div>
        """
    )

    st.markdown("#### 5. Daftar Paper Ilmiah Acuan (Folder `paper/`)")
    papers_df = pd.DataFrame(
        [
            {
                "No": 1,
                "Judul Paper": "IndoNLU: Benchmark and Resources for Evaluating Indonesian Natural Language Understanding",
                "Penulis & Tahun": "Wilie et al. (AACL-IJCNLP 2020)",
                "Peran di Sistem": "Rujukan primer IndoBERT & algoritma tokenisasi WordPiece bahasa Indonesia",
                "ArXiv": "https://arxiv.org/abs/2009.05387",
            },
            {
                "No": 2,
                "Judul Paper": "BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding",
                "Penulis & Tahun": "Devlin et al. (NAACL-HLT 2019)",
                "Peran di Sistem": "Fondasi arsitektur bidirectional Transformer & subword WordPiece ('##')",
                "ArXiv": "https://arxiv.org/abs/1810.04805",
            },
            {
                "No": 3,
                "Judul Paper": "Attention Is All You Need",
                "Penulis & Tahun": "Vaswani et al. (NeurIPS 2017)",
                "Peran di Sistem": "Fondasi mekanisme Multi-Head Self-Attention pada Transformer",
                "ArXiv": "https://arxiv.org/abs/1706.03762",
            },
            {
                "No": 4,
                "Judul Paper": "IndoLEM and IndoBERT: A Benchmark Dataset and Pre-trained Language Model for Indonesian NLP",
                "Penulis & Tahun": "Koto et al. (COLING 2020)",
                "Peran di Sistem": "Evaluasi morfologi & afiksasi bahasa Indonesia pada representasi BERT",
                "ArXiv": "https://arxiv.org/abs/2011.00677",
            },
        ]
    )
    st.dataframe(
        papers_df,
        hide_index=True,
        width="stretch",
        column_config={"ArXiv": st.column_config.LinkColumn("ArXiv", display_text="Buka Paper")},
    )


# ------------------------------------------------------------------------------
# MAIN ROUTER
# ------------------------------------------------------------------------------
def main() -> None:
    init_session_state()
    models, agent = load_engine("v4-live-job-hunter")

    with st.sidebar:
        render_html(
            """
            <div class="sidebar-card">
                <div class="sidebar-title">CareerMap AI Agent</div>
                <div class="sidebar-sub">Asesmen CPMK0503 (UAS) &middot; NLP Semester 7</div>
                <div class="sidebar-id">
                    <strong>Daffa Najmudin Hanif</strong><br/>
                    NIM 1237050114 &middot; Kelas A
                </div>
            </div>
            """
        )

        st.caption("NAVIGASI")
        page = st.radio(
            "Navigasi Aplikasi",
            options=[
                "CareerMap Agent",
                "IndoBERT & Pipeline Inspector",
                "Market Intelligence",
                "Evaluasi Model & Arsitektur",
            ],
            label_visibility="collapsed",
        )

        st.caption("SPESIFIKASI RUNTIME")
        render_html(
            f"""
            <div class="sidebar-spec">
                <strong>Tokenizer:</strong><br/><code>{esc(INDOBERT_TOKENIZER_ID)}</code><br/>
                <strong>Encoder:</strong><br/><code>{esc(INDOBERT_ENCODER_ID)}</code><br/>
                <strong>Ensemble Aktif:</strong><br/>Indo-E5 MLP (20 Ep) + RBF-SVM + TF-IDF SVM (97.44%)<br/>
                <strong>Live Job Hunter:</strong><br/>Kalibrr + LinkedIn ID (Real-Time)<br/>
                <strong>Korpus Latih:</strong> {models.market_stats['total_clean']} lowongan bersih<br/>
                <strong>Kamus Skill:</strong> 150+ Hard &amp; 12 Soft Skills<br/>
                <strong>Mode:</strong> 100% Hugging Face (Tanpa API Key)
            </div>
            """
        )

    if page == "CareerMap Agent":
        page_agent(models, agent)
    elif page == "IndoBERT & Pipeline Inspector":
        page_inspector(models)
    elif page == "Market Intelligence":
        page_market(models)
    else:
        page_evaluation(models)


if __name__ == "__main__":
    main()
