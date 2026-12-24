"""CareerMap AI Agent — Streamlit Web Application (UAS CPMK0503 NLP)."""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src import (
    DOMAIN_DESCRIPTIONS,
    DOMAIN_DISPLAY,
    DOMAIN_LABELS,
    INDOBERT_ENCODER_ID,
    INDOBERT_TOKENIZER_ID,
)
from src.agent import CareerMapAgent
from src.cv_parser import extract_cv_text
from src.predictor import CareerMapModels
from src.preprocessing import preprocess_steps
from src.skills import temukan_skill

st.set_page_config(
    page_title="CareerMap AI Agent — NLP Career Advisory",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Subtle, clean CSS for professional typography and visual hierarchy
st.markdown(
    """
    <style>
    .block-container { padding-top: 1.75rem; padding-bottom: 2.5rem; max-width: 1200px; }
    .skill-chip {
        display: inline-block; padding: 0.22rem 0.6rem; margin: 0.18rem 0.22rem 0.18rem 0;
        border-radius: 999px; font-size: 0.82rem; font-weight: 500;
    }
    .chip-match { background: #DCFCE7; color: #166534; border: 1px solid #BBF7D0; }
    .chip-gap { background: #FEE2E2; color: #991B1B; border: 1px solid #FECACA; }
    .chip-neutral { background: #EFF6FF; color: #1E40AF; border: 1px solid #BFDBFE; }
    .chip-subword { background: #FEF3C7; color: #92400E; border: 1px solid #FDE68A; font-family: monospace; }
    .chip-token { background: #F1F5F9; color: #0F172A; border: 1px solid #CBD5E1; font-family: monospace; }
    .job-card {
        border: 1px solid #E2E8F0; border-radius: 10px; padding: 1rem 1.15rem;
        margin-bottom: 0.85rem; background: #FFFFFF;
    }
    .trace-box {
        border-left: 3px solid #2563EB; padding: 0.45rem 0.85rem; margin-bottom: 0.55rem;
        background: #F8FAFC; border-radius: 0 6px 6px 0; font-size: 0.9rem;
    }
    .section-kicker {
        font-size: 0.78rem; text-transform: uppercase; letter-spacing: 0.08em;
        color: #64748B; font-weight: 600; margin-bottom: 0.2rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource(show_spinner="Memuat model NLP & Pre-trained IndoBERT dari Hugging Face...")
def load_engine():
    models = CareerMapModels(artifacts_dir="artifacts")
    models.warmup_transformers()
    agent = CareerMapAgent(models)
    return models, agent


def render_chips(items: list[str], css_class: str, empty_text: str = "-") -> None:
    if not items:
        st.caption(empty_text)
        return
    html_str = "".join(f'<span class="skill-chip {css_class}">{item}</span>' for item in items)
    st.markdown(html_str, unsafe_allow_html=True)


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
    st.markdown('<div class="section-kicker">Produk Utama NLP Agent</div>', unsafe_allow_html=True)
    st.title("CareerMap AI Agent")
    st.write(
        "Agen konsultan karier bidang teknologi berbasis Pre-trained Transformer Hugging Face "
        "(IndoBERT WordPiece & Indo-E5 Semantic Encoder, akurasi uji 97.44%) serta 777 lowongan riil Indonesia."
    )

    tab_analyzer, tab_chat = st.tabs(["Job-Fit Analyzer & Action Planner", "Agent Chat Interaktif"])

    # --- SUB-TAB A: ANALYZER ---
    with tab_analyzer:
        st.caption("Pilih contoh profil cepat untuk simulasi, atau isi profil dan deskripsi lowongan sendiri:")
        preset_cols = st.columns(len(PRESETS))
        for col, (label, vals) in zip(preset_cols, PRESETS.items()):
            if col.button(label, width="stretch"):
                for k, v in vals.items():
                    st.session_state[k] = v
                st.rerun()

        col_left, col_right = st.columns(2, gap="large")

        with col_left:
            st.subheader("1. Profil Kandidat")
            cand_name = st.text_input("Nama Kandidat", key="cand_name")
            cand_skills = st.text_area(
                "Daftar Keterampilan (pisahkan dengan koma)",
                key="cand_skills",
                height=90,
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
            st.subheader("2. Lowongan Target (Opsional)")
            job_title = st.text_input(
                "Judul Posisi Target",
                key="job_title",
                help="Kosongkan jika ingin Agen merekomendasikan bidang & lowongan langsung dari profil/CV.",
            )
            job_company = st.text_input("Nama Perusahaan", key="job_company")
            job_desc = st.text_area(
                "Deskripsi / Kualifikasi Lowongan",
                key="job_desc",
                height=125,
                help="Tempel deskripsi lowongan dari Glints, Loker.id, Kalibrr, atau LinkedIn.",
            )

        opt_col1, opt_col2 = st.columns([2, 1])
        with opt_col1:
            filter_domain = st.checkbox(
                "Filter rekomendasi lowongan berdasarkan domain terprediksi",
                value=True,
            )
        with opt_col2:
            run_clicked = st.button("Jalankan Analisis CareerMap Agent", type="primary", width="stretch")

        if run_clicked:
            with st.spinner("Agen menjalankan Perception -> Reasoning -> Retrieval -> Action..."):
                result = agent.run_full_analysis(
                    candidate_name=cand_name,
                    skills_text=cand_skills,
                    cv_text=cv_text,
                    job_title=job_title,
                    company=job_company,
                    job_desc=job_desc,
                    filter_by_domain=filter_domain,
                )
                st.session_state["last_analysis"] = result

        res = st.session_state.get("last_analysis")
        if res is not None:
            st.divider()
            gap = res["gap"]
            clf = res["classification"]

            # Top KPI row
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Domain Terprediksi", res["domain_display"])
            m2.metric("Keyakinan Ensemble", f"{clf['confidence']*100:.1f}%")
            m3.metric("Skor Kesiapan (Job-Fit)", f"{gap['readiness_score']:.1f}%")
            m4.metric(
                "Skill Terpenuhi",
                f"{len(gap['matched_skills'])} / {len(gap['required_skills'])}",
            )

            # Agent Tool-Calling Trace
            with st.expander("Lihat Agent Reasoning & Tool Trace (5 Langkah Otonom)", expanded=False):
                for step in res["trace"]:
                    st.markdown(
                        f'<div class="trace-box"><strong>Langkah {step.step_no} [{step.phase}] — {step.tool_name}</strong><br/>{step.summary}</div>',
                        unsafe_allow_html=True,
                    )

            out_t1, out_t2, out_t3, out_t4 = st.tabs(
                [
                    "Skill Gap & Benchmark Pasar",
                    "Rekomendasi Lowongan Riil",
                    "Roadmap 4 Minggu & Cover Letter",
                    "Persiapan Interview",
                ]
            )

            # Result Tab 1: Skill Gap & Probabilities
            with out_t1:
                c_left, c_right = st.columns([1.2, 1], gap="large")
                with c_left:
                    st.markdown("**Skill Terpenuhi (Match)**")
                    render_chips(gap["matched_skills"], "chip-match", "Belum ada skill yang cocok.")

                    st.markdown("**Skill Belum Terpenuhi (Prioritas Gap)**")
                    gap_labels = [
                        f"{m['skill']} ({m['market_pct']}% pasar)" if m["market_pct"] > 0 else m["skill"]
                        for m in gap["missing_details"]
                    ]
                    render_chips(gap_labels, "chip-gap", "Seluruh kualifikasi inti telah terpenuhi.")

                    if gap["extra_strengths"]:
                        st.markdown("**Keterampilan Tambahan Kandidat**")
                        render_chips(gap["extra_strengths"], "chip-neutral")

                    if gap["used_market_fallback"]:
                        st.info(
                            "Deskripsi target minim keyword skill eksplisit, sehingga Agen otomatis "
                            f"melengkapi tolok ukur dengan Top-6 skill pasar kerja domain {res['domain_display']}."
                        )

                with c_right:
                    st.markdown("**Distribusi Probabilitas 4 Domain (Dual Model)**")
                    prob_rows = []
                    for d in DOMAIN_LABELS:
                        prob_rows.append(
                            {
                                "Domain": DOMAIN_DISPLAY[d],
                                "TF-IDF + LinearSVC": round(clf["svm"]["probabilities"][d] * 100, 1),
                                "Pre-trained Indo-E5": round(clf["indobert"]["probabilities"][d] * 100, 1),
                                "Ensemble": round(clf["ensemble_probabilities"][d] * 100, 1),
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
                        height=290,
                        color_discrete_sequence=["#2563EB", "#0EA5E9", "#1E293B"],
                    )
                    fig.update_layout(margin=dict(l=10, r=10, t=10, b=10), legend_title_text="")
                    st.plotly_chart(fig, width="stretch")

            # Result Tab 2: Real Job Recommendations (IndoBERT Semantic Search)
            with out_t2:
                st.markdown(
                    f"Menampilkan **Top-{len(res['recommended_jobs'])} lowongan riil** dari 777 data hasil scraping "
                    f"(Glints, Loker.id, Kalibrr) menggunakan **Hybrid IndoBERT Semantic + TF-IDF Cosine Similarity**."
                )
                for idx, job in enumerate(res["recommended_jobs"], 1):
                    skills_html = "".join(
                        f'<span class="skill-chip chip-neutral">{s}</span>' for s in job["skills"][:7]
                    )
                    st.markdown(
                        f"""
                        <div class="job-card">
                            <div style="display:flex; justify-content:space-between; align-items:flex-start; gap:1rem;">
                                <div>
                                    <strong style="font-size:1.02rem;">{idx}. {job['title']}</strong><br/>
                                    <span style="color:#64748B; font-size:0.86rem;">
                                        Domain: {job['domain_display']} &middot; Sumber: {job['source']}
                                    </span>
                                </div>
                                <div style="text-align:right; white-space:nowrap;">
                                    <strong style="color:#2563EB; font-size:1.05rem;">{job['similarity_pct']}% Match</strong><br/>
                                    <span style="color:#64748B; font-size:0.78rem;">
                                        IndoBERT {job['semantic_pct']}% &middot; Lexical {job['lexical_pct']}%
                                    </span>
                                </div>
                            </div>
                            <p style="margin:0.55rem 0 0.45rem 0; font-size:0.9rem; color:#334155;">{job['description_preview']}</p>
                            <div style="margin-bottom:0.45rem;">{skills_html}</div>
                            <a href="{job['url']}" target="_blank" style="font-size:0.86rem; font-weight:600; color:#2563EB; text-decoration:none;">
                                Buka Tautan Lowongan Asli &rarr;
                            </a>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )

            # Result Tab 3: Roadmap & Cover Letter
            with out_t3:
                r_col, c_col = st.columns([1.05, 1], gap="large")
                with r_col:
                    st.markdown("**Roadmap Pembelajaran Adaptif (4 Minggu)**")
                    for week in res["roadmap"]:
                        with st.container(border=True):
                            st.markdown(f"**{week['week']}**")
                            st.caption(f"Fokus: {week['focus']}")
                            st.markdown(f"- **Materi Inti:** {week['materi']}")
                            st.markdown(f"- **Target Praktik:** {week['deliverable']}")

                with c_col:
                    st.markdown("**Draf Cover Letter Resmi (Siap Sunting & Unduh)**")
                    edited_letter = st.text_area(
                        "Sunting teks jika diperlukan",
                        value=res["cover_letter"],
                        height=340,
                        label_visibility="collapsed",
                    )
                    st.download_button(
                        label="Unduh Cover Letter (.txt)",
                        data=edited_letter.encode("utf-8"),
                        file_name=f"cover_letter_{res['domain']}.txt",
                        mime="text/plain",
                        width="stretch",
                    )

            # Result Tab 4: Technical Interview Coaching
            with out_t4:
                kit = res["interview_kit"]
                st.markdown("**Simulasi Pertanyaan Wawancara Teknis (Sesuai Skill Match & Gap)**")
                for i, q in enumerate(kit["questions"], 1):
                    with st.container(border=True):
                        st.markdown(f"**{i}. [{q['category']}]** {q['question']}")
                        st.caption(f"Strategi jawaban: {q['tip']}")

                st.markdown("**Pertanyaan Strategis untuk Ditanyakan ke Rekruter**")
                for q in kit["ask_recruiter"]:
                    st.markdown(f"- {q}")

    # --- SUB-TAB B: INTERACTIVE MULTI-TURN CHAT ---
    with tab_chat:
        st.write(
            "Berinteraksi langsung dengan CareerMap Agent menggunakan bahasa alami. "
            "Agen secara otonom memilih tool NLP yang relevan (IndoBERT Semantic Search, "
            "Dual Classifier, Market Benchmark, Roadmap, Cover Letter, atau Interview Coach)."
        )

        quick_prompts = [
            "Carikan lowongan magang Python dan SQL",
            "Skill apa yang paling dicari di bidang Data & AI?",
            "Buatkan roadmap belajar untuk menjadi Backend Developer",
            "Kasih latihan soal interview untuk React dan Git",
            "Cek teks ini masuk bidang apa: Merancang wireframe mobile app dengan Figma dan prototyping",
        ]
        st.caption("Contoh perintah cepat:")
        q_cols = st.columns(3)
        selected_quick = None
        for idx, qp in enumerate(quick_prompts):
            if q_cols[idx % 3].button(qp, key=f"qp_{idx}", width="stretch"):
                selected_quick = qp

        if st.session_state["chat_history"] and st.button("Bersihkan Riwayat Chat"):
            st.session_state["chat_history"] = []
            st.rerun()

        for msg in st.session_state["chat_history"]:
            with st.chat_message(msg["role"]):
                st.markdown(msg["content"])
                if msg.get("trace"):
                    with st.expander("Agent Tool Trace", expanded=False):
                        for step in msg["trace"]:
                            st.markdown(f"- **[{step.phase}] {step.tool_name}**: {step.summary}")

        typed_prompt = st.chat_input("Tulis pertanyaan atau tempel profil/lowongan di sini...")
        active_prompt = selected_quick or typed_prompt

        if active_prompt:
            st.session_state["chat_history"].append({"role": "user", "content": active_prompt})
            with st.chat_message("user"):
                st.markdown(active_prompt)

            ctx = st.session_state.get("last_analysis") or {}
            with st.chat_message("assistant"):
                with st.spinner("Agen memproses intensi dan menjalankan tool NLP..."):
                    response = agent.chat(active_prompt, context=ctx)
                st.markdown(response["reply"])
                with st.expander("Agent Tool Trace", expanded=False):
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
    st.markdown('<div class="section-kicker">Transparansi Teknis NLP & Pre-trained Transformer</div>', unsafe_allow_html=True)
    st.title("IndoBERT WordPiece & Pipeline Inspector")
    st.write(
        "Uji kalimat lowongan atau profil kandidat secara bebas untuk melihat tahapan preprocessing, "
        f"hasil tokenisasi WordPiece (`{INDOBERT_TOKENIZER_ID}`), perbandingan klasifikasi model, dan ekstraksi skill."
    )

    sample_text = st.text_area(
        "Masukkan Teks Bebas (Bahasa Indonesia / Inggris)",
        value=(
            "Kami mencari Junior Backend Developer yang menguasai Laravel, Docker, "
            "dan RESTful API untuk magang WFO di Jakarta."
        ),
        height=105,
    )

    if st.button("Jalankan Inspeksi Pipeline NLP", type="primary"):
        if not sample_text.strip():
            st.warning("Masukkan teks terlebih dahulu.")
            return

        steps = preprocess_steps(sample_text)
        wp = models.tokenize_wordpiece(sample_text)
        dual = models.predict_domain_dual(sample_text)
        skills = sorted(temukan_skill(sample_text))

        # 1. WordPiece Tokenization
        st.subheader(f"1. Tokenisasi WordPiece ({wp['model_id']})")
        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Total Token", wp["num_tokens"])
        k2.metric("Subword ('##')", wp["num_subwords"])
        k3.metric("Vocab Size", f"{wp['vocab_size']:,}")
        k4.metric("Token Khusus", f"[CLS]={wp['cls_id']}, [SEP]={wp['sep_id']}")

        token_html = "".join(
            f'<span class="skill-chip {"chip-subword" if t.startswith("##") else "chip-token"}">{t} <sub>{tid}</sub></span>'
            for t, tid in wp["pairs"]
        )
        st.markdown("**Visualisasi Token & Input IDs** *(kuning menandakan subword pecahan `##`)*:")
        st.markdown(token_html, unsafe_allow_html=True)

        with st.expander("Lihat Tensor Numerik Mentah (input_ids & attention_mask)"):
            st.code(
                f"tokens         = {wp['tokens']}\n"
                f"input_ids      = {wp['input_ids']}\n"
                f"attention_mask = {wp['attention_mask']}",
                language="python",
            )

        st.divider()

        # 2. Dual Model Comparison
        st.subheader("2. Perbandingan Prediksi Domain: Supervised ML vs Pre-trained Transformer")
        c1, c2 = st.columns(2, gap="large")
        with c1:
            svm_res = dual["svm"]
            st.markdown(f"**TF-IDF + LinearSVC** -> `{svm_res['domain_display']}` ({svm_res['confidence']*100:.1f}%)")
            svm_df = pd.DataFrame(
                [{"Domain": DOMAIN_DISPLAY[d], "Prob (%)": round(svm_res["probabilities"][d] * 100, 1)} for d in DOMAIN_LABELS]
            )
            st.dataframe(svm_df, hide_index=True, width="stretch")

        with c2:
            bert_res = dual["indobert"]
            st.markdown(f"**Pre-trained Indonesian Transformer ({INDOBERT_ENCODER_ID})** -> `{bert_res['domain_display']}` ({bert_res['confidence']*100:.1f}%)")
            bert_df = pd.DataFrame(
                [{"Domain": DOMAIN_DISPLAY[d], "Prob (%)": round(bert_res["probabilities"][d] * 100, 1)} for d in DOMAIN_LABELS]
            )
            st.dataframe(bert_df, hide_index=True, width="stretch")

        st.divider()

        # 3. Preprocessing Steps & Skill Extraction
        st.subheader("3. Tahapan Preprocessing & Ekstraksi Keterampilan")
        st.markdown("**Skill Terdeteksi (Overlap-Masked Regex):**")
        render_chips(skills, "chip-match", "Tidak ada skill teknis dari kamus yang cocok pada kalimat ini.")

        prep_table = pd.DataFrame(
            [
                {"Tahap": "0. Teks Mentah", "Hasil": steps["raw"]},
                {"Tahap": "1. Pembersihan HTML", "Hasil": steps["step1_html"]},
                {"Tahap": "2. Case Folding", "Hasil": steps["step2_case_folding"]},
                {"Tahap": "3. Hapus URL, Email, Simbol & Angka", "Hasil": steps["step3_clean_symbols"]},
                {"Tahap": "4. Normalisasi Slang Indonesia", "Hasil": steps["step4_slang_normalized"]},
                {"Tahap": "5. Stopword Removal (dengan Whitelist KEEP)", "Hasil": steps["step5_text_clean"]},
            ]
        )
        st.dataframe(prep_table, hide_index=True, width="stretch")


# ------------------------------------------------------------------------------
# PAGE 3: MARKET INTELLIGENCE (777 REAL SCRAPED JOBS)
# ------------------------------------------------------------------------------
def page_market(models: CareerMapModels) -> None:
    st.markdown('<div class="section-kicker">Analisis Data Riil Hasil Web Scraping</div>', unsafe_allow_html=True)
    st.title("Market Intelligence — 777 Lowongan Tech Indonesia")
    stats = models.market_stats
    df = models.dataset

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Data Mentah Scraped", f"{stats['total_raw']}")
    k2.metric("Data Bersih Terkurasi", f"{stats['total_clean']}")
    k3.metric("Jumlah Domain", len(DOMAIN_LABELS))
    k4.metric("Portal Sumber", f"{len(stats['source_counts'])} (Glints, Loker.id, Kalibrr)")

    col_a, col_b = st.columns([1, 1.3], gap="large")
    with col_a:
        st.subheader("Distribusi Lowongan per Domain")
        dom_df = pd.DataFrame(
            [
                {"Domain": DOMAIN_DISPLAY[k], "Jumlah": v}
                for k, v in stats["domain_counts"].items()
            ]
        ).sort_values("Jumlah", ascending=True)
        fig_dom = px.bar(
            dom_df,
            x="Jumlah",
            y="Domain",
            orientation="h",
            text="Jumlah",
            height=340,
            color_discrete_sequence=["#2563EB"],
        )
        fig_dom.update_layout(margin=dict(l=10, r=20, t=10, b=10))
        st.plotly_chart(fig_dom, width="stretch")

    with col_b:
        st.subheader("Top-15 Skill Paling Dicari per Bidang")
        selected_domain = st.selectbox(
            "Pilih Domain",
            options=DOMAIN_LABELS,
            format_func=lambda d: f"{DOMAIN_DISPLAY[d]} ({stats['domain_counts'].get(d, 0)} lowongan)",
        )
        sk_pct = stats["skill_demand_pct"].get(selected_domain, {})
        sk_cnt = stats["skill_demand_counts"].get(selected_domain, {})
        sk_df = pd.DataFrame(
            [
                {"Skill": s, "Persentase (%)": pct, "Jumlah Lowongan": sk_cnt.get(s, 0)}
                for s, pct in list(sk_pct.items())[:15]
            ]
        ).sort_values("Persentase (%)", ascending=True)

        fig_sk = px.bar(
            sk_df,
            x="Persentase (%)",
            y="Skill",
            orientation="h",
            text="Persentase (%)",
            hover_data=["Jumlah Lowongan"],
            height=420,
            color_discrete_sequence=["#0F172A"],
        )
        fig_sk.update_traces(texttemplate="%{text:.1f}%", textposition="outside")
        fig_sk.update_layout(margin=dict(l=10, r=40, t=10, b=10))
        st.plotly_chart(fig_sk, width="stretch")

    st.divider()
    st.subheader("Direktori 777 Lowongan Bersih")
    f1, f2, f3 = st.columns([1.2, 1, 1.5])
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
    kw_filter = f3.text_input("Cari Judul atau Skill (misal: laravel, data, figma)")

    view_df = df[df["label"].isin(dom_filter) & df["source"].isin(src_filter)].copy()
    if kw_filter.strip():
        q = kw_filter.strip().lower()
        view_df = view_df[
            view_df["title"].str.lower().str.contains(q, na=False)
            | view_df["skills_detected"].fillna("").str.lower().str.contains(q, na=False)
        ]

    st.caption(f"Menampilkan {len(view_df)} dari {len(df)} lowongan.")
    display_df = view_df[["title", "label", "source", "skills_detected", "url"]].rename(
        columns={
            "title": "Judul Lowongan",
            "label": "Domain",
            "source": "Portal",
            "skills_detected": "Skill Terdeteksi",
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
    st.markdown('<div class="section-kicker">Evaluasi Ilmiah & Referensi</div>', unsafe_allow_html=True)
    st.title("Evaluasi Model, Arsitektur & Paper Acuan")
    stats = models.market_stats

    st.subheader("1. Perbandingan Benchmark Model (Unseen Test Set — 117 Lowongan)")
    bench_df = pd.DataFrame(stats["benchmarks"])
    bench_df["Test Accuracy (%)"] = (bench_df["test_accuracy"] * 100).round(2)
    bench_df["Test Macro F1 (%)"] = (bench_df["test_macro_f1"] * 100).round(2)
    bench_df["Val Accuracy (%)"] = (bench_df["val_accuracy"] * 100).round(2)
    bench_df["Status Produksi"] = bench_df["deployed"].map(lambda x: "Aktif di Streamlit" if x else "Eksperimen Notebook")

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
        x="model",
        y="Skor (%)",
        color="Metrik",
        barmode="group",
        text="Skor (%)",
        height=360,
        color_discrete_sequence=["#2563EB", "#64748B"],
    )
    fig_bench.update_traces(texttemplate="%{text:.2f}%", textposition="outside")
    fig_bench.update_layout(yaxis_range=[0, 108], xaxis_title="", margin=dict(l=10, r=10, t=20, b=10))
    st.plotly_chart(fig_bench, width="stretch")

    st.divider()

    st.subheader("2. Confusion Matrix pada Unseen Test Set")
    cm_data = stats["confusion_matrices"]
    labels_disp = [DOMAIN_DISPLAY[l] for l in cm_data["labels"]]
    cm_c1, cm_c2 = st.columns(2, gap="large")

    for col, title, matrix in [
        (cm_c1, "TF-IDF + LinearSVC (Test Set)", cm_data["tfidf_svm_test"]),
        (cm_c2, f"Pre-trained Indo-E5 ({INDOBERT_ENCODER_ID})", cm_data["indobert_test"]),
    ]:
        with col:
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
                title=title,
                xaxis_title="Prediksi",
                yaxis_title="Label Aktual",
                yaxis=dict(autorange="reversed"),
                height=340,
                margin=dict(l=10, r=10, t=40, b=10),
            )
            st.plotly_chart(fig_cm, width="stretch")

    st.info(
        "**Catatan Error Analysis (dari Eksperimen Notebook UAS):** Kesalahan klasifikasi paling sering terjadi pada "
        "batas semantik antara posisi *AI Engineer* (`data_ai`) dan `software_dev`, karena lowongan AI Engineer di industri "
        "juga mensyaratkan pembangunan REST API, deployment model, dan pemrograman Python produksi."
    )

    st.divider()

    st.subheader("3. Arsitektur CareerMap AI Agent & Sumber Pre-trained Model")
    st.markdown(
        f"""
        ```
        [Input User: Profil / CV PDF / Lowongan / Chat]
                             |
                             v
          +--------------------------------------------------+
          |  1. PERCEPTION                                   |
          |     - WordPiece Tokenizer: {INDOBERT_TOKENIZER_ID}
          |     - Dual Classifier: TF-IDF+LinearSVC & IndoBERT
          +--------------------------------------------------+
                             |
                             v
          +--------------------------------------------------+
          |  2. REASONING                                    |
          |     - Overlap-Masked Skill Extractor (80+ skill) |
          |     - Skill Gap vs Demand 777 Lowongan Indonesia |
          +--------------------------------------------------+
                             |
                             v
          +--------------------------------------------------+
          |  3. RETRIEVAL                                    |
          |     - Pre-trained Encoder: {INDOBERT_ENCODER_ID}
          |     - Hybrid Semantic + Lexical Cosine Search    |
          +--------------------------------------------------+
                             |
                             v
          +--------------------------------------------------+
          |  4. ACTION                                       |
          |     - Roadmap Belajar 4 Minggu Berbasis Prioritas|
          |     - Cover Letter Resmi & Interview Coaching    |
          +--------------------------------------------------+
        ```
        """
    )

    st.subheader("4. Daftar Paper Ilmiah Acuan (Tersedia di Folder `paper/`)")
    papers_df = pd.DataFrame(
        [
            {
                "No": 1,
                "Judul Paper": "IndoNLU: Benchmark and Resources for Evaluating Indonesian Natural Language Understanding",
                "Penulis & Tahun": "Wilie et al. (AACL-IJCNLP 2020)",
                "Peran di Sistem": "Rujukan primer model IndoBERT Base & IndoBERT Lite serta WordPiece Indonesia",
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
                "Peran di Sistem": "Evaluasi morfologi & afiksasi bahasa Indonesia pada model BERT",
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
    models, agent = load_engine()

    with st.sidebar:
        st.markdown("### CareerMap AI Agent")
        st.caption("Asesmen CPMK0503 (UAS) — NLP Semester 7")
        st.markdown("**Daffa Najmudin Hanif**  \nNIM: 1237050114 · Kelas A")
        st.divider()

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

        st.divider()
        st.markdown("**Spesifikasi Runtime**")
        st.caption(
            f"- Tokenizer: `{INDOBERT_TOKENIZER_ID}`\n"
            f"- Semantic Encoder: `{INDOBERT_ENCODER_ID}`\n"
            f"- Dual Classifier: `Indo-E5 (97.44%) + SVM (95.73%)`\n"
            f"- Korpus: `{models.market_stats['total_clean']} lowongan bersih`\n"
            f"- Mode: `100% Hugging Face (Tanpa API Key)`"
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
