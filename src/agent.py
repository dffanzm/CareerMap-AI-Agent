"""CareerMap AI Agent — Autonomous Perception -> Reasoning -> Retrieval -> Action Orchestrator."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from src import DOMAIN_DESCRIPTIONS, DOMAIN_DISPLAY, DOMAIN_LABELS
from src.live_jobs import build_live_search_query, fetch_live_jobs_parallel
from src.predictor import CareerMapModels
from src.skills import (
    SKILL_LEARNING_GUIDE,
    analyze_skill_gap,
    parse_user_skills,
    temukan_skill,
    temukan_soft_skill,
)


@dataclass
class AgentStep:
    step_no: int
    phase: str
    tool_name: str
    summary: str
    details: Dict[str, Any] = field(default_factory=dict)


class CareerMapAgent:
    """Autonomous Career Advisory NLP Agent powered by Hugging Face IndoBERT & trained models."""

    def __init__(self, models: CareerMapModels) -> None:
        self.models = models

    # ------------------------------------------------------------------
    # FULL PIPELINE RUN (Job-Fit Analyzer + Action Synthesizer)
    # ------------------------------------------------------------------
    def run_full_analysis(
        self,
        candidate_name: str,
        skills_text: str,
        cv_text: str = "",
        job_title: str = "",
        company: str = "",
        job_desc: str = "",
        filter_by_domain: bool = True,
        use_live_search: bool = True,
        live_location: str = "Indonesia",
    ) -> Dict[str, Any]:
        trace: List[AgentStep] = []
        candidate_name = candidate_name.strip() or "Kandidat"
        company_clean = company.strip() or "Perusahaan Tujuan"

        has_target_job = bool(job_title.strip() or job_desc.strip())
        target_text = f"{job_title} {job_desc}".strip()
        profile_text = f"{skills_text}\n{cv_text}".strip()
        primary_input = target_text if has_target_job else profile_text
        if not primary_input:
            primary_input = "software developer python sql git"

        # STEP 1 — Perception: WordPiece Tokenization (IndoBERT Base)
        wp = self.models.tokenize_wordpiece(primary_input[:500])
        trace.append(
            AgentStep(
                step_no=1,
                phase="Perception",
                tool_name=f"IndoBERT WordPiece Tokenizer ({wp['model_id']})",
                summary=f"Menghasilkan {wp['num_tokens']} token ({wp['num_subwords']} subword '##').",
                details={"sample_tokens": wp["tokens"][:20], "subwords": wp["subwords"][:10]},
            )
        )

        # STEP 2 — Perception: Dual Domain Classification (TF-IDF+SVM & Pre-trained IndoBERT)
        dual = self.models.predict_domain_dual(primary_input)
        domain = dual["domain"]
        agree_note = "sepakat" if dual["models_agree"] else "berbeda (menggunakan ensemble)"
        trace.append(
            AgentStep(
                step_no=2,
                phase="Perception",
                tool_name="Dual Domain Classifier (TF-IDF LinearSVC + Pre-trained IndoBERT)",
                summary=(
                    f"Prediksi domain: {DOMAIN_DISPLAY[domain]} "
                    f"(Ensemble {dual['confidence']*100:.1f}%, kedua model {agree_note})."
                ),
                details={
                    "svm_domain": dual["svm"]["domain"],
                    "svm_conf": round(dual["svm"]["confidence"] * 100, 1),
                    "indobert_domain": dual["indobert"]["domain"],
                    "indobert_conf": round(dual["indobert"]["confidence"] * 100, 1),
                },
            )
        )

        # STEP 3 — Reasoning: Skill Extraction (Hard + Soft Skills) & Market-Weighted Gap Analysis
        user_skills = parse_user_skills(skills_text, cv_text)
        target_skills = temukan_skill(target_text) if has_target_job else set()
        target_soft_skills = sorted(temukan_soft_skill(target_text)) if has_target_job else []
        user_soft_skills = sorted(temukan_soft_skill(profile_text))
        gap = analyze_skill_gap(
            user_skills=user_skills,
            target_skills=target_skills,
            domain=domain,
            market_stats=self.models.market_stats,
        )
        gap["target_soft_skills"] = target_soft_skills
        gap["user_soft_skills"] = user_soft_skills
        trace.append(
            AgentStep(
                step_no=3,
                phase="Reasoning",
                tool_name="Market-Aware Skill Extractor & Gap Analyzer",
                summary=(
                    f"Terdeteksi {len(user_skills)} skill kandidat. "
                    f"Cocok {len(gap['matched_skills'])}/{len(gap['required_skills'])} kualifikasi "
                    f"(Skor Kesiapan: {gap['readiness_score']}%)."
                ),
                details={
                    "matched": gap["matched_skills"],
                    "missing": gap["missing_skills"],
                    "used_market_benchmark": gap["used_market_fallback"],
                },
            )
        )

        # STEP 4 — Retrieval: REAL-TIME Live Job Search (Kalibrr + LinkedIn ID) with NLP Re-Ranking!
        retrieval_query = f"{job_title} {skills_text} {cv_text[:400]} {job_desc[:300]}".strip()
        live_jobs_ranked: List[Dict[str, Any]] = []
        live_status: Dict[str, Any] = {"mode": "corpus", "kalibrr_count": 0, "linkedin_count": 0, "query": ""}

        if use_live_search:
            live_kw = build_live_search_query(domain=domain, job_title=job_title, user_skills=sorted(user_skills))
            raw_live, live_status = fetch_live_jobs_parallel(
                keyword=live_kw,
                location=live_location or "Indonesia",
                limit_per_portal=10,
            )
            live_status["mode"] = "live" if raw_live else "fallback_corpus"
            if raw_live:
                live_jobs_ranked = self.models.score_and_rank_live_jobs(
                    query_text=retrieval_query,
                    live_jobs=raw_live,
                    user_skills=user_skills,
                    target_domain=domain if filter_by_domain else None,
                    top_k=8,
                )

        # Also retrieve from our 777 training corpus as reference/fallback
        corpus_jobs = self.models.retrieve_similar_jobs(
            query_text=retrieval_query,
            top_k=5,
            domain_filter=domain if filter_by_domain else None,
        )
        similar_jobs = live_jobs_ranked if live_jobs_ranked else corpus_jobs

        if live_jobs_ranked:
            trace.append(
                AgentStep(
                    step_no=4,
                    phase="Live Retrieval",
                    tool_name="Real-Time Live Job Hunter (Kalibrr + LinkedIn ID) + Indo-E5 Re-Ranker",
                    summary=(
                        f"Menembak LIVE '{live_status['query']}' ({live_status['kalibrr_count']} Kalibrr, "
                        f"{live_status['linkedin_count']} LinkedIn ID) -> Top-{len(live_jobs_ranked)} diranking model NLP "
                        f"(tertinggi {live_jobs_ranked[0]['similarity_pct']}%)."
                    ),
                    details={"query": live_status["query"], "top_titles": [j["title"] for j in live_jobs_ranked[:3]]},
                )
            )
        else:
            trace.append(
                AgentStep(
                    step_no=4,
                    phase="Retrieval",
                    tool_name="Indo-E5 Hybrid Semantic Retriever (777 Corpus Latih)",
                    summary=(
                        f"Menemukan {len(corpus_jobs)} lowongan relevan dari korpus "
                        f"(kemiripan tertinggi {corpus_jobs[0]['similarity_pct'] if corpus_jobs else 0}%)."
                    ),
                    details={"top_titles": [j["title"] for j in corpus_jobs[:3]]},
                )
            )

        # STEP 5 — Action: Synthesize Roadmap, Cover Letter & Interview Coaching
        effective_title = job_title.strip() or (
            similar_jobs[0]["title"] if similar_jobs else f"Junior {DOMAIN_DISPLAY[domain]}"
        )
        roadmap = self._build_roadmap(candidate_name, domain, effective_title, gap)
        cover_letter = self._build_cover_letter(
            candidate_name, domain, effective_title, company_clean, gap
        )
        interview_kit = self._build_interview_kit(effective_title, domain, gap)

        trace.append(
            AgentStep(
                step_no=5,
                phase="Action",
                tool_name="Career Action Planner & Document Synthesizer",
                summary="Menyusun Roadmap Belajar 4 Minggu, Draf Cover Letter Formal, dan Panduan Wawancara Teknis.",
                details={
                    "prioritized_gaps": [m["skill"] for m in gap["missing_details"][:3]],
                    "interview_questions": len(interview_kit["questions"]),
                },
            )
        )

        return {
            "candidate_name": candidate_name,
            "domain": domain,
            "domain_display": DOMAIN_DISPLAY[domain],
            "domain_description": DOMAIN_DESCRIPTIONS[domain],
            "effective_job_title": effective_title,
            "company": company_clean,
            "wordpiece": wp,
            "classification": dual,
            "user_skills": sorted(user_skills),
            "gap": gap,
            "recommended_jobs": similar_jobs,
            "live_jobs": live_jobs_ranked,
            "corpus_jobs": corpus_jobs,
            "live_status": live_status,
            "roadmap": roadmap,
            "cover_letter": cover_letter,
            "interview_kit": interview_kit,
            "trace": trace,
        }

    # ------------------------------------------------------------------
    # ACTION GENERATORS (Grounded in Real Market Stats & Skill Guides)
    # ------------------------------------------------------------------
    def _build_roadmap(
        self, candidate_name: str, domain: str, job_title: str, gap: Dict[str, Any]
    ) -> List[Dict[str, str]]:
        missing_details = gap["missing_details"]
        matched_str = ", ".join(gap["matched_skills"][:4]) or "fundamental teknis"
        domain_name = DOMAIN_DISPLAY[domain]

        if missing_details:
            top1 = missing_details[0]
            top2 = missing_details[1] if len(missing_details) > 1 else top1
            top3 = missing_details[2] if len(missing_details) > 2 else top2

            w1_demand = f" (muncul di {top1['market_pct']}% lowongan {domain_name})" if top1["market_pct"] > 0 else ""
            w2_demand = f" (muncul di {top2['market_pct']}% lowongan {domain_name})" if top2["market_pct"] > 0 else ""

            return [
                {
                    "week": "Minggu 1 — Tutup Gap Prioritas #1",
                    "focus": f"Penguasaan {top1['skill'].upper()}{w1_demand}",
                    "materi": top1["guide"]["topic"],
                    "deliverable": top1["guide"]["practice"],
                },
                {
                    "week": "Minggu 2 — Tutup Gap Prioritas #2 & Integrasi",
                    "focus": f"Integrasi {top2['skill'].upper()}{w2_demand} dengan {matched_str}",
                    "materi": top2["guide"]["topic"],
                    "deliverable": f"Gabungkan {matched_str} dengan {top1['skill']} & {top2['skill']} dalam satu alur kerja nyata.",
                },
                {
                    "week": "Minggu 3 — Proyek Portfolio End-to-End",
                    "focus": f"Studi Kasus {job_title} + {top3['skill'].upper()}",
                    "materi": top3["guide"]["topic"],
                    "deliverable": "Publikasikan 1 proyek portfolio terdokumentasi (README, arsitektur, screenshot hasil) di GitHub/Behance.",
                },
                {
                    "week": "Minggu 4 — Review CV, Aplikasi & Mock Interview",
                    "focus": f"Kesiapan Rekrutmen {domain_name}",
                    "materi": "Evaluasi ATS CV, penyelarasan kata kunci kualifikasi lowongan, dan simulasi tanya-jawab teknis.",
                    "deliverable": f"Lamar minimal 5 lowongan terkurasi pada domain {domain_name} dengan cover letter terpersonalisasi.",
                },
            ]

        return [
            {
                "week": "Minggu 1 — Pendalaman Arsitektur & Best Practice",
                "focus": f"Pendalaman {matched_str}",
                "materi": f"Semua kualifikasi inti sudah terpenuhi. Fokus pada clean code/design system, optimasi performa, dan pengujian untuk posisi {job_title}.",
                "deliverable": "Audit dan refactoring 1 proyek terbaik agar siap dipresentasikan ke user/interviewer.",
            },
            {
                "week": "Minggu 2 — Studi Kasus Skala Produksi",
                "focus": f"Simulasi Proyek Industri {domain_name}",
                "materi": "Mengerjakan mini case-study yang mencerminkan tantangan kerja harian posisi target.",
                "deliverable": "Tulis studi kasus singkat (masalah -> pendekatan -> metrik hasil) untuk portofolio.",
            },
            {
                "week": "Minggu 3 — Simulasi Technical Test & Code/Design Review",
                "focus": "Kecepatan & Ketepatan Eksekusi",
                "materi": "Latihan take-home test dan menjelaskan trade-off keputusan teknis secara terstruktur.",
                "deliverable": "Rekam atau catat penjelasan 5 menit atas proyek unggulan kamu.",
            },
            {
                "week": "Minggu 4 — Eksekusi Lamaran & Networking",
                "focus": "Konversi ke Tahap Wawancara",
                "materi": "Kirim lamaran terarah ke lowongan yang direkomendasikan CareerMap dan siapkan pertanyaan strategis untuk rekruter.",
                "deliverable": f"Targetkan 5-10 aplikasi aktif untuk peran {job_title}.",
            },
        ]

    def _build_cover_letter(
        self,
        candidate_name: str,
        domain: str,
        job_title: str,
        company: str,
        gap: Dict[str, Any],
    ) -> str:
        domain_name = DOMAIN_DISPLAY[domain]
        matched = gap["matched_skills"]
        missing = gap["missing_skills"]
        extras = gap["extra_strengths"][:3]

        matched_phrase = (
            ", ".join(s.title() if len(s) > 3 else s.upper() for s in matched[:5])
            if matched
            else f"dasar teknis bidang {domain_name}"
        )
        extra_phrase = (
            f" Selain itu, saya juga terbiasa menggunakan {', '.join(s.title() if len(s) > 3 else s.upper() for s in extras)} sebagai nilai tambah dalam kolaborasi tim."
            if extras
            else ""
        )

        if missing:
            gap_skills = ", ".join(s.title() if len(s) > 3 else s.upper() for s in missing[:3])
            growth_paragraph = (
                f"Sejalan dengan kebutuhan posisi ini, saya juga sedang aktif memperdalam {gap_skills} "
                f"melalui proyek terapan mandiri agar dapat beradaptasi dengan cepat terhadap standar kerja di {company}."
            )
        else:
            growth_paragraph = (
                f"Dengan kesesuaian kompetensi tersebut, saya siap langsung berkontribusi secara efektif "
                f"serta terus bertumbuh mengikuti standar rekayasa dan target tim di {company}."
            )

        return (
            f"Yth. Tim Rekrutmen {company},\n\n"
            f"Perkenalkan, saya {candidate_name}. Melalui surat ini, saya menyampaikan ketertarikan saya "
            f"untuk melamar posisi {job_title} di {company}. Saya memiliki minat dan fokus pengembangan karier "
            f"pada bidang {domain_name}.\n\n"
            f"Berdasarkan kualifikasi yang dipersyaratkan, saya memiliki pengalaman praktis dalam {matched_phrase}.{extra_phrase} "
            f"{growth_paragraph}\n\n"
            f"Sebagai bahan pertimbangan, saya melampirkan CV serta portofolio proyek relevan yang pernah saya kerjakan. "
            f"Besar harapan saya untuk memperoleh kesempatan wawancara guna mendiskusikan kontribusi yang dapat saya berikan bagi {company}.\n\n"
            f"Terima kasih atas waktu dan perhatian Bapak/Ibu.\n\n"
            f"Hormat saya,\n"
            f"{candidate_name}"
        )

    def _build_interview_kit(
        self, job_title: str, domain: str, gap: Dict[str, Any]
    ) -> Dict[str, Any]:
        questions: List[Dict[str, str]] = []

        # Questions on matched skills (validate depth)
        for item in gap["matched_details"][:2]:
            guide = item.get("guide")
            if guide:
                questions.append(
                    {
                        "category": f"Validasi Keahlian ({item['skill'].upper()})",
                        "question": guide["interview_q"],
                        "tip": f"Sertakan contoh konkret proyek nyata saat kamu menggunakan {item['skill']} (metode STAR: Situation, Task, Action, Result).",
                    }
                )

        # Questions on top missing skills (prepare for gap probes)
        for item in gap["missing_details"][:3]:
            questions.append(
                {
                    "category": f"Antisipasi Gap ({item['skill'].upper()} — {item['market_pct']}% pasar)",
                    "question": item["guide"]["interview_q"],
                    "tip": f"Pahami konsep inti: {item['guide']['topic']} Jika belum berpengalaman produksi, jelaskan proyek latihan mandiri yang sedang kamu bangun.",
                }
            )

        if not questions:
            questions.append(
                {
                    "category": f"Fundamental {DOMAIN_DISPLAY[domain]}",
                    "question": f"Ceritakan proyek {DOMAIN_DISPLAY[domain]} paling menantang yang pernah kamu kerjakan dan bagaimana kamu menyelesaikan hambatannya.",
                    "tip": "Fokus pada keputusan teknis, dampak terukur, dan pelajaran yang diambil.",
                }
            )

        smart_questions_for_recruiter = [
            f"Seperti apa ekspektasi keberhasilan dalam 90 hari pertama untuk posisi {job_title}?",
            "Bagaimana alur kolaborasi, review pekerjaan, dan mentoring yang berjalan di tim saat ini?",
            "Tantangan teknis atau proyek prioritas apa yang sedang dikerjakan tim dalam 3-6 bulan ke depan?",
        ]

        return {
            "questions": questions,
            "ask_recruiter": smart_questions_for_recruiter,
        }

    # ------------------------------------------------------------------
    # INTERACTIVE MULTI-TURN NLP AGENT CHAT
    # ------------------------------------------------------------------
    def _detect_chat_intent(self, message: str) -> str:
        m = message.lower()

        if any(k in m for k in ["token", "wordpiece", "klasifikasi", "masuk bidang apa", "kategori apa", "cek teks"]):
            return "classify_inspect"
        if any(k in m for k in ["cover letter", "surat lamaran", "lamaran kerja"]):
            return "cover_letter"
        if any(k in m for k in ["interview", "wawancara", "latihan soal", "pertanyaan hr", "tanya jawab"]):
            return "interview"
        if any(k in m for k in ["roadmap", "rencana belajar", "belajar apa", "mulai dari mana", "kurang skill", "skill gap"]):
            return "roadmap"
        if any(k in m for k in ["paling dicari", "tren", "pasar kerja", "statistik", "skill populer", "top skill", "demand"]):
            return "market_insight"
        if any(k in m for k in ["cari lowongan", "rekomendasi lowongan", "carikan loker", "loker", "magang", "lowongan"]):
            return "job_search"
        return "profile_consultation"

    def _detect_domain_mention(self, message: str) -> Optional[str]:
        m = message.lower()
        if any(k in m for k in ["data_ai", "data ai", "data analyst", "data scientist", "machine learning", "ai engineer", "bidang data"]):
            return "data_ai"
        if any(k in m for k in ["software_dev", "software dev", "backend", "frontend", "fullstack", "web dev", "mobile", "android", "flutter", "programmer"]):
            return "software_dev"
        if any(k in m for k in ["desain", "ui/ux", "ui ux", "graphic design", "grafis", "figma", "photoshop"]):
            return "desain"
        if any(k in m for k in ["digital_marketing", "digital marketing", "marketing", "seo", "social media", "tiktok", "copywriting"]):
            return "digital_marketing"
        return None

    def chat(
        self,
        user_message: str,
        context: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Autonomous multi-turn NLP Agent response with transparent tool trace."""
        context = context or {}
        intent = self._detect_chat_intent(user_message)
        trace: List[AgentStep] = []
        jobs_out: List[Dict[str, Any]] = []

        trace.append(
            AgentStep(
                step_no=1,
                phase="Intent Routing",
                tool_name="CareerMap Intent Router",
                summary=f"Mendeteksi intensi pengguna: `{intent}`.",
            )
        )

        # 1. Classify & Tokenize Inspect
        if intent == "classify_inspect":
            clean_q = re.sub(r"(?i)^(cek teks|klasifikasikan|klasifikasi|tokenisasi|masuk bidang apa)[:\s-]*", "", user_message).strip()
            target = clean_q or user_message
            wp = self.models.tokenize_wordpiece(target)
            dual = self.models.predict_domain_dual(target)
            skills = sorted(temukan_skill(target))

            trace.append(
                AgentStep(
                    step_no=2,
                    phase="Perception",
                    tool_name="IndoBERT WordPiece + Dual Domain Classifier",
                    summary=f"Domain: {dual['domain_display']} ({dual['confidence']*100:.1f}%), {wp['num_tokens']} token.",
                )
            )

            reply = (
                f"**Hasil Inspeksi NLP & Pre-trained IndoBERT**\n\n"
                f"- **Prediksi Domain (Ensemble)**: `{dual['domain_display']}` (**{dual['confidence']*100:.1f}%**)\n"
                f"  - TF-IDF + LinearSVC: `{dual['svm']['domain_display']}` ({dual['svm']['confidence']*100:.1f}%)\n"
                f"  - Pre-trained IndoBERT: `{dual['indobert']['domain_display']}` ({dual['indobert']['confidence']*100:.1f}%)\n"
                f"- **Skill Terdeteksi**: {', '.join(f'`{s}`' for s in skills) if skills else '_Belum ada keyword skill teknis terdeteksi_'}\n"
                f"- **Token WordPiece IndoBERT ({wp['num_tokens']} token)**:\n"
                f"  `{' | '.join(wp['tokens'][:24])}`\n"
                f"- **Subword `##`**: {', '.join(f'`{s}`' for s in wp['subwords'][:10]) if wp['subwords'] else '_Tidak ada pemecahan subword_'}"
            )
            return {"reply": reply, "intent": intent, "trace": trace, "jobs": []}

        # 2. Market Insight
        if intent == "market_insight":
            domain = self._detect_domain_mention(user_message) or context.get("domain")
            stats = self.models.market_stats.get("skill_demand_pct", {})
            counts = self.models.market_stats.get("domain_counts", {})

            if domain and domain in stats:
                top_skills = list(stats[domain].items())[:10]
                lines = [f"{i+1}. **{s.upper() if len(s)<=3 else s.title()}** — diminta di **{pct:.1f}%** lowongan" for i, (s, pct) in enumerate(top_skills)]
                trace.append(
                    AgentStep(
                        step_no=2,
                        phase="Reasoning",
                        tool_name="Market Intelligence Query (777 Lowongan)",
                        summary=f"Mengambil Top-10 skill domain {DOMAIN_DISPLAY[domain]} ({counts.get(domain, 0)} lowongan).",
                    )
                )
                reply = (
                    f"**Top-10 Skill Paling Dicari di Bidang {DOMAIN_DISPLAY[domain]}**\n"
                    f"*(Berdasarkan analisis {counts.get(domain, 0)} lowongan bersih dari Glints, Loker.id, & Kalibrr)*\n\n"
                    + "\n".join(lines)
                    + "\n\nMau aku buatkan **roadmap belajar** atau **carikan lowongan** untuk bidang ini?"
                )
            else:
                summary_lines = []
                for d in DOMAIN_LABELS:
                    top3 = list(stats.get(d, {}).items())[:3]
                    top3_str = ", ".join(f"{s} ({pct:.0f}%)" for s, pct in top3)
                    summary_lines.append(f"- **{DOMAIN_DISPLAY[d]}** ({counts.get(d, 0)} lowongan): {top3_str}")
                trace.append(
                    AgentStep(
                        step_no=2,
                        phase="Reasoning",
                        tool_name="Market Intelligence Query (All 4 Domains)",
                        summary="Mengambil ringkasan permintaan skill pada 4 domain utama.",
                    )
                )
                reply = (
                    "**Ringkasan Tren Skill Pasar Kerja Tech Indonesia (777 Lowongan)**\n\n"
                    + "\n".join(summary_lines)
                    + "\n\nSebutkan salah satu bidang (misal: *'skill paling dicari di data_ai'*) untuk melihat rincian Top-10-nya."
                )
            return {"reply": reply, "intent": intent, "trace": trace, "jobs": []}

        # 3. Job Search (REAL-TIME LIVE Kalibrr + LinkedIn ID + Indo-E5 Re-Ranking!)
        if intent == "job_search":
            domain_hint = self._detect_domain_mention(user_message)
            skills_mentioned = sorted(temukan_skill(user_message))
            ctx_skills = set(context.get("user_skills", [])) | set(skills_mentioned)

            # Extract optional city/location mention
            loc_match = re.search(r"(?i)\bdi\s+(jakarta|bandung|surabaya|yogyakarta|jogja|bali|tangerang|bekasi|semarang|medan|remote|indonesia)\b", user_message)
            live_loc = loc_match.group(1).title() if loc_match else "Indonesia"

            # Build clean search keyword from user message
            cleaned_kw = re.sub(
                r"(?i)\b(carikan|cari|rekomendasi|tolong|lowongan|loker|yang|aktif|live|hari ini|untuk|bidang|di\s+\w+)\b",
                " ",
                user_message,
            )
            cleaned_kw = " ".join(cleaned_kw.split())
            if len(cleaned_kw) < 3:
                cleaned_kw = build_live_search_query(domain_hint or "software_dev", user_skills=skills_mentioned)

            raw_live, live_st = fetch_live_jobs_parallel(cleaned_kw, location=live_loc, limit_per_portal=8)
            if raw_live:
                jobs_out = self.models.score_and_rank_live_jobs(
                    query_text=user_message,
                    live_jobs=raw_live,
                    user_skills=ctx_skills,
                    target_domain=domain_hint,
                    top_k=6,
                )
                trace.append(
                    AgentStep(
                        step_no=2,
                        phase="Live Retrieval + NLP Re-Rank",
                        tool_name="Live Job Hunter (Kalibrr + LinkedIn ID) + Tri-Model Ensemble",
                        summary=(
                            f"Live search '{cleaned_kw}' di {live_loc}: {live_st['kalibrr_count']} Kalibrr, "
                            f"{live_st['linkedin_count']} LinkedIn ID -> Top-{len(jobs_out)} diranking Indo-E5."
                        ),
                    )
                )
                lines = []
                for i, j in enumerate(jobs_out, 1):
                    sk = ", ".join(j["skills"][:5]) or "-"
                    lines.append(
                        f"{i}. **[{j['title']}]({j['url']})** — **{j['company']}** ({j['location']})\n"
                        f"   `{j['source']}` · Domain NLP: `{j['domain_display']}` ({j['domain_confidence_pct']}%) · Match **{j['similarity_pct']}%** · Skill: {sk}"
                    )
                reply = (
                    f"**Top-{len(jobs_out)} Lowongan LIVE Aktif Hari Ini (`{cleaned_kw}` · {live_loc})**\n"
                    f"*(Ditarik real-time dari Kalibrr & LinkedIn Indonesia lalu diklasifikasi & diranking langsung oleh model NLP kita)*\n\n"
                    + "\n".join(lines)
                    + "\n\nKamu bisa minta aku buatkan **cover letter** atau **latihan interview** untuk salah satu posisi live di atas."
                )
            else:
                query = user_message
                if not skills_mentioned and context.get("user_skills"):
                    query = f"{user_message} {' '.join(context['user_skills'])}"
                jobs_out = self.models.retrieve_similar_jobs(
                    query_text=query,
                    top_k=5,
                    domain_filter=domain_hint,
                )
                trace.append(
                    AgentStep(
                        step_no=2,
                        phase="Retrieval (Fallback)",
                        tool_name="Indo-E5 Hybrid Semantic Retriever (777 Corpus)",
                        summary=f"Portal live sedang lambat; fallback menemukan {len(jobs_out)} lowongan dari korpus.",
                    )
                )
                lines = []
                for i, j in enumerate(jobs_out, 1):
                    sk = ", ".join(j["skills"][:5]) or "-"
                    lines.append(
                        f"{i}. **[{j['title']}]({j['url']})** — `{j['domain_display']}` · *{j['source']}* · Match **{j['similarity_pct']}%** · Skill: {sk}"
                    )
                reply = (
                    f"**Top-{len(jobs_out)} Lowongan Paling Relevan (Mode Fallback Korpus)**\n\n"
                    + "\n".join(lines)
                )
            return {"reply": reply, "intent": intent, "trace": trace, "jobs": jobs_out}

        # 4. Cover Letter
        if intent == "cover_letter":
            domain = self._detect_domain_mention(user_message) or context.get("domain") or "software_dev"
            user_skills = set(context.get("user_skills", [])) | temukan_skill(user_message)
            company_match = re.search(r"(?i)\bdi\s+([A-Za-z0-9 .&-]{2,40})", user_message)
            company = company_match.group(1).strip(" .?,!") if company_match else context.get("company", "Perusahaan Tujuan")
            title_match = re.search(r"(?i)(?:posisi|untuk)\s+([A-Za-z0-9 /&+-]{3,45}?)(?:\s+di\b|$)", user_message)
            title = title_match.group(1).strip(" .?,!") if title_match else context.get("effective_job_title", f"Junior {DOMAIN_DISPLAY[domain]}")
            candidate = context.get("candidate_name", "Daffa Najmudin Hanif")

            gap = analyze_skill_gap(user_skills, set(), domain, self.models.market_stats)
            letter = self._build_cover_letter(candidate, domain, title, company, gap)
            trace.append(
                AgentStep(
                    step_no=2,
                    phase="Action",
                    tool_name="Tailored Cover Letter Synthesizer",
                    summary=f"Menyusun draf cover letter posisi {title} @ {company} (domain {domain}).",
                )
            )
            reply = f"**Draf Cover Letter untuk {title} — {company}**\n\n```text\n{letter}\n```"
            return {"reply": reply, "intent": intent, "trace": trace, "jobs": []}

        # 5. Roadmap
        if intent == "roadmap":
            domain = self._detect_domain_mention(user_message) or context.get("domain")
            mentioned = temukan_skill(user_message)
            if not domain:
                dual = self.models.predict_domain_dual(user_message)
                domain = dual["domain"]
            user_skills = set(context.get("user_skills", []))
            target_skills = mentioned if ("kurang" in user_message.lower() or "belajar" in user_message.lower()) else set()
            gap = analyze_skill_gap(user_skills, target_skills, domain, self.models.market_stats)
            roadmap = self._build_roadmap(context.get("candidate_name", "Kandidat"), domain, DOMAIN_DISPLAY[domain], gap)

            trace.append(
                AgentStep(
                    step_no=2,
                    phase="Action",
                    tool_name="Market-Prioritized Roadmap Planner",
                    summary=f"Menyusun roadmap 4 minggu untuk domain {DOMAIN_DISPLAY[domain]}.",
                )
            )
            lines = [
                f"**{w['week']}** — *{w['focus']}*\n- Materi: {w['materi']}\n- Output/Praktik: {w['deliverable']}"
                for w in roadmap
            ]
            reply = f"**Rencana Belajar 4 Minggu — {DOMAIN_DISPLAY[domain]}**\n\n" + "\n\n".join(lines)
            return {"reply": reply, "intent": intent, "trace": trace, "jobs": []}

        # 6. Interview Coaching
        if intent == "interview":
            domain = self._detect_domain_mention(user_message) or context.get("domain") or "software_dev"
            mentioned = temukan_skill(user_message)
            user_skills = set(context.get("user_skills", [])) | mentioned
            gap = analyze_skill_gap(user_skills, mentioned, domain, self.models.market_stats)
            kit = self._build_interview_kit(context.get("effective_job_title", DOMAIN_DISPLAY[domain]), domain, gap)

            trace.append(
                AgentStep(
                    step_no=2,
                    phase="Action",
                    tool_name="Technical Interview Coach",
                    summary=f"Menyiapkan {len(kit['questions'])} pertanyaan teknis untuk domain {DOMAIN_DISPLAY[domain]}.",
                )
            )
            q_lines = [
                f"{i}. **[{q['category']}]** {q['question']}\n   *Tips jawaban:* {q['tip']}"
                for i, q in enumerate(kit["questions"], 1)
            ]
            reply = (
                f"**Simulasi Pertanyaan Interview Teknis ({DOMAIN_DISPLAY[domain]})**\n\n"
                + "\n\n".join(q_lines)
                + "\n\n**Pertanyaan bagus untuk ditanyakan balik ke rekruter:**\n"
                + "\n".join(f"- {q}" for q in kit["ask_recruiter"])
            )
            return {"reply": reply, "intent": intent, "trace": trace, "jobs": []}

        # 7. Default: Profile Consultation (Full Mini-Pipeline)
        dual = self.models.predict_domain_dual(user_message)
        domain = self._detect_domain_mention(user_message) or dual["domain"]
        detected_skills = temukan_skill(user_message) | set(context.get("user_skills", []))
        gap = analyze_skill_gap(detected_skills, set(), domain, self.models.market_stats)
        jobs_out = self.models.retrieve_similar_jobs(user_message, top_k=3, domain_filter=domain)

        trace.append(
            AgentStep(
                step_no=2,
                phase="Perception + Reasoning + Retrieval",
                tool_name="Dual Classifier + Skill Benchmark + IndoBERT Retriever",
                summary=f"Domain cocok: {DOMAIN_DISPLAY[domain]} ({dual['confidence']*100:.1f}%), kesiapan {gap['readiness_score']}%, {len(jobs_out)} lowongan ditemukan.",
            )
        )

        top_gaps = ", ".join(
            f"**{m['skill']}** ({m['market_pct']}% pasar)" for m in gap["missing_details"][:3]
        ) or "Tidak ada gap signifikan"
        job_lines = [
            f"- **[{j['title']}]({j['url']})** ({j['source']}, kemiripan {j['similarity_pct']}%)"
            for j in jobs_out
        ]
        reply = (
            f"Berdasarkan profil/pesan kamu, bidang yang paling cocok adalah **{DOMAIN_DISPLAY[domain]}** "
            f"(keyakinan model: **{dual['confidence']*100:.1f}%**).\n\n"
            f"- **Skill kamu yang terdeteksi**: {', '.join(f'`{s}`' for s in sorted(detected_skills)) if detected_skills else '_Belum disebutkan — coba tulis skill kamu, misal Python, SQL, Figma_'}\n"
            f"- **Skor Kesiapan terhadap Pasar {DOMAIN_DISPLAY[domain]}**: **{gap['readiness_score']}%**\n"
            f"- **Prioritas Skill yang Perlu Ditambah**: {top_gaps}\n\n"
            f"**3 Lowongan Riil Terdekat dari Database CareerMap:**\n"
            + "\n".join(job_lines)
            + "\n\nCoba tanyakan hal lanjutan seperti:\n"
            f"- *\"Buatkan roadmap belajar untuk {DOMAIN_DISPLAY[domain]}\"*\n"
            f"- *\"Kasih latihan soal interview untuk skill gap saya\"*\n"
            f"- *\"Buatkan cover letter untuk posisi di atas\"*"
        )
        return {"reply": reply, "intent": intent, "trace": trace, "jobs": jobs_out}
