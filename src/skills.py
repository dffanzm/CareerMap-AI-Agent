"""Skill extraction (overlap-safe regex from UAS notebook) and market-aware gap analysis."""

from __future__ import annotations

import re
from typing import Any, Dict, List, Set, Tuple

# Canonical skill aliases audited in UAS notebook Cell 126 + extended domain tech stack
ALIAS_SKILL: Dict[str, List[str]] = {
    # Software Development
    "python": ["python", "python3"],
    "java": ["java"],
    "javascript": ["javascript", "js", "ecmascript"],
    "typescript": ["typescript", "ts"],
    "php": ["php"],
    "laravel": ["laravel"],
    "codeigniter": ["codeigniter"],
    "golang": ["golang", "go lang"],
    "react": ["react", "reactjs", "react.js"],
    "react native": ["react native"],
    "vue": ["vue", "vuejs", "vue.js"],
    "angular": ["angular", "angularjs"],
    "node.js": ["node.js", "nodejs", "node js", "express.js", "expressjs"],
    "html": ["html", "html5"],
    "css": ["css", "css3"],
    "tailwind": ["tailwind", "tailwindcss"],
    "bootstrap": ["bootstrap"],
    "android": ["android", "android studio"],
    "kotlin": ["kotlin"],
    "swift": ["swift"],
    "flutter": ["flutter", "dart"],
    "ios": ["ios"],
    "sql": ["sql"],
    "mysql": ["mysql"],
    "postgresql": ["postgresql", "postgres"],
    "mongodb": ["mongodb", "mongo"],
    "redis": ["redis"],
    "restful api": ["restful api", "rest api", "restful"],
    "api": ["api", "graphql"],
    "git": ["git", "github", "gitlab"],
    "docker": ["docker", "dockerfile", "docker compose"],
    "kubernetes": ["kubernetes", "k8s"],
    "linux": ["linux", "ubuntu"],
    "aws": ["aws", "amazon web services"],
    "gcp": ["gcp", "google cloud"],
    "azure": ["azure"],
    "qa testing": ["qa testing", "automated testing", "unit test", "selenium", "cypress", "postman"],
    "scrum": ["scrum", "agile", "jira"],
    # Data & AI
    "machine learning": ["machine learning", "ml"],
    "deep learning": ["deep learning", "neural network"],
    "nlp": ["nlp", "natural language processing"],
    "computer vision": ["computer vision", "opencv"],
    "tensorflow": ["tensorflow", "keras"],
    "pytorch": ["pytorch"],
    "scikit-learn": ["scikit-learn", "sklearn", "scikit learn"],
    "pandas": ["pandas"],
    "numpy": ["numpy"],
    "data analysis": ["data analysis", "analisis data", "analisa data"],
    "data visualization": ["data visualization", "visualisasi data", "matplotlib", "seaborn"],
    "power bi": ["power bi", "powerbi"],
    "tableau": ["tableau"],
    "dashboard": ["dashboard", "looker", "looker studio"],
    "excel": ["excel", "microsoft excel", "spreadsheet", "google sheets"],
    "etl": ["etl", "elt", "data pipeline"],
    "spark": ["spark", "pyspark", "apache spark"],
    "airflow": ["airflow", "apache airflow"],
    "bigquery": ["bigquery"],
    "modeling": ["modeling", "modelling", "predictive modeling"],
    "statistik": ["statistik", "statistics", "statistical"],
    # Desain (Grafis & UI/UX)
    "figma": ["figma"],
    "photoshop": ["adobe photoshop", "photoshop"],
    "illustrator": ["adobe illustrator", "illustrator"],
    "canva": ["canva"],
    "coreldraw": ["coreldraw", "corel draw"],
    "after effects": ["after effects", "adobe after effects"],
    "premiere": ["adobe premiere", "premiere pro", "premiere"],
    "blender": ["blender", "3d modeling"],
    "desain grafis": ["desain grafis", "graphic design"],
    "ui/ux": ["ui/ux", "ui ux", "ui design", "ux design", "product design"],
    "wireframe": ["wireframe", "wireframing", "prototype", "prototyping"],
    "ux research": ["ux research", "user research", "usability testing"],
    "branding": ["branding", "brand identity", "logo"],
    "layout": ["layout"],
    "typography": ["typography", "tipografi"],
    "motion graphic": ["motion graphic", "motion graphics"],
    # Digital Marketing
    "digital marketing": ["digital marketing", "pemasaran digital"],
    "social media": ["social media", "media sosial", "sosial media"],
    "tiktok": ["tiktok", "tik tok"],
    "instagram": ["instagram"],
    "seo": ["seo", "search engine optimization"],
    "sem": ["sem", "search engine marketing"],
    "google ads": ["google ads", "adwords"],
    "meta ads": ["meta ads", "facebook ads", "fb ads", "instagram ads", "ads manager"],
    "google analytics": ["google analytics", "ga4", "tag manager"],
    "copywriting": ["copywriting", "copywriter", "content writing"],
    "content creation": ["content creation", "content creator", "pembuatan konten"],
    "campaign": ["campaign", "kampanye"],
    "engagement": ["engagement"],
    "email marketing": ["email marketing", "newsletter"],
    "marketplace": ["marketplace", "shopee", "tokopedia", "e-commerce", "ecommerce"],
}

SEMUA_ALIAS: List[Tuple[str, str]] = sorted(
    [(alias, kanonis) for kanonis, aliases in ALIAS_SKILL.items() for alias in aliases],
    key=lambda pasangan: len(pasangan[0]),
    reverse=True,
)

# Curated practical learning & technical interview knowledge base per skill
SKILL_LEARNING_GUIDE: Dict[str, Dict[str, str]] = {
    "sql": {
        "topic": "Query SELECT, JOIN (INNER/LEFT), GROUP BY, CTE, Window Functions, dan optimasi indeks dasar.",
        "practice": "Analisis dataset transaksi e-commerce menggunakan PostgreSQL/SQLite untuk menghitung retensi dan top produk.",
        "interview_q": "Apa perbedaan INNER JOIN dan LEFT JOIN, serta kapan kamu menggunakan Window Function dibanding GROUP BY?",
    },
    "python": {
        "topic": "Struktur data, OOP, virtual environment, list comprehension, dan ekosistem library sesuai bidang (Pandas/FastAPI).",
        "practice": "Bangun script otomasi pengolahan data atau REST API sederhana dan dokumentasikan di GitHub.",
        "interview_q": "Jelaskan perbedaan list, tuple, set, dan dict di Python serta kompleksitas waktu pencarian pada set/dict.",
    },
    "git": {
        "topic": "Branching strategy (Git Flow), pull request, merge vs rebase, dan penyelesaian merge conflict.",
        "practice": "Simulasikan kolaborasi fitur dengan membuat branch terpisah, Pull Request, dan code review di GitHub.",
        "interview_q": "Bagaimana cara kamu menangani merge conflict di tim, dan apa bedanya git merge dengan git rebase?",
    },
    "api": {
        "topic": "HTTP methods (GET/POST/PUT/DELETE), status codes, JSON schema, autentikasi JWT, dan dokumentasi OpenAPI/Swagger.",
        "practice": "Rancang dan uji endpoint CRUD menggunakan Postman beserta validasi error response 400/401/404.",
        "interview_q": "Jelaskan prinsip RESTful API, perbedaan PUT vs PATCH, dan bagaimana mengamankan endpoint API.",
    },
    "restful api": {
        "topic": "Desain resource URI, idempotency, pagination, rate limiting, autentikasi Bearer/JWT, dan testing dengan Postman.",
        "practice": "Bangun mini backend RESTful API dengan autentikasi token dan dokumentasi Swagger.",
        "interview_q": "Mengapa REST bersifat stateless, dan bagaimana kamu mendesain pagination & error handling pada REST API?",
    },
    "react": {
        "topic": "Functional components, Props vs State, Hooks (useState, useEffect, useMemo), dan integrasi fetch API.",
        "practice": "Buat aplikasi dashboard katalog interaktif yang mengambil data dari REST API dengan fitur filter & search.",
        "interview_q": "Bagaimana cara kerja Virtual DOM di React, dan kapan useEffect dapat memicu infinite re-render?",
    },
    "javascript": {
        "topic": "ES6+ (arrow function, destructuring), Asynchronous JS (Promise, async/await), DOM, dan event loop.",
        "practice": "Implementasikan fitur pencarian asynchronous dengan debounce dan error handling fetch API.",
        "interview_q": "Jelaskan konsep event loop, closure, serta perbedaan var, let, dan const pada JavaScript.",
    },
    "typescript": {
        "topic": "Static typing, Interface vs Type Alias, Generics, Union Types, dan type-safe API response handling.",
        "practice": "Migrasi satu mini project JavaScript ke TypeScript dengan strict mode aktif tanpa tipe `any`.",
        "interview_q": "Apa keuntungan utama TypeScript di proyek tim, dan apa perbedaan antara interface dan type?",
    },
    "docker": {
        "topic": "Image vs Container, penulisan Dockerfile multi-stage, volume, port mapping, dan docker-compose.",
        "practice": "Containerize aplikasi backend + database PostgreSQL/MySQL menggunakan docker-compose.yml.",
        "interview_q": "Apa perbedaan Docker Image dan Container, serta mengapa layer caching pada Dockerfile penting?",
    },
    "postgresql": {
        "topic": "Skema relasional, normalisasi (1NF-3NF), constraint, transaksi ACID, dan analisis query dengan EXPLAIN.",
        "practice": "Desain ERD dan implementasikan database relasional aplikasi di PostgreSQL lengkap dengan index.",
        "interview_q": "Jelaskan properti ACID dalam transaksi database dan bagaimana index mempercepat query SELECT.",
    },
    "mysql": {
        "topic": "Relasi antar tabel (Foreign Key), indexing, stored query dasar, dan backup/restore database.",
        "practice": "Buat skema database relasional untuk sistem manajemen inventaris/lowongan dengan query agregasi.",
        "interview_q": "Bagaimana cara mengoptimalkan query MySQL yang lambat pada tabel berukuran besar?",
    },
    "laravel": {
        "topic": "Arsitektur MVC, Eloquent ORM, Migration & Seeder, Middleware, Request Validation, dan Sanctum API.",
        "practice": "Bangun API manajemen tugas menggunakan Laravel + Eloquent relasi + autentikasi Laravel Sanctum.",
        "interview_q": "Apa itu N+1 query problem pada Eloquent ORM Laravel dan bagaimana cara mengatasinya dengan eager loading?",
    },
    "php": {
        "topic": "PHP 8 OOP, Composer autoloading, penanganan session/request, dan keamanan dasar (SQL Injection/XSS).",
        "practice": "Implementasikan modul autentikasi aman menggunakan prepared statements dan password hashing.",
        "interview_q": "Bagaimana cara mencegah SQL Injection dan Cross-Site Scripting (XSS) di aplikasi web PHP?",
    },
    "golang": {
        "topic": "Goroutines & Channels, Struct & Interface, Error Handling idiomatik, dan net/http atau Gin/Fiber.",
        "practice": "Buat layanan microservice HTTP sederhana di Go dengan concurrent worker pool.",
        "interview_q": "Bagaimana goroutine berbeda dari OS thread biasa, dan bagaimana channel mencegah race condition?",
    },
    "machine learning": {
        "topic": "Train/Val/Test split, feature engineering, cross-validation, metrik klasifikasi (F1/ROC-AUC), dan pencegahan overfitting.",
        "practice": "Latih pipeline klasifikasi teks/tabular dengan perbandingan baseline model dan analisis error.",
        "interview_q": "Mengapa akurasi saja bisa menyesatkan pada dataset imbalanced, dan bagaimana cara mendeteksi data leakage?",
    },
    "power bi": {
        "topic": "Power Query (ETL), Data Modeling (Star Schema), formula DAX dasar, dan desain dashboard eksekutif.",
        "practice": "Bangun 1 halaman dashboard interaktif KPI penjualan dengan slicer dan visualisasi tren bulanan.",
        "interview_q": "Apa perbedaan Calculated Column dan Measure di DAX Power BI, serta mengapa Star Schema direkomendasikan?",
    },
    "tableau": {
        "topic": "Dimensions vs Measures, Calculated Fields, Level of Detail (LOD), filter interaktif, dan storytelling dashboard.",
        "practice": "Publikasikan 1 portfolio dashboard interaktif di Tableau Public dari dataset pasar kerja/bisnis.",
        "interview_q": "Bagaimana kamu memilih jenis grafik yang tepat agar insight bisnis langsung dipahami stakeholder non-teknis?",
    },
    "data analysis": {
        "topic": "Data cleaning, Exploratory Data Analysis (EDA), pengujian hipotesis dasar, dan komunikasi insight bisnis.",
        "practice": "Tulis studi kasus EDA end-to-end (masalah bisnis -> pembersihan data -> temuan -> rekomendasi aksi).",
        "interview_q": "Bagaimana langkah kamu membersihkan dataset yang memiliki banyak missing value dan outlier ekstrem?",
    },
    "data visualization": {
        "topic": "Pemilihan visualisasi sesuai tipe data, hierarki visual, pengurangan clutter, dan anotasi temuan utama.",
        "practice": "Ubah tabel laporan mentah menjadi 3 visualisasi ringkas yang menjawab pertanyaan bisnis spesifik.",
        "interview_q": "Kapan sebaiknya menggunakan bar chart, line chart, atau scatter plot, dan mengapa pie chart sering dihindari?",
    },
    "etl": {
        "topic": "Pipeline Extract-Transform-Load, data validation, incremental load, dan penjadwalan batch job.",
        "practice": "Bangun script ETL Python yang membaca data JSON/CSV mentah, membersihkan anomali, lalu memuat ke SQLite/Postgres.",
        "interview_q": "Apa perbedaan ETL dan ELT, serta bagaimana cara memastikan pipeline data bersifat idempotent?",
    },
    "excel": {
        "topic": "XLOOKUP/VLOOKUP, INDEX-MATCH, Pivot Table, Conditional Formatting, dan pembersihan data teks.",
        "practice": "Olah data operasional mentah menjadi ringkasan KPI otomatis menggunakan Pivot Table dan chart dinamis.",
        "interview_q": "Kapan kamu lebih memilih Pivot Table dibanding rumus manual SUMIFS/COUNTIFS?",
    },
    "figma": {
        "topic": "Auto Layout, Components & Variants, Design Tokens/Styles, interactive prototyping, dan developer handoff.",
        "practice": "Desain ulang 3 layar utama aplikasi mobile dengan komponen reusable Auto Layout dan prototype klik.",
        "interview_q": "Bagaimana penggunaan Auto Layout dan Component Variants mempercepat kolaborasi dengan developer?",
    },
    "photoshop": {
        "topic": "Layer masking, color grading, retouching, compositing visual kampanye, dan ekspor aset multi-rasio.",
        "practice": "Buat 3 varian key visual kampanye digital (feed 1:1, story 9:16, banner web) secara non-destruktif.",
        "interview_q": "Mengapa penggunaan Layer Mask lebih direkomendasikan dibanding Eraser Tool dalam alur kerja profesional?",
    },
    "illustrator": {
        "topic": "Pen Tool, Pathfinder, sistem grid logo, tipografi vektor, dan manajemen warna CMYK vs RGB.",
        "practice": "Rancang paket identitas visual sederhana (logo, ikon vektor, dan panduan warna) dalam format SVG/AI.",
        "interview_q": "Apa perbedaan fundamental grafis vektor dan raster, serta kapan harus memakai ruang warna CMYK vs RGB?",
    },
    "branding": {
        "topic": "Brand guidelines, konsistensi warna & tipografi, tone of voice visual, dan diferensiasi audiens.",
        "practice": "Susun mini Brand Guideline 5 halaman berisi logo usage, palet warna, font pairing, dan contoh aplikasi.",
        "interview_q": "Bagaimana kamu menerjemahkan karakter target audiens suatu brand ke dalam pilihan warna dan tipografi?",
    },
    "canva": {
        "topic": "Brand Kit, template scalable untuk konten sosial media, hierarki tipografi cepat, dan kolaborasi tim.",
        "practice": "Buat sistem template carousel 5 slide yang konsisten untuk konten edukasi media sosial.",
        "interview_q": "Bagaimana menjaga orisinalitas dan konsistensi identitas visual saat memproduksi konten cepat di Canva?",
    },
    "seo": {
        "topic": "Keyword research, On-Page SEO (heading, meta, internal linking), Technical SEO dasar, dan Google Search Console.",
        "practice": "Lakukan audit On-Page SEO pada 1 halaman website/artikel dan buat rekomendasi perbaikan terukur.",
        "interview_q": "Apa perbedaan On-Page, Off-Page, dan Technical SEO, serta bagaimana kamu mengukur keberhasilan kampanye SEO?",
    },
    "social media": {
        "topic": "Content pillar, editorial calendar, analisis metrik (Reach, ER, CTR, Save/Share), dan optimasi algoritma platform.",
        "practice": "Rancang kalender konten 2 minggu untuk 1 brand lengkap dengan hook, format konten, dan target KPI.",
        "interview_q": "Bagaimana kamu mengevaluasi konten yang punya views tinggi tapi engagement atau konversinya rendah?",
    },
    "copywriting": {
        "topic": "Framework AIDA & PAS, hook 3 detik pertama, CTA yang jelas, dan penyesuaian tone of voice per audiens.",
        "practice": "Tulis 3 variasi copy iklan (awareness, consideration, conversion) untuk produk teknologi yang sama.",
        "interview_q": "Jelaskan bagaimana kamu menerapkan framework AIDA atau PAS untuk meningkatkan Click-Through Rate (CTR).",
    },
    "google analytics": {
        "topic": "Event tracking GA4, funnel konversi, analisis sumber trafik (UTM parameters), dan pembacaan bounce/engagement rate.",
        "practice": "Buat struktur penamaan UTM untuk 3 kanal kampanye dan simulasikan laporan evaluasi performa trafik.",
        "interview_q": "Bagaimana cara melacak efektivitas iklan dari berbagai platform menggunakan UTM parameter di GA4?",
    },
    "google ads": {
        "topic": "Struktur Campaign-Ad Group-Keyword, Match Types, Quality Score, bidding strategy, dan metrik CPC/CPA/ROAS.",
        "practice": "Susun struktur kampanye Search Ads lengkap dengan daftar keyword, negative keyword, dan copy iklan.",
        "interview_q": "Faktor apa saja yang memengaruhi Quality Score di Google Ads dan bagaimana cara menurunkan CPC?",
    },
    "tiktok": {
        "topic": "Hook visual 3 detik awal, storytelling singkat, pemanfaatan tren/audio relevan, dan analisis watch-time/retention.",
        "practice": "Susun 3 skrip video pendek (15-45 detik) dengan struktur Hook -> Value -> Call-to-Action.",
        "interview_q": "Metrik apa yang paling krusial di TikTok untuk menentukan apakah konten layak didorong lebih luas?",
    },
    "instagram": {
        "topic": "Optimasi format Reels vs Carousel vs Story, interaksi komunitas, dan analisis Instagram Insights.",
        "practice": "Desain alur funnel konten Instagram dari Reels (awareness) hingga Story link/DM (konversi).",
        "interview_q": "Kapan sebaiknya memilih format Carousel dibanding Reels untuk mencapai tujuan kampanye tertentu?",
    },
}


def temukan_skill(teks: str) -> Set[str]:
    """Extract canonical skills using overlap-masked word-boundary regex (from UAS notebook)."""
    t = str(teks).lower()
    ditemukan: Set[str] = set()

    for alias, kanonis in SEMUA_ALIAS:
        pola = rf"(?<!\w){re.escape(alias)}(?!\w)"
        cocok = re.search(pola, t)
        if cocok:
            ditemukan.add(kanonis)
            awal, akhir = cocok.start(), cocok.end()
            t = t[:awal] + " " * (akhir - awal) + t[akhir:]

    return ditemukan


def parse_user_skills(skills_text: str, extra_text: str = "") -> Set[str]:
    """Parse both comma-separated user skills and free-text CV/profile descriptions."""
    combined = f"{skills_text} , {extra_text}"
    detected = temukan_skill(combined)

    # Also capture explicitly typed comma-separated items even if rare
    for raw_item in str(skills_text).split(","):
        item = raw_item.strip().lower()
        if not item:
            continue
        matched = temukan_skill(item)
        if matched:
            detected.update(matched)
        elif 2 <= len(item) <= 30:
            detected.add(item)

    return detected


def analyze_skill_gap(
    user_skills: Set[str],
    target_skills: Set[str],
    domain: str,
    market_stats: Dict[str, Any],
) -> Dict[str, Any]:
    """Compare candidate skills vs target job skills & real market demand."""
    domain_skills_pct: Dict[str, float] = (
        market_stats.get("skill_demand_pct", {}).get(domain, {})
    )

    # If target job text had very few explicit skills, augment benchmark with top market skills
    effective_target = set(target_skills)
    used_market_fallback = False
    if len(effective_target) < 3 and domain_skills_pct:
        top_market = list(domain_skills_pct.keys())[:6]
        effective_target.update(top_market)
        used_market_fallback = True

    matched = sorted(
        effective_target & user_skills,
        key=lambda s: domain_skills_pct.get(s, 0.0),
        reverse=True,
    )
    missing = sorted(
        effective_target - user_skills,
        key=lambda s: domain_skills_pct.get(s, 0.0),
        reverse=True,
    )
    extra_strengths = sorted(
        user_skills - effective_target,
        key=lambda s: domain_skills_pct.get(s, 0.0),
        reverse=True,
    )

    readiness = (len(matched) / len(effective_target) * 100.0) if effective_target else 50.0

    missing_with_demand = [
        {
            "skill": s,
            "market_pct": round(domain_skills_pct.get(s, 0.0), 1),
            "guide": SKILL_LEARNING_GUIDE.get(
                s,
                {
                    "topic": f"Fundamental, praktik terbaik, dan pola penggunaan {s} di proyek industri.",
                    "practice": f"Buat mini-project portfolio yang mendemonstrasikan penerapan nyata {s}.",
                    "interview_q": f"Ceritakan pengalaman atau pemahaman kamu dalam menerapkan {s} untuk menyelesaikan masalah nyata.",
                },
            ),
        }
        for s in missing
    ]

    matched_with_demand = [
        {
            "skill": s,
            "market_pct": round(domain_skills_pct.get(s, 0.0), 1),
            "guide": SKILL_LEARNING_GUIDE.get(s),
        }
        for s in matched
    ]

    return {
        "required_skills": sorted(effective_target),
        "matched_skills": matched,
        "missing_skills": missing,
        "extra_strengths": extra_strengths,
        "readiness_score": round(readiness, 1),
        "used_market_fallback": used_market_fallback,
        "missing_details": missing_with_demand,
        "matched_details": matched_with_demand,
    }
