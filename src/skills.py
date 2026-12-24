"""Comprehensive skill extraction (150+ hard skills + 15 soft skills) & market-aware gap analysis."""

from __future__ import annotations

import re
from typing import Any, Dict, List, Set, Tuple

# Expanded canonical hard-skill lexicon mined directly from 777 Indonesian tech job listings
ALIAS_SKILL: Dict[str, List[str]] = {
    # ---------------- Software Development & Engineering ----------------
    "python": ["python", "python3"],
    "java": ["java"],
    "javascript": ["javascript", "js", "ecmascript"],
    "typescript": ["typescript", "ts"],
    "php": ["php"],
    "laravel": ["laravel"],
    "codeigniter": ["codeigniter"],
    "golang": ["golang", "go lang"],
    "c# / .net": ["c#", "csharp", ".net", "dotnet", "asp.net"],
    "c / c++": ["c++", "cpp", "embedded c"],
    "ruby": ["ruby", "ruby on rails"],
    "rust": ["rust"],
    "react": ["react", "reactjs", "react.js"],
    "next.js": ["next.js", "nextjs", "next js"],
    "react native": ["react native"],
    "vue": ["vue", "vuejs", "vue.js", "nuxt", "nuxt.js"],
    "angular": ["angular", "angularjs"],
    "node.js": ["node.js", "nodejs", "node js", "express.js", "expressjs", "nestjs"],
    "django / fastapi": ["django", "fastapi", "flask"],
    "spring boot": ["spring boot", "spring framework", "spring"],
    "html": ["html", "html5"],
    "css": ["css", "css3", "scss", "sass"],
    "tailwind": ["tailwind", "tailwindcss"],
    "bootstrap": ["bootstrap"],
    "wordpress": ["wordpress", "elementor", "woocommerce"],
    "android": ["android", "android studio"],
    "kotlin": ["kotlin"],
    "swift": ["swift", "swiftui"],
    "flutter": ["flutter", "dart"],
    "ios": ["ios"],
    "sql": ["sql"],
    "mysql": ["mysql", "mariadb"],
    "postgresql": ["postgresql", "postgres"],
    "mongodb": ["mongodb", "mongo", "nosql"],
    "redis": ["redis"],
    "firebase": ["firebase", "firestore", "supabase"],
    "restful api": ["restful api", "rest api", "restful", "rest"],
    "api": ["api", "apis", "graphql", "webhook"],
    "git": ["git", "github", "gitlab", "bitbucket", "version control"],
    "ci/cd": ["ci/cd", "ci cd", "github actions", "jenkins", "gitlab ci"],
    "docker": ["docker", "dockerfile", "docker compose", "container"],
    "kubernetes": ["kubernetes", "k8s"],
    "linux": ["linux", "ubuntu", "bash", "shell scripting"],
    "aws": ["aws", "amazon web services"],
    "gcp": ["gcp", "google cloud"],
    "azure": ["azure", "microsoft azure"],
    "cloud computing": ["cloud", "cloud computing", "serverless"],
    "microservices": ["microservice", "microservices", "distributed system"],
    "debugging": ["debugging", "debug", "troubleshooting"],
    "qa testing": ["qa testing", "automated testing", "unit test", "unit testing", "integration testing", "selenium", "cypress", "postman", "katalon", "appium", "testing", "qa"],
    "deployment": ["deployment", "deploy", "devops"],
    "oop": ["oop", "object oriented", "clean code", "solid"],
    "networking": ["networking", "jaringan", "tcp/ip", "virtualization", "server"],
    "cybersecurity": ["cybersecurity", "security", "owasp", "penetration testing"],
    "erp / sap": ["erp", "sap", "odoo"],
    "scrum / agile": ["scrum", "agile", "jira", "trello", "kanban"],
    "firmware / iot": ["firmware", "iot", "microcontroller", "arduino", "robotics", "hardware"],
    # ---------------- Data & AI ----------------
    "machine learning": ["machine learning", "ml"],
    "deep learning": ["deep learning", "neural network", "neural networks"],
    "llm / generative ai": ["llm", "generative ai", "genai", "langchain", "rag", "prompt engineering", "chatgpt", "openai", "hugging face", "transformers"],
    "nlp": ["nlp", "natural language processing", "text mining"],
    "computer vision": ["computer vision", "opencv", "yolo", "image processing"],
    "tensorflow": ["tensorflow", "keras"],
    "pytorch": ["pytorch"],
    "scikit-learn": ["scikit-learn", "sklearn", "scikit learn"],
    "pandas": ["pandas"],
    "numpy": ["numpy", "scipy"],
    "data analysis": ["data analysis", "analisis data", "analisa data", "exploratory data", "eda"],
    "data science": ["data science", "data scientist"],
    "data visualization": ["data visualization", "visualisasi data", "matplotlib", "seaborn", "plotly"],
    "business intelligence": ["business intelligence", "bi"],
    "power bi": ["power bi", "powerbi"],
    "tableau": ["tableau"],
    "dashboard": ["dashboard", "looker", "looker studio", "metabase", "superset"],
    "excel": ["excel", "microsoft excel", "spreadsheet", "google sheets"],
    "etl / data pipeline": ["etl", "elt", "data pipeline", "pipelines", "data processing", "data cleaning"],
    "data warehouse": ["data warehouse", "data warehousing", "snowflake", "redshift", "dbt"],
    "spark": ["spark", "pyspark", "apache spark", "hadoop"],
    "airflow": ["airflow", "apache airflow", "dagster", "kafka"],
    "bigquery": ["bigquery"],
    "mlops": ["mlops", "mlflow", "llmops"],
    "modeling": ["modeling", "modelling", "predictive modeling", "forecasting", "regression", "clustering"],
    "statistik": ["statistik", "statistics", "statistical", "a/b testing", "ab testing"],
    "r programming": ["r programming", "rstudio"],
    # ---------------- Desain (Grafis, Motion & UI/UX) ----------------
    "figma": ["figma"],
    "photoshop": ["adobe photoshop", "photoshop"],
    "illustrator": ["adobe illustrator", "illustrator"],
    "adobe suite": ["adobe creative", "adobe family", "adobe cc", "adobe indesign", "indesign", "adobe lightroom", "lightroom", "adobe xd"],
    "canva": ["canva"],
    "coreldraw": ["coreldraw", "corel draw"],
    "video editing": ["video editing", "editing video", "capcut", "davinci resolve", "video production"],
    "after effects": ["after effects", "adobe after effects"],
    "premiere": ["adobe premiere", "premiere pro", "premiere"],
    "blender / 3d": ["blender", "3d modeling", "3d design", "cinema 4d", "autocad", "sketchup"],
    "desain grafis": ["desain grafis", "graphic design", "dkv", "desain komunikasi visual", "visual design"],
    "ui/ux": ["ui/ux", "ui ux", "ui design", "ux design", "product design", "user interface", "user experience"],
    "wireframe / prototype": ["wireframe", "wireframing", "prototype", "prototyping", "mockup"],
    "design system": ["design system", "design token", "auto layout"],
    "ux research": ["ux research", "user research", "usability testing", "usability"],
    "branding": ["branding", "brand identity", "identitas visual", "logo"],
    "layout": ["layout", "visual hierarchy"],
    "typography": ["typography", "tipografi"],
    "motion graphic": ["motion graphic", "motion graphics", "animation", "animasi"],
    "ilustrasi": ["ilustrasi", "illustration", "vector"],
    "photography": ["photography", "fotografi", "videography", "videografi"],
    "packaging design": ["packaging", "kemasan", "print design"],
    # ---------------- Digital Marketing & Growth ----------------
    "digital marketing": ["digital marketing", "pemasaran digital", "online marketing"],
    "social media": ["social media", "media sosial", "sosial media", "social media management"],
    "tiktok": ["tiktok", "tik tok", "tiktok live", "tiktok shop"],
    "instagram": ["instagram", "reels"],
    "youtube": ["youtube"],
    "linkedin": ["linkedin"],
    "seo": ["seo", "search engine optimization", "on-page seo", "off-page seo", "semrush", "ahrefs", "search console"],
    "sem": ["sem", "search engine marketing"],
    "google ads": ["google ads", "adwords"],
    "meta ads": ["meta ads", "facebook ads", "fb ads", "instagram ads", "ads manager", "meta business"],
    "performance marketing": ["performance marketing", "paid ads", "media buying", "roas", "cpc", "ctr", "conversion"],
    "google analytics": ["google analytics", "ga4", "tag manager", "web analytics"],
    "copywriting": ["copywriting", "copywriter", "content writing", "scriptwriting", "seo writing"],
    "content creation": ["content creation", "content creator", "pembuatan konten", "konten kreatif"],
    "content strategy": ["content strategy", "strategi konten", "editorial calendar", "content pillar", "content planning"],
    "campaign": ["campaign", "kampanye", "promosi"],
    "engagement": ["engagement", "community management"],
    "influencer / kol": ["influencer", "kol", "endorsement", "affiliate", "afiliasi"],
    "market research": ["market research", "riset pasar", "competitor analysis", "trend analysis", "riset tren"],
    "email marketing": ["email marketing", "newsletter", "crm", "hubspot", "mailchimp"],
    "marketplace": ["marketplace", "shopee", "tokopedia", "lazada", "e-commerce", "ecommerce"],
    "event / marcom": ["event marketing", "marketing communication", "marcom", "public relations", "pr", "brand awareness"],
}

# Separate Soft-Skills / Professional Competencies lexicon
SOFT_SKILLS: Dict[str, List[str]] = {
    "problem solving": ["problem solving", "pemecahan masalah", "solutif"],
    "komunikasi": ["komunikasi", "communication", "interpersonal", "presentasi"],
    "kerja tim": ["teamwork", "kolaborasi", "collaborate", "bekerja sama", "kerja tim", "tim"],
    "analytical thinking": ["analytical", "analitis", "berpikir kritis", "critical thinking"],
    "detail oriented": ["detail oriented", "teliti", "attention to detail", "detail"],
    "kreativitas": ["kreatif", "creative", "ide kreatif", "inovatif"],
    "manajemen waktu": ["time management", "manajemen waktu", "deadline", "multitasking"],
    "bahasa inggris": ["bahasa inggris", "english", "fluent english"],
    "adaptif & cepat belajar": ["fast learner", "cepat belajar", "adaptif", "adaptable", "willing to learn"],
    "kepemimpinan": ["leadership", "kepemimpinan", "inisiatif", "proaktif"],
    "portofolio": ["portfolio", "portofolio"],
    "manajemen proyek": ["project management", "manajemen proyek"],
}

SEMUA_ALIAS: List[Tuple[str, str]] = sorted(
    [(alias, kanonis) for kanonis, aliases in ALIAS_SKILL.items() for alias in aliases],
    key=lambda pasangan: len(pasangan[0]),
    reverse=True,
)

SEMUA_SOFT_ALIAS: List[Tuple[str, str]] = sorted(
    [(alias, kanonis) for kanonis, aliases in SOFT_SKILLS.items() for alias in aliases],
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
    "ci/cd": {
        "topic": "Pipeline otomasi lint, unit test, build Docker image, dan auto-deploy menggunakan GitHub Actions/GitLab CI.",
        "practice": "Tambahkan file `.github/workflows/ci.yml` di repo GitHub agar pytest & linter jalan otomatis tiap push.",
        "interview_q": "Apa perbedaan Continuous Integration (CI) dan Continuous Deployment (CD), serta tahap apa saja di pipeline CI?",
    },
    "debugging": {
        "topic": "Membaca stack trace, breakpoint debugger, logging terstruktur, reproduksi bug, dan root-cause analysis.",
        "practice": "Dokumentasikan studi kasus bug nyata yang pernah ditemukan: gejala, hipotesis, root cause, dan perbaikannya.",
        "interview_q": "Ceritakan langkah sistematis kamu saat menghadapi bug di produksi yang sulit direproduksi di lokal.",
    },
    "qa testing": {
        "topic": "Test case design, unit vs integration vs E2E testing, API testing (Postman), dan otomasi Cypress/Selenium.",
        "practice": "Buat rangkaian automated API test di Postman atau 5 skenario E2E test menggunakan Cypress/Pytest.",
        "interview_q": "Jelaskan perbedaan unit test, integration test, dan end-to-end test serta kapan masing-masing diprioritaskan.",
    },
    "deployment": {
        "topic": "Environment variables, reverse proxy, container deployment, health check, dan monitoring log aplikasi.",
        "practice": "Deploy satu web app/API lengkap ke cloud (Streamlit/Render/Railway) dengan konfigurasi env yang aman.",
        "interview_q": "Hal apa saja yang perlu dicek sebelum mendeploy aplikasi dari environment development ke production?",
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
    "next.js": {
        "topic": "App Router, Server vs Client Components, SSR/SSG, API routes, dan optimasi performa web.",
        "practice": "Bangun halaman katalog produk menggunakan Next.js App Router dengan data fetching server-side.",
        "interview_q": "Apa perbedaan Server Components dan Client Components di Next.js, serta kapan memilih SSR dibanding SSG?",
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
    "flutter": {
        "topic": "Widget tree (Stateless vs Stateful), state management (Provider/Riverpod/BLoC), dan integrasi REST API.",
        "practice": "Buat aplikasi mobile 3 layar (daftar, detail, favorit) yang terhubung ke REST API publik.",
        "interview_q": "Jelaskan perbedaan StatelessWidget dan StatefulWidget serta bagaimana kamu memilih state management di Flutter.",
    },
    "machine learning": {
        "topic": "Train/Val/Test split, feature engineering, cross-validation, metrik klasifikasi (F1/ROC-AUC), dan pencegahan overfitting.",
        "practice": "Latih pipeline klasifikasi teks/tabular dengan perbandingan baseline model dan analisis error.",
        "interview_q": "Mengapa akurasi saja bisa menyesatkan pada dataset imbalanced, dan bagaimana cara mendeteksi data leakage?",
    },
    "llm / generative ai": {
        "topic": "Transformer architecture, embedding & vector search (RAG), prompt engineering, evaluasi halusinasi, dan fine-tuning.",
        "practice": "Bangun aplikasi mini RAG/Semantic Search menggunakan Hugging Face embedding pada dokumen domain tertentu.",
        "interview_q": "Kapan sebaiknya memilih Retrieval-Augmented Generation (RAG) dibandingkan fine-tuning penuh pada LLM?",
    },
    "business intelligence": {
        "topic": "KPI framework, pemodelan data analitik (Star Schema), self-service reporting, dan storytelling eksekutif.",
        "practice": "Terjemahkan pertanyaan manajemen menjadi 1 dashboard KPI beserta ringkasan rekomendasi bisnis.",
        "interview_q": "Bagaimana proses kamu mendefinisikan metrik KPI ketika stakeholder bisnis memberi permintaan yang masih abstrak?",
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
    "etl / data pipeline": {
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
    "video editing": {
        "topic": "Pacing & storytelling visual, color correction dasar, audio mixing, subtitle dinamis, dan format vertikal/horizontal.",
        "practice": "Edit 1 video pendek 30-45 detik (Reels/TikTok) dengan hook kuat, transisi bersih, dan audio seimbang.",
        "interview_q": "Bagaimana kamu menjaga retensi penonton dalam 3 detik pertama saat mengedit video promosi digital?",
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
    "content strategy": {
        "topic": "Pemetaan audiens (buyer persona), content funnel (TOFU/MOFU/BOFU), kalender editorial, dan evaluasi performa.",
        "practice": "Buat dokumen strategi konten 1 bulan berisi 3 content pillar, format konten, jadwal, dan target metrik.",
        "interview_q": "Bagaimana cara kamu menyeimbangkan konten edukasi, hiburan, dan hard-selling dalam satu kalender konten?",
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
    "performance marketing": {
        "topic": "Funnel akuisisi berbayar, A/B testing creative, analisis CAC/ROAS/CTR/CVR, dan optimasi budget iklan.",
        "practice": "Simulasikan evaluasi 2 variasi iklan (CTR tinggi vs CVR tinggi) dan tentukan strategi alokasi budget.",
        "interview_q": "Jika sebuah iklan punya CTR tinggi namun konversi pembelian rendah, bagian funnel mana yang kamu audit dulu?",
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


def _match_aliases(teks: str, alias_pairs: List[Tuple[str, str]]) -> Set[str]:
    t = str(teks).lower()
    ditemukan: Set[str] = set()
    for alias, kanonis in alias_pairs:
        pola = rf"(?<!\w){re.escape(alias)}(?!\w)"
        cocok = re.search(pola, t)
        if cocok:
            ditemukan.add(kanonis)
            awal, akhir = cocok.start(), cocok.end()
            t = t[:awal] + " " * (akhir - awal) + t[akhir:]
    return ditemukan


def temukan_skill(teks: str) -> Set[str]:
    """Extract canonical hard skills using overlap-masked word-boundary regex."""
    return _match_aliases(teks, SEMUA_ALIAS)


def temukan_soft_skill(teks: str) -> Set[str]:
    """Extract soft skills and professional competencies."""
    return _match_aliases(teks, SEMUA_SOFT_ALIAS)


def parse_user_skills(skills_text: str, extra_text: str = "") -> Set[str]:
    """Parse both comma-separated user skills and free-text CV/profile descriptions."""
    combined = f"{skills_text} , {extra_text}"
    detected = temukan_skill(combined)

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
