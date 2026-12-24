"""CareerMap AI Agent — Core NLP & Agentic modules."""

DOMAIN_LABELS = ["data_ai", "desain", "digital_marketing", "software_dev"]

DOMAIN_DISPLAY = {
    "software_dev": "Software Development",
    "data_ai": "Data & AI",
    "desain": "Desain (Grafis & UI/UX)",
    "digital_marketing": "Digital Marketing",
}

DOMAIN_DESCRIPTIONS = {
    "software_dev": "Pengembangan web (Frontend, Backend, Fullstack), mobile (Android/iOS/Flutter), QA Software, dan DevOps.",
    "data_ai": "Data Analysis, Data Science, Data Engineering, Business Intelligence, dan Machine Learning / AI Engineering.",
    "desain": "Desain Grafis, Visual Branding, Ilustrasi, Motion Graphic, serta UI/UX & Product Design.",
    "digital_marketing": "Social Media Management, SEO/SEM, Performance Ads, Copywriting, dan Content & Campaign Strategy.",
}

INDOBERT_TOKENIZER_ID = "indobenchmark/indobert-base-p1"
INDOBERT_ENCODER_ID = "LazarusNLP/all-indo-e5-small-v4"
