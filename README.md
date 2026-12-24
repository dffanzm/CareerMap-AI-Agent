# CareerMap AI Agent

**Implementasi NLP Agent Berbasis Pre-trained Transformer Hugging Face untuk Analisis Kesiapan Karier & Rekomendasi Lowongan Teknologi Indonesia**

Asesmen CPMK0503 (UAS) — Mata Kuliah Natural Language Processing (NLP), Semester 7.

| Identitas | Keterangan |
| :--- | :--- |
| **Nama** | Daffa Najmudin Hanif |
| **NIM** | 1237050114 |
| **Kelas** | A |
| **Mata Kuliah** | Natural Language Processing (NLP) — Semester 7 |
| **Deployment** | Streamlit Community Cloud (100% Hugging Face Pre-trained, tanpa API Key eksternal) |

---

## Ringkasan Produk

**CareerMap AI Agent** adalah produk NLP Agent interaktif berbahasa Indonesia yang membantu mahasiswa dan *fresh graduate* menavigasi karier di 4 domain utama teknologi:

1. **`software_dev`** — Frontend, Backend, Fullstack, Mobile (Android/iOS/Flutter), QA Software, DevOps.
2. **`data_ai`** — Data Analyst, Data Scientist, Data Engineer, BI, Machine Learning & AI Engineer.
3. **`desain`** — Desain Grafis, Visual Branding, Ilustrasi, Motion Graphic, UI/UX & Product Design.
4. **`digital_marketing`** — Social Media, SEO/SEM, Performance Ads, Copywriting, Content Strategy.

### Arsitektur NLP Agent (Perception -> Reasoning -> Retrieval -> Action)

```text
Input User (Profil / Upload CV PDF / Deskripsi Lowongan / Chat Bahasa Alami)
                                   |
                                   v
  1. PERCEPTION  -> WordPiece Tokenizer (indobenchmark/indobert-base-p1)
                 -> Dual Domain Classifier:
                    - Pre-trained Indonesian Transformer (LazarusNLP/all-indo-e5-small-v4)
                    - Supervised TF-IDF + Calibrated LinearSVC
                                   |
                                   v
  2. REASONING   -> Overlap-Masked Skill Extractor (80+ hard skills & aliases)
                 -> Market-Weighted Skill Gap Analysis vs 777 lowongan riil Indonesia
                                   |
                                   v
  3. RETRIEVAL   -> Hybrid Semantic + Lexical Cosine Search (Indo-E5 + TF-IDF)
                 -> Top-5 lowongan asli dari Glints, Loker.id, & Kalibrr lengkap dengan URL
                                   |
                                   v
  4. ACTION      -> Roadmap Pembelajaran Adaptif 4 Minggu berbasis prioritas pasar
                 -> Draf Cover Letter Formal Bahasa Indonesia (siap sunting & unduh .txt)
                 -> Simulasi Pertanyaan Wawancara Teknis & Interactive Multi-Turn Agent Chat
```

---

## Sumber Pre-trained Model & Paper Acuan

Aplikasi ini berjalan sepenuhnya menggunakan model terbuka dari Hugging Face Hub tanpa memerlukan API key berbayar:

1. **WordPiece Tokenizer**: [`indobenchmark/indobert-base-p1`](https://huggingface.co/indobenchmark/indobert-base-p1) — Tokenizer WordPiece (30.521 vocab) untuk pemecahan subword (`##`) dan inspeksi tokenisasi teks Indonesia.
2. **Indonesian Semantic Transformer**: [`LazarusNLP/all-indo-e5-small-v4`](https://huggingface.co/LazarusNLP/all-indo-e5-small-v4) — Pre-trained Transformer 384-dimensi berformat `safetensors` yang dioptimasi khusus untuk representasi semantik dan *retrieval* bahasa Indonesia.

Empat paper ilmiah acuan tersimpan langsung pada direktori [`paper/`](paper/README.md):
- Wilie et al. (AACL-IJCNLP 2020) — *IndoNLU: Benchmark and Resources for Evaluating Indonesian NLU* ([arXiv:2009.05387](https://arxiv.org/abs/2009.05387))
- Devlin et al. (NAACL-HLT 2019) — *BERT: Pre-training of Deep Bidirectional Transformers* ([arXiv:1810.04805](https://arxiv.org/abs/1810.04805))
- Vaswani et al. (NeurIPS 2017) — *Attention Is All You Need* ([arXiv:1706.03762](https://arxiv.org/abs/1706.03762))
- Koto et al. (COLING 2020) — *IndoLEM and IndoBERT* ([arXiv:2011.00677](https://arxiv.org/abs/2011.00677))

---

## Hasil Evaluasi Model (Unseen Test Set — 117 Lowongan)

Seluruh model dievaluasi secara setara pada kolom **`description` saja** (tanpa *title leakage*) pada pembagian terstratifikasi 70/15/15 (`Train: 543`, `Val: 117`, `Test: 117`) dari **777 lowongan bersih** (dikurasi dari 843 data mentah hasil web scraping Glints, Loker.id, dan Kalibrr):

| Model | Pendekatan | Val Accuracy | Test Accuracy | Test Macro F1 | Status di App |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **Pre-trained Indo-E5 + LogReg** | Hugging Face Transformer (`all-indo-e5-small-v4`) | **99.15%** | **97.44%** | **96.77%** | Aktif (Ensemble + Retrieval) |
| **TF-IDF + LinearSVC** | Supervised ML (Notebook UAS) | 96.58% | 95.73% | 94.98% | Aktif (Ensemble + Lexical) |
| **FastText Pretrained + BiLSTM** | Deep Learning (Notebook UAS) | 98.29% | 94.87% | 93.83% | Benchmark Eksperimen |
| **Embedding Scratch + BiLSTM** | Deep Learning Ablation (Notebook UAS) | 94.02% | 92.31% | 90.96% | Benchmark Eksperimen |

---

## Struktur Repositori

```text
CareerMap-AI-Agent/
├── app.py                        # Aplikasi Streamlit multi-halaman (entrypoint utama)
├── train_export.py               # Pipeline kurasi 843 -> 777 data, training, & export artifacts
├── requirements.txt              # Dependensi ringan CPU-only untuk Streamlit Community Cloud
├── .streamlit/config.toml        # Konfigurasi tema bersih Streamlit
├── src/
│   ├── __init__.py               # Konstanta domain & identifier model Hugging Face
│   ├── preprocessing.py          # 5 tahap text preprocessing + whitelist KEEP (sesuai notebook)
│   ├── skills.py                 # Overlap-masked regex skill extractor & learning knowledge base
│   ├── cv_parser.py              # Ekstraktor teks CV berformat PDF / TXT
│   ├── predictor.py              # Loader TF-IDF+SVM, WordPiece IndoBERT, & Indo-E5 retriever
│   └── agent.py                  # Autonomous CareerMapAgent (Tool Trace + Interactive Chat)
├── artifacts/                    # Artifact ringan (~5.5 MB total) untuk booting cepat di Cloud
│   ├── dataset_clean.csv         # 777 lowongan bersih lengkap dengan URL asli
│   ├── tfidf_svm.joblib          # Model TF-IDF + Calibrated LinearSVC
│   ├── indobert_clf.joblib       # Classification head di atas embedding Indo-E5
│   ├── job_embeddings.npy        # Pre-computed embedding 777 lowongan (777 x 384)
│   ├── job_tfidf.npz             # Matriks sparse TF-IDF 777 lowongan
│   ├── market_stats.json         # Statistik pasar skill & hasil benchmark evaluasi
│   └── stopwords.json            # Cache stopword Indonesia + Inggris (minus whitelist KEEP)
├── data/                         # Dataset mentah hasil scraping (843 baris + raw JSONL)
├── scraping/                     # Bukti & kode sumber pipeline web scraping (Glints, Loker.id, Kalibrr)
├── notebooks/                    # Notebook eksperimen Colab (UAS & UTS)
└── paper/                        # 4 paper PDF ilmiah acuan + sitasi BibTeX
```

---

## Cara Menjalankan di Lokal

```bash
# 1. Buat dan aktifkan virtual environment (Python 3.11 direkomendasikan)
python -m venv .venv
.venv\Scripts\activate      # Windows
# source .venv/bin/activate # Linux / macOS

# 2. Instal dependensi
pip install -r requirements.txt

# 3. (Opsional) Jalankan ulang pipeline training & export artifacts
python train_export.py

# 4. Jalankan aplikasi Streamlit
streamlit run app.py
```

---

## Cara Deploy ke Streamlit Community Cloud

1. Pastikan seluruh kode dan folder `artifacts/` sudah ter-push ke repositori GitHub `https://github.com/dffanzm/CareerMap-AI-Agent.git` pada branch `main`.
2. Buka [share.streamlit.io](https://share.streamlit.io) dan login dengan akun GitHub.
3. Klik **Create app** -> **Deploy a public app from GitHub**.
4. Isi konfigurasi berikut:
   - **Repository**: `dffanzm/CareerMap-AI-Agent`
   - **Branch**: `main`
   - **Main file path**: `app.py`
   - **Advanced settings -> Python version**: `3.11`
5. Klik **Deploy**. Tidak diperlukan konfigurasi API key/secrets apa pun karena seluruh model dimuat langsung dari Hugging Face Hub.
