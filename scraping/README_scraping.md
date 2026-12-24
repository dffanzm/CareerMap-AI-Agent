# Pengembangan Dataset Lowongan Kerja Bidang Teknologi Berbahasa Indonesia untuk Klasifikasi Teks Multi-Kelas (NLP)

> **Tugas Besar Natural Language Processing (NLP) — Semester 7**  
> Proyek *web scraping*, kurasi, dan pelabelan otomatis dataset teks lowongan magang & *entry-level* teknologi berbahasa Indonesia untuk klasifikasi multi-domain.

### 👤 Identitas Mahasiswa
| Data | Keterangan |
| :--- | :--- |
| **Nama** | **Daffa Najmudin Hanif** |
| **NIM** | **1237050114** |
| **Kelas** | **A** |
| **Mata Kuliah** | **Natural Language Processing (NLP)** |
| **Semester** | **7** |

---

## 📌 Ringkasan Proyek

Dataset ini dirancang khusus untuk melatih dan mengevaluasi model NLP dalam mengklasifikasikan lowongan pekerjaan teknologi ke dalam 6 domain spesifik. Seluruh data dikumpulkan secara legal dan etis dari portal lowongan kerja terkemuka di Indonesia (**Glints**, **Loker.id**, dan **Kalibrr**) dengan delay rate-limiting yang aman dan tanpa bypass ilegal.

Teks deskripsi (`description`) dan kualifikasi (`qualifications`) disimpan **dalam kondisi teks mentah asli (unprocessed raw text)** tanpa *case-folding*, *stopword removal*, atau *stemming*, sehingga kebebasan eksplorasi preprocessing dan tokenisasi sepenuhnya dapat dilakukan pada tahap eksperimen di Google Colab.

---

## 📊 Statistik Dataset Final (`data/dataset_raw.csv`)

- **Total Baris Bersih:** `843 baris`
- **Deduplikasi:** URL unik 100% (tidak ada duplikasi lowongan)
- **Kelengkapan Teks:** `100%` baris memiliki judul (`title`) dan deskripsi (`description`) lengkap.

### 1. Distribusi per Sumber Portal
| Portal Sumber | Jumlah Lowongan | Tipe Lowongan |
| :--- | :---: | :--- |
| **Glints** | 792 | Lowongan Magang Resmi (`INTERNSHIP`) + Entry-Level/Junior (0–1 Tahun) |
| **Loker.id** | 49 | Kategori Magang Resmi + Pencarian Spesifik Bidang Teknologi |
| **Kalibrr** | 2 | Lowongan Magang Tech Terfilter |
| **Total** | **843** | |

### 2. Distribusi per Label Kategori
| Label | Jumlah | Keterangan & Contoh Peran |
| :--- | :---: | :--- |
| `web_dev` | 264 | Frontend, Backend, Fullstack Developer, QA Tester, DevOps Engineer |
| `digital_marketing` | 208 | Digital Marketing, SEO Specialist, Social Media Specialist, Copywriter |
| `desain_grafis` | 150 | Graphic Designer, Visual Designer, Illustrator, Motion Graphic Artist |
| `data_ai` | 101 | Data Analyst, Data Scientist, Data Engineer, Machine Learning / AI Engineer |
| `mobile_dev` | 56 | Android Developer, iOS Developer, Flutter Developer, React Native Dev |
| `ui_ux` | 46 | UI/UX Designer, Product Designer (Digital), UX Researcher |
| `needs_review` | 17 | Judul *hybrid* / multi-disiplin (misal: *Fullstack & Mobile Developer*) |
| **Total** | **843** | |

---

## 📋 Skema Data (`data/dataset_raw.csv`)

File final diekspor tepat dalam **6 kolom utama**:

| Nama Kolom | Tipe Data | Deskripsi |
| :--- | :--- | :--- |
| `title` | `string` | Judul lowongan pekerjaan asli dari situs sumber. |
| `description` | `string` | Isi lengkap deskripsi pekerjaan, tanggung jawab, dan persyaratan (mentah). |
| `qualifications` | `string` | Kualifikasi eksplisit atau daftar tag skill (jika disediakan terpisah oleh portal). |
| `label` | `string` | Kategori domain hasil klasifikasi berbasis aturan judul terpusat. |
| `source` | `string` | Asal portal lowongan (`glints`, `lokerid`, `kalibrr`). |
| `url` | `string` | Tautan langsung (*permalink*) unik menuju lowongan pekerjaan asli. |

---

## ⚙️ Arsitektur & Teknologi Scraping

Proyek ini dibangun menggunakan Python dengan pendekatan modular:

```
c:/Semester 7/NLP/
├── data/
│   ├── raw/                      # Data mentah per portal dalam format .jsonl
│   │   ├── glints.jsonl          # Raw data Glints
│   │   ├── lokerid.jsonl         # Raw data Loker.id
│   │   └── kalibrr.jsonl         # Raw data Kalibrr
│   └── dataset_raw.csv           # DATASET FINAL (Merged & Curated)
├── scrapers/
│   ├── base.py                   # Base class scraper & rate-limiter helper
│   ├── glints.py                 # Scraper Glints jalur magang resmi (INTERNSHIP)
│   ├── glints_entry_level.py     # Scraper Glints jalur entry-level & junior tech
│   ├── lokerid.py                # Scraper Loker.id (Requests + JSON-LD Parser)
│   └── kalibrr.py                # Scraper Kalibrr (REST API Client)
├── config.py                     # Konfigurasi keyword domain & parameter scraper
├── labeling.py                   # Aturan pelabelan terpusat (RegEx rule-based)
├── merge.py                      # Skrip penggabungan, dedup, filtering, & export CSV
├── monitor.py                    # Real-time monitoring jumlah baris & label
├── requirements.txt              # Daftar dependensi Python
└── README.md                     # Dokumentasi proyek
```

### Metode Scraping per Portal:
1. **Glints ([`scrapers/glints.py`](file:///c:/Semester%207/NLP/scrapers/glints.py), [`scrapers/glints_entry_level.py`](file:///c:/Semester%207/NLP/scrapers/glints_entry_level.py)):**
   - Menggunakan **Playwright (Chromium Headless)** untuk inisialisasi sesi resmi tanpa bot-blocking.
   - Mengakses endpoint GraphQL internal `searchJobsV3` (`page=1`, `pageSize=30`) dari dalam browser context.
   - Mengambil isi deskripsi lengkap via REST API `GET /api/v2-alc/job/<id>` dan mengekstrak blok DraftJS `descriptionJsonString`.
2. **Loker.id ([`scrapers/lokerid.py`](file:///c:/Semester%207/NLP/scrapers/lokerid.py)):**
   - Menggunakan **`requests` + `BeautifulSoup4`**.
   - Melakukan evaluasi judul pada kartu listing sebelum mendownload halaman detail (menghemat ~90% bandwidth dan request).
   - Mengekstrak data terstruktur **JSON-LD** (`<script type="application/ld+json">`) untuk deskripsi yang rapi dan bersih.
3. **Kalibrr ([`scrapers/kalibrr.py`](file:///c:/Semester%207/NLP/scrapers/kalibrr.py)):**
   - Menggunakan **`requests`** langsung ke endpoint REST API publik `/api/job_board/search`.

---

## 🏷️ Logika Pelabelan Terpusat (`labeling.py`)

Pelabelan tidak mengandalkan keyword pencarian (yang sering menghasilkan *false positive*), melainkan ditentukan secara terpusat dari judul lowongan (`title`) dengan aturan ketat:

1. **Prioritas Kata "Designer":**
   - Mengandung `ui`, `ux`, `product`, `web`, `app`, `figma`, `interaction` $\rightarrow$ `ui_ux`.
   - Mengandung `graphic`, `visual`, `creative`, `social media`, `content`, `illustrator`, `motion`, `video`, `3d` $\rightarrow$ `desain_grafis`.
2. **Penyaringan Peran Non-IT & Fisik (Negative Filtering):**
   - Menolak peran administrasi/umum: `admin, data entry, accounting, tax, finance, hr, legal, customer service, sales, purchasing`.
   - Menolak peran logistik/lapangan: `driver, supir, kurir, security, ob, cleaning, spg, kasir, barista`.
   - Menolak peran teknisi mekanik/pabrik: `teknisi, technician, dokter, crew, rider, mekanik, cnc, mesin, milling, pabrik, manufaktur, qc produksi`.
   - Menolak desainer fisik: `packaging, kemasan, bags, tas, furniture, mebel, interior, fashion`.
3. **Pengetatan `mobile_dev`:**
   - Framework spesifik (`android`, `ios`, `flutter`, `react native`, `kotlin`, `swift`) langsung masuk `mobile_dev`.
   - Kata `mobile` wajib berdampingan dengan kata `developer, engineer, programmer, app, software` agar tidak menjaring peran non-software (seperti *teknisi mobile* atau *dokter mobile*).
4. **Pencegahan Ambiguitas `web_dev`:**
   - Kata generik `programmer, developer, software engineer, qa, tester` dimasukkan ke `web_dev` jika dan hanya jika tidak mengandung spesifik `mobile` atau `data`.
   - Pola React disesuaikan agar `React Native` tidak tertukar dengan `ReactJS` web.
5. **Multi-Label Detection (`needs_review`):**
   - Jika suatu judul memenuhi lebih dari satu domain (misalnya `Junior Frontend Mobile Developer` atau `Full Stack Developer & UI/UX`), scraper **tidak menebak**, melainkan menandainya sebagai `needs_review` untuk dikurasi secara manual.

---

## 🚀 Panduan Menjalankan

### 1. Prasyarat Sistem
Pastikan Python 3.10+ sudah terinstal di komputer Anda.

### 2. Instalasi Dependensi
```bash
# Clone repository atau buka folder proyek
cd "c:/Semester 7/NLP"

# Buat virtual environment (opsional tapi disarankan)
python -m venv venv
venv\Scripts\activate

# Install pustaka yang diperlukan
pip install -r requirements.txt

# Install browser engine untuk Playwright
playwright install chromium
```

### 3. Menjalankan Scraper
```bash
# 1. Jalankan scraper Glints (magang resmi)
python scrapers/glints.py

# 2. Jalankan scraper Glints (entry-level & junior 0-1 tahun)
python scrapers/glints_entry_level.py

# 3. Jalankan scraper Loker.id
python scrapers/lokerid.py
```

### 4. Memantau Progres Scrape
```bash
python monitor.py
```

### 5. Menggabungkan & Mengekspor Dataset Final
```bash
python merge.py
```
Perintah ini akan membaca semua file di `data/raw/*.jsonl`, melakukan deduplikasi URL, menerapkan aturan `labeling.py`, dan menghasilkan file siap pakai di [`data/dataset_raw.csv`](file:///c:/Semester%207/NLP/data/dataset_raw.csv).

---

## 💡 Contoh Penggunaan di Google Colab / Notebook

Setelah mengunggah `dataset_raw.csv` ke Google Drive / Google Colab:

```python
import pandas as pd

# Load dataset
df = pd.read_csv("dataset_raw.csv")

print("Dimensi dataset:", df.shape)
print("\nDistribusi Label:")
print(df["label"].value_counts())

# Contoh membuang baris needs_review untuk baseline modeling 6 kelas
df_clean = df[df["label"] != "needs_review"].dropna(subset=["description"])
print("\nDataset siap latih:", df_clean.shape)

# Tampilkan contoh 1 baris
sample = df_clean.iloc[0]
print(f"\n[Judul] {sample['title']} | [Label] {sample['label']}")
print(f"[Deskripsi Snippet]\n{sample['description'][:300]}...")
```

---

## 🛡️ Etika & Kepatuhan Scraping
1. **Polite Request Delays:** Menggunakan jeda acak 2 hingga 5 detik per panggilan agar tidak menimbulkan beban (*denial of service*) pada server penyedia kerja.
2. **Tanpa Bypassing Captcha / Token Ilegal:** Hanya membaca data yang disajikan secara terbuka untuk umum melalui antarmuka web dan API publik.
3. **Penggunaan Non-Komersial:** Data ini dihimpun murni untuk kepentingan pendidikan, penelitian akademik, dan tugas besar pembelajaran mesin / NLP.
