# PLAN: Scraping Dataset Lowongan Magang (CareerMap)

Tugas Besar NLP 2026 - Agentic Campus
**Scope dokumen ini: HANYA scraping.** Cleaning teks, pre-processing, balancing, split, dan modeling dikerjakan di Google Colab (tahap berikutnya).

---

## 1. Tujuan & Output

**Tujuan:** ngumpulin lowongan magang sebanyak dan sebersih mungkin dari beberapa situs, dengan label awal dari keyword/kategori situs.

**Output tahap ini (yang diupload ke Colab):**

| File | Isi |
|---|---|
| `data/raw/<source>.jsonl` | Hasil scrape mentah per situs (jangan diedit) |
| `data/dataset_raw.csv` | Gabungan semua situs + dedup URL |
| `scrape_log.txt` | Catatan jumlah per situs/label (bahan laporan) |

**Target:**
- [ ] >= 2000 lowongan unik mentah (biar sisa 1500+ setelah cleaning di Colab)
- [ ] >= 2 situs berbeda
- [ ] Tiap label >= 300 baris mentah (6 label)
- [ ] Kolom `title` dan `description` terisi >= 95%

---

## 2. Label Awal

| Label | Contoh judul |
|---|---|
| `web_dev` | Frontend/Backend/Fullstack Intern |
| `mobile_dev` | Android/iOS/Flutter Intern |
| `data_ai` | Data Analyst/Scientist/ML Intern |
| `ui_ux` | UI/UX Designer Intern |
| `digital_marketing` | Digital Marketing, SEO, Social Media Intern |
| `desain_grafis` | Graphic/Visual Designer, Video Editor Intern |

Label di tahap ini = **bidang dari keyword yang dipakai nyari** (`label_source = keyword_query`) atau kategori situs kalau ada. Validasi dan perapihan label dilakukan di Colab.

---

## 3. Struktur Folder

```
careermap/
├── plan.md
├── requirements.txt
├── config.py
├── scrapers/
│   ├── base.py
│   ├── glints.py
│   ├── kalibrr.py
│   └── jobstreet.py
├── merge.py
├── monitor.py
└── data/
    ├── raw/
    └── dataset_raw.csv
```

`requirements.txt`
```
requests
beautifulsoup4
lxml
playwright
pandas
tqdm
```
Setup: `pip install -r requirements.txt && playwright install chromium`

**Jalankan scraping di laptop sendiri, bukan Colab.** IP datacenter Colab lebih sering diblok situs. Hasil `dataset_raw.csv` baru diupload ke Colab.

---

## 4. Skema Data

| Kolom | Keterangan |
|---|---|
| `id` | hash dari url |
| `source` | glints / kalibrr / jobstreet |
| `url` | link lowongan |
| `title` | judul |
| `company` | perusahaan |
| `location` | kota |
| `description` | deskripsi pekerjaan |
| `qualifications` | persyaratan (kosongin kalau gak terpisah) |
| `category_raw` | kategori asli situs (kalau ada) |
| `search_keyword` | keyword yang nemu lowongan ini |
| `label` | label awal dari keyword |
| `label_source` | `keyword_query` atau `site_category` |
| `scraped_at` | timestamp ISO |

Tips: kalau situs gak misahin deskripsi dan kualifikasi, taruh semuanya di `description`, kolom lain kosong. Jangan buang waktu mecah-mecah.

---

## 5. Keyword Pencarian

Taruh di `config.py`:

```python
KEYWORDS = {
    "web_dev": [
        "frontend developer intern", "frontend developer magang", "front end intern",
        "backend developer intern", "backend developer magang", "back end intern",
        "fullstack developer intern", "fullstack developer magang", "full stack magang",
        "web developer intern", "web developer magang", "programmer magang",
        "software engineer intern", "software developer magang",
        "laravel developer intern", "php developer magang", "react developer intern",
        "reactjs magang", "vue developer intern", "nextjs intern",
        "nodejs developer intern", "javascript developer magang", "typescript intern",
        "golang intern", "java developer intern", "spring boot intern",
        ".net developer intern", "django developer intern", "wordpress developer magang",
        "api developer intern", "qa engineer intern", "software tester magang",
        "devops intern", "web programmer magang",
    ],
    "mobile_dev": [
        "android developer intern", "android developer magang", "kotlin developer intern",
        "ios developer intern", "ios developer magang", "swift developer intern",
        "flutter developer intern", "flutter developer magang", "dart developer intern",
        "react native intern", "react native magang", "mobile developer intern",
        "mobile developer magang", "mobile app developer magang", "mobile engineer intern",
        "android programmer magang", "mobile application intern",
    ],
    "data_ai": [
        "data analyst intern", "data analyst magang", "data analis magang",
        "data scientist intern", "data scientist magang", "data engineer intern",
        "data engineer magang", "machine learning intern", "machine learning magang",
        "ai engineer intern", "artificial intelligence magang", "deep learning intern",
        "nlp intern", "computer vision intern", "business intelligence intern",
        "business intelligence magang", "bi analyst intern", "data visualization magang",
        "power bi intern", "tableau intern", "sql analyst magang",
        "business analyst intern", "data analytics magang", "research analyst intern",
        "mlops intern", "data science internship", "python data magang",
        "statistician intern", "big data intern",
    ],
    "ui_ux": [
        "ui ux designer intern", "ui ux designer magang", "ui/ux magang",
        "ui designer intern", "ui designer magang", "ux designer intern",
        "ux designer magang", "ux researcher intern", "ux researcher magang",
        "ux writer intern", "product designer intern", "product designer magang",
        "interaction designer intern", "web designer magang", "app designer intern",
        "figma designer magang", "user experience intern", "user interface magang",
        "ux research magang", "design system intern", "usability intern",
        "wireframe designer magang", "digital product designer intern",
    ],
    "digital_marketing": [
        "digital marketing intern", "digital marketing magang", "digital marketer magang",
        "social media specialist intern", "social media specialist magang",
        "social media admin magang", "social media intern", "seo specialist intern",
        "seo intern", "seo magang", "sem intern", "content marketing intern",
        "content marketing magang", "content writer intern", "content writer magang",
        "copywriter intern", "copywriter magang", "performance marketing intern",
        "meta ads specialist magang", "google ads intern", "marketing intern",
        "marketing magang", "brand marketing intern", "growth marketing intern",
        "email marketing intern", "influencer marketing magang", "community manager intern",
        "marketing communication magang", "digital campaign intern", "e-commerce marketing magang",
        "marketplace specialist magang", "public relations intern",
    ],
    "desain_grafis": [
        "graphic designer intern", "graphic designer magang", "desain grafis magang",
        "desainer grafis magang", "graphic design internship", "visual designer intern",
        "visual designer magang", "video editor intern", "video editor magang",
        "motion graphic intern", "motion designer magang", "content creator intern",
        "content creator magang", "content designer intern", "social media designer magang",
        "creative designer intern", "creative intern", "brand designer intern",
        "illustrator intern", "ilustrator magang", "photographer magang",
        "videographer magang", "multimedia designer intern", "packaging designer magang",
        "layout designer magang", "canva designer magang", "digital artist intern",
        "animator intern", "3d artist intern", "desain visual magang",
    ],
}

MAX_PAGES = 5            # halaman per keyword
DELAY_RANGE = (2, 5)     # detik, acak antar request
```

~170 keyword, banyak yang hasilnya tumpang tindih, jadi dedup URL wajib.

---

## 6. Strategi Per Situs

### Aturan umum
1. Hanya data publik, tanpa login, jangan ambil data pribadi.
2. Cek `robots.txt` dan ketentuan layanan tiap situs. Kalau scraping dilarang, pindah sumber dan catat di laporan.
3. Delay acak 2-5 detik, 1 request sekali jalan.
4. Simpan mentah per baris ke `.jsonl` (append). Jangan olah apa-apa di tahap ini.
5. Kalau kena blok/captcha 2-3 kali berturut-turut, **stop situs itu dan pindah**. Jangan buang waktu.

### Langkah A: Recon (15-30 menit per situs)
1. Buka halaman pencarian lowongan, cari satu keyword.
2. DevTools > Network > filter `Fetch/XHR`. Cari request yang balikin **JSON daftar lowongan**.
3. Kalau ketemu endpoint JSON: pakai `requests` biasa. Paling gampang dan stabil.
4. Kalau gak ketemu: pakai Playwright (render JS).
5. Catat: URL, parameter keyword & halaman, field JSON/selector untuk tiap kolom.

### Langkah B: Pilot
- Ambil 20 lowongan, cek semua kolom, pastikan deskripsi lengkap (gak kepotong "baca selengkapnya").

### Langkah C: Scrape penuh
- Loop keyword x halaman, skip URL yang sudah ada (resume-able).
- Pantau dengan `monitor.py` per beberapa menit.

### Urutan situs
Mulai dari yang paling gampang hasil recon. Perkiraan gua (belum dicek, bisa beda): situs yang punya endpoint JSON publik paling enak. Cek sendiri, jangan percaya tebakan ini.

---

## 7. Kode

> Selector, endpoint, dan nama field di bawah **placeholder**. Isi dari hasil recon.

### `scrapers/base.py`
```python
import json, time, random, hashlib
from pathlib import Path
from datetime import datetime

RAW = Path("data/raw"); RAW.mkdir(parents=True, exist_ok=True)

def sleep_random(lo=2, hi=5):
    time.sleep(random.uniform(lo, hi))

def make_id(url: str) -> str:
    return hashlib.md5(url.encode()).hexdigest()[:12]

def load_seen(path: Path) -> set:
    if not path.exists():
        return set()
    seen = set()
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            seen.add(json.loads(line)["url"])
    return seen

def save_row(path: Path, row: dict):
    row["id"] = make_id(row["url"])
    row["scraped_at"] = datetime.now().isoformat(timespec="seconds")
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")
```

### Versi A: kalau ada endpoint JSON (`scrapers/<situs>.py`)
```python
import requests
from base import RAW, sleep_random, load_seen, save_row
from config import KEYWORDS, MAX_PAGES, DELAY_RANGE

OUT = RAW / "situs1.jsonl"
HEADERS = {"User-Agent": "Mozilla/5.0"}

def scrape():
    seen = load_seen(OUT)
    for label, kws in KEYWORDS.items():
        for kw in kws:
            for page in range(1, MAX_PAGES + 1):
                try:
                    r = requests.get(
                        "<API_URL>",                                   # TODO
                        params={"keyword": kw, "page": page},          # TODO
                        headers=HEADERS, timeout=20,
                    )
                    r.raise_for_status()
                    items = r.json()["<PATH_LIST>"]                    # TODO
                except Exception as e:
                    print("skip:", kw, page, e)
                    break
                if not items:
                    break
                for it in items:
                    url = it["<FIELD_URL>"]                            # TODO
                    if url in seen:
                        continue
                    save_row(OUT, {
                        "source": "situs1",
                        "url": url,
                        "title": it["<FIELD_TITLE>"],                  # TODO
                        "company": it.get("<FIELD_COMPANY>", ""),
                        "location": it.get("<FIELD_LOCATION>", ""),
                        "description": it.get("<FIELD_DESC>", ""),
                        "qualifications": "",
                        "category_raw": it.get("<FIELD_CATEGORY>", ""),
                        "search_keyword": kw,
                        "label": label,
                        "label_source": "keyword_query",
                    })
                    seen.add(url)
                sleep_random(*DELAY_RANGE)

if __name__ == "__main__":
    scrape()
```

Catatan: kalau endpoint list cuma ngasih ringkasan, deskripsi lengkap biasanya ada di endpoint detail per lowongan. Tambah request kedua per lowongan.

### Versi B: kalau butuh Playwright
```python
from playwright.sync_api import sync_playwright
from base import RAW, sleep_random, load_seen, save_row
from config import KEYWORDS, MAX_PAGES, DELAY_RANGE

OUT = RAW / "situs2.jsonl"

def scrape():
    seen = load_seen(OUT)
    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        page = browser.new_page()
        for label, kws in KEYWORDS.items():
            for kw in kws:
                for pg in range(1, MAX_PAGES + 1):
                    try:
                        page.goto(f"<URL_PENCARIAN>?keyword={kw}&page={pg}",   # TODO
                                  wait_until="networkidle", timeout=45000)
                        links = page.eval_on_selector_all(
                            "<SEL_LINK>", "els => els.map(e => e.href)")        # TODO
                    except Exception as e:
                        print("skip list:", kw, pg, e)
                        break
                    if not links:
                        break
                    for link in links:
                        if link in seen:
                            continue
                        try:
                            page.goto(link, wait_until="networkidle", timeout=45000)
                            save_row(OUT, {
                                "source": "situs2",
                                "url": link,
                                "title": page.inner_text("<SEL_TITLE>"),        # TODO
                                "company": page.inner_text("<SEL_COMPANY>"),    # TODO
                                "location": page.inner_text("<SEL_LOC>"),       # TODO
                                "description": page.inner_text("<SEL_DESC>"),   # TODO
                                "qualifications": "",
                                "category_raw": "",
                                "search_keyword": kw,
                                "label": label,
                                "label_source": "keyword_query",
                            })
                            seen.add(link)
                        except Exception as e:
                            print("skip detail:", link, e)
                        sleep_random(*DELAY_RANGE)
        browser.close()

if __name__ == "__main__":
    scrape()
```

Trik hemat waktu di Playwright: daripada parsing HTML, dengerin response JSON yang dipanggil halaman:
```python
def on_response(resp):
    if "<POLA_URL_API>" in resp.url and resp.status == 200:
        data = resp.json()   # simpan data ini
page.on("response", on_response)
```

### `merge.py`
```python
import json, glob
import pandas as pd

rows = []
for f in glob.glob("data/raw/*.jsonl"):
    for line in open(f, encoding="utf-8"):
        if line.strip():
            rows.append(json.loads(line))

df = pd.DataFrame(rows)
before = len(df)
df = df.drop_duplicates(subset="url")
df = df[df["title"].notna() & df["description"].notna()]
df = df[df["description"].str.strip().str.len() > 0]
print(f"{before} -> {len(df)} baris")
print(df["source"].value_counts())
print(df["label"].value_counts())
df.to_csv("data/dataset_raw.csv", index=False, encoding="utf-8")
```

Catatan: satu URL bisa ketemu dari keyword label berbeda. `drop_duplicates` ngambil yang pertama muncul. Biarin, label dibereskan di Colab.

### `monitor.py`
```python
import json, glob
from collections import Counter

c_src, c_lab = Counter(), Counter()
for f in glob.glob("data/raw/*.jsonl"):
    for line in open(f, encoding="utf-8"):
        if line.strip():
            r = json.loads(line)
            c_src[r["source"]] += 1
            c_lab[r["label"]] += 1
print("per situs :", dict(c_src))
print("per label :", dict(c_lab))
print("total     :", sum(c_src.values()))
```

Jalanin `python monitor.py` tiap 10-15 menit. Kalau satu label ketinggalan jauh, tambah keyword buat label itu.

---

## 8. Cek Kualitas Cepat (sebelum upload ke Colab)

Cuma sanity check, bukan cleaning:
- [ ] Buka 10 baris acak di CSV: kolom terisi, deskripsi utuh
- [ ] Gak ada baris yang isinya pesan error/captcha ("Access denied", "Just a moment", dll.)
- [ ] Panjang deskripsi masuk akal (bukan 1 kalimat doang)
- [ ] Tiap label dan tiap situs punya baris
- [ ] Catat jumlah di `scrape_log.txt`

---

## 9. Handoff ke Colab

1. Upload `data/dataset_raw.csv` ke Google Drive (atau langsung ke sesi Colab).
2. Di Colab: `pd.read_csv(...)`, lanjut cleaning, validasi label, balancing, split, pre-processing.
3. Hal yang perlu diingat di tahap Colab (biar gak lupa):
   - Validasi label dari judul dan sampling manual
   - Dedup tambahan: title+company, deskripsi sama
   - Buang yang bukan magang dan yang deskripsinya terlalu pendek
   - Jaga istilah teknis (Python, SQL, Figma) saat stemming/stopword
   - Split stratified **sebelum** fit TF-IDF/embedding

---

## 10. Timeline Scraping

| Fase | Pekerjaan | Estimasi |
|---|---|---|
| 0 | Setup folder, install, `config.py` | 0.5 jam |
| 1 | Recon 3 situs, pilih 2 | 1.5 jam |
| 2 | Pilot + scrape penuh situs 1 | 2-3 jam |
| 3 | Pilot + scrape penuh situs 2 (dan 3 kalau perlu) | 2-3 jam |
| 4 | Merge, sanity check, upload ke Colab | 0.5 jam |
| **Total** | | **~7-8 jam** (scraping jalan di background) |

Selagi situs 1 scraping, lu bisa recon situs 2.

---

## 11. Risiko & Plan B

| Risiko | Penanganan |
|---|---|
| Situs ngeblok / captcha | Playwright + delay lebih lama; kalau tetap, ganti situs |
| Semua situs diblok | Cari dataset lowongan di Kaggle/Hugging Face, gabung dengan data scrape sebagian supaya tetap ada proses collecting |
| Layout/endpoint berubah | Data mentah tersimpan per baris, ulang bagian yang gagal |
| Deskripsi kepotong | Cek tombol "lihat selengkapnya", ambil dari halaman detail |
| Label gak seimbang | Tambah keyword untuk label kurang |
| IP kena rate-limit | Berhenti, lanjut nanti (resume dari `load_seen`) |

---

## 12. Checklist

- [ ] Buat folder + `config.py` + `requirements.txt`
- [ ] Cek `robots.txt` & ketentuan 3 situs
- [ ] Recon Glints
- [ ] Recon Kalibrr
- [ ] Recon Jobstreet
- [ ] Pilih 2 situs terbaik
- [ ] Pilot 20 lowongan situs 1
- [ ] Scrape penuh situs 1
- [ ] Pilot + scrape penuh situs 2
- [ ] `monitor.py`: tiap label >= 300
- [ ] `merge.py` > `dataset_raw.csv`
- [ ] Cek kualitas cepat (bagian 8)
- [ ] Upload ke Colab
