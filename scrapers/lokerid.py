import sys
import json
import re
import urllib.parse
import requests
from bs4 import BeautifulSoup
from pathlib import Path
from collections import Counter

# Add project root to sys.path
ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from scrapers.base import RAW, sleep_random, load_seen, save_row
from labeling import classify_title
from config import DELAY_RANGE

OUT = RAW / "lokerid.jsonl"

HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36",
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
    "Accept-Language": "id-ID,id;q=0.9,en-US;q=0.8,en;q=0.7",
}

# Targeted keywords for Loker.id search (covering all 6 domains + entry level)
LOKERID_KEYWORDS = [
    # General intern & entry-level
    "magang",
    "intern",
    "internship",
    "trainee",
    "fresh graduate",
    # Web Dev
    "web developer",
    "frontend developer",
    "backend developer",
    "fullstack developer",
    "software engineer",
    "programmer",
    "qa engineer",
    # Mobile Dev
    "mobile developer",
    "android developer",
    "ios developer",
    "flutter developer",
    "react native",
    # Data & AI
    "data analyst",
    "data science",
    "data engineer",
    "machine learning",
    "business intelligence",
    # UI/UX
    "ui ux designer",
    "product designer",
    "ux designer",
    "ui designer",
    # Desain Grafis
    "graphic designer",
    "desain grafis",
    "visual designer",
    "illustrator",
    "motion designer",
    # Digital Marketing
    "digital marketing",
    "social media",
    "seo specialist",
    "content writer",
    "copywriter",
]

def extract_job_details(html_text: str, fallback_title: str = "") -> dict:
    soup = BeautifulSoup(html_text, "html.parser")

    # 1. Coba ekstrak dari Schema.org JSON-LD
    json_ld = soup.find("script", type="application/ld+json")
    if json_ld and json_ld.string:
        try:
            ld_data = json.loads(json_ld.string)
            if isinstance(ld_data, list):
                ld_data = ld_data[0]
            if isinstance(ld_data, dict) and ld_data.get("@type") == "JobPosting":
                title = ld_data.get("title", "").strip() or fallback_title
                company = (ld_data.get("hiringOrganization") or {}).get("name", "").strip()
                location = (ld_data.get("jobLocation") or {}).get("address", {}).get("addressLocality", "")
                if not location:
                    location = (ld_data.get("jobLocation") or {}).get("address", {}).get("addressRegion", "Indonesia")
                description = ld_data.get("description", "").strip()
                emp_type = ld_data.get("employmentType", "INTERN")
                
                return {
                    "title": title,
                    "company": company,
                    "location": location,
                    "description": description,
                    "employment_type": emp_type,
                }
        except Exception:
            pass

    # 2. Fallback ekstraksi dari elemen HTML
    title_el = soup.find("h1")
    title = title_el.get_text(strip=True) if title_el else fallback_title

    desc_el = soup.select_one(".entry-content, .job-description, .desc")
    description = desc_el.get_text(separator="\n", strip=True) if desc_el else ""

    return {
        "title": title,
        "company": "",
        "location": "Indonesia",
        "description": description,
        "employment_type": "INTERN",
    }

def extract_items_from_page(soup: BeautifulSoup) -> list[tuple[str, str]]:
    """Ekstrak pasangan (title, full_url) langsung dari halaman daftar lowongan."""
    raw_items = []
    for a in soup.find_all("a", href=True):
        href = a["href"]
        if ".html" in href and not any(x in href for x in ["/kategori/", "/lokasi/", "/perusahaan/", "/tipe-pekerjaan/"]):
            title = a.get_text(strip=True)
            if title and len(title) > 3 and not title.startswith("PT") and not title.startswith("CV"):
                full_url = urllib.parse.urljoin("https://www.loker.id", href)
                raw_items.append((title, full_url))
    
    seen_urls = set()
    unique_items = []
    for t, u in raw_items:
        if u not in seen_urls:
            seen_urls.add(u)
            unique_items.append((t, u))
    return unique_items

def scrape(limit_total: int = None):
    seen = load_seen(OUT)
    print(f"Loker.id scraper starting... Already seen: {len(seen)} jobs", flush=True)

    collected = 0
    total_inspected = 0
    total_relevant = 0
    total_discarded = 0
    stats_per_label = Counter()

    session = requests.Session()
    session.headers.update(HEADERS)

    # Tahap 1: Crawl kategori khusus /tipe-pekerjaan/magang (halaman 1 s/d 7)
    print("\n=== [Tahap 1: Kategori Magang Resmi Loker.id] ===", flush=True)
    for page in range(1, 8):
        url = f"https://www.loker.id/tipe-pekerjaan/magang?page={page}"
        print(f"Fetching kategori magang page {page}...", flush=True)
        try:
            r = session.get(url, timeout=15)
            if r.status_code != 200:
                print(f"  Status {r.status_code}, selesai kategori magang.", flush=True)
                break
            soup = BeautifulSoup(r.text, "html.parser")
            job_items = extract_items_from_page(soup)

            if not job_items:
                break

            for title, j_url in job_items:
                total_inspected += 1
                if j_url in seen:
                    continue

                # Filter awal berdasarkan judul langsung dari daftar (cepat tanpa download HTML detail yang tidak perlu)
                assigned_label = classify_title(title)
                if not assigned_label:
                    total_discarded += 1
                    continue

                # Unduh halaman detail hanya jika judul relevan
                sleep_random(*DELAY_RANGE)
                try:
                    r_det = session.get(j_url, timeout=15)
                    if r_det.status_code != 200:
                        continue
                    details = extract_job_details(r_det.text, fallback_title=title)
                except Exception as e:
                    print(f"  Error detail {j_url}: {e}", flush=True)
                    continue

                actual_title = details.get("title") or title
                final_label = classify_title(actual_title) or assigned_label

                total_relevant += 1
                row = {
                    "source": "lokerid",
                    "url": j_url,
                    "title": actual_title,
                    "company": details.get("company", ""),
                    "location": details.get("location", ""),
                    "description": details.get("description", ""),
                    "qualifications": "",
                    "category_raw": "magang",
                    "job_type": details.get("employment_type", "INTERN"),
                    "search_keyword": "tipe-pekerjaan/magang",
                    "label": final_label,
                    "label_source": "title_rule",
                }

                save_row(OUT, row)
                seen.add(j_url)
                collected += 1
                stats_per_label[final_label] += 1
                print(f"  [+] [{final_label}] {actual_title} @ {row['company']} ({collected} tersimpan)", flush=True)

                if limit_total and collected >= limit_total:
                    print(f"\nTarget pilot {limit_total} lowongan Loker.id tercapai!", flush=True)
                    print_summary(total_inspected, total_relevant, total_discarded, collected, seen, stats_per_label)
                    return

        except Exception as e:
            print(f"Error crawling page {page}: {e}", flush=True)

    # Tahap 2: Crawl pencarian kata kunci tech jika target belum tercapai
    if not limit_total or collected < limit_total:
        print("\n=== [Tahap 2: Pencarian Kata Kunci Tech Loker.id] ===", flush=True)
        for kw in LOKERID_KEYWORDS:
            for page in range(1, 6):
                url = f"https://www.loker.id/cari-lowongan-kerja?q={urllib.parse.quote(kw)}&page={page}"
                print(f"Searching '{kw}' page {page}...", flush=True)
                try:
                    r = session.get(url, timeout=15)
                    if r.status_code != 200:
                        break
                    soup = BeautifulSoup(r.text, "html.parser")
                    job_items = extract_items_from_page(soup)

                    if not job_items:
                        break

                    for title, j_url in job_items:
                        total_inspected += 1
                        if j_url in seen:
                            continue

                        assigned_label = classify_title(title)
                        if not assigned_label:
                            total_discarded += 1
                            continue

                        sleep_random(*DELAY_RANGE)
                        try:
                            r_det = session.get(j_url, timeout=15)
                            if r_det.status_code != 200:
                                continue
                            details = extract_job_details(r_det.text, fallback_title=title)
                        except Exception as e:
                            continue

                        actual_title = details.get("title") or title
                        final_label = classify_title(actual_title) or assigned_label

                        total_relevant += 1
                        row = {
                            "source": "lokerid",
                            "url": j_url,
                            "title": actual_title,
                            "company": details.get("company", ""),
                            "location": details.get("location", ""),
                            "description": details.get("description", ""),
                            "qualifications": "",
                            "category_raw": kw,
                            "job_type": details.get("employment_type", "INTERN"),
                            "search_keyword": kw,
                            "label": final_label,
                            "label_source": "title_rule",
                        }

                        save_row(OUT, row)
                        seen.add(j_url)
                        collected += 1
                        stats_per_label[final_label] += 1
                        print(f"  [+] [{final_label}] {actual_title} @ {row['company']} ({collected} tersimpan)", flush=True)

                        if limit_total and collected >= limit_total:
                            print(f"\nTarget pilot {limit_total} lowongan Loker.id tercapai!", flush=True)
                            print_summary(total_inspected, total_relevant, total_discarded, collected, seen, stats_per_label)
                            return
                except Exception as e:
                    print(f"Error search '{kw}' page {page}: {e}", flush=True)

    print("\nScraping Loker.id selesai.", flush=True)
    print_summary(total_inspected, total_relevant, total_discarded, collected, seen, stats_per_label)

def print_summary(total_inspected, total_relevant, total_discarded, collected, seen, stats_per_label):
    print(f"\n=== LAPORAN HASIL LOKER.ID ===", flush=True)
    print(f"Total lowongan diperiksa      : {total_inspected}", flush=True)
    print(f"Lolos kriteria relevan        : {total_relevant}", flush=True)
    print(f"Dibuang (negatif / tidak cocok): {total_discarded}", flush=True)
    print(f"Tersimpan sesi ini            : {collected}", flush=True)
    print(f"Total unik di lokerid.jsonl   : {len(seen)}", flush=True)
    print(f"Distribusi label              : {dict(stats_per_label)}", flush=True)

if __name__ == "__main__":
    pilot_limit = 20 if "--pilot" in sys.argv else None
    scrape(limit_total=pilot_limit)
