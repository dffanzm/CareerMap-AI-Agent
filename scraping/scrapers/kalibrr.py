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
from config import KEYWORDS, MAX_PAGES, DELAY_RANGE

OUT = RAW / "kalibrr.jsonl"
HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36",
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
    "Accept-Language": "id-ID,id;q=0.9,en-US;q=0.8,en;q=0.7",
}

# Regex filter for internship / trainee / fresh graduate
INTERN_PATTERN = re.compile(r'\b(intern|magang|internship|trainee|fresh\s*graduate)\b', re.IGNORECASE)

def extract_location(job: dict) -> str:
    g_loc = job.get("googleLocation") or job.get("google_location")
    if isinstance(g_loc, dict):
        comps = g_loc.get("addressComponents") or g_loc.get("address_components")
        if isinstance(comps, dict):
            parts = [comps.get("city"), comps.get("region"), comps.get("country")]
            loc = ", ".join([p for p in parts if p])
            if loc:
                return loc
        if g_loc.get("address"):
            return g_loc.get("address")
    comp_loc = job.get("companyLocation") or job.get("company_location")
    if isinstance(comp_loc, dict):
        parts = [comp_loc.get("city"), comp_loc.get("region"), comp_loc.get("country")]
        loc = ", ".join([p for p in parts if p])
        if loc:
            return loc
    return ""

def extract_url(job: dict) -> str:
    job_id = job.get("id")
    slug = job.get("slug", "")
    comp = job.get("company")
    comp_code = comp.get("code") if isinstance(comp, dict) else "company"
    if comp_code and job_id and slug:
        return f"https://www.kalibrr.com/c/{comp_code}/jobs/{job_id}/{slug}"
    elif job_id:
        return f"https://www.kalibrr.com/c/jobs/{job_id}"
    return ""

def is_internship(title: str, description: str) -> bool:
    text = f"{title} {description}"
    return bool(INTERN_PATTERN.search(text))

def fetch_page_data(keyword: str, page: int) -> tuple[list, int]:
    encoded_kw = urllib.parse.quote(keyword)
    url = f"https://www.kalibrr.com/id-ID/home/te/{encoded_kw}/{page}"
    r = requests.get(url, headers=HEADERS, timeout=15)
    if r.status_code != 200:
        return [], 0
    soup = BeautifulSoup(r.text, "html.parser")
    nd_el = soup.find("script", id="__NEXT_DATA__")
    if not nd_el or not nd_el.string:
        return [], 0
    try:
        nd = json.loads(nd_el.string)
        page_props = nd.get("props", {}).get("pageProps", {})
        jobs = page_props.get("jobs", []) or []
        count = page_props.get("count", 0) or 0
        return jobs, count
    except Exception:
        return [], 0

def scrape(limit_total: int = None):
    seen = load_seen(OUT)
    print(f"Kalibrr scraper starting... Already seen: {len(seen)} jobs", flush=True)
    collected = 0
    total_inspected = 0
    total_passed = 0
    stats_per_label = Counter()

    for label, kws in KEYWORDS.items():
        print(f"\n[Label: {label}] ({len(kws)} keywords)", flush=True)
        for kw in kws:
            print(f"  Searching: '{kw}'", flush=True)
            page = 1
            max_pages_for_kw = MAX_PAGES

            while page <= max_pages_for_kw:
                try:
                    jobs, total_count = fetch_page_data(kw, page)
                except Exception as e:
                    print(f"    Skip '{kw}' page {page}: {e}", flush=True)
                    break

                if not jobs or total_count == 0:
                    break

                # Batasi pagination sesuai jumlah hasil aktual
                actual_max_pages = (total_count + 14) // 15
                max_pages_for_kw = min(MAX_PAGES, actual_max_pages)

                new_in_page = 0
                for job in jobs:
                    total_inspected += 1
                    title = job.get("name", "")
                    description = job.get("description", "")

                    # Filter internship / magang / trainee / fresh graduate
                    if not is_internship(title, description):
                        continue

                    total_passed += 1

                    url = extract_url(job)
                    if not url or url in seen:
                        continue

                    qualifications = job.get("qualifications", "")
                    company = job.get("companyName") or (job.get("company") or {}).get("name") or ""
                    location = extract_location(job)
                    category_raw = job.get("function", "")

                    save_row(OUT, {
                        "source": "kalibrr",
                        "url": url,
                        "title": title,
                        "company": company,
                        "location": location,
                        "description": description or "",
                        "qualifications": qualifications or "",
                        "category_raw": category_raw or "",
                        "search_keyword": kw,
                        "label": label,
                        "label_source": "keyword_query",
                    })
                    seen.add(url)
                    collected += 1
                    new_in_page += 1
                    stats_per_label[label] += 1

                    if limit_total and collected >= limit_total:
                        print(f"    Reached pilot target of {limit_total} jobs!", flush=True)
                        pass_rate = (total_passed / total_inspected * 100) if total_inspected > 0 else 0
                        print(f"\n=== HASIL PILOT ===", flush=True)
                        print(f"Total lowongan hasil pencarian diperiksa: {total_inspected}", flush=True)
                        print(f"Lolos filter internship: {total_passed} ({pass_rate:.1f}%)", flush=True)
                        print(f"Lowongan unik tersimpan: {collected}", flush=True)
                        print(f"Distribusi per label: {dict(stats_per_label)}", flush=True)
                        return

                print(f"    Page {page}/{max_pages_for_kw}: +{new_in_page} lolos filter (Total tersimpan: {collected})", flush=True)
                page += 1
                sleep_random(*DELAY_RANGE)

    pass_rate = (total_passed / total_inspected * 100) if total_inspected > 0 else 0
    print(f"\nKalibrr scraping selesai.", flush=True)
    print(f"Total diperiksa: {total_inspected}, Lolos filter: {total_passed} ({pass_rate:.1f}%), Disimpan: {collected}", flush=True)

if __name__ == "__main__":
    pilot_limit = 20 if "--pilot" in sys.argv else None
    scrape(limit_total=pilot_limit)
