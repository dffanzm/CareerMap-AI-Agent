import sys
import json
import re
import urllib.parse
from pathlib import Path
from collections import Counter
from playwright.sync_api import sync_playwright

# Add project root to sys.path
ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from scrapers.base import RAW, sleep_random, load_seen, save_row
from labeling import classify_title
from config import DELAY_RANGE

OUT = RAW / "glints.jsonl"

# 36 Keyword Lebar (6 per bidang)
BROAD_KEYWORDS = {
    "web_dev": [
        "frontend developer",
        "backend developer",
        "fullstack developer",
        "web developer",
        "software engineer",
        "programmer",
    ],
    "mobile_dev": [
        "mobile developer",
        "android developer",
        "ios developer",
        "flutter developer",
        "react native",
        "mobile engineer",
    ],
    "data_ai": [
        "data analyst",
        "data engineer",
        "data scientist",
        "machine learning",
        "business intelligence",
        "artificial intelligence",
    ],
    "ui_ux": [
        "ui ux designer",
        "product designer",
        "ui designer",
        "ux designer",
        "interaction designer",
        "ux researcher",
    ],
    "digital_marketing": [
        "digital marketing",
        "social media",
        "seo specialist",
        "content writer",
        "copywriter",
        "growth marketing",
    ],
    "desain_grafis": [
        "graphic designer",
        "desain grafis",
        "visual designer",
        "creative designer",
        "illustrator",
        "motion designer",
    ],
}

def extract_description_text(job_data: dict) -> str:
    desc_json_str = job_data.get("descriptionJsonString")
    if desc_json_str:
        try:
            desc_obj = json.loads(desc_json_str)
            blocks = desc_obj.get("blocks", [])
            lines = [b.get("text", "") for b in blocks if b.get("text")]
            if lines:
                return "\n".join(lines)
        except Exception:
            pass
    return job_data.get("description") or ""

def scrape(target_total: int = 1200):
    seen = load_seen(OUT)
    print(f"Glints scraper starting... Already seen: {len(seen)} jobs", flush=True)

    collected = 0
    total_inspected = 0
    total_relevant = 0
    total_negative = 0
    total_unmatched = 0
    total_needs_review = 0
    consecutive_errors = 0
    stats_per_label = Counter()

    graphql_query = """
    query searchJobsV3($data: JobSearchConditionInput!) {
      searchJobsV3(data: $data) {
        jobsInPage {
          id
          title
          type
          status
          minYearsOfExperience
          maxYearsOfExperience
          company {
            name
          }
          city {
            name
          }
          country {
            name
          }
        }
        hasMore
      }
    }
    """

    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        context = browser.new_context(
            user_agent="Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36"
        )
        page = context.new_page()

        print("Navigating to Glints base URL to initialize session...", flush=True)
        page.goto("https://glints.com/id", wait_until="domcontentloaded", timeout=45000)
        print("Session ready. Starting broad keyword search loops (page=1 only)...\n", flush=True)

        # Loop 36 broad keywords
        for domain, kws in BROAD_KEYWORDS.items():
            print(f"\n=== [Domain Target: {domain}] ({len(kws)} keywords) ===", flush=True)
            for kw in kws:
                print(f"  Searching: '{kw}' (Country: ID, type: INTERNSHIP, page=1)", flush=True)
                variables = {
                    "data": {
                        "CountryCode": "ID",
                        "SearchTerm": kw,
                        "type": ["INTERNSHIP"],
                        "includeExternalJobs": True,
                        "pageSize": 30,
                        "page": 1
                    }
                }

                try:
                    res = page.evaluate("""
                    async ({query, variables}) => {
                        const resp = await fetch('https://glints.com/api/v2-alc/graphql?op=searchJobsV3', {
                            method: 'POST',
                            headers: {
                                'Content-Type': 'application/json',
                                'Accept': 'application/json'
                            },
                            body: JSON.stringify({
                                operationName: 'searchJobsV3',
                                query: query,
                                variables: variables
                            })
                        });
                        return await resp.json();
                    }
                    """, {"query": graphql_query, "variables": variables})
                    consecutive_errors = 0
                except Exception as e:
                    consecutive_errors += 1
                    print(f"    Error executing search '{kw}': {e}", flush=True)
                    if consecutive_errors >= 3:
                        print("    STOPPED: 3 consecutive errors occurred.", flush=True)
                        browser.close()
                        return
                    sleep_random(*DELAY_RANGE)
                    continue

                if res.get("errors"):
                    err_msg = res.get("errors")[0].get("message", "")
                    print(f"    API Error for '{kw}': {err_msg}", flush=True)
                    consecutive_errors += 1
                    if consecutive_errors >= 3:
                        print("    STOPPED: 3 consecutive auth/API errors occurred.", flush=True)
                        browser.close()
                        return
                    sleep_random(*DELAY_RANGE)
                    continue

                jobs = res.get("data", {}).get("searchJobsV3", {}).get("jobsInPage", [])
                if not jobs:
                    print(f"    0 jobs found for '{kw}'", flush=True)
                    sleep_random(*DELAY_RANGE)
                    continue

                new_saved_for_kw = 0
                for j in jobs:
                    total_inspected += 1
                    job_id = j.get("id")
                    title = j.get("title", "")
                    slug = re.sub(r'[^a-zA-Z0-9]+', '-', title).strip('-').lower()
                    job_url = f"https://glints.com/id/opportunities/jobs/{slug}/{job_id}"

                    if not job_id or job_url in seen:
                        continue

                    # Klasifikasi label berdasarkan judul
                    assigned_label = classify_title(title)
                    if not assigned_label:
                        # Cek apakah ditolak oleh negatif filter atau tidak cocok bidang
                        if re.search(r'\b(data\s+entry|admin|administrasi|accounting|akuntansi|tax|perpajakan|pajak|finance|keuangan|hr|human\s+resources|hrd|legal|hukum|customer\s+service|cs|sales|penjualan|purchasing|pengadaan)\b', title, re.IGNORECASE):
                            total_negative += 1
                        else:
                            total_unmatched += 1
                        continue

                    if assigned_label == "needs_review":
                        total_needs_review += 1

                    total_relevant += 1

                    # Fetch detail data job untuk deskripsi & kualifikasi
                    sleep_random(*DELAY_RANGE)
                    try:
                        detail_res = page.evaluate("""
                        async (id) => {
                            const resp = await fetch('https://glints.com/api/v2-alc/job/' + id);
                            return await resp.json();
                        }
                        """, job_id)
                        job_data = detail_res.get("data", {}) or {}
                    except Exception as e:
                        print(f"    Error detail for {job_id}: {e}", flush=True)
                        job_data = {}

                    company = (job_data.get("company") or {}).get("name") or (j.get("company") or {}).get("name") or ""
                    location = (job_data.get("location") or {}).get("formattedName") or (job_data.get("location") or {}).get("name") or (j.get("city") or {}).get("name") or "Indonesia"
                    description = extract_description_text(job_data)
                    category_raw = (job_data.get("hierarchicalJobCategory") or {}).get("name") or ""
                    skills_list = [s.get("name") for s in job_data.get("skills", []) if isinstance(s, dict) and s.get("name")]
                    qualifications = ", ".join(skills_list) if skills_list else ""
                    job_type = job_data.get("type") or j.get("type") or "INTERNSHIP"
                    min_exp = job_data.get("minYearsOfExperience", j.get("minYearsOfExperience", 0))
                    max_exp = job_data.get("maxYearsOfExperience", j.get("maxYearsOfExperience", 1))

                    row = {
                        "source": "glints",
                        "url": job_url,
                        "title": title,
                        "company": company,
                        "location": location,
                        "description": description,
                        "qualifications": qualifications,
                        "category_raw": category_raw,
                        "job_type": job_type,
                        "experience_level": f"{min_exp}-{max_exp} years",
                        "search_keyword": kw,
                        "label": assigned_label,
                        "label_source": "title_rule",
                    }

                    save_row(OUT, row)
                    seen.add(job_url)
                    collected += 1
                    new_saved_for_kw += 1
                    stats_per_label[assigned_label] += 1

                    if collected % 50 == 0:
                        print(f"  >>> Progress: {collected} total lowongan unik tersimpan (Total dicek: {total_inspected})", flush=True)

                    if target_total and (len(seen) >= target_total):
                        print(f"\nTarget {target_total} lowongan Glints tercapai!", flush=True)
                        break

                print(f"    -> +{new_saved_for_kw} lowongan baru tersimpan (Total sesi ini: {collected}, Total seen: {len(seen)})", flush=True)
                if target_total and (len(seen) >= target_total):
                    break
                sleep_random(*DELAY_RANGE)

        browser.close()

    print(f"\n=== LAPORAN HASIL SCRAPING GLINTS ===", flush=True)
    print(f"Total lowongan diperiksa      : {total_inspected}")
    print(f"Lolos kriteria relevan        : {total_relevant}")
    print(f"Dibuang (kata kunci negatif)  : {total_negative}")
    print(f"Dibuang (tidak cocok domain)  : {total_unmatched}")
    print(f"Ditandai multi-label review   : {total_needs_review}")
    print(f"Lowongan baru tersimpan sesi ini: {collected}")
    print(f"Total kumulatif di glints.jsonl : {len(seen)}")
    print(f"Distribusi label sesi ini     : {dict(stats_per_label)}")

if __name__ == "__main__":
    scrape()
