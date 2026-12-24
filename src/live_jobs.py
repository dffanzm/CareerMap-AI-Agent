"""Real-time live Indonesian job fetcher (Kalibrr Indonesia + LinkedIn Jobs Indonesia)."""

from __future__ import annotations

import json
import urllib.parse
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Dict, List, Tuple

import requests
from bs4 import BeautifulSoup

from src.preprocessing import hapus_html

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/126.0.0.0 Safari/537.36"
    ),
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
    "Accept-Language": "id-ID,id;q=0.9,en-US;q=0.8,en;q=0.7",
}

DOMAIN_DEFAULT_QUERIES: Dict[str, str] = {
    "software_dev": "software developer",
    "data_ai": "data analyst",
    "desain": "graphic designer ui ux",
    "digital_marketing": "digital marketing",
}


def build_live_search_query(
    domain: str,
    job_title: str = "",
    user_skills: List[str] | None = None,
) -> str:
    """Build a clean, high-recall live search keyword from user input & predicted domain."""
    clean_title = " ".join(str(job_title).strip().split())
    if clean_title and len(clean_title) >= 3:
        # Strip noisy seniority/intern words only if very long so live portals return rich matches
        words = clean_title.split()
        return " ".join(words[:4])

    base = DOMAIN_DEFAULT_QUERIES.get(domain, "developer")
    if user_skills:
        top_skill = user_skills[0]
        if top_skill.lower() not in base.lower() and len(top_skill) <= 18:
            return f"{base} {top_skill}"
    return base


def _extract_kalibrr_location(job: Dict[str, Any]) -> str:
    for key in ("google_location", "googleLocation", "company_location", "companyLocation"):
        loc = job.get(key)
        if isinstance(loc, dict):
            comps = loc.get("address_components") or loc.get("addressComponents")
            if isinstance(comps, dict):
                parts = [comps.get("city"), comps.get("region"), comps.get("country")]
                joined = ", ".join(p for p in parts if p)
                if joined:
                    return joined
            if loc.get("address"):
                return str(loc["address"])
    return "Indonesia"


def _extract_kalibrr_url(job: Dict[str, Any]) -> str:
    job_id = job.get("id")
    slug = job.get("slug") or ""
    comp = job.get("company")
    comp_code = comp.get("code") if isinstance(comp, dict) else ""
    if comp_code and job_id and slug:
        return f"https://www.kalibrr.com/c/{comp_code}/jobs/{job_id}/{slug}"
    if job_id:
        return f"https://www.kalibrr.com/c/jobs/{job_id}"
    return "https://www.kalibrr.com/id-ID/home"


def fetch_kalibrr_live(keyword: str, limit: int = 12, timeout: int = 10) -> List[Dict[str, Any]]:
    """Fetch live active Indonesian jobs from Kalibrr via __NEXT_DATA__ JSON."""
    encoded = urllib.parse.quote(keyword.strip())
    url = f"https://www.kalibrr.com/id-ID/home/te/{encoded}/1"
    resp = requests.get(url, headers=HEADERS, timeout=timeout)
    if resp.status_code != 200:
        return []

    soup = BeautifulSoup(resp.text, "html.parser")
    nd_el = soup.find("script", id="__NEXT_DATA__")
    if not nd_el or not nd_el.string:
        return []

    data = json.loads(nd_el.string)
    jobs_raw = data.get("props", {}).get("pageProps", {}).get("jobs", []) or []

    results: List[Dict[str, Any]] = []
    for j in jobs_raw[:limit]:
        title = str(j.get("name") or "").strip()
        if not title:
            continue
        comp = j.get("company")
        company_name = str(comp.get("name") if isinstance(comp, dict) else "").strip() or "Perusahaan di Kalibrr"
        desc_raw = str(j.get("description") or "")
        qual_raw = str(j.get("qualifications") or "")
        full_desc = hapus_html(f"{desc_raw}\n{qual_raw}").strip()
        if not full_desc:
            full_desc = f"Lowongan {title} di {company_name}."

        posted = str(j.get("activationDate") or j.get("activation_date") or j.get("created_at") or "")[:10]
        work_mode = "WFH / Remote" if j.get("isWorkFromHome") else ("Hybrid" if j.get("isHybrid") else "Onsite")
        fresh_grad = bool(j.get("isOpenToFreshGrads"))
        results.append(
            {
                "title": title,
                "company": company_name,
                "location": _extract_kalibrr_location(j),
                "description": full_desc,
                "url": _extract_kalibrr_url(j),
                "source": "Kalibrr (Live)",
                "posted_at": posted or "Aktif",
                "work_mode": work_mode,
                "fresh_grad": fresh_grad,
                "is_live": True,
            }
        )
    return results


def fetch_linkedin_indonesia_live(
    keyword: str,
    location: str = "Indonesia",
    limit: int = 10,
    timeout: int = 10,
) -> List[Dict[str, Any]]:
    """Fetch live active Indonesian jobs from LinkedIn public guest jobs endpoint."""
    params = {
        "keywords": keyword.strip(),
        "location": location.strip() or "Indonesia",
        "start": 0,
    }
    url = "https://www.linkedin.com/jobs-guest/jobs/api/seeMoreJobPostings/search"
    resp = requests.get(url, params=params, headers=HEADERS, timeout=timeout)
    if resp.status_code != 200:
        return []

    soup = BeautifulSoup(resp.text, "html.parser")
    cards = soup.select("li")

    results: List[Dict[str, Any]] = []
    for card in cards[:limit]:
        title_el = card.select_one("h3")
        comp_el = card.select_one("h4")
        loc_el = card.select_one(".job-search-card__location")
        link_el = card.select_one("a.base-card__full-link") or card.select_one("a[href*='/jobs/view/']")
        time_el = card.select_one("time")

        if not title_el:
            continue
        title = title_el.get_text(strip=True)
        company = comp_el.get_text(strip=True) if comp_el else "Perusahaan di LinkedIn"
        loc_str = loc_el.get_text(strip=True) if loc_el else location
        raw_href = (link_el.get("href") or "").split("?")[0] if link_el else ""
        if not raw_href:
            continue
        posted = (
            (time_el.get("datetime") or time_el.get_text(strip=True)) if time_el else "Aktif"
        )

        # Build informative text for NLP classification & semantic ranking
        desc = f"{title} di {company} ({loc_str}). Lowongan aktif bidang {keyword}."
        results.append(
            {
                "title": title,
                "company": company,
                "location": loc_str,
                "description": desc,
                "url": raw_href,
                "source": "LinkedIn ID (Live)",
                "posted_at": str(posted)[:20],
                "work_mode": "Indonesia",
                "fresh_grad": any(k in title.lower() for k in ("intern", "magang", "junior", "fresh", "trainee")),
                "is_live": True,
            }
        )
    return results


def fetch_live_jobs_parallel(
    keyword: str,
    location: str = "Indonesia",
    limit_per_portal: int = 10,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Query Kalibrr Indonesia and LinkedIn Indonesia concurrently and deduplicate."""
    status: Dict[str, Any] = {
        "query": keyword,
        "location": location,
        "kalibrr_count": 0,
        "linkedin_count": 0,
        "errors": [],
    }

    def _run_kalibrr() -> List[Dict[str, Any]]:
        try:
            return fetch_kalibrr_live(keyword, limit=limit_per_portal)
        except Exception as exc:
            status["errors"].append(f"Kalibrr: {exc}")
            return []

    def _run_linkedin() -> List[Dict[str, Any]]:
        try:
            return fetch_linkedin_indonesia_live(keyword, location=location, limit=limit_per_portal)
        except Exception as exc:
            status["errors"].append(f"LinkedIn: {exc}")
            return []

    with ThreadPoolExecutor(max_workers=2) as pool:
        fut_k = pool.submit(_run_kalibrr)
        fut_l = pool.submit(_run_linkedin)
        kalibrr_jobs = fut_k.result()
        linkedin_jobs = fut_l.result()

    status["kalibrr_count"] = len(kalibrr_jobs)
    status["linkedin_count"] = len(linkedin_jobs)

    # Interleave Kalibrr & LinkedIn and deduplicate cleanly
    merged: List[Dict[str, Any]] = []
    seen_keys = set()
    max_len = max(len(kalibrr_jobs), len(linkedin_jobs))
    for i in range(max_len):
        for bucket in (kalibrr_jobs, linkedin_jobs):
            if i < len(bucket):
                job = bucket[i]
                dedup_key = (job["title"].lower(), job["company"].lower())
                if dedup_key not in seen_keys and job["url"] not in seen_keys:
                    seen_keys.add(dedup_key)
                    seen_keys.add(job["url"])
                    merged.append(job)

    return merged, status
