"""Text preprocessing pipeline matching the UAS NLP notebook."""

from __future__ import annotations

import html
import json
import re
import warnings
from pathlib import Path
from typing import Dict, Iterable, Set

from bs4 import BeautifulSoup

warnings.filterwarnings("ignore", category=UserWarning)

SLANG: Dict[str, str] = {
    "yg": "yang",
    "dgn": "dengan",
    "utk": "untuk",
    "tdk": "tidak",
    "krn": "karena",
    "sbg": "sebagai",
    "dr": "dari",
    "jd": "jadi",
    "pd": "pada",
    "thn": "tahun",
    "bhs": "bahasa",
    "maks": "maksimal",
    "min": "minimal",
}

KEEP: Set[str] = {
    "ui", "ux", "ai", "ml", "bi", "it", "sql", "seo", "sem", "qa", "api",
    "figma", "python", "java", "react", "flutter", "android", "ios",
    "excel", "canva", "git", "php", "css", "html", "vue", "aws", "gcp",
    "etl", "nlp", "docker", "golang", "laravel", "mysql", "node", "r",
}

_FALLBACK_STOPWORDS: Set[str] = {
    "yang", "dan", "di", "ke", "dari", "pada", "untuk", "dengan", "adalah",
    "ini", "itu", "atau", "juga", "akan", "dalam", "sebagai", "oleh", "kami",
    "anda", "kita", "mereka", "bisa", "dapat", "harus", "memiliki", "serta",
    "the", "and", "to", "of", "in", "a", "for", "with", "on", "is", "are",
    "be", "as", "at", "by", "an", "or", "from", "that", "this", "will", "you",
    "we", "our", "your", "have", "has", "not", "but", "all", "can", "more",
}

_STOPWORDS_CACHE: Set[str] | None = None


def load_stopwords(artifacts_dir: Path | str = "artifacts") -> Set[str]:
    """Load Indonesian + English stopwords from cached JSON or NLTK."""
    global _STOPWORDS_CACHE
    if _STOPWORDS_CACHE is not None:
        return _STOPWORDS_CACHE

    sw_path = Path(artifacts_dir) / "stopwords.json"
    if sw_path.exists():
        data = json.loads(sw_path.read_text(encoding="utf-8"))
        _STOPWORDS_CACHE = set(data) - KEEP
        return _STOPWORDS_CACHE

    try:
        import nltk
        from nltk.corpus import stopwords

        try:
            id_sw = set(stopwords.words("indonesian"))
            en_sw = set(stopwords.words("english"))
        except LookupError:
            nltk.download("stopwords", quiet=True)
            id_sw = set(stopwords.words("indonesian"))
            en_sw = set(stopwords.words("english"))
        _STOPWORDS_CACHE = (id_sw | en_sw) - KEEP
        return _STOPWORDS_CACHE
    except Exception:
        _STOPWORDS_CACHE = _FALLBACK_STOPWORDS - KEEP
        return _STOPWORDS_CACHE


def hapus_html(teks: str) -> str:
    teks = html.unescape(str(teks))
    return BeautifulSoup(teks, "lxml").get_text(" ")


def case_folding(teks: str) -> str:
    return teks.lower()


def bersihkan_simbol(teks: str) -> str:
    teks = re.sub(r"https?://\S+|www\.\S+", " ", teks)
    teks = re.sub(r"\S+@\S+", " ", teks)
    teks = re.sub(r"[^a-z\s]", " ", teks)
    return re.sub(r"\s+", " ", teks).strip()


def normalisasi_slang(teks: str) -> str:
    return " ".join(SLANG.get(w, w) for w in teks.split())


def hapus_stopword(teks: str, stopwords_set: Iterable[str] | None = None) -> str:
    sw = set(stopwords_set) if stopwords_set is not None else load_stopwords()
    return " ".join(w for w in teks.split() if w not in sw and len(w) > 1)


def preprocess_text(teks: str, stopwords_set: Iterable[str] | None = None) -> str:
    """Apply the validated 5-step cleaning pipeline (text_clean without stemming)."""
    t = hapus_html(teks)
    t = case_folding(t)
    t = bersihkan_simbol(t)
    t = normalisasi_slang(t)
    t = hapus_stopword(t, stopwords_set=stopwords_set)
    return t


def preprocess_steps(teks: str) -> Dict[str, object]:
    """Return every intermediate preprocessing output for pipeline inspection."""
    step1 = hapus_html(teks)
    step2 = case_folding(step1)
    step3 = bersihkan_simbol(step2)
    step4 = normalisasi_slang(step3)
    step5 = hapus_stopword(step4)
    tokens = step5.split()
    return {
        "raw": str(teks),
        "step1_html": step1,
        "step2_case_folding": step2,
        "step3_clean_symbols": step3,
        "step4_slang_normalized": step4,
        "step5_text_clean": step5,
        "tokens": tokens,
    }
