import json
import time
import random
import hashlib
from pathlib import Path
from datetime import datetime

# Root directory of the project
ROOT_DIR = Path(__file__).resolve().parent.parent
RAW = ROOT_DIR / "data" / "raw"
RAW.mkdir(parents=True, exist_ok=True)

def sleep_random(lo=2, hi=5):
    time.sleep(random.uniform(lo, hi))

def make_id(url: str) -> str:
    return hashlib.md5(url.encode()).hexdigest()[:12]

def load_seen(path: Path) -> set:
    if not path.exists():
        return set()
    seen = set()
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                try:
                    seen.add(json.loads(line)["url"])
                except Exception:
                    pass
    return seen

def save_row(path: Path, row: dict):
    row["id"] = make_id(row["url"])
    row["scraped_at"] = datetime.now().isoformat(timespec="seconds")
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")
