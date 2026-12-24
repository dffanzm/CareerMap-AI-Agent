import json
from collections import Counter
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent
RAW = ROOT_DIR / "data" / "raw"

c_src, c_lab = Counter(), Counter()
for f in RAW.glob("*.jsonl"):
    with open(f, encoding="utf-8") as file:
        for line in file:
            line = line.strip()
            if line:
                try:
                    r = json.loads(line)
                    c_src[r.get("source", "unknown")] += 1
                    c_lab[r.get("label", "unknown")] += 1
                except Exception:
                    pass

print("per situs :", dict(c_src))
print("per label :", dict(c_lab))
print("total     :", sum(c_src.values()))
