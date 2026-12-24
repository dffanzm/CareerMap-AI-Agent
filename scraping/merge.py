import json
import pandas as pd
from pathlib import Path
from labeling import classify_title

ROOT_DIR = Path(__file__).resolve().parent
RAW = ROOT_DIR / "data" / "raw"
DATA_DIR = ROOT_DIR / "data"

rows = []
for f in RAW.glob("*.jsonl"):
    with open(f, encoding="utf-8") as file:
        for line in file:
            line = line.strip()
            if line:
                try:
                    rows.append(json.loads(line))
                except Exception:
                    pass

if not rows:
    print("Tidak ada data di data/raw/*.jsonl")
    exit(0)

df = pd.DataFrame(rows)
before_total = len(df)

# Deduplikasi berdasarkan URL
df = df.drop_duplicates(subset="url")
after_dedup = len(df)

# Pastikan title dan description ada
df = df[df["title"].notna() & df["description"].notna()]
df = df[df["description"].astype(str).str.strip().str.len() > 0]

# Terapkan fungsi labeling terpusat dari labeling.py ke semua baris
df["label"] = df["title"].astype(str).apply(classify_title)

# Buang data yang tidak cocok bidang mana pun (label is None)
before_filter = len(df)
df = df[df["label"].notna()]
discarded = before_filter - len(df)

# Kolom yang disimpan sesuai instruksi: title, description, qualifications, label, source, url
target_columns = ["title", "description", "qualifications", "label", "source", "url"]
for col in target_columns:
    if col not in df.columns:
        df[col] = ""

df_final = df[target_columns].copy().fillna("")

print(f"=== HASIL MERGE DATASET ===")
print(f"Total baris mentah dibaca : {before_total}")
print(f"Setelah dedup URL         : {after_dedup}")
print(f"Dibuang (label tidak cocok/negatif): {discarded}")
print(f"Total baris akhir tersimpan: {len(df_final)}")
print("\nDistribusi per sumber:")
print(df_final["source"].value_counts())
print("\nDistribusi per label:")
print(df_final["label"].value_counts())

DATA_DIR.mkdir(parents=True, exist_ok=True)
out_csv = DATA_DIR / "dataset_raw.csv"
df_final.to_csv(out_csv, index=False, encoding="utf-8")
print(f"\nBerhasil disimpan ke: {out_csv}")
