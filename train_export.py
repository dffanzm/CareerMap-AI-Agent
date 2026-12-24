"""Reproduce UAS notebook cleaning/splitting and export all model artifacts for Streamlit.

Usage:
    python train_export.py
"""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict

import joblib
import nltk
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split
from sklearn.svm import LinearSVC
from transformers import AutoModel, AutoTokenizer

from src import DOMAIN_LABELS, INDOBERT_ENCODER_ID
from src.predictor import encode_texts_indobert
from src.preprocessing import KEEP, preprocess_text
from src.skills import temukan_skill

RAW_PATH = Path("data/dataset_raw.csv")
ARTIFACTS_DIR = Path("artifacts")


def clean_dataset_exact_uas(raw_path: Path) -> pd.DataFrame:
    """Replicate exact data curation steps from Natural_Language_Processing_UAS.ipynb (843 -> 777)."""
    df = pd.read_csv(raw_path)
    print(f"[1] Raw dataset loaded: {df.shape}")

    # Cell 13: drop qualifications
    if "qualifications" in df.columns:
        df = df.drop(columns=["qualifications"])

    # Cell 15: drop needs_review
    df = df[df["label"] != "needs_review"]

    # Cell 21: deduplicate by description
    df = df.drop_duplicates(subset="description")

    # Cell 23: consolidate 6 labels -> 4 primary domains
    df["label"] = df["label"].replace(
        {
            "web_dev": "software_dev",
            "mobile_dev": "software_dev",
            "desain_grafis": "desain",
            "ui_ux": "desain",
        }
    )

    # Cell 28-29: remove boilerplate conflict row
    mask_conflict = df["description"].str.contains("Membangun, menangani, dan me", regex=False, na=False)
    df = df[~mask_conflict]

    # Cell 34: remove descriptions < 20 words
    n_kata = df["description"].str.split().str.len()
    df = df[n_kata >= 20].reset_index(drop=True)

    # Cell 37: remove non-software QA rows
    df = df.drop(index=[604, 605, 606, 791, 793, 794]).reset_index(drop=True)

    # Cell 41: remove 11 non-IT engineering rows
    df = df.drop(index=[4, 272, 273, 323, 324, 325, 326, 329, 332, 333, 593]).reset_index(drop=True)

    # Cell 44: remove final 2 non-IT outlier rows
    df = df.drop(index=[251, 749]).reset_index(drop=True)

    print(f"[2] Cleaned dataset: {df.shape}")
    print(df["label"].value_counts())
    return df


def export_stopwords(artifacts_dir: Path) -> set[str]:
    try:
        id_sw = set(nltk.corpus.stopwords.words("indonesian"))
        en_sw = set(nltk.corpus.stopwords.words("english"))
    except LookupError:
        nltk.download("stopwords", quiet=True)
        id_sw = set(nltk.corpus.stopwords.words("indonesian"))
        en_sw = set(nltk.corpus.stopwords.words("english"))

    sw = (id_sw | en_sw) - KEEP
    (artifacts_dir / "stopwords.json").write_text(
        json.dumps(sorted(sw), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"[3] Exported {len(sw)} stopwords to artifacts/stopwords.json")
    return sw


def main() -> None:
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Clean dataset
    df = clean_dataset_exact_uas(RAW_PATH)
    sw = export_stopwords(ARTIFACTS_DIR)

    # 2. Preprocess all descriptions (text_clean, validated optimal vs stemming in UAS notebook)
    print("[4] Running 5-step NLP text preprocessing...")
    df["text_clean"] = df["description"].map(lambda x: preprocess_text(x, stopwords_set=sw))
    df["skills_detected"] = df["text_clean"].map(lambda x: ", ".join(sorted(temukan_skill(x))))
    df.to_csv(ARTIFACTS_DIR / "dataset_clean.csv", index=False, encoding="utf-8")
    print(f"    Saved artifacts/dataset_clean.csv ({len(df)} rows)")

    # 3. Exact 70/15/15 stratified split (seed=42)
    train_df, temp_df = train_test_split(
        df, test_size=0.30, stratify=df["label"], random_state=42
    )
    val_df, test_df = train_test_split(
        temp_df, test_size=0.50, stratify=temp_df["label"], random_state=42
    )
    print(f"[5] Split sizes -> Train: {len(train_df)} | Val: {len(val_df)} | Test: {len(test_df)}")

    # 4. Train TF-IDF + LinearSVC (exact notebook config) & Calibrated wrapper for probabilities
    tfidf = TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_df=0.9, sublinear_tf=True)
    Xtr = tfidf.fit_transform(train_df["text_clean"])
    Xva = tfidf.transform(val_df["text_clean"])
    Xte = tfidf.transform(test_df["text_clean"])

    raw_svm = LinearSVC(C=1.0, class_weight="balanced", random_state=42)
    raw_svm.fit(Xtr, train_df["label"])
    pred_svm_val = raw_svm.predict(Xva)
    pred_svm_test = raw_svm.predict(Xte)

    svm_val_acc = accuracy_score(val_df["label"], pred_svm_val)
    svm_val_f1 = f1_score(val_df["label"], pred_svm_val, average="macro")
    svm_test_acc = accuracy_score(test_df["label"], pred_svm_test)
    svm_test_f1 = f1_score(test_df["label"], pred_svm_test, average="macro")
    print(f"[6] Raw TF-IDF + LinearSVC -> Val Acc: {svm_val_acc:.4f} (F1: {svm_val_f1:.4f}) | Test Acc: {svm_test_acc:.4f} (F1: {svm_test_f1:.4f})")

    cal_svm = CalibratedClassifierCV(
        LinearSVC(C=1.0, class_weight="balanced", random_state=42),
        cv=5,
        method="sigmoid",
    )
    cal_svm.fit(Xtr, train_df["label"])
    pred_cal_test = cal_svm.predict(Xte)
    cal_test_acc = accuracy_score(test_df["label"], pred_cal_test)
    cal_test_f1 = f1_score(test_df["label"], pred_cal_test, average="macro")
    print(f"    Calibrated TF-IDF + LinearSVC -> Test Acc: {cal_test_acc:.4f} (F1: {cal_test_f1:.4f})")

    joblib.dump({"tfidf": tfidf, "clf": cal_svm}, ARTIFACTS_DIR / "tfidf_svm.joblib", compress=3)
    job_tfidf = tfidf.transform(df["text_clean"])
    sparse.save_npz(ARTIFACTS_DIR / "job_tfidf.npz", job_tfidf)
    print("    Saved artifacts/tfidf_svm.joblib & artifacts/job_tfidf.npz")

    # 5. Pre-trained Hugging Face Indonesian Transformer Embeddings & Classifier
    print(f"[7] Loading Hugging Face Pre-trained Transformer: {INDOBERT_ENCODER_ID} ...")
    enc_tok = AutoTokenizer.from_pretrained(INDOBERT_ENCODER_ID)
    enc_model = AutoModel.from_pretrained(INDOBERT_ENCODER_ID, low_cpu_mem_usage=True)

    # Encode description-only for strictly fair apples-to-apples classification benchmark (same input as SVM & BiLSTM)
    desc_texts = df["description"].fillna("").tolist()
    print(f"    Encoding all {len(desc_texts)} job descriptions (fair classification input)...")
    desc_embeddings = encode_texts_indobert(
        desc_texts, enc_tok, enc_model, batch_size=32, max_length=256, prefix="passage: "
    )

    # Encode title + description for rich semantic job retrieval
    retrieval_texts = (df["title"].fillna("") + ". " + df["description"].fillna("")).tolist()
    print(f"    Encoding all {len(retrieval_texts)} jobs (title + description for semantic retrieval)...")
    all_embeddings = encode_texts_indobert(
        retrieval_texts, enc_tok, enc_model, batch_size=32, max_length=256, prefix="passage: "
    )
    np.save(ARTIFACTS_DIR / "job_embeddings.npy", all_embeddings)
    print(f"    Saved artifacts/job_embeddings.npy shape={all_embeddings.shape}")

    Xtr_bert = desc_embeddings[train_df.index.to_numpy()]
    Xva_bert = desc_embeddings[val_df.index.to_numpy()]
    Xte_bert = desc_embeddings[test_df.index.to_numpy()]

    indobert_clf = LogisticRegression(
        C=3.0,
        max_iter=1000,
        class_weight="balanced",
        random_state=42,
    )
    indobert_clf.fit(Xtr_bert, train_df["label"])
    pred_bert_val = indobert_clf.predict(Xva_bert)
    pred_bert_test = indobert_clf.predict(Xte_bert)

    bert_val_acc = accuracy_score(val_df["label"], pred_bert_val)
    bert_val_f1 = f1_score(val_df["label"], pred_bert_val, average="macro")
    bert_test_acc = accuracy_score(test_df["label"], pred_bert_test)
    bert_test_f1 = f1_score(test_df["label"], pred_bert_test, average="macro")
    print(
        f"[8] Pre-trained Indo-E5 + LogReg (description-only) -> Val Acc: {bert_val_acc:.4f} (F1: {bert_val_f1:.4f}) | "
        f"Test Acc: {bert_test_acc:.4f} (F1: {bert_test_f1:.4f})"
    )
    joblib.dump(indobert_clf, ARTIFACTS_DIR / "indobert_clf.joblib", compress=3)

    # 6. Compute Market Skill Demand Statistics & Benchmark Metadata
    freq_by_domain: Dict[str, Counter] = defaultdict(Counter)
    for _, row in df.iterrows():
        for sk in temukan_skill(row["text_clean"]):
            freq_by_domain[row["label"]][sk] += 1

    domain_counts = df["label"].value_counts().to_dict()
    source_counts = df["source"].value_counts().to_dict()

    skill_demand_pct: Dict[str, Dict[str, float]] = {}
    skill_demand_counts: Dict[str, Dict[str, int]] = {}
    for label in DOMAIN_LABELS:
        n_total = domain_counts.get(label, 1)
        most_common = freq_by_domain[label].most_common(25)
        skill_demand_counts[label] = {s: int(c) for s, c in most_common}
        skill_demand_pct[label] = {s: round(c / n_total * 100.0, 1) for s, c in most_common}

    svm_cm = confusion_matrix(test_df["label"], pred_svm_test, labels=DOMAIN_LABELS).tolist()
    bert_cm = confusion_matrix(test_df["label"], pred_bert_test, labels=DOMAIN_LABELS).tolist()
    svm_report = classification_report(
        test_df["label"], pred_svm_test, labels=DOMAIN_LABELS, output_dict=True, zero_division=0
    )
    bert_report = classification_report(
        test_df["label"], pred_bert_test, labels=DOMAIN_LABELS, output_dict=True, zero_division=0
    )

    market_stats = {
        "total_raw": 843,
        "total_clean": int(len(df)),
        "split": {"train": int(len(train_df)), "val": int(len(val_df)), "test": int(len(test_df))},
        "domain_counts": {k: int(v) for k, v in domain_counts.items()},
        "source_counts": {k: int(v) for k, v in source_counts.items()},
        "skill_demand_counts": skill_demand_counts,
        "skill_demand_pct": skill_demand_pct,
        "benchmarks": [
            {
                "model": "TF-IDF + LinearSVC",
                "type": "Supervised ML (Notebook UAS)",
                "val_accuracy": round(float(svm_val_acc), 4),
                "val_macro_f1": round(float(svm_val_f1), 4),
                "test_accuracy": round(float(svm_test_acc), 4),
                "test_macro_f1": round(float(svm_test_f1), 4),
                "deployed": True,
            },
            {
                "model": "FastText Pretrained + BiLSTM",
                "type": "Deep Learning (Notebook UAS)",
                "val_accuracy": 0.9829,
                "val_macro_f1": 0.9765,
                "test_accuracy": 0.9487,
                "test_macro_f1": 0.9383,
                "deployed": False,
            },
            {
                "model": "Pre-trained Indo-E5 + LogReg",
                "type": f"Hugging Face Transformer ({INDOBERT_ENCODER_ID})",
                "val_accuracy": round(float(bert_val_acc), 4),
                "val_macro_f1": round(float(bert_val_f1), 4),
                "test_accuracy": round(float(bert_test_acc), 4),
                "test_macro_f1": round(float(bert_test_f1), 4),
                "deployed": True,
            },
            {
                "model": "Embedding Scratch + BiLSTM",
                "type": "Deep Learning Ablation (Notebook UAS)",
                "val_accuracy": 0.9402,
                "val_macro_f1": 0.9277,
                "test_accuracy": 0.9231,
                "test_macro_f1": 0.9096,
                "deployed": False,
            },
        ],
        "confusion_matrices": {
            "labels": DOMAIN_LABELS,
            "tfidf_svm_test": svm_cm,
            "indobert_test": bert_cm,
        },
        "classification_reports": {
            "tfidf_svm_test": svm_report,
            "indobert_test": bert_report,
        },
    }

    (ARTIFACTS_DIR / "market_stats.json").write_text(
        json.dumps(market_stats, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print("[9] Saved artifacts/market_stats.json successfully! All artifacts ready.")


if __name__ == "__main__":
    main()
