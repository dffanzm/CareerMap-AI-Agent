"""Reproduce UAS notebook curation, fine-tune Indo-E5 layers 10-11 by epoch, and export all artifacts.

Usage:
    python train_export.py
"""

from __future__ import annotations

import copy
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List

import joblib
import nltk
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from scipy import sparse
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import FeatureUnion
from sklearn.svm import LinearSVC
from sklearn.utils.class_weight import compute_class_weight
from transformers import AutoModel, AutoTokenizer

from src import DOMAIN_LABELS, INDOBERT_ENCODER_ID
from src.predictor import (
    build_finetuned_classifier_head,
    encode_texts_indobert,
    mean_pool_normalize,
)
from src.preprocessing import KEEP, preprocess_text
from src.skills import temukan_skill, temukan_soft_skill

RAW_PATH = Path("data/dataset_raw.csv")
ARTIFACTS_DIR = Path("artifacts")


def clean_dataset_exact_uas(raw_path: Path) -> pd.DataFrame:
    """Replicate exact data curation steps from Natural_Language_Processing_UAS.ipynb (843 -> 777)."""
    df = pd.read_csv(raw_path)
    print(f"[1] Raw dataset loaded: {df.shape}")

    if "qualifications" in df.columns:
        df = df.drop(columns=["qualifications"])

    df = df[df["label"] != "needs_review"]
    df = df.drop_duplicates(subset="description")
    df["label"] = df["label"].replace(
        {
            "web_dev": "software_dev",
            "mobile_dev": "software_dev",
            "desain_grafis": "desain",
            "ui_ux": "desain",
        }
    )

    mask_conflict = df["description"].str.contains("Membangun, menangani, dan me", regex=False, na=False)
    df = df[~mask_conflict]

    n_kata = df["description"].str.split().str.len()
    df = df[n_kata >= 20].reset_index(drop=True)

    df = df.drop(index=[604, 605, 606, 791, 793, 794]).reset_index(drop=True)
    df = df.drop(index=[4, 272, 273, 323, 324, 325, 326, 329, 332, 333, 593]).reset_index(drop=True)
    df = df.drop(index=[251, 749]).reset_index(drop=True)

    print(f"[2] Cleaned dataset: {df.shape}")
    print(df["label"].value_counts())
    return df


def export_stopwords(artifacts_dir: Path) -> set[str]:
    sw_path = artifacts_dir / "stopwords.json"
    if sw_path.exists():
        sw = set(json.loads(sw_path.read_text(encoding="utf-8"))) - KEEP
        print(f"[3] Reused cached {len(sw)} stopwords from artifacts/stopwords.json")
        return sw

    try:
        id_sw = set(nltk.corpus.stopwords.words("indonesian"))
        en_sw = set(nltk.corpus.stopwords.words("english"))
    except LookupError:
        nltk.download("stopwords", quiet=True)
        id_sw = set(nltk.corpus.stopwords.words("indonesian"))
        en_sw = set(nltk.corpus.stopwords.words("english"))

    sw = (id_sw | en_sw) - KEEP
    sw_path.write_text(json.dumps(sorted(sw), ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[3] Exported {len(sw)} stopwords to artifacts/stopwords.json")
    return sw


def precompute_layer10_inputs(
    texts: List[str],
    tokenizer,
    model,
    batch_size: int = 32,
    max_length: int = 192,
):
    """Run frozen layers 0..9 once to obtain exact inputs to Transformer layer 10 for fast CPU fine-tuning."""
    model.eval()
    h10_list = []
    mask_list = []

    with torch.no_grad():
        for start in range(0, len(texts), batch_size):
            batch = [f"passage: {str(t).strip() or 'lowongan kerja'}" for t in texts[start : start + batch_size]]
            enc = tokenizer(
                batch,
                padding="max_length",
                truncation=True,
                max_length=max_length,
                return_tensors="pt",
            )
            out = model(**enc, output_hidden_states=True)
            h10_list.append(out.hidden_states[10].cpu())
            mask_list.append(enc["attention_mask"].cpu())

    return torch.cat(h10_list, dim=0), torch.cat(mask_list, dim=0)


def forward_top2_layers(layer10, layer11, head, h10_batch, mask_batch):
    ext_mask = (1.0 - mask_batch[:, None, None, :].to(h10_batch.dtype)) * torch.finfo(h10_batch.dtype).min
    h = layer10(h10_batch, attention_mask=ext_mask)
    if isinstance(h, tuple):
        h = h[0]
    h = layer11(h, attention_mask=ext_mask)
    if isinstance(h, tuple):
        h = h[0]
    pooled = mean_pool_normalize(h, mask_batch)
    logits = head(pooled)
    return logits, pooled


def finetune_indoe5_top2_layers(
    enc_model,
    enc_tok,
    desc_texts: List[str],
    train_idx: np.ndarray,
    val_idx: np.ndarray,
    test_idx: np.ndarray,
    y_all_labels: np.ndarray,
    epochs: int = 8,
    batch_size: int = 24,
):
    """Partial end-to-end fine-tuning of Indo-E5 Transformer layers 10 & 11 + classification head."""
    torch.manual_seed(42)
    np.random.seed(42)

    label_to_id = {lbl: i for i, lbl in enumerate(DOMAIN_LABELS)}
    y_ids = np.array([label_to_id[lbl] for lbl in y_all_labels], dtype=np.int64)

    print("    Precomputing frozen Transformer layers 0..9 representations (max_length=192)...")
    h10_all, mask_all = precompute_layer10_inputs(desc_texts, enc_tok, enc_model, batch_size=32, max_length=192)

    h10_tr, mask_tr, y_tr = h10_all[train_idx], mask_all[train_idx], torch.tensor(y_ids[train_idx], dtype=torch.long)
    h10_va, mask_va, y_va = h10_all[val_idx], mask_all[val_idx], torch.tensor(y_ids[val_idx], dtype=torch.long)
    h10_te, mask_te, y_te = h10_all[test_idx], mask_all[test_idx], torch.tensor(y_ids[test_idx], dtype=torch.long)

    # Freeze layers 0..9, unfreeze Transformer layers 10 & 11 + classification head
    for p in enc_model.parameters():
        p.requires_grad = False

    layer10 = enc_model.encoder.layer[10]
    layer11 = enc_model.encoder.layer[11]
    for p in layer10.parameters():
        p.requires_grad = True
    for p in layer11.parameters():
        p.requires_grad = True

    head = build_finetuned_classifier_head(hidden_size=enc_model.config.hidden_size, num_classes=len(DOMAIN_LABELS))

    trainable_params = sum(p.numel() for p in layer10.parameters()) + sum(p.numel() for p in layer11.parameters()) + sum(p.numel() for p in head.parameters())
    print(f"    Fine-tuning Indo-E5 Layers 10-11 + Head ({trainable_params:,} trainable params, {epochs} epochs)...")

    class_weights = compute_class_weight("balanced", classes=np.arange(len(DOMAIN_LABELS)), y=y_ids[train_idx])
    criterion = nn.CrossEntropyLoss(weight=torch.tensor(class_weights, dtype=torch.float32))

    optimizer = torch.optim.AdamW(
        [
            {"params": list(layer10.parameters()) + list(layer11.parameters()), "lr": 8e-5, "weight_decay": 0.01},
            {"params": head.parameters(), "lr": 1.5e-3, "weight_decay": 0.01},
        ]
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=5e-6)

    history = []
    best_score = -1.0
    best_state = None
    best_epoch = 1

    n_train = len(y_tr)
    for ep in range(1, epochs + 1):
        layer10.train()
        layer11.train()
        head.train()

        perm = torch.randperm(n_train)
        running_loss = 0.0
        tr_preds = []
        tr_targets = []

        for start in range(0, n_train, batch_size):
            idx = perm[start : start + batch_size]
            optimizer.zero_grad()
            logits, _ = forward_top2_layers(layer10, layer11, head, h10_tr[idx], mask_tr[idx])
            loss = criterion(logits, y_tr[idx])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                list(layer10.parameters()) + list(layer11.parameters()) + list(head.parameters()),
                max_norm=1.0,
            )
            optimizer.step()

            running_loss += float(loss.item()) * len(idx)
            tr_preds.extend(logits.argmax(dim=-1).cpu().tolist())
            tr_targets.extend(y_tr[idx].cpu().tolist())

        scheduler.step()
        train_loss = running_loss / n_train
        train_acc = accuracy_score(tr_targets, tr_preds)

        # Validation evaluation
        layer10.eval()
        layer11.eval()
        head.eval()
        val_logits_list = []
        with torch.no_grad():
            for start in range(0, len(y_va), batch_size):
                lg, _ = forward_top2_layers(
                    layer10, layer11, head, h10_va[start : start + batch_size], mask_va[start : start + batch_size]
                )
                val_logits_list.append(lg)
        val_logits = torch.cat(val_logits_list, dim=0)
        val_loss = float(criterion(val_logits, y_va).item())
        val_preds = val_logits.argmax(dim=-1).cpu().numpy()
        val_acc = accuracy_score(y_va.numpy(), val_preds)
        val_f1 = f1_score(y_va.numpy(), val_preds, average="macro")

        history.append(
            {
                "epoch": ep,
                "train_loss": round(train_loss, 4),
                "val_loss": round(val_loss, 4),
                "train_acc": round(float(train_acc), 4),
                "val_acc": round(float(val_acc), 4),
                "val_macro_f1": round(float(val_f1), 4),
            }
        )
        print(
            f"      Epoch {ep:02d}/{epochs:02d} | train_loss={train_loss:.4f} acc={train_acc:.4f} "
            f"| val_loss={val_loss:.4f} acc={val_acc:.4f} f1={val_f1:.4f}"
        )

        # Track best checkpoint by val_macro_f1 (tie-break by lower val_loss)
        score = val_f1 - 0.02 * val_loss
        if score > best_score:
            best_score = score
            best_epoch = ep
            best_state = {
                "layer10": copy.deepcopy(layer10.state_dict()),
                "layer11": copy.deepcopy(layer11.state_dict()),
                "head": copy.deepcopy(head.state_dict()),
            }

    # Restore best checkpoint
    layer10.load_state_dict(best_state["layer10"])
    layer11.load_state_dict(best_state["layer11"])
    head.load_state_dict(best_state["head"])
    layer10.eval()
    layer11.eval()
    head.eval()

    # Final Val & Test probabilities
    def predict_proba_split(h10_s, mask_s):
        probs_all = []
        with torch.no_grad():
            for start in range(0, len(h10_s), batch_size):
                lg, _ = forward_top2_layers(
                    layer10, layer11, head, h10_s[start : start + batch_size], mask_s[start : start + batch_size]
                )
                probs_all.append(torch.softmax(lg, dim=-1).cpu().numpy())
        return np.vstack(probs_all)

    val_probs = predict_proba_split(h10_va, mask_va)
    test_probs = predict_proba_split(h10_te, mask_te)
    val_preds_lbl = [DOMAIN_LABELS[i] for i in val_probs.argmax(axis=1)]
    test_preds_lbl = [DOMAIN_LABELS[i] for i in test_probs.argmax(axis=1)]

    # Save compact fp16 delta (only layers 10 & 11 + classification head -> ~7 MB!)
    encoder_delta = {}
    for name, tensor in enc_model.state_dict().items():
        if name.startswith("encoder.layer.10.") or name.startswith("encoder.layer.11."):
            encoder_delta[name] = tensor.detach().cpu().half()

    head_state = {k: v.detach().cpu().half() for k, v in head.state_dict().items()}
    ckpt = {
        "base_model_id": INDOBERT_ENCODER_ID,
        "finetuned_layers": ["encoder.layer.10", "encoder.layer.11"],
        "hidden_size": enc_model.config.hidden_size,
        "classes": DOMAIN_LABELS,
        "best_epoch": best_epoch,
        "trainable_params": trainable_params,
        "encoder_delta": encoder_delta,
        "head_state": head_state,
    }
    torch.save(ckpt, ARTIFACTS_DIR / "indoe5_finetuned.pt")
    size_mb = (ARTIFACTS_DIR / "indoe5_finetuned.pt").stat().st_size / 1e6
    print(f"    Saved artifacts/indoe5_finetuned.pt ({size_mb:.2f} MB, best_epoch={best_epoch})")

    return val_preds_lbl, test_preds_lbl, val_probs, test_probs, history, best_epoch, trainable_params


def main() -> None:
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Clean dataset
    df = clean_dataset_exact_uas(RAW_PATH)
    sw = export_stopwords(ARTIFACTS_DIR)

    # 2. Preprocess all descriptions + expanded hard/soft skill extraction
    print("[4] Running 5-step NLP text preprocessing & expanded 150+ skill extraction...")
    df["text_clean"] = df["description"].map(lambda x: preprocess_text(x, stopwords_set=sw))
    df["skills_detected"] = df["text_clean"].map(lambda x: ", ".join(sorted(temukan_skill(x))))
    df["soft_skills_detected"] = df["text_clean"].map(lambda x: ", ".join(sorted(temukan_soft_skill(x))))
    df.to_csv(ARTIFACTS_DIR / "dataset_clean.csv", index=False, encoding="utf-8")

    cov_ge2 = (df["skills_detected"].map(lambda s: len([x for x in s.split(",") if x.strip()])) >= 2).mean() * 100
    print(f"    Saved artifacts/dataset_clean.csv ({len(df)} rows | >=2 hard skills coverage: {cov_ge2:.1f}%)")

    # 3. Exact 70/15/15 stratified split (seed=42)
    train_df, temp_df = train_test_split(
        df, test_size=0.30, stratify=df["label"], random_state=42
    )
    val_df, test_df = train_test_split(
        temp_df, test_size=0.50, stratify=temp_df["label"], random_state=42
    )
    train_idx = train_df.index.to_numpy()
    val_idx = val_df.index.to_numpy()
    test_idx = test_df.index.to_numpy()
    print(f"[5] Split sizes -> Train: {len(train_df)} | Val: {len(val_df)} | Test: {len(test_df)}")

    # 4. Upgraded Lexical Model: Word (1,2) + Char_wb (3,5) TF-IDF + Calibrated LinearSVC
    tfidf = FeatureUnion(
        [
            ("word", TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_df=0.9, sublinear_tf=True)),
            ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=3, max_df=0.9, sublinear_tf=True)),
        ]
    )
    Xtr = tfidf.fit_transform(train_df["text_clean"])
    Xva = tfidf.transform(val_df["text_clean"])
    Xte = tfidf.transform(test_df["text_clean"])

    cal_svm = CalibratedClassifierCV(
        LinearSVC(C=1.0, class_weight="balanced", random_state=42),
        cv=5,
        method="sigmoid",
    )
    cal_svm.fit(Xtr, train_df["label"])
    svm_val_probs = cal_svm.predict_proba(Xva)
    svm_test_probs = cal_svm.predict_proba(Xte)
    pred_svm_val = cal_svm.predict(Xva)
    pred_svm_test = cal_svm.predict(Xte)

    svm_val_acc = accuracy_score(val_df["label"], pred_svm_val)
    svm_val_f1 = f1_score(val_df["label"], pred_svm_val, average="macro")
    svm_test_acc = accuracy_score(test_df["label"], pred_svm_test)
    svm_test_f1 = f1_score(test_df["label"], pred_svm_test, average="macro")
    print(
        f"[6] Word+Char TF-IDF + LinearSVC -> Val Acc: {svm_val_acc:.4f} (F1: {svm_val_f1:.4f}) | "
        f"Test Acc: {svm_test_acc:.4f} (F1: {svm_test_f1:.4f})"
    )

    joblib.dump({"tfidf": tfidf, "clf": cal_svm}, ARTIFACTS_DIR / "tfidf_svm.joblib", compress=3)
    job_tfidf = tfidf.transform(df["text_clean"])
    sparse.save_npz(ARTIFACTS_DIR / "job_tfidf.npz", job_tfidf)

    # 5. Load Pre-trained Indonesian Transformer & evaluate Frozen Linear Probe baseline
    print(f"[7] Loading Hugging Face Pre-trained Transformer: {INDOBERT_ENCODER_ID} ...")
    enc_tok = AutoTokenizer.from_pretrained(INDOBERT_ENCODER_ID)
    enc_model = AutoModel.from_pretrained(INDOBERT_ENCODER_ID, low_cpu_mem_usage=True)

    desc_texts = df["description"].fillna("").tolist()
    print("    Evaluating Frozen Indo-E5 + Logistic Regression (Linear Probe baseline)...")
    frozen_desc_emb = encode_texts_indobert(
        desc_texts, enc_tok, enc_model, batch_size=32, max_length=256, prefix="passage: "
    )
    indobert_clf = LogisticRegression(C=3.0, max_iter=1000, class_weight="balanced", random_state=42)
    indobert_clf.fit(frozen_desc_emb[train_idx], train_df["label"])
    pred_probe_val = indobert_clf.predict(frozen_desc_emb[val_idx])
    pred_probe_test = indobert_clf.predict(frozen_desc_emb[test_idx])
    probe_val_acc = accuracy_score(val_df["label"], pred_probe_val)
    probe_val_f1 = f1_score(val_df["label"], pred_probe_val, average="macro")
    probe_test_acc = accuracy_score(test_df["label"], pred_probe_test)
    probe_test_f1 = f1_score(test_df["label"], pred_probe_test, average="macro")
    print(
        f"    Frozen Indo-E5 Linear Probe -> Val Acc: {probe_val_acc:.4f} (F1: {probe_val_f1:.4f}) | "
        f"Test Acc: {probe_test_acc:.4f} (F1: {probe_test_f1:.4f})"
    )
    joblib.dump(indobert_clf, ARTIFACTS_DIR / "indobert_clf.joblib", compress=3)

    # 6. Partial End-to-End Fine-Tuning of Indo-E5 Layers 10 & 11 (8 Epochs)
    print("[8] Running Partial End-to-End Fine-Tuning of Indo-E5 (Layers 10 & 11)...")
    ft_val_pred, ft_test_pred, ft_val_probs, ft_test_probs, ft_history, best_ep, trainable_params = (
        finetune_indoe5_top2_layers(
            enc_model=enc_model,
            enc_tok=enc_tok,
            desc_texts=desc_texts,
            train_idx=train_idx,
            val_idx=val_idx,
            test_idx=test_idx,
            y_all_labels=df["label"].to_numpy(),
            epochs=8,
            batch_size=24,
        )
    )
    ft_val_acc = accuracy_score(val_df["label"], ft_val_pred)
    ft_val_f1 = f1_score(val_df["label"], ft_val_pred, average="macro")
    ft_test_acc = accuracy_score(test_df["label"], ft_test_pred)
    ft_test_f1 = f1_score(test_df["label"], ft_test_pred, average="macro")
    print(
        f"    Fine-Tuned Indo-E5 (Best Ep {best_ep}) -> Val Acc: {ft_val_acc:.4f} (F1: {ft_val_f1:.4f}) | "
        f"Test Acc: {ft_test_acc:.4f} (F1: {ft_test_f1:.4f})"
    )

    # 7. Evaluate Deployed Ensemble (55% Fine-Tuned Indo-E5 + 45% Word+Char TF-IDF SVM)
    # Align SVM probability columns to DOMAIN_LABELS order
    svm_col_order = [list(cal_svm.classes_).index(lbl) for lbl in DOMAIN_LABELS]
    ens_val_probs = 0.55 * ft_val_probs + 0.45 * svm_val_probs[:, svm_col_order]
    ens_test_probs = 0.55 * ft_test_probs + 0.45 * svm_test_probs[:, svm_col_order]
    ens_val_pred = [DOMAIN_LABELS[i] for i in ens_val_probs.argmax(axis=1)]
    ens_test_pred = [DOMAIN_LABELS[i] for i in ens_test_probs.argmax(axis=1)]

    ens_val_acc = accuracy_score(val_df["label"], ens_val_pred)
    ens_val_f1 = f1_score(val_df["label"], ens_val_pred, average="macro")
    ens_test_acc = accuracy_score(test_df["label"], ens_test_pred)
    ens_test_f1 = f1_score(test_df["label"], ens_test_pred, average="macro")
    print(
        f"[9] Deployed Ensemble (Fine-Tuned Indo-E5 + Word+Char SVM) -> Val Acc: {ens_val_acc:.4f} (F1: {ens_val_f1:.4f}) | "
        f"Test Acc: {ens_test_acc:.4f} (F1: {ens_test_f1:.4f})"
    )

    # 8. Re-encode all 777 jobs (title + description) with Fine-Tuned Indo-E5 for domain-adapted retrieval
    retrieval_texts = (df["title"].fillna("") + ". " + df["description"].fillna("")).tolist()
    print(f"[10] Encoding all {len(retrieval_texts)} jobs with Fine-Tuned Indo-E5 for Semantic Retrieval...")
    all_embeddings = encode_texts_indobert(
        retrieval_texts, enc_tok, enc_model, batch_size=32, max_length=256, prefix="passage: "
    )
    np.save(ARTIFACTS_DIR / "job_embeddings.npy", all_embeddings)

    # 9. Compute Market Demand Statistics (Hard Skills + Soft Skills)
    freq_by_domain: Dict[str, Counter] = defaultdict(Counter)
    soft_by_domain: Dict[str, Counter] = defaultdict(Counter)
    for _, row in df.iterrows():
        for sk in temukan_skill(row["text_clean"]):
            freq_by_domain[row["label"]][sk] += 1
        for ssk in temukan_soft_skill(row["text_clean"]):
            soft_by_domain[row["label"]][ssk] += 1

    domain_counts = df["label"].value_counts().to_dict()
    source_counts = df["source"].value_counts().to_dict()

    skill_demand_pct: Dict[str, Dict[str, float]] = {}
    skill_demand_counts: Dict[str, Dict[str, int]] = {}
    soft_skill_demand_pct: Dict[str, Dict[str, float]] = {}
    for label in DOMAIN_LABELS:
        n_total = domain_counts.get(label, 1)
        most_common = freq_by_domain[label].most_common(30)
        skill_demand_counts[label] = {s: int(c) for s, c in most_common}
        skill_demand_pct[label] = {s: round(c / n_total * 100.0, 1) for s, c in most_common}
        soft_skill_demand_pct[label] = {
            s: round(c / n_total * 100.0, 1) for s, c in soft_by_domain[label].most_common(12)
        }

    market_stats = {
        "total_raw": 843,
        "total_clean": int(len(df)),
        "split": {"train": int(len(train_df)), "val": int(len(val_df)), "test": int(len(test_df))},
        "domain_counts": {k: int(v) for k, v in domain_counts.items()},
        "source_counts": {k: int(v) for k, v in source_counts.items()},
        "skill_demand_counts": skill_demand_counts,
        "skill_demand_pct": skill_demand_pct,
        "soft_skill_demand_pct": soft_skill_demand_pct,
        "finetune_meta": {
            "base_model": INDOBERT_ENCODER_ID,
            "unfrozen_layers": "encoder.layer.10, encoder.layer.11 + MLP Head",
            "trainable_params": int(trainable_params),
            "epochs": len(ft_history),
            "best_epoch": int(best_ep),
            "optimizer": "AdamW (lr=8e-5 Transformer / 1.5e-3 Head) + CosineAnnealingLR",
            "history": ft_history,
        },
        "benchmarks": [
            {
                "model": "Ensemble (Fine-Tuned Indo-E5 + Word+Char SVM)",
                "type": "Dual Production Ensemble",
                "val_accuracy": round(float(ens_val_acc), 4),
                "val_macro_f1": round(float(ens_val_f1), 4),
                "test_accuracy": round(float(ens_test_acc), 4),
                "test_macro_f1": round(float(ens_test_f1), 4),
                "deployed": True,
            },
            {
                "model": "Fine-Tuned Indo-E5 (Layers 10-11, 8 Epochs)",
                "type": f"Fine-Tuned Transformer ({INDOBERT_ENCODER_ID})",
                "val_accuracy": round(float(ft_val_acc), 4),
                "val_macro_f1": round(float(ft_val_f1), 4),
                "test_accuracy": round(float(ft_test_acc), 4),
                "test_macro_f1": round(float(ft_test_f1), 4),
                "deployed": True,
            },
            {
                "model": "Frozen Indo-E5 + LogReg",
                "type": "Transfer Learning Linear Probe",
                "val_accuracy": round(float(probe_val_acc), 4),
                "val_macro_f1": round(float(probe_val_f1), 4),
                "test_accuracy": round(float(probe_test_acc), 4),
                "test_macro_f1": round(float(probe_test_f1), 4),
                "deployed": False,
            },
            {
                "model": "Word+Char TF-IDF + LinearSVC",
                "type": "Hybrid Lexical Supervised ML",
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
            "tfidf_svm_test": confusion_matrix(test_df["label"], pred_svm_test, labels=DOMAIN_LABELS).tolist(),
            "indobert_test": confusion_matrix(test_df["label"], ft_test_pred, labels=DOMAIN_LABELS).tolist(),
            "ensemble_test": confusion_matrix(test_df["label"], ens_test_pred, labels=DOMAIN_LABELS).tolist(),
        },
        "classification_reports": {
            "tfidf_svm_test": classification_report(
                test_df["label"], pred_svm_test, labels=DOMAIN_LABELS, output_dict=True, zero_division=0
            ),
            "indobert_test": classification_report(
                test_df["label"], ft_test_pred, labels=DOMAIN_LABELS, output_dict=True, zero_division=0
            ),
            "ensemble_test": classification_report(
                test_df["label"], ens_test_pred, labels=DOMAIN_LABELS, output_dict=True, zero_division=0
            ),
        },
    }

    (ARTIFACTS_DIR / "market_stats.json").write_text(
        json.dumps(market_stats, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print("[11] Saved artifacts/market_stats.json successfully! Fine-tuning & export complete.")


if __name__ == "__main__":
    main()
