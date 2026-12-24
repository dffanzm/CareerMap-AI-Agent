"""Model loader, Hugging Face IndoBERT tokenizer/encoder, dual classifier, and semantic retriever."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional

import joblib
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.metrics.pairwise import cosine_similarity

from src import DOMAIN_DISPLAY, DOMAIN_LABELS, INDOBERT_ENCODER_ID, INDOBERT_TOKENIZER_ID
from src.preprocessing import preprocess_text
from src.skills import temukan_skill


def encode_texts_indobert(
    texts: List[str],
    tokenizer: Any,
    model: Any,
    batch_size: int = 32,
    max_length: int = 256,
    prefix: str = "",
) -> np.ndarray:
    """Compute L2-normalized mean-pooled embeddings using a Hugging Face Transformer."""
    import torch

    model.eval()
    all_vecs: List[np.ndarray] = []

    with torch.no_grad():
        for start in range(0, len(texts), batch_size):
            batch = [
                f"{prefix}{str(t).strip() if str(t).strip() else 'lowongan kerja'}"
                for t in texts[start : start + batch_size]
            ]
            encoded = tokenizer(
                batch,
                padding=True,
                truncation=True,
                max_length=max_length,
                return_tensors="pt",
            )
            outputs = model(**encoded)
            hidden = outputs.last_hidden_state  # (B, L, D)
            mask = encoded["attention_mask"].unsqueeze(-1).float()  # (B, L, 1)
            summed = (hidden * mask).sum(dim=1)
            counts = mask.sum(dim=1).clamp(min=1e-9)
            pooled = summed / counts
            pooled = torch.nn.functional.normalize(pooled, p=2, dim=1)
            all_vecs.append(pooled.cpu().numpy().astype(np.float32))

    if not all_vecs:
        return np.zeros((0, 384), dtype=np.float32)
    return np.vstack(all_vecs)


class CareerMapModels:
    """Unified runtime container for CareerMap ML + Hugging Face Pre-trained Transformer models."""

    def __init__(self, artifacts_dir: str | Path = "artifacts") -> None:
        self.artifacts_dir = Path(artifacts_dir)
        self.dataset: pd.DataFrame = pd.read_csv(self.artifacts_dir / "dataset_clean.csv")
        self.market_stats: Dict[str, Any] = json.loads(
            (self.artifacts_dir / "market_stats.json").read_text(encoding="utf-8")
        )

        # Classical supervised pipeline (TF-IDF + Calibrated LinearSVC)
        svm_bundle = joblib.load(self.artifacts_dir / "tfidf_svm.joblib")
        self.tfidf = svm_bundle["tfidf"]
        self.svm_clf = svm_bundle["clf"]
        self.job_tfidf = sparse.load_npz(self.artifacts_dir / "job_tfidf.npz")

        # Pre-trained IndoBERT classification head + precomputed 777-job embeddings
        self.indobert_clf = joblib.load(self.artifacts_dir / "indobert_clf.joblib")
        self.job_embeddings: np.ndarray = np.load(self.artifacts_dir / "job_embeddings.npy")

        # Hugging Face Pre-trained Models (lazy-loaded on first use or eager via warmup)
        self._wp_tokenizer: Any = None
        self._enc_tokenizer: Any = None
        self._enc_model: Any = None

    @property
    def wp_tokenizer(self) -> Any:
        """WordPiece tokenizer from indobenchmark/indobert-base-p1 (UTS design)."""
        if self._wp_tokenizer is None:
            from transformers import AutoTokenizer

            self._wp_tokenizer = AutoTokenizer.from_pretrained(INDOBERT_TOKENIZER_ID)
        return self._wp_tokenizer

    def _ensure_encoder(self) -> None:
        """Load safetensors-native Indonesian Pre-trained Transformer from Hugging Face."""
        if self._enc_model is None or self._enc_tokenizer is None:
            from transformers import AutoModel, AutoTokenizer

            self._enc_tokenizer = AutoTokenizer.from_pretrained(INDOBERT_ENCODER_ID)
            self._enc_model = AutoModel.from_pretrained(
                INDOBERT_ENCODER_ID,
                low_cpu_mem_usage=True,
            )
            self._enc_model.eval()

    def warmup_transformers(self) -> None:
        """Pre-load Hugging Face tokenizer & encoder cleanly during app startup."""
        _ = self.wp_tokenizer
        self._ensure_encoder()

    # ------------------------------------------------------------------
    # 1. WordPiece Tokenization (indobenchmark/indobert-base-p1)
    # ------------------------------------------------------------------
    def tokenize_wordpiece(self, text: str, max_length: int = 128) -> Dict[str, Any]:
        tok = self.wp_tokenizer
        encoded = tok(text, truncation=True, max_length=max_length)
        input_ids: List[int] = encoded["input_ids"]
        attention_mask: List[int] = encoded["attention_mask"]
        tokens: List[str] = tok.convert_ids_to_tokens(input_ids)
        subwords = [t for t in tokens if t.startswith("##")]

        return {
            "model_id": INDOBERT_TOKENIZER_ID,
            "tokens": tokens,
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "num_tokens": len(tokens),
            "subwords": subwords,
            "num_subwords": len(subwords),
            "cls_token": tok.cls_token,
            "cls_id": tok.cls_token_id,
            "sep_token": tok.sep_token,
            "sep_id": tok.sep_token_id,
            "vocab_size": tok.vocab_size,
            "pairs": list(zip(tokens, input_ids)),
        }

    # ------------------------------------------------------------------
    # 2. Domain Classification: TF-IDF + LinearSVC vs Pre-trained IndoBERT
    # ------------------------------------------------------------------
    def predict_domain_svm(self, text: str) -> Dict[str, Any]:
        cleaned = preprocess_text(text)
        vec = self.tfidf.transform([cleaned])
        probs_arr = self.svm_clf.predict_proba(vec)[0]
        classes = list(self.svm_clf.classes_)
        probs = {cls: float(p) for cls, p in zip(classes, probs_arr)}
        best_domain = max(probs, key=probs.get)
        return {
            "model_name": "TF-IDF + LinearSVC",
            "domain": best_domain,
            "domain_display": DOMAIN_DISPLAY[best_domain],
            "confidence": probs[best_domain],
            "probabilities": probs,
            "cleaned_text": cleaned,
        }

    def predict_domain_indobert(self, text: str) -> Dict[str, Any]:
        self._ensure_encoder()
        cleaned = preprocess_text(text)
        enc_input = str(text).strip() if len(str(text).strip()) > 10 else cleaned
        vec = encode_texts_indobert(
            [enc_input], self._enc_tokenizer, self._enc_model, batch_size=1, prefix="passage: "
        )
        probs_arr = self.indobert_clf.predict_proba(vec)[0]
        classes = list(self.indobert_clf.classes_)
        probs = {cls: float(p) for cls, p in zip(classes, probs_arr)}
        best_domain = max(probs, key=probs.get)
        return {
            "model_name": f"Pre-trained Transformer ({INDOBERT_ENCODER_ID})",
            "domain": best_domain,
            "domain_display": DOMAIN_DISPLAY[best_domain],
            "confidence": probs[best_domain],
            "probabilities": probs,
            "embedding": vec,
        }

    def predict_domain_dual(self, text: str) -> Dict[str, Any]:
        svm_res = self.predict_domain_svm(text)
        bert_res = self.predict_domain_indobert(text)

        # Balanced 50/50 ensemble: Pre-trained Indo-E5 Transformer (97.44%) + TF-IDF LinearSVC (95.73%)
        ensemble_probs = {
            cls: round(0.50 * svm_res["probabilities"].get(cls, 0.0) + 0.50 * bert_res["probabilities"].get(cls, 0.0), 4)
            for cls in DOMAIN_LABELS
        }
        best_domain = max(ensemble_probs, key=ensemble_probs.get)

        return {
            "domain": best_domain,
            "domain_display": DOMAIN_DISPLAY[best_domain],
            "confidence": ensemble_probs[best_domain],
            "ensemble_probabilities": ensemble_probs,
            "models_agree": svm_res["domain"] == bert_res["domain"],
            "svm": svm_res,
            "indobert": bert_res,
        }

    # ------------------------------------------------------------------
    # 3. Hybrid Semantic Job Retrieval (IndoBERT Dense + TF-IDF Lexical)
    # ------------------------------------------------------------------
    def retrieve_similar_jobs(
        self,
        query_text: str,
        top_k: int = 5,
        domain_filter: Optional[str] = None,
        query_embedding: Optional[np.ndarray] = None,
    ) -> List[Dict[str, Any]]:
        if query_embedding is None:
            self._ensure_encoder()
            query_embedding = encode_texts_indobert(
                [query_text], self._enc_tokenizer, self._enc_model, batch_size=1, prefix="query: "
            )

        # Dense semantic cosine similarity (IndoBERT)
        sem_scores = cosine_similarity(query_embedding, self.job_embeddings)[0]

        # Sparse lexical cosine similarity (TF-IDF)
        cleaned = preprocess_text(query_text)
        if cleaned:
            q_tfidf = self.tfidf.transform([cleaned])
            lex_scores = cosine_similarity(q_tfidf, self.job_tfidf)[0]
        else:
            lex_scores = np.zeros_like(sem_scores)

        # Hybrid score prioritizes Pre-trained Indonesian Transformer semantics + exact tech stack boost
        hybrid_scores = 0.75 * sem_scores + 0.25 * lex_scores

        # Optional domain filter
        df = self.dataset
        if domain_filter and domain_filter in DOMAIN_LABELS:
            mask = (df["label"] == domain_filter).to_numpy()
            filtered_scores = np.where(mask, hybrid_scores, -1.0)
        else:
            filtered_scores = hybrid_scores

        top_indices = np.argsort(filtered_scores)[::-1][:top_k]

        results: List[Dict[str, Any]] = []
        for idx in top_indices:
            if filtered_scores[idx] < 0:
                continue
            row = df.iloc[idx]
            desc = str(row["description"])
            skills = sorted(temukan_skill(str(row.get("text_clean", desc))))
            results.append(
                {
                    "index": int(idx),
                    "title": str(row["title"]),
                    "label": str(row["label"]),
                    "domain_display": DOMAIN_DISPLAY.get(str(row["label"]), str(row["label"])),
                    "source": str(row["source"]),
                    "url": str(row["url"]),
                    "description_preview": desc[:260].replace("\n", " ") + ("..." if len(desc) > 260 else ""),
                    "skills": skills[:10],
                    "similarity_pct": round(float(max(0.0, min(1.0, hybrid_scores[idx]))) * 100.0, 1),
                    "semantic_pct": round(float(max(0.0, min(1.0, sem_scores[idx]))) * 100.0, 1),
                    "lexical_pct": round(float(max(0.0, min(1.0, lex_scores[idx]))) * 100.0, 1),
                }
            )
        return results
