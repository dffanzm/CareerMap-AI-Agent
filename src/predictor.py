"""Model loader: Fine-Tuned Indo-E5 Transformer, WordPiece IndoBERT, Hybrid TF-IDF SVM, Semantic Retriever, & Corpus Explorer."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Dict, List, Optional

import joblib
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from src import DOMAIN_DISPLAY, DOMAIN_LABELS, INDOBERT_ENCODER_ID, INDOBERT_TOKENIZER_ID
from src.preprocessing import preprocess_text
from src.skills import temukan_skill


def build_finetuned_classifier_head(hidden_size: int = 384, num_classes: int = 4):
    """PyTorch classification head fine-tuned jointly with top 2 Transformer layers."""
    import torch.nn as nn

    return nn.Sequential(
        nn.Dropout(0.25),
        nn.Linear(hidden_size, 128),
        nn.GELU(),
        nn.Dropout(0.20),
        nn.Linear(128, num_classes),
    )


def mean_pool_normalize(hidden_states, attention_mask):
    """Differentiable L2-normalized mean pooling for PyTorch Transformer outputs."""
    import torch

    mask = attention_mask.unsqueeze(-1).float()
    summed = (hidden_states * mask).sum(dim=1)
    counts = mask.sum(dim=1).clamp(min=1e-9)
    pooled = summed / counts
    return torch.nn.functional.normalize(pooled, p=2, dim=1)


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
            pooled = mean_pool_normalize(outputs.last_hidden_state, encoded["attention_mask"])
            all_vecs.append(pooled.cpu().numpy().astype(np.float32))

    if not all_vecs:
        return np.zeros((0, 384), dtype=np.float32)
    return np.vstack(all_vecs)


class CareerMapModels:
    """Unified runtime container for Fine-Tuned Transformer + Supervised ML + Corpus Explorer."""

    def __init__(self, artifacts_dir: str | Path = "artifacts") -> None:
        self.artifacts_dir = Path(artifacts_dir)
        self.dataset: pd.DataFrame = pd.read_csv(self.artifacts_dir / "dataset_clean.csv")
        self.market_stats: Dict[str, Any] = json.loads(
            (self.artifacts_dir / "market_stats.json").read_text(encoding="utf-8")
        )

        # Classical supervised pipeline (Word+Char TF-IDF + Calibrated LinearSVC)
        svm_bundle = joblib.load(self.artifacts_dir / "tfidf_svm.joblib")
        self.tfidf = svm_bundle["tfidf"]
        self.svm_clf = svm_bundle["clf"]
        self.job_tfidf = sparse.load_npz(self.artifacts_dir / "job_tfidf.npz")

        # Transformer-based classifiers: Epoch-trained PyTorch MLP + RBF-SVM + LogReg
        clf_bundle = joblib.load(self.artifacts_dir / "indobert_clf.joblib")
        if isinstance(clf_bundle, dict):
            self.indobert_logreg = clf_bundle["logreg"]
            self.indobert_rbf = clf_bundle["rbf_svm"]
        else:
            self.indobert_logreg = clf_bundle
            self.indobert_rbf = None

        self.job_embeddings: np.ndarray = np.load(self.artifacts_dir / "job_embeddings.npy")
        self.mlp_head_path = self.artifacts_dir / "indoe5_mlp.pt"
        self.finetuned_delta_path = self.artifacts_dir / "indoe5_finetuned.pt"

        # Lazy-loaded Hugging Face Pre-trained Models & PyTorch MLP head
        self._wp_tokenizer: Any = None
        self._enc_tokenizer: Any = None
        self._enc_model: Any = None
        self._mlp_head: Any = None
        self._mlp_classes: List[str] = list(DOMAIN_LABELS)

    @property
    def wp_tokenizer(self) -> Any:
        """WordPiece tokenizer from indobenchmark/indobert-base-p1."""
        if self._wp_tokenizer is None:
            from transformers import AutoTokenizer

            self._wp_tokenizer = AutoTokenizer.from_pretrained(INDOBERT_TOKENIZER_ID)
        return self._wp_tokenizer

    def _ensure_encoder(self) -> None:
        """Load Indo-E5 backbone from Hugging Face + epoch-trained PyTorch MLP head."""
        if self._enc_model is None or self._enc_tokenizer is None:
            import torch
            from transformers import AutoModel, AutoTokenizer

            self._enc_tokenizer = AutoTokenizer.from_pretrained(INDOBERT_ENCODER_ID)
            self._enc_model = AutoModel.from_pretrained(
                INDOBERT_ENCODER_ID,
                low_cpu_mem_usage=True,
            )
            self._enc_model.eval()

            if self.mlp_head_path.exists():
                ckpt = torch.load(self.mlp_head_path, map_location="cpu", weights_only=False)
                head = build_finetuned_classifier_head(
                    hidden_size=384,
                    num_classes=len(ckpt.get("classes", DOMAIN_LABELS)),
                )
                head.load_state_dict(ckpt["head_state"])
                head.eval()
                self._mlp_head = head
                self._mlp_classes = list(ckpt.get("classes", DOMAIN_LABELS))

    def warmup_transformers(self) -> None:
        """Pre-load Hugging Face tokenizer & fine-tuned Transformer encoder during app startup."""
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
    # 2. Domain Classification: Word+Char TF-IDF SVM vs Fine-Tuned Indo-E5
    # ------------------------------------------------------------------
    def predict_domain_svm(self, text: str) -> Dict[str, Any]:
        cleaned = preprocess_text(text)
        vec = self.tfidf.transform([cleaned])
        probs_arr = self.svm_clf.predict_proba(vec)[0]
        classes = list(self.svm_clf.classes_)
        probs = {cls: float(p) for cls, p in zip(classes, probs_arr)}
        best_domain = max(probs, key=probs.get)
        return {
            "model_name": "TF-IDF (1,2-gram) + LinearSVC",
            "domain": best_domain,
            "domain_display": DOMAIN_DISPLAY[best_domain],
            "confidence": probs[best_domain],
            "probabilities": probs,
            "cleaned_text": cleaned,
        }

    def predict_domain_indobert(self, text: str) -> Dict[str, Any]:
        import torch

        self._ensure_encoder()
        cleaned = preprocess_text(text)
        enc_input = str(text).strip() if len(str(text).strip()) > 10 else cleaned
        vec = encode_texts_indobert(
            [enc_input], self._enc_tokenizer, self._enc_model, batch_size=1, prefix="passage: "
        )

        # Primary Transformer head: 20-Epoch PyTorch Neural MLP
        if self._mlp_head is not None:
            with torch.no_grad():
                logits = self._mlp_head(torch.from_numpy(vec))
                probs_arr = torch.softmax(logits, dim=-1).squeeze(0).cpu().numpy()
            classes = self._mlp_classes
            model_label = "Indo-E5 + PyTorch MLP (20 Epochs)"
        else:
            probs_arr = self.indobert_logreg.predict_proba(vec)[0]
            classes = list(self.indobert_logreg.classes_)
            model_label = "Indo-E5 + Logistic Regression"

        probs = {cls: float(p) for cls, p in zip(classes, probs_arr)}
        best_domain = max(probs, key=probs.get)

        # Secondary Transformer head: Non-linear RBF-SVM on 384d Indo-E5 embeddings
        if self.indobert_rbf is not None:
            rbf_arr = self.indobert_rbf.predict_proba(vec)[0]
            rbf_probs = {cls: float(p) for cls, p in zip(self.indobert_rbf.classes_, rbf_arr)}
        else:
            rbf_probs = probs
        rbf_domain = max(rbf_probs, key=rbf_probs.get)

        return {
            "model_name": model_label,
            "domain": best_domain,
            "domain_display": DOMAIN_DISPLAY[best_domain],
            "confidence": probs[best_domain],
            "probabilities": probs,
            "rbf": {
                "model_name": "Indo-E5 + RBF-SVM",
                "domain": rbf_domain,
                "domain_display": DOMAIN_DISPLAY[rbf_domain],
                "confidence": rbf_probs[rbf_domain],
                "probabilities": rbf_probs,
            },
            "embedding": vec,
        }

    def predict_domain_dual(self, text: str) -> Dict[str, Any]:
        svm_res = self.predict_domain_svm(text)
        bert_res = self.predict_domain_indobert(text)
        rbf_res = bert_res["rbf"]

        # Tri-Model Production Soft-Voting Ensemble (35% Indo-E5 MLP + 30% Indo-E5 RBF-SVM + 35% Word TF-IDF SVM)
        ensemble_probs = {
            cls: round(
                0.35 * bert_res["probabilities"].get(cls, 0.0)
                + 0.30 * rbf_res["probabilities"].get(cls, 0.0)
                + 0.35 * svm_res["probabilities"].get(cls, 0.0),
                4,
            )
            for cls in DOMAIN_LABELS
        }
        best_domain = max(ensemble_probs, key=ensemble_probs.get)

        return {
            "domain": best_domain,
            "domain_display": DOMAIN_DISPLAY[best_domain],
            "confidence": ensemble_probs[best_domain],
            "ensemble_probabilities": ensemble_probs,
            "models_agree": (svm_res["domain"] == bert_res["domain"] == rbf_res["domain"]),
            "svm": svm_res,
            "indobert": bert_res,
            "rbf": rbf_res,
        }

    # ------------------------------------------------------------------
    # 3. Hybrid Semantic Job Retrieval (Fine-Tuned Indo-E5 + TF-IDF)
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

        sem_scores = cosine_similarity(query_embedding, self.job_embeddings)[0]

        cleaned = preprocess_text(query_text)
        if cleaned:
            q_tfidf = self.tfidf.transform([cleaned])
            lex_scores = cosine_similarity(q_tfidf, self.job_tfidf)[0]
        else:
            lex_scores = np.zeros_like(sem_scores)

        hybrid_scores = 0.75 * sem_scores + 0.25 * lex_scores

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

    # ------------------------------------------------------------------
    # 3B. Live Job NLP Scoring & Ranking (Runs Trained Models on Fresh Live Jobs!)
    # ------------------------------------------------------------------
    def score_and_rank_live_jobs(
        self,
        query_text: str,
        live_jobs: List[Dict[str, Any]],
        user_skills: Optional[set[str]] = None,
        target_domain: Optional[str] = None,
        top_k: int = 8,
    ) -> List[Dict[str, Any]]:
        """Apply trained Tri-Model Ensemble + Indo-E5 + Skill Extractor LIVE on newly fetched portal jobs."""
        import torch

        if not live_jobs:
            return []

        self._ensure_encoder()
        user_skills = user_skills or set()

        # 1. Batch-encode query + all live jobs using Pre-trained Indo-E5 in one fast pass
        q_emb = encode_texts_indobert(
            [query_text], self._enc_tokenizer, self._enc_model, batch_size=1, prefix="query: "
        )
        job_texts = [f"{j['title']}. {j['description']}" for j in live_jobs]
        job_embs = encode_texts_indobert(
            job_texts, self._enc_tokenizer, self._enc_model, batch_size=32, max_length=256, prefix="passage: "
        )
        sem_scores = cosine_similarity(q_emb, job_embs)[0]

        # 2. Batch-classify every live job with our trained Tri-Model Ensemble!
        cleaned_jobs = [preprocess_text(t) for t in job_texts]
        X_tfidf = self.tfidf.transform(cleaned_jobs)
        svm_probs = self.svm_clf.predict_proba(X_tfidf)
        svm_col = [list(self.svm_clf.classes_).index(l) for l in DOMAIN_LABELS]
        svm_probs = svm_probs[:, svm_col]

        if self._mlp_head is not None:
            with torch.no_grad():
                mlp_probs = torch.softmax(self._mlp_head(torch.from_numpy(job_embs)), dim=-1).numpy()
        else:
            lr_col = [list(self.indobert_logreg.classes_).index(l) for l in DOMAIN_LABELS]
            mlp_probs = self.indobert_logreg.predict_proba(job_embs)[:, lr_col]

        if self.indobert_rbf is not None:
            rbf_col = [list(self.indobert_rbf.classes_).index(l) for l in DOMAIN_LABELS]
            rbf_probs = self.indobert_rbf.predict_proba(job_embs)[:, rbf_col]
        else:
            rbf_probs = mlp_probs

        ens_probs = 0.35 * mlp_probs + 0.30 * rbf_probs + 0.35 * svm_probs

        # 3. Lexical similarity between query and live jobs
        q_clean = preprocess_text(query_text)
        if q_clean:
            q_vec = self.tfidf.transform([q_clean])
            lex_scores = cosine_similarity(q_vec, X_tfidf)[0]
        else:
            lex_scores = np.zeros(len(live_jobs))

        scored: List[Dict[str, Any]] = []
        for i, job in enumerate(live_jobs):
            pred_idx = int(np.argmax(ens_probs[i]))
            pred_domain = DOMAIN_LABELS[pred_idx]
            pred_conf = float(ens_probs[i, pred_idx])

            job_skills = temukan_skill(job_texts[i])
            matched_u = sorted(job_skills & user_skills)
            missing_u = sorted(job_skills - user_skills)

            domain_bonus = 0.15 if (target_domain and pred_domain == target_domain) else 0.0
            final_score = 0.65 * float(sem_scores[i]) + 0.20 * float(lex_scores[i]) + domain_bonus
            desc = str(job["description"])

            scored.append(
                {
                    "title": job["title"],
                    "company": job.get("company", ""),
                    "location": job.get("location", "Indonesia"),
                    "work_mode": job.get("work_mode", "Indonesia"),
                    "fresh_grad": bool(job.get("fresh_grad", False)),
                    "posted_at": job.get("posted_at", "Aktif"),
                    "label": pred_domain,
                    "domain_display": DOMAIN_DISPLAY[pred_domain],
                    "domain_confidence_pct": round(pred_conf * 100.0, 1),
                    "source": job["source"],
                    "url": job["url"],
                    "is_live": True,
                    "description_preview": desc[:260].replace("\n", " ") + ("..." if len(desc) > 260 else ""),
                    "skills": sorted(job_skills)[:10],
                    "matched_user_skills": matched_u[:8],
                    "missing_user_skills": missing_u[:6],
                    "similarity_pct": round(float(max(0.0, min(0.99, final_score))) * 100.0, 1),
                    "semantic_pct": round(float(max(0.0, min(1.0, sem_scores[i]))) * 100.0, 1),
                    "lexical_pct": round(float(max(0.0, min(1.0, lex_scores[i]))) * 100.0, 1),
                }
            )

        scored.sort(key=lambda x: x["similarity_pct"], reverse=True)
        return scored[:top_k]

    # ------------------------------------------------------------------
    # 4. Deep Corpus Vocabulary & Keyword-in-Context (KWIC) Explorer
    # ------------------------------------------------------------------
    def explore_domain_vocabulary(
        self,
        domain: str,
        ngram_mode: str = "Bigram (Frasa 2 Kata)",
        top_n: int = 20,
    ) -> pd.DataFrame:
        """Compute most distinctive terms (TF-IDF) for a chosen domain across all 777 jobs."""
        ngram_map = {
            "Unigram (1 Kata)": (1, 1),
            "Bigram (Frasa 2 Kata)": (2, 2),
            "Unigram + Bigram": (1, 2),
        }
        ngram_range = ngram_map.get(ngram_mode, (1, 2))
        df = self.dataset
        texts = df["text_clean"].fillna("").tolist()

        vec = TfidfVectorizer(ngram_range=ngram_range, min_df=3, max_df=0.80, sublinear_tf=True)
        X = vec.fit_transform(texts)
        terms = vec.get_feature_names_out()

        in_mask = (df["label"] == domain).to_numpy()
        out_mask = ~in_mask

        in_mean = np.asarray(X[in_mask].mean(axis=0)).ravel()
        out_mean = np.asarray(X[out_mask].mean(axis=0)).ravel()
        # Distinctiveness score = high in target domain, low in other domains
        distinctiveness = in_mean - 0.55 * out_mean
        doc_freq = np.asarray((X[in_mask] > 0).sum(axis=0)).ravel()
        n_domain = int(in_mask.sum())

        top_idx = np.argsort(distinctiveness)[::-1][:top_n]
        rows = []
        for idx in top_idx:
            if doc_freq[idx] <= 0:
                continue
            rows.append(
                {
                    "Istilah / Frasa": terms[idx],
                    "Jumlah Lowongan": int(doc_freq[idx]),
                    "Cakupan (%)": round(int(doc_freq[idx]) / max(n_domain, 1) * 100.0, 1),
                    "Skor Khas TF-IDF": round(float(in_mean[idx]), 4),
                }
            )
        return pd.DataFrame(rows)

    def search_keyword_concordance(self, keyword: str, max_samples: int = 8) -> Dict[str, Any]:
        """Search any arbitrary word/phrase across all 777 jobs and return domain breakdown + KWIC snippets."""
        q = keyword.strip()
        if not q:
            return {"total_hits": 0, "domain_hits": {}, "snippets": []}

        pattern = re.compile(rf"(?i)(?<!\w){re.escape(q)}(?!\w)")
        df = self.dataset

        domain_hits = {d: 0 for d in DOMAIN_LABELS}
        snippets: List[Dict[str, str]] = []
        total_hits = 0

        for _, row in df.iterrows():
            raw_text = f"{row['title']} — {row['description']}"
            match = pattern.search(raw_text)
            if match:
                total_hits += 1
                lbl = str(row["label"])
                domain_hits[lbl] = domain_hits.get(lbl, 0) + 1
                if len(snippets) < max_samples:
                    start = max(0, match.start() - 75)
                    end = min(len(raw_text), match.end() + 95)
                    snippet = raw_text[start:end].replace("\n", " ").strip()
                    snippets.append(
                        {
                            "title": str(row["title"]),
                            "domain": DOMAIN_DISPLAY.get(lbl, lbl),
                            "source": str(row["source"]),
                            "url": str(row["url"]),
                            "snippet": f"...{snippet}...",
                        }
                    )

        return {
            "keyword": q,
            "total_hits": total_hits,
            "pct_corpus": round(total_hits / max(len(df), 1) * 100.0, 1),
            "domain_hits": domain_hits,
            "snippets": snippets,
        }
