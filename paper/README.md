# 📚 Daftar Paper Acuan Resmi — Tugas Besar & UTS NLP (CareerMap Agent)

Folder ini berisi dokumen dan paper ilmiah (*peer-reviewed* & preprint kredibel) yang menjadi fondasi teoretis dan teknis perancangan **CareerMap AI Agent**, mencakup arsitektur Transformer, model pre-trained bahasa Indonesia (**IndoBERT**), tokenisasi **WordPiece**, serta benchmark NLP bahasa Indonesia.

---

## 📑 Ringkasan Paper Acuan

### 1. IndoNLU & IndoBERT (Paper Utama / Rujukan Model)
- **Judul**: *IndoNLU: Benchmark and Resources for Evaluating Indonesian Natural Language Understanding*
- **Penulis**: Bryan Wilie, Karissa Vincentio, Genta Indra Winata, Samuel Cahyawijaya, Xiaohong Li, Zhi Yuan Lim, Sidik Soleman, Rahmad Mahendra, Pascale Fung, Syafri Bahar, Ayu Purwarianti
- **Tahun & Konferensi**: 2020, Proceedings of the 1st Conference of the Asia-Pacific Chapter of the Association for Computational Linguistics and the 10th International Joint Conference on Natural Language Processing (AACL-IJCNLP 2020)
- **ArXiv**: [arXiv:2009.05387](https://arxiv.org/abs/2009.05387)
- **File PDF**: [`2009.05387_IndoNLU_IndoBERT_Wilie_et_al.pdf`](./2009.05387_IndoNLU_IndoBERT_Wilie_et_al.pdf)
- **Relevansi Proyek**:
  - Merupakan rujukan primer untuk model **`indobenchmark/indobert-base-p1`**.
  - Mengembangkan model BERT khusus bahasa Indonesia pertama yang dilatih pada korpus Indo4B (sekitar 4 miliar token bahasa Indonesia dari berita, Twitter, dan Wikipedia).
  - Menggunakan algoritma tokenisasi **WordPiece** dengan kosakata 30.521 token.

---

### 2. BERT: Pre-training of Deep Bidirectional Transformers
- **Judul**: *BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding*
- **Penulis**: Jacob Devlin, Ming-Wei Chang, Kenton Lee, Kristina Toutanova (Google AI Language)
- **Tahun & Konferensi**: 2018 / 2019, NAACL-HLT 2019
- **ArXiv**: [arXiv:1810.04805](https://arxiv.org/abs/1810.04805)
- **File PDF**: [`1810.04805_BERT_Devlin_et_al.pdf`](./1810.04805_BERT_Devlin_et_al.pdf)
- **Relevansi Proyek**:
  - Fondasi algoritma *masked language modeling* (MLM) dan *next sentence prediction* (NSP).
  - Menjelaskan mekanisme representasi kontekstual dua arah (*bidirectional contextual embeddings*) dan cara kerja tokenisasi **WordPiece** (pemisahan subword dengan awalan `##`).

---

### 3. Attention Is All You Need (Fondasi Arsitektur Transformer)
- **Judul**: *Attention Is All You Need*
- **Penulis**: Ashish Vaswani, Noam Shazeer, Niki Parmar, Jakob Uszkoreit, Llion Jones, Aidan N. Gomez, Łukasz Kaiser, Illia Polosukhin (Google Brain & Google Research)
- **Tahun & Konferensi**: 2017, Advances in Neural Information Processing Systems (NeurIPS 2017)
- **ArXiv**: [arXiv:1706.03762](https://arxiv.org/abs/1706.03762)
- **File PDF**: [`1706.03762_Attention_Is_All_You_Need_Vaswani_et_al.pdf`](./1706.03762_Attention_Is_All_You_Need_Vaswani_et_al.pdf)
- **Relevansi Proyek**:
  - Paper penemu arsitektur **Transformer** yang menggantikan RNN/LSTM dengan mekanisme **Scaled Dot-Product Multi-Head Self-Attention**.
  - Menjadi dasar arsitektur semua model LLM dan BERT yang digunakan pada proyek ini.

---

### 4. IndoLEM & Indo4B (Evaluasi Morfologi & Sintaksis Indonesia)
- **Judul**: *IndoLEM and IndoBERT: A Benchmark Dataset and Pre-trained Language Model for Indonesian NLP*
- **Penulis**: Fajri Koto, Afshin Rahimi, Jey Han Lau, Timothy Baldwin
- **Tahun & Konferensi**: 2020, COLING 2020
- **ArXiv**: [arXiv:2011.00677](https://arxiv.org/abs/2011.00677)
- **File PDF**: [`2011.00677_IndoLEM_Indo4B_Koto_et_al.pdf`](./2011.00677_IndoLEM_Indo4B_Koto_et_al.pdf)
- **Relevansi Proyek**:
  - Membahas variasi pretrained transformer bahasa Indonesia lainnya (`indolem/indobert-base-uncased`).
  - Meneliti aspek morfologi bahasa Indonesia (afiksasi/imbuhan) dan bagaimana representasi subword BERT menangani struktur bahasa Indonesia.

---

## 🏷️ Format Sitasi BibTeX

```bibtex
@inproceedings{wilie2020indonlu,
  title     = {IndoNLU: Benchmark and Resources for Evaluating Indonesian Natural Language Understanding},
  author    = {Wilie, Bryan and Vincentio, Karissa and Winata, Genta Indra and Cahyawijaya, Samuel and Li, Xiaohong and Lim, Zhi Yuan and Soleman, Sidik and Mahendra, Rahmad and Fung, Pascale and Bahar, Syafri and Purwarianti, Ayu},
  booktitle = {Proceedings of the 1st Conference of the Asia-Pacific Chapter of the Association for Computational Linguistics and the 10th International Joint Conference on Natural Language Processing},
  pages     = {843--860},
  year      = {2020},
  url       = {https://aclanthology.org/2020.aacl-main.85/}
}

@inproceedings{devlin2019bert,
  title     = {BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding},
  author    = {Devlin, Jacob and Chang, Ming-Wei and Lee, Kenton and Toutanova, Kristina},
  booktitle = {Proceedings of NAACL-HLT 2019},
  pages     = {4171--4186},
  year      = {2019},
  url       = {https://aclanthology.org/N19-1423/}
}

@inproceedings{vaswani2017attention,
  title     = {Attention Is All You Need},
  author    = {Vaswani, Ashish and Shazeer, Noam and Parmar, Niki and Uszkoreit, Jakob and Jones, Llion and Gomez, Aidan N. and Kaiser, {\L}ukasz and Polosukhin, Illia},
  booktitle = {Advances in Neural Information Processing Systems (NeurIPS 2017)},
  volume    = {30},
  year      = {2017},
  url       = {https://arxiv.org/abs/1706.03762}
}

@inproceedings{koto2020indolem,
  title     = {IndoLEM and IndoBERT: A Benchmark Dataset and Pre-trained Language Model for Indonesian NLP},
  author    = {Koto, Fajri and Rahimi, Afshin and Lau, Jey Han and Baldwin, Timothy},
  booktitle = {Proceedings of the 28th International Conference on Computational Linguistics (COLING 2020)},
  pages     = {757--770},
  year      = {2020},
  url       = {https://aclanthology.org/2020.coling-main.66/}
}
```

