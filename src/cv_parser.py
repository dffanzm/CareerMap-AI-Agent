"""CV PDF and plain-text extraction helper for CareerMap AI Agent."""

from __future__ import annotations

import io
from typing import Tuple


def extract_cv_text(uploaded_file) -> Tuple[str, str]:
    """Extract text from a Streamlit UploadedFile (PDF or TXT).

    Returns:
        (extracted_text, status_message)
    """
    if uploaded_file is None:
        return "", ""

    name = getattr(uploaded_file, "name", "").lower()
    raw_bytes = uploaded_file.getvalue()

    if name.endswith(".txt"):
        text = raw_bytes.decode("utf-8", errors="ignore").strip()
        return text, f"Berhasil membaca berkas teks ({len(text.split())} kata)."

    if name.endswith(".pdf"):
        try:
            from pypdf import PdfReader

            reader = PdfReader(io.BytesIO(raw_bytes))
            pages = []
            for page in reader.pages:
                content = page.extract_text() or ""
                if content.strip():
                    pages.append(content.strip())
            text = "\n".join(pages).strip()
            if not text:
                return (
                    "",
                    "PDF terbaca tetapi tidak memiliki lapisan teks (kemungkinan hasil scan gambar). Silakan ketik skill/profil secara manual.",
                )
            return text, f"Berhasil mengekstrak CV PDF ({len(reader.pages)} halaman, {len(text.split())} kata)."
        except Exception as exc:
            return "", f"Gagal membaca PDF: {exc}"

    return "", "Format berkas belum didukung. Gunakan PDF atau TXT."
