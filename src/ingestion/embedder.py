"""TUGAS: pembungkus model embedding.

- GeminiEmbedder : memanggil Gemini API (dipakai untuk hasil sebenarnya).
- FakeEmbedder   : berbasis hash n-gram karakter, HANYA untuk menguji alur tanpa API.
                   Kualitas semantiknya tidak representatif.

Dokumen memakai task_type RETRIEVAL_DOCUMENT, pertanyaan memakai RETRIEVAL_QUERY.
Model dan dimensi untuk dokumen dan pertanyaan HARUS sama.
"""

import hashlib
import re
import time

import numpy as np

from src.config import (EMBED_BATCH_SIZE, EMBED_SLEEP_SEC, EMBEDDER, EMBEDDING_DIM,
                        EMBEDDING_MODEL, GEMINI_API_KEY)


def l2_normalize(m: np.ndarray) -> np.ndarray:
    """Normalisasi L2 baris demi baris. Baris nol tetap nol.
    
    Args:
        m: array 2D (n, d) atau 1D (d)

    Returns:
        array 2D (n, d) atau 1D (d) dengan panjang L2 = 1.0 per baris 
        (atau tetap nol jika baris nol)
    """
    m = np.atleast_2d(m).astype(np.float32)
    norm = np.linalg.norm(m, axis=1, keepdims=True)
    norm[norm == 0] = 1.0
    return m / norm


class FakeEmbedder:
    """Embedder palsu berbasis hash n-gram karakter. HANYA untuk menguji alur tanpa API."""
    def __init__(self, dim: int):
        self.dim = dim
        self.fingerprint = f"fake-hash|{dim}"

    def _vec(self, text: str) -> np.ndarray:
        """Hitung vektor embedding palsu dari teks. 
        Hanya untuk pengujian alur, kualitas semantik tidak representatif.
        
        Args:
            text: teks input

        Returns:
            vektor embedding 1D (dim,)
        """
        v = np.zeros(self.dim, dtype=np.float32)
        t = " " + re.sub(r"\s+", " ", text.lower()) + " "
        for i in range(len(t) - 2):
            h = int(hashlib.md5(t[i:i + 3].encode("utf-8")).hexdigest(), 16)
            v[h % self.dim] += 1.0
        return v

    def embed_documents(self, texts):
        """Hitung embedding untuk dokumen (task_type RETRIEVAL_DOCUMENT).

        Args:
            texts: iterable teks dokumen

        Returns:
            array 2D (n, dim) vektor embedding dokumen
        """
        return l2_normalize(np.array([self._vec(t) for t in texts]))

    def embed_query(self, text):
        """Hitung embedding untuk pertanyaan (task_type RETRIEVAL_QUERY).
        
        Args:
            text: teks pertanyaan
            
        Returns:
            vektor embedding 1D (dim,)
        """
        return l2_normalize(self._vec(text))[0]

    def embed_queries(self, texts):
        """Hitung embedding untuk pertanyaan (task_type RETRIEVAL_QUERY).
        
        Args:
            texts: iterable teks pertanyaan

        Returns:
            array 2D (n, dim) vektor embedding pertanyaan
        """
        return l2_normalize(np.array([self._vec(t) for t in texts]))

class GeminiEmbedder:
    """Embedder berbasis Gemini API. Dipakai untuk hasil sebenarnya."""
    def __init__(self, api_key, model, dim, batch_size=16, sleep_sec=1.0, max_retries=6):
        if not api_key:
            raise RuntimeError("GEMINI_API_KEY belum diisi. Salin .env.example menjadi .env lalu isi.")
        from google import genai
        from google.genai import types
        self._types = types
        self.client = genai.Client(api_key=api_key)
        self.model, self.dim = model, dim
        self.batch_size, self.sleep_sec, self.max_retries = batch_size, sleep_sec, max_retries
        self.fingerprint = f"{model}|{dim}"

    def _call(self, batch, task_type):
        """Panggil API embedding Gemini untuk batch teks.
        
        Args:
            batch: list teks
            task_type: tipe tugas (RETRIEVAL_DOCUMENT atau RETRIEVAL_QUERY)
        
        Returns:
            list vektor embedding 2D (len(batch), dim)
        """
        cfg = self._types.EmbedContentConfig(task_type=task_type, output_dimensionality=self.dim)
        for attempt in range(self.max_retries):
            try:
                res = self.client.models.embed_content(model=self.model, contents=batch, config=cfg)
                vecs = [e.values for e in res.embeddings]
                if len(vecs) != len(batch):
                    raise ValueError(f"API mengembalikan {len(vecs)} vektor untuk {len(batch)} teks. "
                                     f"Cek cara batch untuk model '{self.model}'.")
                return vecs
            except Exception as exc:                      
                code = getattr(exc, "code", None)
                if code in (400, 401, 403, 404) or isinstance(exc, ValueError):
                    raise                                   # kesalahan permanen: jangan diulang
                wait = min(2 ** attempt * 2, 60)
                print(f"  [retry {attempt + 1}/{self.max_retries}] {type(exc).__name__}: "
                      f"{str(exc)[:100]} -> tunggu {wait} detik")
                time.sleep(wait)
        raise RuntimeError("Gagal memanggil API embedding. Periksa API key, kuota, dan koneksi.")

    def _embed(self, texts, task_type):
        """Hitung embedding untuk teks (dokumen atau pertanyaan) dengan batching.
        
        Args:
            texts: list teks
            task_type: tipe tugas (RETRIEVAL_DOCUMENT atau RETRIEVAL_QUERY)
        
        Returns:
            array 2D (n, dim) vektor embedding
        """
        out = []
        for i in range(0, len(texts), self.batch_size):
            out += self._call(texts[i:i + self.batch_size], task_type)
            if i + self.batch_size < len(texts):
                time.sleep(self.sleep_sec)
        return l2_normalize(np.array(out, dtype=np.float32))

    def embed_documents(self, texts):
        """Hitung embedding untuk dokumen (task_type RETRIEVAL_DOCUMENT).

        Args:
            texts: iterable teks dokumen

        Returns:
            array 2D (n, dim) vektor embedding dokumen
        """
        return self._embed(list(texts), "RETRIEVAL_DOCUMENT")

    def embed_query(self, text):
        """Hitung embedding untuk pertanyaan (task_type RETRIEVAL_QUERY).

        Args:
            text: teks pertanyaan

        Returns:
            vektor embedding 1D (dim,)
        """
        return self._embed([text], "RETRIEVAL_QUERY")[0]

    def embed_queries(self, texts):
        """Hitung embedding untuk pertanyaan (task_type RETRIEVAL_QUERY).

        Args:
            texts: iterable teks pertanyaan

        Returns:
            array 2D (n, dim) vektor embedding pertanyaan
        """
        return self._embed(list(texts), "RETRIEVAL_QUERY")

def get_embedder():
    """Buat embedder sesuai konfigurasi EMBEDDER.

    Returns:
        instance GeminiEmbedder atau FakeEmbedder
    """
    if EMBEDDER == "fake":
        return FakeEmbedder(EMBEDDING_DIM)
    if EMBEDDER == "gemini":
        return GeminiEmbedder(GEMINI_API_KEY, EMBEDDING_MODEL, EMBEDDING_DIM,
                              EMBED_BATCH_SIZE, EMBED_SLEEP_SEC)
    raise ValueError(f"EMBEDDER tidak dikenal: {EMBEDDER} (pilih gemini atau fake)")