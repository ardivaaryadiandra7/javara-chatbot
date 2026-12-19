"""TUGAS (langkah 7): embedding pertanyaan dengan cache di disk.

Evaluasi menjalankan puluhan pertanyaan berulang kali. Dengan cache, pertanyaan
yang sama tidak memanggil API lagi (hemat kuota dan waktu).
"""
import hashlib
import json

import numpy as np

from src.config import QUERY_CACHE_PATH

def _key(fingerprint: str, query: str) -> str:
    """Buat kunci cache dari fingerprint model embedding + teks pertanyaan.

    Args:
        fingerprint: fingerprint model embedding
        query: teks pertanyaan

    Returns:
        kunci cache (str)
    """
    return hashlib.sha256(f"{fingerprint}|RETRIEVAL_QUERY|{query}".encode("utf-8")).hexdigest()

def embed_queries_cached(embedder, queries) -> np.ndarray:
    """Hitung embedding pertanyaan dengan cache di disk.

    Args:
        embedder: instance Embedder (src.ingestion.embedder)
        queries: iterable teks pertanyaan

    Returns:
        array 2D (n, dim) vektor embedding pertanyaan
    """
    queries = [str(q) for q in queries]
    cache = json.loads(QUERY_CACHE_PATH.read_text()) if QUERY_CACHE_PATH.exists() else {}
    keys = [_key(embedder.fingerprint, q) for q in queries]
    todo = {k: q for k, q in zip(keys, queries) if k not in cache}   # buang duplikat
    if todo:
        vecs = embedder.embed_queries(list(todo.values()))
        for k, v in zip(todo, vecs):
            cache[k] = [round(float(x), 6) for x in v]
        QUERY_CACHE_PATH.write_text(json.dumps(cache), encoding="utf-8")
    return np.array([cache[k] for k in keys], dtype=np.float32)