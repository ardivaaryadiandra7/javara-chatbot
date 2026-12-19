"""TUGAS 3: Embedding dokumen (langkah 5).

Tujuan: mengubah teks tiap dokumen menjadi vektor. Hasil disimpan di cache, jadi
dokumen yang tidak berubah TIDAK memanggil API lagi saat skrip dijalankan ulang.
Hasil: artifacts/embeddings.npz, artifacts/embedding_cache.json

Jalankan:  python -m scripts.s03_embed_docs
"""
import hashlib
import json
import sys

import numpy as np

from src.config import DOCS_PATH, EMBED_CACHE_PATH, EMBEDDINGS_PATH
from src.ingestion.embedder import get_embedder

if not DOCS_PATH.exists():
    sys.exit("artifacts/docs.jsonl belum ada. Jalankan s02 dulu.")

"""
Baca dokumen, panggil embedder, simpan hasil ke cache + npz
"""
docs = [json.loads(line) for line in DOCS_PATH.read_text(encoding="utf-8").splitlines() if line.strip()]
emb = get_embedder()
print(f"Embedder: {emb.fingerprint} | dokumen: {len(docs)}")

"""
Cek cache: dokumen yang sudah ada di cache tidak perlu dipanggil ke API lagi.
Cache key: SHA256(f"{fingerprint}|RETRIEVAL_DOCUMENT|{text}"), 
sehingga jika fingerprint embedder berubah, cache akan diabaikan.
"""
def cache_key(text: str) -> str:
    return hashlib.sha256(f"{emb.fingerprint}|RETRIEVAL_DOCUMENT|{text}".encode("utf-8")).hexdigest()

cache = json.loads(EMBED_CACHE_PATH.read_text()) if EMBED_CACHE_PATH.exists() else {}
keys = [cache_key(d["text"]) for d in docs]
todo = [(k, d) for k, d in zip(keys, docs) if k not in cache]
print(f"Dari cache: {len(docs) - len(todo)} | perlu dipanggil ke API: {len(todo)}")

if todo:
    new_vecs = emb.embed_documents([d["text"] for _, d in todo])
    for (k, _), v in zip(todo, new_vecs):
        cache[k] = [round(float(x), 6) for x in v]

vectors = np.array([cache[k] for k in keys], dtype=np.float32)

"""
Pemeriksaan : Memastikan hasil embedding sesuai dengan harapan
"""
assert vectors.ndim == 2 and len(vectors) == len(docs), "Jumlah vektor tidak sama dengan jumlah dokumen"
assert not np.isnan(vectors).any(), "Ada nilai NaN pada vektor"
norms = np.linalg.norm(vectors, axis=1)
print(f"Bentuk vektor: {vectors.shape} | norma min/maks: {norms.min():.3f}/{norms.max():.3f}")

np.savez(EMBEDDINGS_PATH, ids=np.array([d["id"] for d in docs]), keys=np.array(keys),
         vectors=vectors, fingerprint=np.array(emb.fingerprint))
EMBED_CACHE_PATH.write_text(json.dumps({k: cache[k] for k in keys}), encoding="utf-8")  # buang cache usang
print(f"Tersimpan: {EMBEDDINGS_PATH}")